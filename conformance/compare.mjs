#!/usr/bin/env node
/**
 * Conformance comparator.
 *
 *   node compare.mjs [--results out/results] [--packs out/packs] [--goldens goldens]
 *                    [--rerun out/rerun] [--require a,b,c] [--report out/report.json]
 *                    [--strict-fingerprints]
 *   node compare.mjs --bless [--reference webgpu-f32]
 *
 * Every result directory (one per backend variant) is checked against the
 * committed goldens. Because all variants are checked against the same goldens,
 * passing means the backends agree with each other, not just with themselves.
 *
 * Checks, tightest first:
 *   pack         result and golden were produced from the current scene pack
 *   finite       no NaN / Inf anywhere
 *   forward      one neural V-cycle from fixed inputs      (relative L-inf)
 *   gradient     physics gradient at a perturbed state     (relative L-inf)
 *   frame1       positions after the first frame           (max vertex distance)
 *   late         later checkpoints: centroid, extents, mean edge strain
 *                (aggregates only: per-vertex positions diverge chaotically)
 *   invariants   pinned vertices fixed, floor and sphere respected, strain bounded
 *   determinism  (with --rerun) a second run of the same variant is bit-identical
 *   fingerprint  exact output hash per variant vs the blessed run; advisory unless
 *                --strict-fingerprints (bit-exact output is platform-specific)
 */
import { readFileSync, readdirSync, existsSync, mkdirSync, copyFileSync, writeFileSync, statSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { decodeTnpk, fnv1a64Words } from "./lib/tnpk.mjs";

const here = dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const a = {
    results: join(here, "out", "results"), packs: join(here, "out", "packs"), goldens: join(here, "goldens"),
    rerun: null, require: [], report: join(here, "out", "report.json"), bless: false, reference: "webgpu-f32",
    tolerances: join(here, "tolerances.json"), strictFingerprints: false,
  };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === "--bless") a.bless = true;
    else if (k === "--strict-fingerprints") a.strictFingerprints = true;
    else if (k === "--require") a.require = argv[++i].split(",").filter(Boolean);
    else if (["--results", "--packs", "--goldens", "--rerun", "--report", "--reference", "--tolerances"].includes(k)) a[k.slice(2)] = argv[++i];
    else throw new Error(`unknown argument ${k}`);
  }
  return a;
}

const text = (rec) => (rec ? new TextDecoder().decode(rec) : "");
const listDirs = (root) => (existsSync(root) ? readdirSync(root).filter((d) => statSync(join(root, d)).isDirectory()).sort() : []);
const listScenes = (dir) => readdirSync(dir).filter((f) => f.endsWith(".tnpk")).map((f) => f.slice(0, -5)).sort();

function allFinite(arr) {
  for (let i = 0; i < arr.length; i++) if (!Number.isFinite(arr[i])) return false;
  return true;
}

/** max |a - b| over selected components, divided by max |b|. */
function relLinf(a, b, stride = 1, comps = 1) {
  if (a.length !== b.length) return Infinity;
  let d = 0, m = 0;
  for (let i = 0; i < a.length; i += stride) {
    for (let c = 0; c < comps; c++) {
      d = Math.max(d, Math.abs(a[i + c] - b[i + c]));
      m = Math.max(m, Math.abs(b[i + c]));
    }
  }
  return m > 0 ? d / m : d;
}

function maxAbs(a, b) {
  if (a.length !== b.length) return Infinity;
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

function frame(traj, k, N) { return traj.subarray(k * N * 3, (k + 1) * N * 3); }

function maxVertexDist(a, b) {
  if (a.length !== b.length) return Infinity;
  let d2 = 0;
  for (let i = 0; i < a.length; i += 3) {
    const dx = a[i] - b[i], dy = a[i + 1] - b[i + 1], dz = a[i + 2] - b[i + 2];
    d2 = Math.max(d2, dx * dx + dy * dy + dz * dz);
  }
  return Math.sqrt(d2);
}

/** Aggregates that stay comparable after per-vertex trajectories have diverged. */
function stats(pos, pack) {
  const N = pos.length / 3;
  const c = [0, 0, 0], lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < 3; k++) {
      const v = pos[i * 3 + k];
      c[k] += v / N; lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v);
    }
  }
  const rest = pack.get("m.positions"), edges = pack.get("m.edges");
  let sMean = 0, sMax = 0;
  const E = edges.length / 2;
  for (let e = 0; e < E; e++) {
    const i = edges[e * 2], j = edges[e * 2 + 1];
    const len = Math.hypot(pos[i * 3] - pos[j * 3], pos[i * 3 + 1] - pos[j * 3 + 1], pos[i * 3 + 2] - pos[j * 3 + 2]);
    const r = Math.hypot(rest[i * 4] - rest[j * 4], rest[i * 4 + 1] - rest[j * 4 + 1], rest[i * 4 + 2] - rest[j * 4 + 2]);
    const s = r > 0 ? len / r : 1;
    sMean += s / Math.max(E, 1); sMax = Math.max(sMax, s);
  }
  return { centroid: c, extent: [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]], minY: lo[1], strainMean: sMean, strainMax: sMax };
}

function invariants(res, pack, N, K) {
  const traj = res.get("traj.pos");
  const pinned = pack.get("m.pinned"), rest = pack.get("m.positions");
  const floorY = pack.get("p.floor_y")[0], sph = pack.get("p.sphere");
  let pinDrift = 0, floorPen = 0, sphPen = 0;
  for (let k = 0; k < K; k++) {
    const p = frame(traj, k, N);
    for (let i = 0; i < N; i++) {
      const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
      if (pinned[i] > 0.5) {
        pinDrift = Math.max(pinDrift, Math.abs(x - rest[i * 4]), Math.abs(y - rest[i * 4 + 1]), Math.abs(z - rest[i * 4 + 2]));
      }
      floorPen = Math.max(floorPen, floorY - y);
      if (sph[3] > 0) sphPen = Math.max(sphPen, sph[3] - Math.hypot(x - sph[0], y - sph[1], z - sph[2]));
    }
  }
  return { pinDrift, floorPen, sphPen };
}

/** Exact fingerprint of everything a variant produced for one scene. */
function fingerprint(res) {
  const parts = ["fwd.update", "fwd.log_scale", "grad.grad", "traj.pos"].map((k) => {
    const a = res.get(k);
    return new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  });
  const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let off = 0;
  for (const p of parts) { all.set(p, off); off += p.length; }
  return [...fnv1a64Words(all)].map((w) => w.toString(16).padStart(8, "0")).reverse().join("");
}

function sameWords(a, b) { return a && b && a.length === 2 && b.length === 2 && a[0] === b[0] && a[1] === b[1]; }

function bless(args) {
  const src = join(args.results, args.reference);
  if (!existsSync(src)) throw new Error(`cannot bless: no results for reference backend at ${src}`);
  const packScenes = listScenes(args.packs);
  const have = listScenes(src);
  const missing = packScenes.filter((s) => !have.includes(s));
  if (missing.length) throw new Error(`cannot bless: reference results missing for ${missing.join(", ")}`);
  mkdirSync(args.goldens, { recursive: true });
  const manifest = { reference: args.reference, scenes: {} };
  for (const id of packScenes) {
    const bytes = readFileSync(join(src, `${id}.tnpk`));
    const res = decodeTnpk(bytes);
    const packWords = fnv1a64Words(readFileSync(join(args.packs, `${id}.tnpk`)));
    if (!sameWords(res.get("meta.pack_fnv1a64"), packWords)) throw new Error(`cannot bless ${id}: results are from a different scene pack`);
    copyFileSync(join(src, `${id}.tnpk`), join(args.goldens, `${id}.tnpk`));
    manifest.scenes[id] = {
      pack_fnv1a64: [...packWords].map((w) => w.toString(16).padStart(8, "0")).reverse().join(""),
      device: text(res.get("meta.device")),
      bytes: bytes.length,
    };
    console.log(`blessed ${id} from ${args.reference}`);
  }
  writeFileSync(join(args.goldens, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");

  // Exact per-variant fingerprints. Only meaningful on a deterministic platform
  // (single-threaded lavapipe); compare.mjs reports changes as advisory.
  const prints = { platform: "", variants: {} };
  for (const variant of listDirs(args.results)) {
    prints.variants[variant] = {};
    for (const id of packScenes) {
      const path = join(args.results, variant, `${id}.tnpk`);
      if (!existsSync(path)) continue;
      const res = decodeTnpk(readFileSync(path));
      prints.variants[variant][id] = fingerprint(res);
      if (variant === args.reference) prints.platform = text(res.get("meta.device"));
    }
  }
  writeFileSync(join(args.goldens, "fingerprints.json"), JSON.stringify(prints, null, 2) + "\n");
  console.log(`recorded fingerprints for ${Object.keys(prints.variants).length} backend variants`);
}

function main() {
  const args = parseArgs(process.argv);
  if (args.bless) return bless(args);

  const tolFile = JSON.parse(readFileSync(args.tolerances, "utf8"));
  const tolFor = (scene) => ({ ...tolFile.default, ...(tolFile.scenes?.[scene] ?? {}) });
  const scenes = listScenes(args.packs);
  const variants = listDirs(args.results);
  const rows = [];
  const add = (variant, scene, check, value, limit, ok, unit = "") => rows.push({ variant, scene, check, value, limit, ok, unit });
  const printsPath = join(args.goldens, "fingerprints.json");
  const prints = existsSync(printsPath) ? JSON.parse(readFileSync(printsPath, "utf8")) : { variants: {} };
  const printChanges = [];
  let printsChecked = 0;

  for (const need of args.require) {
    if (!variants.includes(need)) add(need, "*", "present", 0, 1, false);
  }
  if (!existsSync(args.goldens) || listScenes(args.goldens).length === 0) {
    console.error(`no goldens in ${args.goldens}: run the reference backend, then \`node compare.mjs --bless\``);
    process.exit(2);
  }

  for (const scene of scenes) {
    const packBytes = readFileSync(join(args.packs, `${scene}.tnpk`));
    const pack = decodeTnpk(packBytes);
    const packWords = fnv1a64Words(packBytes);
    const tol = tolFor(scene);
    const N = pack.get("m.positions").length / 4;
    const K = pack.get("t.checkpoints").length;
    const goldPath = join(args.goldens, `${scene}.tnpk`);
    if (!existsSync(goldPath)) { add("goldens", scene, "present", 0, 1, false); continue; }
    const gold = decodeTnpk(readFileSync(goldPath));
    if (!sameWords(gold.get("meta.pack_fnv1a64"), packWords)) {
      // The mesh builder or scene definition changed: every comparison below would be meaningless.
      add("goldens", scene, "pack (scene changed: re-bless if intended)", 0, 1, false);
      continue;
    }
    const goldStats = [];
    for (let k = 0; k < K; k++) goldStats.push(stats(frame(gold.get("traj.pos"), k, N), pack));

    for (const variant of variants) {
      const path = join(args.results, variant, `${scene}.tnpk`);
      if (!existsSync(path)) { add(variant, scene, "present", 0, 1, false); continue; }
      const res = decodeTnpk(readFileSync(path));
      add(variant, scene, "pack", 0, 0, sameWords(res.get("meta.pack_fnv1a64"), packWords));

      const fwd = res.get("fwd.update"), grad = res.get("grad.grad"), traj = res.get("traj.pos");
      const shapesOk = fwd?.length === N * 4 && grad?.length === N * 4 && traj?.length === K * N * 3 && res.get("fwd.log_scale")?.length === 3;
      if (!shapesOk) { add(variant, scene, "shapes", 0, 0, false); continue; }
      const finite = allFinite(fwd) && allFinite(grad) && allFinite(traj) && allFinite(res.get("fwd.log_scale"));
      add(variant, scene, "finite", 0, 0, finite);
      if (!finite) continue;

      const f = relLinf(fwd, gold.get("fwd.update"));
      add(variant, scene, "forward", f, tol.kernel_forward_rel, f <= tol.kernel_forward_rel);
      const ls = maxAbs(res.get("fwd.log_scale"), gold.get("fwd.log_scale"));
      add(variant, scene, "forward.log_scale", ls, tol.kernel_log_scale_abs, ls <= tol.kernel_log_scale_abs);
      const g = relLinf(grad, gold.get("grad.grad"), 4, 3);
      add(variant, scene, "gradient", g, tol.kernel_grad_rel, g <= tol.kernel_grad_rel);

      const d1 = maxVertexDist(frame(traj, 0, N), frame(gold.get("traj.pos"), 0, N)) * 1000;
      add(variant, scene, "frame1", d1, tol.first_frame_max_mm, d1 <= tol.first_frame_max_mm, "mm");

      let cen = 0, ext = 0, strain = 0, strainMax = 0;
      for (let k = 1; k < K; k++) {
        const s = stats(frame(traj, k, N), pack), gs = goldStats[k];
        cen = Math.max(cen, Math.hypot(s.centroid[0] - gs.centroid[0], s.centroid[1] - gs.centroid[1], s.centroid[2] - gs.centroid[2]) * 1000);
        for (let a = 0; a < 3; a++) ext = Math.max(ext, Math.abs(s.extent[a] - gs.extent[a]) * 1000);
        strain = Math.max(strain, Math.abs(s.strainMean - gs.strainMean));
        strainMax = Math.max(strainMax, s.strainMax);
      }
      add(variant, scene, "late.centroid", cen, tol.late_centroid_mm, cen <= tol.late_centroid_mm, "mm");
      add(variant, scene, "late.extent", ext, tol.late_extent_mm, ext <= tol.late_extent_mm, "mm");
      add(variant, scene, "late.mean_strain", strain, tol.late_mean_strain_abs, strain <= tol.late_mean_strain_abs);

      const inv = invariants(res, pack, N, K);
      add(variant, scene, "inv.pinned", inv.pinDrift * 1000, tol.pinned_drift_mm, inv.pinDrift * 1000 <= tol.pinned_drift_mm, "mm");
      add(variant, scene, "inv.floor", inv.floorPen * 1000, tol.floor_penetration_mm, inv.floorPen * 1000 <= tol.floor_penetration_mm, "mm");
      add(variant, scene, "inv.sphere", inv.sphPen * 1000, tol.sphere_penetration_mm, inv.sphPen * 1000 <= tol.sphere_penetration_mm, "mm");
      add(variant, scene, "inv.max_strain", strainMax, tol.max_edge_strain, strainMax <= tol.max_edge_strain);

      const blessedPrint = prints.variants?.[variant]?.[scene];
      if (blessedPrint) {
        printsChecked++;
        if (fingerprint(res) !== blessedPrint) {
          printChanges.push(`${variant}/${scene}`);
          if (args.strictFingerprints) add(variant, scene, "fingerprint (output changed bit-for-bit)", 1, 0, false);
        }
      }

      if (args.rerun) {
        const p2 = join(args.rerun, variant, `${scene}.tnpk`);
        if (!existsSync(p2)) add(variant, scene, "determinism (rerun missing)", 0, 0, false);
        else {
          const r2 = decodeTnpk(readFileSync(p2));
          let diff = 0;
          for (const key of ["fwd.update", "grad.grad", "traj.pos"]) {
            const a = new Uint32Array(res.get(key).buffer), b = new Uint32Array(r2.get(key).buffer);
            if (a.length !== b.length) { diff = Infinity; break; }
            for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) diff++;
          }
          add(variant, scene, "determinism", diff, 0, diff === 0, "differing floats");
        }
      }
    }
  }

  // ---- report ----
  const fmt = (v) => (v === 0 ? "0" : Math.abs(v) >= 0.01 && Math.abs(v) < 1e4 ? v.toFixed(3) : v.toExponential(2));
  const groups = new Map();
  for (const r of rows) {
    const key = `${r.variant}\u0000${r.scene}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }
  const pick = (rs, name) => rs.find((r) => r.check === name);
  console.log(`${"variant".padEnd(22)} ${"scene".padEnd(13)} ${"forward".padStart(9)} ${"gradient".padStart(9)} ${"frame1 mm".padStart(9)} ${"late mm".padStart(8)}  result`);
  for (const [key, rs] of groups) {
    const [variant, scene] = key.split("\u0000");
    const ok = rs.every((r) => r.ok);
    const cell = (name) => { const r = pick(rs, name); return (r ? fmt(r.value) : "-"); };
    console.log(`${variant.padEnd(22)} ${scene.padEnd(13)} ${cell("forward").padStart(9)} ${cell("gradient").padStart(9)} ${cell("frame1").padStart(9)} ${cell("late.centroid").padStart(8)}  ${ok ? "PASS" : "FAIL"}`);
    for (const r of rs.filter((x) => !x.ok)) {
      console.log(`    FAIL ${r.check}: ${fmt(r.value)}${r.unit ? " " + r.unit : ""} (limit ${fmt(r.limit)})`);
    }
  }
  const failed = rows.filter((r) => !r.ok);
  if (printsChecked > 0) {
    if (printChanges.length === 0) {
      console.log(`\nfingerprints: ${printsChecked}/${printsChecked} outputs are bit-identical to the blessed run`);
    } else {
      console.log(`\nfingerprints: ${printChanges.length}/${printsChecked} outputs differ bit-for-bit from the blessed run` +
        ` (${args.strictFingerprints ? "failing: --strict-fingerprints" : "advisory"}):`);
      console.log(`    ${printChanges.join(", ")}`);
      console.log("    Expected after an intended solver change or on a different driver/CPU; otherwise review, then re-bless.");
    }
  }
  mkdirSync(dirname(args.report), { recursive: true });
  writeFileSync(args.report, JSON.stringify({
    passed: failed.length === 0, checks: rows.length, failed: failed.length,
    fingerprints: { checked: printsChecked, changed: printChanges }, rows,
  }, null, 2) + "\n");
  console.log(`\n${failed.length === 0 ? "CONFORMANCE: ALL PASSED" : "CONFORMANCE: " + failed.length + " CHECK(S) FAILED"} (${rows.length} checks, ${variants.length} backend variants, ${scenes.length} scenes)`);
  process.exit(failed.length === 0 ? 0 : 1);
}

main();
