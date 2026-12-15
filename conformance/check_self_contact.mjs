// Run with node conformance/check_self_contact.mjs after npm ci in conformance/.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { create, globals } from "webgpu";
import { createEmbeddedSolver } from "../packages/three/dist/index.js";
import { TinyNedoWebGPUSolver } from "../engine.js";
import { buildClothFromIndexedMesh } from "../mesh.js";

Object.assign(globalThis, globals);
const gpu = create([]);
const adapter = await gpu.requestAdapter();
assert.ok(adapter, "a WebGPU adapter is required");
const device = await adapter.requestDevice();
const cases = new Map();
const test = (name, run) => cases.set(name, run);
const read = (path) => readFileSync(new URL("../" + path, import.meta.url));
const shaders = {
  physics: read("shaders/physics_grad.wgsl").toString(),
  tet: read("shaders/tet_grad.wgsl").toString(),
  nedo: read("shaders/tiny_nedo_v2.wgsl").toString(),
  dat: read("shaders/planar_dat.wgsl").toString(),
};
const weights = read("weights/tiny_nedo_v2_w32.f32.bin");

// Isolate DAT from the learned update. A free point moves 12 mm towards a
// stationary primitive 5 mm away. The accepted motion should stop short.
async function predict(mesh, moving, opts = {}, pin = false, pairsPerElement) {
  const v = new Float32Array(mesh.positions.length);
  const targets = mesh.positions.slice();
  mesh.pinned.fill(1);
  for (const i of moving) {
    mesh.pinned[i] = Number(pin);
    v[4*i+1] = -1.2;
    targets[4*i+1] -= 0.012;
    targets[4*i+3] = 1;
  }
  for (let i = 0; i < mesh.pinned.length; i++) v[4*i+3] = mesh.pinned[i];

  const solver = new TinyNedoWebGPUSolver(device, mesh, weights, shaders, { pairsPerElement });
  device.queue.writeBuffer(solver.velCurrBuf, 0, v);
  if (pin) solver.setPinTargets(targets);
  const out = device.createBuffer({size: v.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
  const enc = device.createCommandEncoder();
  solver.encodeStep(enc, {dt: 0.01, substeps: 1, iterations: 0, gravity: 0, damping: 0, floorY: -1, ...opts});
  enc.copyBufferToBuffer(solver.posCurrBuf, 0, out, 0, out.size);
  device.queue.submit([enc.finish()]);

  await out.mapAsync(GPUMapMode.READ);
  const pos = new Float32Array(out.getMappedRange()).slice();
  out.destroy();
  return moving.map(i => pos[4*i+1]);
}

const checkGap = y => assert.ok(y > 0 && y < 0.0049, 'expected a positive gap after motion, got ' + y);
function pointFace(size = 0.04) {
  return buildClothFromIndexedMesh([0,0,0, size,0,0, 0,0,size, 0.01,0.005,0.01], [0,1,2]);
}

test("VT near a corner far from the triangle centroid", async () => {
  const mesh = pointFace(1);
  mesh.restExclR2 = 0;
  checkGap((await predict(mesh, [3]))[0]);
});

test("disconnected pieces close in the same rest layer still collide", async () => {
  checkGap((await predict(pointFace(), [3]))[0]);
});

test("kinematic targets respect the same separator", async () => {
  const mesh = pointFace();
  mesh.restExclR2 = 0;
  checkGap((await predict(mesh, [3], {}, true))[0]);
});

test("EE crossing near the end of a long edge, in either index order", async () => {
  for (const order of [[0,1,2,3], [2,3,0,1]]) {
    const mesh = buildClothFromIndexedMesh([0,0,0, 1,0,0, 0.01,0.005,-0.02, 0.01,0.005,0.02], []);
    mesh.edges = new Uint32Array(order);
    mesh.restExclR2 = 0;
    (await predict(mesh, [2,3])).forEach(checkGap);
    assert.ok((await predict(mesh, [2,3], {enableEE: false})).every(y => y < 0));
  }
});

test("a floor correction cannot push a point through a pinned face", async () => {
  const mesh = pointFace();
  mesh.positions[13] = -0.005;
  const [y] = await predict(mesh, [3], { floorY: 0.007 });
  checkGap(-y);
});

test("crowded cells retain contacts beyond the old 64-face limit", async () => {
  const positions = [], indices = [], points = [];
  for (let i = 0; i < 81; i++) {
    const x = (i % 9) * 0.006, z = Math.floor(i / 9) * 0.006;
    positions.push(x, 0, z, x + 0.004, 0, z, x, 0, z + 0.004, x + 0.001, 0.005, z + 0.001);
    indices.push(4*i, 4*i+1, 4*i+2);
    points.push(4*i+3);
  }
  const mesh = buildClothFromIndexedMesh(positions, indices);
  (await predict(mesh, points, { enableEE: false })).forEach(checkGap);
});

test("overflow holds vertices of deterministically dropped pairs", async () => {
  const mesh = buildClothFromIndexedMesh([
    0, 0, 0, 0.04, 0, 0, 0, 0, 0.04,
    0.01, 0.005, 0.01, 0.02, 0.005, 0.01,
  ], [0, 1, 2]);
  const [kept, held] = await predict(mesh, [3, 4], { enableEE: false }, false, 0.1);
  checkGap(kept);
  assert.equal(held, mesh.positions[17]);
});

test("tiny offset crossing edges still find a separating axis", async () => {
  // A 0.5 mm segment gives a fourth-power denominator below 1e-12.
  const mesh = buildClothFromIndexedMesh([
    -0.00025, 0, 0, 0.00025, 0, 0,
    0, 0.00001, -0.00025, 0, 0.00001, 0.00025,
  ], []);
  mesh.edges = new Uint32Array([0,1,2,3]);
  for (const y of await predict(mesh, [2,3])) assert.ok(y > 0 && y < 0.000009);
});

test("embedded v3 DAT clips along the checked direction and records actual motion", async () => {
  // After a rebuild at x=0, move 10 mm along x. Then try a 15 mm
  // tangential correction inside the step budget but outside the query ball.
  const mesh = buildClothFromIndexedMesh([0, 0, 0], []);
  const solver = createEmbeddedSolver(device, mesh);
  const first = device.createCommandEncoder();
  solver.encodeStep(first, { substeps: 1, iterations: 0, gravity: 0, queryRadius: 0.036 });
  device.queue.submit([first.finish()]);
  const point = new Float32Array([0.01, 0, 0, 0]);
  device.queue.writeBuffer(solver.posCurrBuf, 0, point);
  device.queue.writeBuffer(solver.candidateBuf, 0, point);
  device.queue.writeBuffer(solver.updateOutBuf, 0, new Float32Array([0, 0.015, 0, 0]));
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  const stages = solver.stepStages();
  for (const name of ["datInit", "datApply"]) {
    const [pipeline, groups] = stages[name];
    pass.setPipeline(pipeline);
    groups.forEach((group, i) => pass.setBindGroup(i, group));
    pass.dispatchWorkgroups(1);
  }
  pass.end();
  const out = device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  enc.copyBufferToBuffer(solver.candidateBuf, 0, out, 0, 16);
  enc.copyBufferToBuffer(solver.lastUpdateBuf, 0, out, 16, 16);
  device.queue.submit([enc.finish()]);
  await out.mapAsync(GPUMapMode.READ);
  const [x, y, , , dx, dy] = new Float32Array(out.getMappedRange());
  out.destroy();
  assert.equal(x, point[0]);
  assert.equal(dx, 0);
  assert.equal(dy, y);
  assert.ok(y > 0 && Math.abs(Math.hypot(x, y) - 0.036 * 0.45) < 1e-7);
});

let failed = false;
device.addEventListener("uncapturederror", e => { console.error(e.error.message); failed = true; });
for (const [name, run] of cases) {
  try {
    await run();
    console.log("[ok]", name);
  } catch (error) {
    console.error("[FAIL]", name, error.message);
    failed = true;
  }
}
await device.queue.onSubmittedWorkDone();
device.destroy();
process.exit(failed ? 1 : 0);
