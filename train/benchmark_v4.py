"""Run the paired FP16 impact holdout from native/vulkan after selecting a candidate."""
import argparse
import hashlib
import itertools
import json
import os
import re
import statistics
import subprocess
import tempfile
from pathlib import Path


def measure(weights, mode, scale, suite, shaders="build"):
    run = subprocess.run(["build/test_parity_vulkan", weights, shaders, str(mode), suite],
                         env={**os.environ, "TINYNEDO_VK_PLAYGROUND_SCALE": scale},
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if run.returncode:
        raise RuntimeError(run.stdout)
    devices = set(re.findall(r"Backend selection \((.+?), N=", run.stdout))
    rows = [dict(item.split("=") for item in line.split()[1:])
            for line in run.stdout.splitlines() if line.startswith("impact ")]
    expected = 16 if suite.startswith("--settling-") else 32
    if len(devices) != 1 or len(rows) != expected:
        raise ValueError(f"Expected one GPU and {expected} results, got {devices}, {len(rows)} results")
    return devices.pop(), rows


def settling_summary(rows):
    def mean(key):
        return round(statistics.mean(float(r[key]) for r in rows), 6)

    def peak(row):
        return max(float(row["any_late_mps"]), float(row["tail_peak_mps"]))

    result = {
        "runs": len(rows),
        "mean_end_mps_1_5s": mean("end_mps"),
        "mean_end_mps_3s": mean("tail_end_mps"),
        "mean_tail_travel_m": mean("tail_travel_m"),
        "max_any_late_mps": max(map(peak, rows)),
        "cases_any_late_over_4_mps": sum(peak(r) > 4 for r in rows),
        "max_grid_drift_m": max(max(float(r["drift_m"]), float(r["tail_drift_m"])) for r in rows),
        "cases_left_terrain": sum(int(r["left_terrain"]) for r in rows),
        "cases_end_over_0_1_mps": sum(float(r["tail_end_mps"]) > .1 for r in rows),
    }
    result["mean_end_mps_3s_by_terrain"] = {
        name: round(statistics.mean(float(r["tail_end_mps"]) for r in rows if int(r["terrain"]) == t), 6)
        for t, name in enumerate(("flat", "uphill", "downhill", "hills"))
    }
    if rows[0]["guarded"] == "1":
        result["corrections_first_90_frames"] = sum(int(r["corrections"].split("/")[0]) for r in rows)
        for key in ("early_corr", "late_corr", "tail_corr"):
            result[key] = sum(int(r[key]) for r in rows)
    return result


def compare_settling(out, modes):
    out.mkdir(exist_ok=True, parents=True)
    weights = Path("../../weights/tiny_nedo_v3_w32.f16.bin")
    report = {"weights_sha256": {"v3": hashlib.sha256(weights.read_bytes()).hexdigest()}, "vulkan_fp16": {}}
    cases = None
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        energy = Path(tmp)
        for spv in Path("build").glob("*.spv"):
            if spv.name != "solid_finish.spv":
                (energy / spv.name).symlink_to(spv.resolve())
        subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.3", "-DENERGY_ONLY=1",
                        "shaders/solid_finish.comp", "-o", energy / "solid_finish.spv"], check=True)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", energy / "solid_finish.spv"], check=True)
        for mode in modes:
            results = {}
            for scale, guard in (("scene", "full"), ("body-rms", "off"), ("body-rms", "energy"),
                                 ("body-rms", "full"), ("body-rms-stop", "off"), ("body-rms-stop", "full")):
                suite = "--settling-unguarded" if guard == "off" else "--settling-report"
                device, rows = measure(weights, mode, scale, suite, energy if guard == "energy" else "build")
                if report.setdefault("device", device) != device:
                    raise ValueError("GPU changed during comparison")
                configs = [tuple(r[k] for k in ("grid", "terrain", "shape", "kg", "offset", "speed", "shots"))
                           for r in rows]
                if cases is None:
                    cases = configs
                if configs != cases or len(set(configs)) != 16 or any(
                        r["iterations"] != "6" or int(r["guarded"]) != (guard != "off") for r in rows):
                    raise ValueError("Mismatched settling cases or guard mode")
                label = f"{scale}-{guard}"
                (out / f"{label}-mode{mode}.json").write_text(json.dumps(rows, indent=2) + "\n")
                results[label] = settling_summary(rows)
                print(device, mode, label, results[label], flush=True)
            report["vulkan_fp16"][str(mode)] = results
    (out / "benchmark_settling_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def summarize(rows):
    result = {}
    for iterations in ("6", "4"):
        for guarded in ("0", "1"):
            group = [r for r in rows if r["iterations"] == iterations and r["guarded"] == guarded]
            if len(group) != 8:
                raise ValueError("Incomplete holdout")
            summary = {"max_" + key: max(float(r[key]) for r in group)
                       for key in ("late_mps", "any_late_mps", "accel_mps2", "drift_m")}
            for key in ("end_mps", "rebound_mps"):
                summary["mean_" + key] = round(statistics.mean(float(r[key]) for r in group), 6)
            summary["cases_any_late_over_4_mps"] = sum(float(r["any_late_mps"]) > 4 for r in group)
            if guarded == "1":
                counts = [r["corrections"].split("/") for r in group]
                summary["corrected_substeps"] = sum(int(a) for a, _ in counts)
                summary["total_substeps"] = sum(int(b) for _, b in counts)
            result[f"it{iterations}_" + ("guarded" if guarded == "1" else "unguarded")] = summary
    return result


def compare(out, modes, compare_scales, local):
    report = {"weights_sha256": {}, "vulkan_fp16": {}}
    weights_dir = Path("../../weights")
    models = {"v3": weights_dir / "tiny_nedo_v3_w32.f16.bin",
              "v4": (weights_dir if compare_scales or local else out) / "tiny_nedo_v4_w32.f16.bin"}
    suite = "--local-holdout" if local else "--impact-holdout"
    if local:
        models["v5"] = out / "tiny_nedo_v5_w32.f16.bin"
        report["residuals_fp32"] = json.loads((out / "benchmark_v5_residuals.json").read_text())
        report["suite"] = suite
        variants = [("v3", "scene")] + [(name, "body-rms") for name in models]
        filename = "benchmark_v5_report.json"
    elif compare_scales:
        out.mkdir(exist_ok=True, parents=True)
        variants = list(itertools.product(models, ("scene", "body", "body-rms")))
        filename = "benchmark_scale_report.json"
    else:
        report["residuals_fp32"] = json.loads((out / "benchmark_v4_residuals.json").read_text())
        variants = [(name, "scene") for name in models]
        filename = "benchmark_v4_report.json"
    for name, weights in models.items():
        report["weights_sha256"][name] = hashlib.sha256(weights.read_bytes()).hexdigest()
    cases = None
    for mode in modes:
        results = {}
        for name, scale in variants:
            device, rows = measure(models[name], mode, scale, suite)
            if report.setdefault("device", device) != device:
                raise ValueError("GPU changed during comparison")
            keys = ("grid", "terrain", "shape", "kg", "offset", "speed", "shots", "iterations", "guarded")
            configs = [tuple(row[k] for k in keys) for row in rows]
            if cases is None:
                cases = configs
            if cases != configs or len(set(configs)) != len(configs):
                raise ValueError("Mismatched or duplicate impact cases")
            label = f"{name}-{scale}" if compare_scales or local else name
            results[label] = summarize(rows)
            (out / f"{label}-mode{mode}.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(device, mode, label, results[label]["it6_guarded"], flush=True)
        report["vulkan_fp16"][str(mode)] = results
        if local:
            device, rows = measure(models["v5"], mode, "body-rms", "--impact-holdout")
            if device != report["device"]:
                raise ValueError("GPU changed during previous-suite comparison")
            report.setdefault("previous_holdout_v5", {})[str(mode)] = summarize(rows)
            (out / f"v5-previous-mode{mode}.json").write_text(json.dumps(rows, indent=2) + "\n")
    (out / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Candidate directory, or output directory for --compare-scales")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--compare-scales", action="store_true", help="Compare all controllers with repository v3/v4 weights")
    experiment.add_argument("--local", action="store_true", help="Compare v5 with v3 and v4 on the new local-training holdout")
    experiment.add_argument("--settling", action="store_true", help="Compare v3 guard and convergence modes over three seconds")
    parser.add_argument("--modes", type=int, nargs="+", choices=range(4), default=[0])
    args = parser.parse_args()
    if args.settling:
        compare_settling(args.out, args.modes)
    else:
        compare(args.out, args.modes, args.compare_scales, args.local)
