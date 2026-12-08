# tinyNeDO conformance suite

One set of scenes, run through every backend, compared against one set of goldens.
It answers two questions on every commit:

1. **Do the backends still compute the same physics as each other?**
2. **Did this change alter the solver's behaviour, and was that intended?**

It needs no GPU. The real WGSL shaders run through `engine.js` on Dawn's Node
bindings, the real GLSL shaders run through the native Vulkan backend, and both
execute on Mesa lavapipe (software Vulkan), which is what CI uses.

```bash
# Ubuntu: sudo apt-get install mesa-vulkan-drivers libvulkan-dev glslang-tools spirv-tools
git submodule update --init native/vulkan/third_party/Vulkan-Headers
conformance/run.sh                 # pack scenes, run WebGPU + Vulkan twice, compare
conformance/run.sh --no-vulkan     # WebGPU only (Node is the only requirement)
conformance/run.sh --bless         # re-record goldens after an intended change
```

A full run takes about 100 seconds on two CPU cores.

## What is covered

| Backend variant | What runs |
| :--- | :--- |
| `webgpu-f32` (reference) | `engine.js` + `tiny_nedo_v2.wgsl`, FP32 weights |
| `webgpu-f16` | `engine.js` + `tiny_nedo_v2_f16.wgsl`, FP16 weights |
| `webgpu-f16_subgroups` | `engine.js` + `tiny_nedo_v2_f16_subgroups.wgsl` |
| `vulkan-glsl450` | native Vulkan, repo GLSL 450 path |
| `vulkan-scalar_f16` | native Vulkan, scalar FP16 path |
| `vulkan-coopmat`, `vulkan-coopmat2` | run automatically when the device supports them (lavapipe does not) |

Scenes ([`scenes.mjs`](scenes.mjs)), all on the v3 3-level V-cycle:

| Scene | Exercises |
| :--- | :--- |
| `cloth_hang` | membrane + bending energy, pins, wind drag and lift |
| `cloth_sphere` | analytic sphere and floor contact, VT + EE self-contact, Planar-DAT |
| `jelly_tet` | Neo-Hookean tetrahedra, floor contact |

## How a run works

1. [`pack_scenes.mjs`](pack_scenes.mjs) builds each scene once with `mesh.js` and writes a
   **scene pack**: mesh arrays, every step parameter, and fixed inputs for the kernel tests.
   All backends read the same bytes, so mesh building and backend defaults cannot differ.
2. Each runner ([`run_webgpu.mjs`](run_webgpu.mjs), [`conformance_vulkan.cpp`](../native/vulkan/conformance_vulkan.cpp))
   writes one result file per scene into `out/results/<backend>-<variant>/`.
3. [`compare.mjs`](compare.mjs) checks every result file against [`goldens/`](goldens/manifest.json)
   (recorded from `webgpu-f32`). Checking everything against one golden is what makes this a
   cross-backend test.

### Checks

| Check | What it compares | Limit | Measured |
| :--- | :--- | :--- | :--- |
| `forward` | one neural V-cycle from fixed inputs, relative L-inf | `3e-5` | `1.5e-6` |
| `gradient` | physics gradient at a perturbed state, relative L-inf | `1e-5` | `0` to `2e-7` |
| `frame1` | vertex positions after one frame, max distance | `0.5` / `0.03` / `0.005` mm per scene | `0.145` / `0.003` / `0.0002` mm |
| `late.*` | later checkpoints: centroid, extents, mean edge strain | `40` mm, `60` mm, `0.04` | up to `20` mm, `36` mm, `0.019` |
| `inv.*` | pinned vertices fixed, floor and sphere respected, strain bounded | see [`tolerances.json`](tolerances.json) | all zero penetration |
| `determinism` | a second run of the same variant | bit-identical | bit-identical |
| `fingerprint` | exact output hash per variant vs the blessed run | advisory | identical |

"Measured" is the worst value over all five variants and three scenes on lavapipe.

### Why later frames are compared loosely

Per-vertex positions cannot be compared tightly beyond the first frame. The solver
accumulates gradients with float atomics, so thread scheduling changes the rounding
order, and the simulation amplifies that quickly. Running **the same backend twice**
on multi-threaded lavapipe gives positions that agree to `0.0002` mm after frame 1 but
differ by up to `24` mm (`cloth_hang`) and `116` mm (`cloth_sphere`) by frame 30.
The physical behaviour is the same (centroid within `20` mm, mean strain within `0.02`),
so later checkpoints compare those aggregates instead.

`run.sh` sets `LP_NUM_THREADS=1`, which makes lavapipe single-threaded and every
variant bit-reproducible. That is what the `determinism` check and the fingerprints
rely on. Fingerprints are advisory by default because bit-exact output depends on the
driver and CPU; pass `--strict-fingerprints` to `compare.mjs` to make a change fail.
On a real GPU use `run.sh --no-determinism`.

### What the suite catches

Each row is a deliberate one-line break, run through the suite and then reverted:

| Break | Caught by |
| :--- | :--- |
| Vulkan cloth shader: membrane force scaled by 1.02 | `gradient` |
| `engine.js`: one solver iteration dropped per substep | `frame1` |
| `engine.js`: prolongation pass skipped | `frame1`, `late.*`, `inv.max_strain` |
| `engine.js`: Planar-DAT safe radius 0.45 changed to 0.30 | `late.mean_strain` |
| `mesh.js`: default cloth density changed | `pack` (scene changed, goldens stale) |
| FP16 WGSL network: LayerNorm epsilon 1e-5 changed to 1e-3 | fingerprint only |

The last row is a known gap: the kernel inputs have large variance, so the epsilon
never matters there, and the resulting drift stays inside the cross-precision tolerance.

## Known differences between backends

Found while building the suite. All are inside the current tolerances, and all are
candidates for the single-source shader work:

- **Broadphase cadence.** `engine.js` rebuilds the contact pairs on iteration 0 and every
  fourth iteration; the Vulkan backend rebuilds once per substep.
- **Planar-DAT safe radius.** `engine.js` uses `0.45 * query_radius`; Vulkan uses
  `0.5 * 0.85 * query_radius` (= `0.425`).
- **Defaults.** Pinch radius (`0.085` vs `0.12`), wind lift (`0.35` vs caller-supplied) and the
  disabled pull vertex (`0` vs `0xFFFFFFFF`) differ. The suite passes every parameter
  explicitly, so these do not affect results here, but they do affect applications.

## Adding a backend

A backend joins the suite by reading scene packs and writing result files. Both use the
TNPK record container, described at the top of [`lib/tnpk.mjs`](lib/tnpk.mjs), with a
header-only C++ implementation in [`lib/tnpk.hpp`](lib/tnpk.hpp).

For each `out/packs/<scene>.tnpk`, write `out/results/<backend>-<variant>/<scene>.tnpk` with:

| Record | Type | Content |
| :--- | :--- | :--- |
| `meta.backend`, `meta.variant`, `meta.device` | u8 text | provenance |
| `meta.pack_fnv1a64` | u32[2] | FNV-1a 64 of the pack file, low word first |
| `fwd.update` | f32[N*4] | network output for `k.grad_in`, `k.last_grad`, `k.last_update`, `k.log_scale_in` |
| `fwd.log_scale` | f32[3] | next log-scale from the same pass |
| `grad.grad` | f32[N*4] | physics gradient with positions = candidate = inertial = `k.pos_perturbed` |
| `traj.checkpoints` | u32[K] | copy of `t.checkpoints` |
| `traj.pos` | f32[K*N*3] | xyz after each checkpoint frame, stepping `t.frames` frames from rest |

Step parameters are the `p.*` records; mirror `stepOpts()` in `run_webgpu.mjs` or
`paramsFromPack()` in `conformance_vulkan.cpp`. Then add the variant to `--require` in
`run.sh`. Metal and CUDA are the next two; CUDA needs a GPU runner.

## Not covered yet

- Multi-layer cloth, tearing and plasticity, rods, voxel SDF colliders, capsules, pin targets
  and two-way rigid coupling.
- `demo.js`, which carries its own copy of the step orchestration, and `engine.ts`.
- Metal, CUDA, Unity, Godot and Unreal.
- The cooperative-matrix Vulkan paths on CI (they need hardware support).
