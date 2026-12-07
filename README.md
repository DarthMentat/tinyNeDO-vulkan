# tinyNeDO

**60 FPS WebGPU learned physics optimizer** — a **22.5 KB** (`FP16` SRAM) 2-level V-cycle variant of [NeDO (Neural Deformable Optimizer)](https://zhoujingyu.com/nedo/) running 100% on-GPU in WGSL with zero CPU–GPU readbacks.

**[Live WebGPU Demo → wrong-nebula.github.io/tinyNeDO](https://wrong-nebula.github.io/tinyNeDO/)** *(Chrome 113+, Edge, Safari 18+ · [UI-free showcase](https://wrong-nebula.github.io/tinyNeDO/?clean=1&showcase=1))*

Simulates multi-layer cloth, heterogeneous volumetric Neo-Hookean soft bodies, and oriented rigid ABD colliders with lock-free **VT + EE Planar-DAT** contact safety in a static browser page (zero build step).

![tinyNeDO 6 Live WebGPU Scenes](assets/scenes_grid.png)

---

## Quick Start

Serve the repository with any static HTTP server and open in a WebGPU browser (Chrome 113+, Edge, Safari 18+):

```bash
git clone https://github.com/wrong-nebula/tinyNeDO.git
cd tinyNeDO
python3 -m http.server 8000
# Open http://localhost:8000/
```

URL flags:
- `?clean=1` — hide HUD
- `?clean=1&showcase=1` — UI-free looping 4-act showcase
- `?f32=1` — force portable `FP32` weights (`45.1 KB`) instead of `shader-f16` SRAM (`22.5 KB`)

---

## Scenes

| Scene | Solver & Coupling | Mesh (Physics → 4× Subdiv) | Live FPS |
| :--- | :--- | :--- | :---: |
| [**3-Layer Sphere**](assets/scenes/scene_sphere3.png) | 3-layer cloth · VT+EE Planar-DAT · spinning sphere | `2,187 v` → `16,224 tris` | **60.0 FPS** |
| [**Cloth + Jelly**](assets/scenes/scene_trampoline.png) | Coupled 10:1 Neo-Hookean tets + pinned silk hammock | `841 v` (`625 tets`) → `5,808 tris` | **59.9 FPS** |
| [**Soft Jelly**](assets/scenes/scene_jelly.png) | 10:1 heterogeneous Neo-Hookean jello + tilted ABD ramp | `512 v` (`1,715 tets`) → `2,352 tris` | **59.9 FPS** |
| [**ABD Box + Cloth**](assets/scenes/scene_abd_box.png) | 2-layer cloth + dynamic machined Rigid ABD box | `1,250 v` → `9,216 tris` | **60.0 FPS** |
| [**Curtain**](assets/scenes/scene_curtain.png) | Hanging catenary sheet + swinging metallic sphere | `1,089 v` → `8,192 tris` | **60.0 FPS** |
| [**Cloth Table**](assets/scenes/scene_pull.png) | Single sheet + soft Gaussian multi-vertex finger pinch | `1,369 v` → `10,368 tris` | **59.9 FPS** |

Controls: drag to **Orbit**, `Shift`+drag (or **Pinch Soft**) for soft Gaussian fabric/jelly pinch, **Drag Collider** to grab and fling the sphere or ABD box.

---

## Benchmarks

### Footprint, Compute & Live WebGPU Throughput

![Model Footprint & Live 60 FPS WebGPU Throughput](assets/benchmark_perf.png)

### Unseen Generalization & Convergence

Relative gradient residual `‖∇G_K‖ / ‖∇G_0‖` (lower is better) across 5 unseen scenes and 3 timestep sizes (`weights/benchmark_v2_report.json`). WGSL parity vs PyTorch: **`1.16e-9`** (`FP32`) and **`2.00e-6`** (`FP16` weights → `FP32` accumulators).

![Unseen Convergence Across 5 Scenes](assets/benchmark_convergence.png)

| Unseen Scene | `dt = 1/60 s` (5 / 10 / 20 it) | `dt = 1/120 s` (5 / 10 / 20 it) | `dt = 1/300 s` (5 / 10 / 20 it) |
| :--- | :---: | :---: | :---: |
| **`cloth_24x24`** (576 v) | `0.0829` / `0.0133` / **`0.0038`** | `0.0638` / `0.0092` / **`0.0007`** | `0.0260` / `0.0021` / **`0.0001`** |
| **`cloth_40x40`** (1,600 v) | `0.0854` / `0.0121` / **`0.0020`** | `0.0615` / `0.0090` / `0.0015` | `0.0388` / `0.0039` / **`0.0002`** |
| **`cloth_2layer`** (Planar-DAT) | `0.0903` / `0.0131` / `0.0034` | `0.0649` / `0.0079` / **`0.0005`** | `0.0292` / `0.0017` / **`0.0001`** |
| **`cloth_box`** (Rigid ABD Box) | `0.0759` / `0.0093` / `0.0012` | `0.0503` / `0.0065` / **`0.0002`** | `0.0221` / `0.0012` / **`0.0001`** |
| **`tet_7x7x7`** (50:1 stiff tets) | `0.1464` / `0.0248` / `0.0018` | `0.0771` / `0.0090` / **`0.0002`** | `0.0260` / `0.0088` / `0.0006` |

---

## Architecture

- **2-Level V-Cycle (`11,238` params):** Compact `width=32, mlp_mult=2, depth=1` backbone (`13.2×` fewer FLOPs than NeDO-96) + 2-hop coarse cluster branch (`N/16` clusters) bridging 16–24 fine rings per iteration.
- **`shader-f16` On-Chip SRAM Cache:** `shaders/tiny_nedo_v2_f16.wgsl` caches Stage-1 (`3.0 KB`) and Stage-3 (`12.6 KB`) `f16` weights inside `< 15 KB` `var<workgroup>` SRAM while keeping all activations, LayerNorms, and reductions in `f32` (automatic fallback to `tiny_nedo_v2.wgsl` when `shader-f16` is unavailable).
- **Zero-Readback VT + EE Planar-DAT:** Fixed-cadence spatial hash (`hash_query_vt` + `hash_query_ee` with rest-pose 2-ring same-layer exclusion) drives `dispatchWorkgroupsIndirect` and lock-free IEEE-754 `atomicMin` separating-plane truncation. Every pass stays `<= 8` storage buffers/stage.
- **Unified Multi-Material GPU Loop:** Cloth membranes (`physics_grad.wgsl`), heterogeneous 3D Stable Neo-Hookean tetrahedra (`tet_grad.wgsl`), and oriented Rigid ABD Box colliders share one `GPUCommandEncoder` per frame (`0.1–0.2 ms` JS encode).

---

## Training

Self-supervised batched PyTorch trainer (incremental potential loss + Planar-DAT rollouts + automatic LayerNorm folding and `f16`/`f32` WebGPU export):

```bash
TINY_NEDO_STEPS=30000 python3 train/train_tiny_nedo_v2.py
```

Outputs `tiny_nedo_v2_w32.f16.bin`, `tiny_nedo_v2_w32.f32.bin`, `tiny_nedo_v2_w32.manifest.json`, and `benchmark_v2_report.json` with built-in WGSL parity verification.

---

## License & Attribution

Released under the **Apache License 2.0** ([LICENSE](LICENSE)) — the same license as the original [NeDO](https://github.com/zhojyu/nedo) project by Jingyu Zhou et al.
