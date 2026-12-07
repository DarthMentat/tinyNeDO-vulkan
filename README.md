# tinyNeDO

**60+ FPS neural physics optimizer** — a **26.8 KB** (`FP16` SRAM) **3-level multigrid V-cycle** variant (**Tiny-NeDO v3**) of [NeDO (Neural Deformable Optimizer)](https://zhoujingyu.com/nedo/) running 100% on-GPU across **WebGPU, Three.js, Apple Metal, NVIDIA CUDA (Tensor Cores + Batched Multi-Env RL), Unity, Godot 4, Unreal Engine 5, and unified Slang**.

- **[Live 9-Scene WebGPU Demo → wrong-nebula.github.io/tinyNeDO](https://wrong-nebula.github.io/tinyNeDO/)** *(Chrome 113+, Edge, Safari 18+ · [UI-free showcase](https://wrong-nebula.github.io/tinyNeDO/?clean=1&showcase=1))*
- **[Live Three.js WebGPU Demo → Cape, 7 Skinned Capsules & Wind](https://wrong-nebula.github.io/tinyNeDO/examples/three/)**

Simulates multi-layer cloth (anisotropic warp/weft + wind/aerodynamics), heterogeneous volumetric Neo-Hookean soft bodies, **zero-readback two-way GPU rigid–deformable coupling**, **`64³` `rgba16float` 3D texture voxel SDFs**, **live cloth tearing & elastoplastic yield**, dynamic character capsules, and kinematic bone pins with lock-free **VT + EE Planar-DAT** contact safety.

![Tiny-NeDO v3 New Interactive Physics Scenes](assets/scenes_v3.png)

![tinyNeDO 6 Original Live WebGPU Scenes](assets/scenes_grid.png)

---

## Quick Start

Serve the repository with any static HTTP server (zero build step):

```bash
git clone https://github.com/wrong-nebula/tinyNeDO.git
cd tinyNeDO
python3 -m http.server 8000
# Main 9-scene sandbox: http://localhost:8000/
# Three.js WebGPU demo: http://localhost:8000/examples/three/
```

URL flags: `?scene=hammock2way|torusknot|tear|...`, `?clean=1` (hide HUD), `?clean=1&showcase=1` (looping showcase), `?f32=1` (force FP32), `?nosubgroups=1` (disable WebGPU `subgroups`).

---

## Scenes & Three.js WebGPU Drop-In

| Scene | Solver & Coupling | Mesh (Physics → 4× Subdiv) | Live FPS |
| :--- | :--- | :--- | :---: |
| [**2-Way Rigid**](assets/scenes/scene_hammock2way.png) | Zero-readback GPU 3rd-law reaction force + torque + quaternion box | `729 v` → `5,408 tris` | **59.9 FPS** |
| [**Torus-Knot SDF**](assets/scenes/scene_torusknot.png) | `64³` `rgba16float` 3D texture voxel SDF · O(1) trilinear lookup | `735 v` → `5,120 tris` | **59.9 FPS** |
| [**Tearable Silk**](assets/scenes/scene_tear.png) | Live per-face fracture + hinge severing + elastoplastic yield | `1,225 v` → `2,312 tris` | **59.9 FPS** |
| [**3-Layer Sphere**](assets/scenes/scene_sphere3.png) | 3-layer cloth · VT+EE Planar-DAT · spinning sphere | `2,187 v` → `16,224 tris` | **58–60 FPS** |
| [**Cloth + Jelly**](assets/scenes/scene_trampoline.png) | Coupled 10:1 Neo-Hookean tets + pinned silk hammock | `841 v` (`625 tets`) → `5,808 tris` | **59.9 FPS** |
| [**Soft Jelly**](assets/scenes/scene_jelly.png) | 10:1 heterogeneous Neo-Hookean jello + tilted ABD ramp | `512 v` (`1,715 tets`) → `2,352 tris` | **59.9 FPS** |
| [**ABD Box + Cloth**](assets/scenes/scene_abd_box.png) | 2-layer cloth + dynamic machined Rigid ABD box | `1,250 v` → `9,216 tris` | **60.0 FPS** |
| [**Curtain**](assets/scenes/scene_curtain.png) | Hanging catenary sheet + swinging metallic sphere | `1,089 v` → `8,192 tris` | **60.0 FPS** |
| [**Cloth Table**](assets/scenes/scene_pull.png) | Single sheet + soft Gaussian multi-vertex finger pinch | `1,369 v` → `10,368 tris` | **59.9 FPS** |
| [**Three.js Cape**](examples/three/index.html) | Bone-pinned cape · 7 dynamic capsules · wind & anisotropy | `1,015 v` (`THREE.PlaneGeometry`) | **60.0 FPS** |

![tinyNeDO Three.js WebGPU Cape & Capsules](assets/demo_threejs.png)

Attach any indexed `THREE.BufferGeometry` in ~10 lines via [`@tinynedo/three`](packages/three/README.md) (uses [`mesh.js`](mesh.js) automatic tangent `Dm^-1`, hinges, CSR, and 2-level V-cycle clustering + zero-readback GPU-to-GPU blit into TSL `StorageBufferAttribute`).

---

## Benchmarks

### Tiny-NeDO v3 (3-Level V-Cycle) & Batched Multi-Env CUDA RL (`B = 1..1024`)

Adding a Level-2 super-cluster hierarchy (`+2,112` weights → **`26.8 KB` FP16**, [`weights/benchmark_v3_report.json`](weights/benchmark_v3_report.json)) improves unseen 5-iteration real-time convergence on **14/14** high-resolution cloth and tet benchmarks (`-5%` to `-17%` residual across `40²` → `128²`). The batched CUDA RL engine ([`native/cuda/batched_rl_benchmark.json`](native/cuda/batched_rl_benchmark.json)) executes up to **`1,024` parallel cloth-folding RL environments** (`262K`–`295K` deformable vertices simultaneously) inside **one CUDA Graph** with `2.98e-8` per-env isolation parity:

![Tiny-NeDO v3 High-Res Convergence & Batched CUDA RL Scaling](assets/benchmark_v3_rl.png)

| Batched RL Grid | Parallel Envs (`B`) | Total Deformable Verts | 1 CUDA Graph Step (T4, 6 v3 iters) | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| **`16×16` Cloth Folding** (`256 v/env`) | `64` | `16,384` | `3.21 ms` | **`19,930 env-steps/s`** |
| **`16×16` Cloth Folding** (`256 v/env`) | `256` | `65,536` | `10.38 ms` | **`24,667 env-steps/s`** |
| **`16×16` Cloth Folding** (`256 v/env`) | **`1,024`** | **`262,144`** | **`40.15 ms`** | **`25,507 env-steps/s`** |
| **`24×24` Cloth Folding** (`576 v/env`) | `64` | `36,864` | `6.33 ms` | **`10,110 env-steps/s`** |
| **`24×24` Cloth Folding** (`576 v/env`) | **`512`** | **`294,912`** | **`45.68 ms`** | **`11,209 env-steps/s`** |

### Native Single-Mesh GPU Backends (Apple M1 Metal vs NVIDIA Tesla T4 CUDA)

Measured end-to-end **full physics + 16 V-cycle iterations/frame** (`2 substeps × 8 iters`, anisotropic cloth + hinges + wind + sphere + capsule) from [`native/metal/metal_benchmark.json`](native/metal/metal_benchmark.json) and [`native/cuda/cuda_benchmark.json`](native/cuda/cuda_benchmark.json):

![Native Metal vs CUDA GPU Scaling Benchmark](assets/benchmark_backends.png)

| Mesh Vertices | Apple M1 Metal (`simdgroup_matrix` MMA) | NVIDIA Tesla T4 CUDA (`wmma` + Graphs) | 1-Iter MLP Speedup vs PyTorch (T4) |
| :--- | :---: | :---: | :---: |
| **`1,089`** (`33×33`) | `4.97 ms` (**201 FPS**) | **`2.01 ms`** (**498 FPS**) | **`7.3×`** (`0.32 ms` vs `2.36 ms`) |
| **`4,096`** (`64×64`) | `7.98 ms` (**125 FPS**) | **`3.21 ms`** (**312 FPS**) | **`8.0×`** (`0.26 ms` vs `2.06 ms`) |
| **`16,384`** (`128×128`) | `33.31 ms` (**30 FPS** @ 16 it) | **`8.68 ms`** (**115 FPS**) | **`4.1×`** (`0.56 ms` vs `2.30 ms`) |
| **`65,536`** (`256×256`) | `144.74 ms` (`1.20×` vs scalar) | **`39.95 ms`** (**25 FPS** @ 16 it) | **`2.6×`** (`2.46 ms` vs `6.49 ms`) |
| **`200,704`** (`448×448`) | — | **`132.82 ms`** (`400K tris`) | **`2.3×`** (`7.97 ms` vs `18.26 ms`) |

Numerical parity vs PyTorch FP32 reference (`weights/tiny_nedo_v2_w32.f32.bin`): WGSL FP32 **`1.16e-9`**, WGSL FP16 SRAM **`2.00e-6`**, Metal `simdgroup_matrix` **`4.01e-6`**, CUDA FP16 Tensor Core `wmma` **`9.10e-6`**.

### Model Footprint, WebGPU Throughput & Unseen Convergence

![Model Footprint & Live 60 FPS WebGPU Throughput](assets/benchmark_perf.png)

![Unseen Convergence Across 5 Scenes](assets/benchmark_convergence.png)

| Unseen Scene | `dt = 1/60 s` (5 / 10 / 20 it) | `dt = 1/120 s` (5 / 10 / 20 it) | `dt = 1/300 s` (5 / 10 / 20 it) |
| :--- | :---: | :---: | :---: |
| **`cloth_24x24`** (576 v) | `0.0829` / `0.0133` / **`0.0038`** | `0.0638` / `0.0092` / **`0.0007`** | `0.0260` / `0.0021` / **`0.0001`** |
| **`cloth_40x40`** (1,600 v) | `0.0854` / `0.0121` / **`0.0020`** | `0.0615` / `0.0090` / `0.0015` | `0.0388` / `0.0039` / **`0.0002`** |
| **`cloth_2layer`** (Planar-DAT) | `0.0903` / `0.0131` / `0.0034` | `0.0649` / `0.0079` / **`0.0005`** | `0.0292` / `0.0017` / **`0.0001`** |
| **`cloth_box`** (Rigid ABD Box) | `0.0759` / `0.0093` / `0.0012` | `0.0503` / `0.0065` / **`0.0002`** | `0.0221` / `0.0012` / **`0.0001`** |
| **`tet_7x7x7`** (50:1 stiff tets) | `0.1464` / `0.0248` / `0.0018` | `0.0771` / `0.0090` / **`0.0002`** | `0.0260` / `0.0088` / `0.0006` |

---

## Engines, Native Backends & Single-Source Shaders

All backends load the **same `26.8 KB` v3 (or `22.5 KB` v2) FP16 weight file** ([`weights/tiny_nedo_v3_w32.f16.bin`](weights/tiny_nedo_v3_w32.f16.bin) · [`weights/tiny_nedo_v2_w32.f16.bin`](weights/tiny_nedo_v2_w32.f16.bin)):

| Target | Path | Highlights |
| :--- | :--- | :--- |
| **WebGPU Core (v3)** | [`engine.ts`](engine.ts) · [`mesh.js`](mesh.js) · [`shaders/`](shaders/) | 3-level V-cycle (`tiny_nedo_v3_super.wgsl`), 2-way GPU rigid (`rigid_couple.wgsl`), `64³` 3D SDF (`voxel_sdf.wgsl`), tearing/plasticity (`tear_plastic.wgsl`), VT+EE Planar-DAT, 32 capsules, bone pins, wind, anisotropy |
| **Three.js WebGPU** | [`packages/three/`](packages/three/README.md) · [`examples/three/`](examples/three/index.html) | `TinyNedoThreeCloth.fromBufferGeometry`, TSL `StorageBufferAttribute` zero-readback blit |
| **Apple Metal (`MSL`)** | [`native/metal/`](native/metal/README.md) | `<16 KB` `threadgroup` SRAM + Apple Silicon `simdgroup_half8x8 -> float8x8` MMA + C API |
| **NVIDIA CUDA + RL** | [`native/cuda/`](native/cuda/README.md) | `16×16×16` FP16 Tensor Core `nvcuda::wmma` + CUDA Graphs + `BatchedTinyNedoEnv` (`B = 1..1024` RL envs) |
| **Unified Slang** | [`shaders/slang/`](shaders/slang/build_shaders.sh) | Verified `slangc` build: all 8 kernels compile with 0 warnings to **SPIR-V, HLSL, MSL, WGSL, and CUDA** |
| **Unity (UPM)** | [`integrations/unity/`](integrations/unity/README.md) | `TinyNedoCloth` MonoBehaviour, `GraphicsBuffer`, `CapsuleCollider[]`, HLSL ComputeShaders |
| **Godot 4** | [`integrations/godot/`](integrations/godot/README.md) | `RenderingDevice` compute addon (`tiny_nedo_cloth.gd` + Vulkan/Metal/D3D12 GLSL 450) |
| **Unreal Engine 5** | [`integrations/unreal/`](integrations/unreal/README.md) | `TinyNedo.uplugin`, `UTinyNedoComponent`, `FGlobalShader` + `FRDGBuilder`, USF compute |

---

## Training

Self-supervised batched PyTorch trainer (incremental potential loss + Planar-DAT rollouts + LayerNorm folding + `f16`/`f32` export & parity check):

```bash
# Train 2-level v2 from scratch:
TINY_NEDO_STEPS=30000 python3 train/train_tiny_nedo_v2.py

# Warm-start & train 3-level v3 (26.8 KB FP16) on high-res 48²–80² cloth + tets:
TINY_NEDO_V3_STEPS=7000 python3 train/train_tiny_nedo_v3.py
```

---

## License & Attribution

Released under the **Apache License 2.0** ([LICENSE](LICENSE)) — the same license as the original [NeDO](https://github.com/zhojyu/nedo) project by Jingyu Zhou et al.
