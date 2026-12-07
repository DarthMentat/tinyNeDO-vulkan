# tinyNeDO

**60+ FPS neural physics optimizer** — a **22.5 KB** (`FP16` SRAM) 2-level V-cycle variant of [NeDO (Neural Deformable Optimizer)](https://zhoujingyu.com/nedo/) running 100% on-GPU across **WebGPU, Three.js, Apple Metal, NVIDIA CUDA (Tensor Cores + PyTorch), Unity, Godot 4, Unreal Engine 5, and unified Slang**.

- **[Live 6-Scene WebGPU Demo → wrong-nebula.github.io/tinyNeDO](https://wrong-nebula.github.io/tinyNeDO/)** *(Chrome 113+, Edge, Safari 18+ · [UI-free showcase](https://wrong-nebula.github.io/tinyNeDO/?clean=1&showcase=1))*
- **[Live Three.js WebGPU Demo → Cape, 7 Skinned Capsules & Wind](https://wrong-nebula.github.io/tinyNeDO/examples/three/)**

Simulates multi-layer cloth (anisotropic warp/weft + wind/aerodynamics), heterogeneous volumetric Neo-Hookean soft bodies, oriented rigid ABD boxes, dynamic character capsules, and kinematic bone pins with lock-free **VT + EE Planar-DAT** contact safety.

![tinyNeDO 6 Live WebGPU Scenes](assets/scenes_grid.png)

---

## Quick Start

Serve the repository with any static HTTP server (zero build step):

```bash
git clone https://github.com/wrong-nebula/tinyNeDO.git
cd tinyNeDO
python3 -m http.server 8000
# Main 6-scene sandbox: http://localhost:8000/
# Three.js WebGPU demo: http://localhost:8000/examples/three/
```

URL flags: `?clean=1` (hide HUD), `?clean=1&showcase=1` (looping 4-act showcase), `?f32=1` (force `45.1 KB` FP32), `?nosubgroups=1` (disable WebGPU `subgroups`).

---

## Scenes & Three.js WebGPU Drop-In

| Scene | Solver & Coupling | Mesh (Physics → 4× Subdiv) | Live FPS |
| :--- | :--- | :--- | :---: |
| [**3-Layer Sphere**](assets/scenes/scene_sphere3.png) | 3-layer cloth · VT+EE Planar-DAT · spinning sphere | `2,187 v` → `16,224 tris` | **60.0 FPS** |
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

### Native GPU Backends (Apple M1 Metal vs NVIDIA Tesla T4 CUDA)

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

All backends load the **same `22.5 KB` weight file** ([`weights/tiny_nedo_v2_w32.f16.bin`](weights/tiny_nedo_v2_w32.f16.bin)):

| Target | Path | Highlights |
| :--- | :--- | :--- |
| **WebGPU Core** | [`engine.ts`](engine.ts) · [`mesh.js`](mesh.js) · [`shaders/`](shaders/) | 3-tier fallback (`f16+subgroups` → `f16` → `f32`), VT+EE Planar-DAT, 32 capsules, bone pins, wind, anisotropy |
| **Three.js WebGPU** | [`packages/three/`](packages/three/README.md) · [`examples/three/`](examples/three/index.html) | `TinyNedoThreeCloth.fromBufferGeometry`, TSL `StorageBufferAttribute` zero-readback blit |
| **Apple Metal (`MSL`)** | [`native/metal/`](native/metal/README.md) | `<16 KB` `threadgroup` SRAM + Apple Silicon `simdgroup_half8x8 -> float8x8` MMA + C API |
| **NVIDIA CUDA + PyTorch** | [`native/cuda/`](native/cuda/README.md) | `16×16×16` FP16 Tensor Core `nvcuda::wmma` + CUDA Graphs + zero-copy PyTorch C++ op |
| **Unified Slang** | [`shaders/slang/`](shaders/slang/build_shaders.sh) | Verified `slangc` build: all 8 kernels compile with 0 warnings to **SPIR-V, HLSL, MSL, WGSL, and CUDA** |
| **Unity (UPM)** | [`integrations/unity/`](integrations/unity/README.md) | `TinyNedoCloth` MonoBehaviour, `GraphicsBuffer`, `CapsuleCollider[]`, HLSL ComputeShaders |
| **Godot 4** | [`integrations/godot/`](integrations/godot/README.md) | `RenderingDevice` compute addon (`tiny_nedo_cloth.gd` + Vulkan/Metal/D3D12 GLSL 450) |
| **Unreal Engine 5** | [`integrations/unreal/`](integrations/unreal/README.md) | `TinyNedo.uplugin`, `UTinyNedoComponent`, `FGlobalShader` + `FRDGBuilder`, USF compute |

---

## Training

Self-supervised batched PyTorch trainer (incremental potential loss + Planar-DAT rollouts + LayerNorm folding + `f16`/`f32` export & parity check):

```bash
TINY_NEDO_STEPS=30000 python3 train/train_tiny_nedo_v2.py
```

---

## License & Attribution

Released under the **Apache License 2.0** ([LICENSE](LICENSE)) — the same license as the original [NeDO](https://github.com/zhojyu/nedo) project by Jingyu Zhou et al.
