# Tiny-NeDO Native Vulkan 1.3 Compute Backend (`VK_KHR_cooperative_matrix`)

Full native Vulkan 1.3 + Dear ImGui port of **Tiny-NeDO v3** (12 interactive scenes: 3-Layer Sphere, Trampoline, Curtain+Wind, Hammock 2-Way Rigid, Torus Knot SDF, Cloth Table, Cape+Capsules, Live Tearing, Soft-Body Jelly, ABD Rigid Box, PPO RL Cloth Fold, Cosserat Hair Rods, plus 128×128 Stress Test) featuring three live-switchable Stage-2/Stage-3 execution paths:

- **`TINYNEDO_VK_MODE_COOPMAT_XMX` (`2`, default)**: `VK_KHR_cooperative_matrix` (`8×16×16` FP16→FP32) with `requiredSubgroupSize = 16`, 16-lane coalesced FP16 `v_buf`, fused `prolong`, and 32-vertex/WG occupancy accelerating `nedo_encode` and `nedo_update`. Automatically falls back to Scalar FP16 on GPUs without `VK_KHR_cooperative_matrix`.
- **`TINYNEDO_VK_MODE_SCALAR_F16` (`1`)**: Native `float16_t` shared memory + `subgroupAdd`/`subgroupMax` reductions (no CoopMat).
- **`TINYNEDO_VK_MODE_REPO_GLSL450` (`0`)**: Direct port of the upstream GLSL 450 path (`unpackHalf2x16()` + barrier shared-memory pooling).

## Prerequisites (Linux)

- Vulkan 1.3 driver + loader (`libvulkan-dev`)
- GLFW 3 (`libglfw3-dev`)
- `glslangValidator` (`glslang-tools`) & `spirv-val` (`spirv-tools`)
- `g++` with C++17 support

## Clone, Build & Run

```bash
git clone --recursive <repo-url>
cd tinyNeDO/native/vulkan

# Build demo, parity test suite, and benchmark:
make -j$(nproc) all

# Run interactive Vulkan + ImGui demo (VSync off by default, live GPU MHz HUD):
make demo

# Run 13-test parity suite (CoopMat vs Scalar vs Repo GLSL + all 12 scenes):
make test

# Run standalone 128×128 / 181×181 / 256×256 benchmark:
make run
```

*(You can override `VK_INC=/usr/include` or `IMGUI_DIR=/path/to/imgui` if you prefer system/custom copies instead of the `third_party/` submodules.)*

## Measured Performance (Intel Lunar Lake Xe2, `8×16×16` XMX, `test_parity_vulkan` 13/13 PASS)

| Scene | XMX CoopMat | Scalar FP16 | Notes |
| --- | ---: | ---: | --- |
| `sphere3` (settled, 220+ frames) | **4.33 ms** | 8.71 ms | **2.01×** faster at full boost (`2050 MHz`) |
| `sphere3` (peak impact) | **5.34 ms** | — | 3-layer cloth + self-contact |
| `trampoline` | **2.48 ms** | — | 2-way rigid + cloth |
| `jelly` (soft-body tet) | **2.21 ms** | — | Volumetric tetrahedral FEM |
| `abd_box` | **3.40 ms** | — | Affine Body Dynamics |
| `bench_vulkan` 128×128 (16 iters) | **18.74 ms** | — | 53.3 FPS; **2.18×** 1-iter NN vs Scalar |

*Parity*: CoopMat vs Repo GLSL max abs diff = `1.317e-06` (FP16 tolerance).

## Interactive Controls
- **HUD Panel**: Full v3 parity controls (12 scenes, Fabric presets, Iterations, Wind, Gravity, Tear/Plasticity, RL Fold, VSync toggle, live GPU MHz readout, and 3-way A/B benchmark)
- **Left-Drag / Scroll**: Orbit / Zoom · **`Shift` + Left-Drag**: Soft Pinch-Pull cloth
- **`F1` / `F2` / `F3`** (or **`M`**): Live-switch **Repo GLSL 450** / **Scalar FP16** / **CoopMat XMX**
- **`Space` / `R` / `Esc`**: Pause / Reset / Quit
