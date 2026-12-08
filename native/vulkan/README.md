# Tiny-NeDO Native Vulkan 1.3 Compute Backend (`VK_KHR_cooperative_matrix`)

Full native Vulkan 1.3 + Dear ImGui port of **Tiny-NeDO v3** (12 interactive scenes: 3-Layer Sphere, Trampoline, Curtain+Wind, Hammock 2-Way Rigid, Torus Knot SDF, Cloth Table, Cape+Capsules, Live Tearing, Soft-Body Jelly, ABD Rigid Box, PPO RL Cloth Fold, Cosserat Hair Rods, plus 128×128 Stress Test) featuring three live-switchable Stage-2/Stage-3 execution paths:

- **`TINYNEDO_VK_MODE_COOPMAT_XMX` (`2`, default)**: `VK_KHR_cooperative_matrix` (`8×16×16` FP16→FP32) with `requiredSubgroupSize = 16`, 16-lane coalesced FP16 `v_buf`, fused `prolong`, and 32-vertex/WG occupancy accelerating `nedo_encode` and `nedo_update`. Automatically falls back to Scalar FP16 on GPUs without `VK_KHR_cooperative_matrix`.
- **`TINYNEDO_VK_MODE_SCALAR_F16` (`1`)**: Native `float16_t` shared memory + `subgroupAdd`/`subgroupMax` reductions (no CoopMat).
- **`TINYNEDO_VK_MODE_REPO_GLSL450` (`0`)**: Direct port of the upstream GLSL 450 path (`unpackHalf2x16()` + barrier shared-memory pooling).

## Windows: Clone, Build & Run

Install these once:

- **Git for Windows**.
- **Visual Studio 2022 or newer**, or **Visual Studio Build Tools**, with the **Desktop development with C++** workload. Include the MSVC x64 compiler, a Windows SDK, and **C++ CMake tools for Windows** (or install CMake 3.24+ separately and add it to `PATH`).
- The [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows), including `glslangValidator` and SPIR-V Tools (`spirv-val`). Open a new terminal after installation so `VULKAN_SDK` and `PATH` are updated.
- An up-to-date GPU driver supporting Vulkan 1.3, FP16 shaders, and `VK_EXT_shader_atomic_float`. Cooperative matrices are optional; the solver falls back to Scalar FP16.

From a normal PowerShell terminal (no Developer Command Prompt, GNU Make, WSL, Python, or manually installed GLFW required):

```powershell
git clone --recursive https://github.com/DarthMentat/tinyNeDO-vulkan.git
cd tinyNeDO-vulkan\native\vulkan

# Equivalent to Linux's: make -j$(nproc) all && make test && make demo
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 all
if ($LASTEXITCODE -eq 0) { powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 test }
if ($LASTEXITCODE -eq 0) { powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 demo }
```

`-ExecutionPolicy Bypass` applies only to that PowerShell process; it does not change your machine's execution policy. If script execution is already allowed, the shorter equivalent is:

```powershell
.\build.ps1 all,test,demo
```

The script discovers Visual Studio using `vswhere`, uses its bundled CMake when CMake is not on `PATH`, and builds x64 Release binaries. CMake uses an installed GLFW CMake package if available; otherwise it downloads and builds pinned GLFW 3.4 sources on the first configuration (internet access required). Dear ImGui and Vulkan headers come from the checked-in submodule revisions. For a clone made without `--recursive`, run `git submodule update --init --recursive` first.

All commands resolve paths relative to the script, so they also work when invoked from another directory. Available actions are `all` (default), `test`, `demo`, `run` (benchmark), and `clean` (remove compiled outputs, retain the configuration/dependency cache). Failed builds or tests stop the script and return a nonzero exit code.

```powershell
.\build.ps1 all -Configuration Debug -Jobs 2
.\build.ps1 demo -SmokeFrames 12       # Bounded graphical smoke test
.\build.ps1 run                       # Standalone benchmark
```

Build artifacts live in `build\windows`, with executables in `build\windows\bin\Release` and SPIR-V in `build\windows\shaders`. `test` runs the full 13-check GPU parity suite through CTest. The script supplies absolute weights/shader paths when launching applications. You can also open `build\windows\tinynedo_vulkan.sln` in Visual Studio; application debug arguments are preconfigured.

CMake also embeds the configured absolute weights and shader paths as executable defaults, so you can launch the binaries directly from any working directory, without the helper. For example, from the repository root:

```powershell
.\native\vulkan\build\windows\bin\Release\bench_vulkan.exe
.\native\vulkan\build\windows\bin\Release\demo_vulkan.exe
```

Command-line weights/shader paths still override these defaults. If you move the checkout or build directory after compiling, reconfigure and rebuild to update the embedded defaults. Benchmark JSON output remains relative to your current working directory unless an output path is supplied.

Windows defaults to **VSync on** to avoid uncapped GPU load; toggle it in the HUD when benchmarking. The live GPU MHz readout is Linux/Intel-specific and is not polled on Windows. The benchmark action is intentionally uncapped. CI builds the Windows executables and validates every shader; running tests or the demo requires a real Vulkan-capable GPU and, for the demo, a desktop session.

### CMake without the helper

With CMake on `PATH`, the standard build workflow also works from this directory. CMake discovers Visual Studio automatically on Windows:

```powershell
cmake -S . -B build\windows -A x64
cmake --build build\windows --config Release --parallel 2
ctest --test-dir build\windows -C Release --output-on-failure
cmake --build build\windows --config Release --target demo
```

Use the same generator/build directory across commands. If Vulkan tools cannot be found, verify `VULKAN_SDK` points to the SDK installation and that its `Bin` directory contains both `glslangValidator.exe` and `spirv-val.exe`.

## Linux: Prerequisites

- Vulkan 1.3 driver + loader (`libvulkan-dev`)
- GLFW 3 (`libglfw3-dev`)
- `glslangValidator` (`glslang-tools`) & `spirv-val` (`spirv-tools`)
- `g++` with C++17 support

## Linux: Clone, Build & Run

```bash
git clone --recursive https://github.com/DarthMentat/tinyNeDO-vulkan.git
cd tinyNeDO-vulkan/native/vulkan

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
