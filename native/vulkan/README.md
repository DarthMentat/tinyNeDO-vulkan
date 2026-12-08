# Tiny-NeDO Native Vulkan 1.3 Compute Backend (CoopMat / CoopMat2)

Full native Vulkan 1.3 + Dear ImGui port of **Tiny-NeDO v3** (12 interactive scenes: 3-Layer Sphere, Trampoline, Curtain+Wind, Hammock 2-Way Rigid, Torus Knot SDF, Cloth Table, Cape+Capsules, Live Tearing, Soft-Body Jelly, ABD Rigid Box, PPO RL Cloth Fold, Cosserat Hair Rods, plus 128×128 Stress Test) featuring Auto selection and four live-switchable Stage-2/Stage-3 execution paths:

- **`TINYNEDO_VK_MODE_AUTO` (`-1`, demo default)**: On solver creation, checks update/log-scale parity against Scalar FP16, warms up Scalar FP16 and supported matrix paths, then compares median GPU forward-pass times in rotating order. Selects the fastest correct candidate for that mesh, including Scalar FP16 if matrices are slower.
- **CoopMat (`TINYNEDO_VK_MODE_COOPMAT`, `2`)**: `VK_KHR_cooperative_matrix`, using `8×16×16` FP16→FP32 tiles with 16-lane subgroups or `16×16×16` tiles with 32-lane subgroups. The original 16-lane shaders are preserved. `TINYNEDO_VK_MODE_COOPMAT_XMX` remains a source-compatibility alias.
- **CoopMat2 (`TINYNEDO_VK_MODE_COOPMAT2`, `3`)**: `VK_NV_cooperative_matrix2` flexible dimensions with 32-lane subgroups and wider `16×32×16` / `16×32×32` tiles. Requires the extension, feature bit, supported dimensions/types/scope, and compiled shaders; an extension name alone does not enable it.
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
git clone --recursive https://github.com/wrong-nebula/tinyNeDO.git
cd tinyNeDO\native\vulkan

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

Build artifacts live in `build\windows`, with executables in `build\windows\bin\Release` and SPIR-V in `build\windows\shaders`. `test` runs the GPU parity suite, including matrix tile tails and Auto selection, through CTest. The script supplies absolute weights/shader paths when launching applications. You can also open `build\windows\tinynedo_vulkan.sln` in Visual Studio; application debug arguments are preconfigured.

CMake also embeds the configured absolute weights and shader paths as executable defaults, so you can launch the binaries directly from any working directory, without the helper. For example, from the repository root:

```powershell
.\native\vulkan\build\windows\bin\Release\bench_vulkan.exe
.\native\vulkan\build\windows\bin\Release\demo_vulkan.exe
```

Command-line weights/shader paths still override these defaults. If you move the checkout or build directory after compiling, reconfigure and rebuild to update the embedded defaults. Benchmark JSON output remains relative to your current working directory unless an output path is supplied.

VSync defaults to **off on Windows and Linux**, including direct executable launches and the build helpers. Enable it explicitly in the HUD if desired. With VSync off, the renderer prefers immediate presentation, then mailbox; FIFO is used only if the surface offers neither, with an explicit diagnostic. The live GPU MHz readout is Linux/Intel-specific and is not polled on Windows. The benchmark action is intentionally uncapped. CI builds the Windows executables and validates every shader; running tests or the demo requires a real Vulkan-capable GPU and, for the demo, a desktop session.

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
- GPU support for FP16 storage/arithmetic, the Vulkan memory model, and `shaderBufferFloat32AtomicAdd` (`VK_EXT_shader_atomic_float`); matrix extensions are optional
- GLFW 3 (`libglfw3-dev`)
- `glslangValidator` (`glslang-tools`) & `spirv-val` (`spirv-tools`)
- `g++` with C++17 support

Install the build dependencies before running `make` (GLFW is a system
dependency, not one of the bundled submodules):

```bash
# Ubuntu / Debian:
sudo apt-get install build-essential pkg-config libvulkan-dev libglfw3-dev glslang-tools spirv-tools

# CachyOS / Arch Linux:
sudo pacman -S --needed base-devel pkgconf vulkan-headers vulkan-icd-loader glfw glslang spirv-tools
```

`fatal error: GLFW/glfw3.h: No such file or directory` means the GLFW development
headers are missing. Install `libglfw3-dev` on Ubuntu/Debian, not just the runtime
library.

## Linux: Clone, Build & Run

```bash
git clone --recursive https://github.com/wrong-nebula/tinyNeDO.git
cd tinyNeDO/native/vulkan

# Build demo, parity test suite, and benchmark:
make -j$(nproc) all

# Run interactive Vulkan + ImGui demo (VSync off by default, live GPU MHz HUD):
make demo

# Run parity tests, including matrix tile tails and Auto selection:
make test

# Compare supported paths on 33×33 through 256×256 grids; save vulkan_benchmark.json:
make run
```

*(You can override `VK_INC=/usr/include` or `IMGUI_DIR=/path/to/imgui` if you prefer system/custom copies instead of the `third_party/` submodules.)*

GLFW compiler/linker flags are discovered with `pkg-config` when available,
with the existing `-lglfw` fallback for standard system installations. For a
custom GLFW installation, set `PKG_CONFIG_PATH` to its pkg-config directory or
override `GLFW_CFLAGS` and `GLFW_LIBS` when invoking `make`.

CoopMat2 shaders are built automatically when `glslangValidator` supports
`GL_NV_cooperative_matrix2`. Older shader compilers still build the other paths;
missing CoopMat2 shaders produce an explicit runtime diagnostic and are excluded
from Auto. GPUs without compatible matrix support continue to use Scalar FP16.

To force a backend or run a short graphical check:

```bash
./build/demo_vulkan --backend coopmat2
./build/demo_vulkan --backend auto --smoke-frames 3
# Backend names: auto, repo, scalar, coopmat, coopmat2.
```

The standalone benchmark checks parity before timing. Each full-step sample
starts from the same reset state; backend order rotates, and results use medians
of 15 GPU-timestamp samples after warm-up. Unsupported paths are reported as
unavailable, not timed through a fallback. The fourth positional benchmark
argument optionally limits the largest grid side, for example:

```bash
./build/bench_vulkan ../../weights/tiny_nedo_v3_w32.f16.bin build comparison.json 64
# Force all trajectory tests to CoopMat (2) or CoopMat2 (3); default is Auto (-1):
./build/test_parity_vulkan ../../weights/tiny_nedo_v3_w32.f16.bin build 3
```

## Device-local storage, VRAM and ReBAR

`TINYNEDO_VK_MEMORY` selects solver storage **before process startup**:

| Value | Storage policy |
| --- | --- |
| `auto` (default) | CPU-mapped device-local storage on integrated GPUs; unmapped device-local storage on other GPUs. |
| `device` | Require device-local storage, never map it, and use reusable staging buffers for uploads/readbacks. |
| `mapped` | Require device-local, host-visible, host-coherent storage. This uses UMA on integrated GPUs or a CPU-visible VRAM aperture on discrete GPUs. |

Neither storage path silently falls back to host-only memory. Unsupported memory
types, exhausted mapped apertures, and allocation failures are explicit errors;
use `device` if the GPU cannot accommodate `mapped`. Mapped VRAM does not prove
Resizable BAR is enabled: that is a BIOS/driver setting, and a small BAR can also
expose some host-visible VRAM. Windows/driver residency management still applies.
On UMA both policies use shared physical memory; forcing `device` there exercises
the staging path but cannot predict a discrete GPU's PCIe/VRAM performance.

All neural iterations and physics substeps remain GPU-resident in one cached
compute command buffer. Initialization/reset uploads are batched; pin updates
are uploaded before the next submission. Rendering reads the same GPU buffers.
Positions, gradients and inference outputs are downloaded only when explicitly
requested by a CPU API (for example mouse picking or parity checks). The position
pointer API now returns a synchronous snapshot, valid until its next call or
solver destruction, rather than a live mapped buffer. Step/timing APIs still
wait once per complete step; this update does not add asynchronous frame overlap.
Uniforms and staging remain host-visible in both policies.

From `native\vulkan`, compare the same bounded workload on a discrete GPU:

```powershell
.\build.ps1 all -Jobs 2
$weights = '..\..\weights\tiny_nedo_v3_w32.f16.bin'
$shaders = '.\build\windows\shaders'
$bench = '.\build\windows\bin\Release\bench_vulkan.exe'

$env:TINYNEDO_VK_MEMORY = 'device'
& $bench $weights $shaders device.json 64 --profile
$env:TINYNEDO_VK_MEMORY = 'mapped'
& $bench $weights $shaders mapped.json 64 --profile
Remove-Item Env:TINYNEDO_VK_MEMORY
```

Increase `64` up to `256` for larger workloads. The startup diagnostic and JSON
report device-local storage capacity and its mapped subset; `device` must report
zero mapped storage bytes. `--profile` additionally records three-sample
per-pass GPU medians for every supported backend. Instrumented totals can differ
from ordinary step timings, and medians of individual passes need not sum to the
median total. GPU timestamps exclude CPU transfers/reset/readback overhead and
are not end-to-end frame timings. Compare identical grid sizes, backends, driver
settings and thermal conditions; run GPU-heavy comparisons serially.

For a quick staged-memory regression check (also registered as CTest
`storage_device`), or a bounded demo:

```powershell
$env:TINYNEDO_VK_MEMORY = 'device'
.\build\windows\bin\Release\test_parity_vulkan.exe $weights $shaders -1 --storage-only
.\build\windows\bin\Release\demo_vulkan.exe --smoke-frames 3
Remove-Item Env:TINYNEDO_VK_MEMORY
```

On Linux use `TINYNEDO_VK_MEMORY=device ./build/demo_vulkan` or
`TINYNEDO_VK_MEMORY=mapped make test`. For synchronization validation, install the
Vulkan validation layer and set `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`
and `VK_LAYER_VALIDATE_SYNC=1`; unset them before measuring performance.

### Global neural work

For meshes with at least 1,024 vertices, a single final reduction computes the
gradient RMS instead of every encoder workgroup rescanning all partials. A
single parallel 32-output control head computes the next log-scale and step
scale, then the finish workgroups apply it to vertices. Smaller meshes retain
the original fused work to avoid extra dispatch overhead. Both ordinary and
profiled steps share this scheduling. The reduction/FMA orders and FP16/FP32
precision are preserved; Auto still selects among the supported MLP backends.

## Measured Performance

### NVIDIA GeForce RTX 4090 (driver 580.159.03)

Full 16-iteration steps, median milliseconds; performance is workload-dependent:

| Grid | Scalar FP16 | CoopMat | CoopMat2 | Auto |
| --- | ---: | ---: | ---: | --- |
| 33×33 | 1.727 | 1.340 | **1.325** | CoopMat2 |
| 128×128 | 2.874 | 2.126 | **2.107** | CoopMat2 |
| 256×256 | 6.462 | **5.981** | 6.029 | CoopMat |

CoopMat2 is only slightly faster on smaller meshes; CoopMat wins at 65,536
vertices. Auto measures the local GPU rather than hard-coding either extension
as universally faster. Both paths passed update/log-scale parity (maximum
update difference from Scalar FP16: `5.458e-06` on the benchmark parity input).

### Intel Lunar Lake Xe2 (original 16-lane CoopMat measurements)

| Scene | CoopMat | Scalar FP16 | Notes |
| --- | ---: | ---: | --- |
| `sphere3` (settled, 220+ frames) | **4.33 ms** | 8.71 ms | **2.01×** faster at full boost (`2050 MHz`) |
| `sphere3` (peak impact) | **5.34 ms** | — | 3-layer cloth + self-contact |
| `trampoline` | **2.48 ms** | — | 2-way rigid + cloth |
| `jelly` (soft-body tet) | **2.21 ms** | — | Volumetric tetrahedral FEM |
| `abd_box` | **3.40 ms** | — | Affine Body Dynamics |
| `bench_vulkan` 128×128 (16 iters) | **18.74 ms** | — | 53.3 FPS; **2.18×** 1-iter NN vs Scalar |

*Parity*: CoopMat vs Repo GLSL max abs diff = `1.317e-06` (FP16 tolerance).

## Interactive Controls
- **HUD Panel**: Full v3 parity controls (12 scenes + 128×128 stress test, Fabric presets, Iterations, Wind, Gravity, Tear/Plasticity, RL Fold, VSync toggle, live GPU MHz readout, and backend benchmark)
- **Left-Drag / Scroll**: Orbit / Zoom · **`Shift` + Left-Drag**: Soft Pinch-Pull cloth
- **`B`**: Cycle **Auto** / **Repo GLSL** / **Scalar FP16** / **CoopMat** / **CoopMat2**, skipping unavailable paths. The HUD badge and window title show the active backend.
- **`Space` / `R` / `Esc`**: Pause / Reset / Quit
