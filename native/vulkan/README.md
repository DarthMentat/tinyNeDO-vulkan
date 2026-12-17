# Tiny-NeDO Native Vulkan 1.3 Compute Backend (CoopMat / CoopMat2)

Native Vulkan 1.3 + Dear ImGui port of **Tiny-NeDO v3** with 17 presets, including 2D and 3D smoke, PPO cloth folding, an animated cape and the 128×128 stress test. Auto selection and four live-switchable Stage-2/Stage-3 execution paths are available:

- **`TINYNEDO_VK_MODE_AUTO` (`-1`, demo default)**: On solver creation, checks Repo GLSL, Scalar FP16 and supported matrix paths against Scalar FP16 for update/log-scale parity. It warms up the passing candidates and selects the fastest for that mesh by median GPU forward-pass time in rotating order.
- **CoopMat (`TINYNEDO_VK_MODE_COOPMAT`, `2`)**: `VK_KHR_cooperative_matrix`, using `8×16×16` FP16→FP32 tiles with 16-lane subgroups or `16×16×16` tiles with 32-lane subgroups. `TINYNEDO_VK_MODE_COOPMAT_XMX` remains a source-compatibility alias.
- **CoopMat2 (`TINYNEDO_VK_MODE_COOPMAT2`, `3`)**: `VK_NV_cooperative_matrix2` flexible dimensions with 32-lane subgroups and wider `16×32×16` / `16×32×32` tiles. Requires the extension, feature bit, supported dimensions/types/scope, and compiled shaders; an extension name alone does not enable it.
- **`TINYNEDO_VK_MODE_SCALAR_F16` (`1`)**: Native FP16 weights + `subgroupAdd`/`subgroupMax` reductions (no CoopMat).
- **`TINYNEDO_VK_MODE_REPO_GLSL450` (`0`)**: Packed FP16 weights with `unpackHalf2x16()` and barrier-based shared-memory pooling.

## Windows: Clone, Build & Run

Install these once:

- **Git for Windows**.
- **Visual Studio 2022 or newer**, or **Visual Studio Build Tools**, with the **Desktop development with C++** workload. Include the MSVC x64 compiler, a Windows SDK, and **C++ CMake tools for Windows** (or install CMake 3.24+ separately and add it to `PATH`).
- The [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows), including `glslangValidator` and SPIR-V Tools (`spirv-val`). Open a new terminal after installation so `VULKAN_SDK` and `PATH` are updated.
- An up-to-date GPU driver supporting Vulkan 1.3, FP16 storage/arithmetic and the device-scope Vulkan memory model. Cooperative matrices are optional.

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

All commands resolve paths relative to the script, so they also work when invoked from another directory. Available actions are `all` (default), `test`, `conformance`, `demo`, `run` (benchmark), and `clean` (remove compiled outputs, retain the configuration/dependency cache). Failed builds or tests stop the script and return a nonzero exit code.

```powershell
.\build.ps1 all -Configuration Debug -Jobs 2
.\build.ps1 demo -SmokeFrames 12       # Bounded graphical smoke test
.\build.ps1 run                       # Standalone benchmark
.\build.ps1 conformance               # Cross-backend goldens; also needs Node.js 20+
```

Build artifacts live in `build\windows`, with executables in `build\windows\bin\Release` and SPIR-V in `build\windows\shaders`. `test` runs the GPU parity suite, including matrix tile tails and Auto selection, through CTest. The script supplies absolute weights/shader paths when launching applications. You can also open `build\windows\tinynedo_vulkan.sln` in Visual Studio; application debug arguments are preconfigured.

`conformance` packs six fixed scenes, runs every supported Vulkan backend, and compares
kernel outputs and physical trajectories against the upstream goldens. It needs no npm
dependencies or WebGPU addon. Results and the JSON report are under
`build\windows\conformance`. Real GPU trajectories use the suite's hardware tolerances,
not software-rasterizer bit-exact determinism checks.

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
- GPU support for FP16 storage/arithmetic and the device-scope Vulkan memory model; matrix extensions are optional. Fixed-point gradient scatter uses integer atomics, not FP32 atomic add.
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
from Auto. Without matrix support, Auto compares Repo GLSL and Scalar FP16.

To force a backend or run a short graphical check:

```bash
./build/demo_vulkan --backend coopmat2
./build/demo_vulkan --backend auto --smoke-frames 3
# Backend names: auto, repo, scalar, coopmat, coopmat2.
```

### Sandbox demos

Choose a preset in the HUD or launch it directly from `native/vulkan`:

```bash
./build/demo_vulkan --scene smoke2d --max-fps 60
./build/demo_vulkan --scene smoke3d --max-fps 60
./build/demo_vulkan --scene rl_fold --max-fps 60
./build/demo_vulkan --scene cape_walk --max-fps 60
./build/demo_vulkan --scene playground --max-fps 60
```

On Windows use `.\build\windows\bin\Release\demo_vulkan.exe` with the same arguments.
`--smoke-frames N` just exits after N frames **in any scene**; it does not select smoke.

- `smoke2d` (128×128) and `smoke3d` (32³) use the joint smoke weights and the same three-level neural pressure solve as the WebGPU sandbox. Drag to inject in 2D or orbit in 3D. **Shift+drag** injects in either mode. Drag the obstacle to move it. Wind, pressure iterations, wireframe, pause, step and reset work in both. The mesh-only backend benchmark is hidden for smoke.
- `rl_fold` runs the trained PPO policy for 48 actions, holds the cloth, then restarts the episode. `cape_walk` attaches the shoulder pins to a walking seven-capsule rig. `cape` retains the original static rig.
- Other scene IDs: `sphere3`, `trampoline`, `jelly`, `abd_box`, `curtain`, `pull`, `hammock`, `hammock2way`, `torusknot`, `tear`, `hair_rods`, `stress`.

Keep `tiny_nedo_v3_smoke_joint_w32.f16.bin` and `ppo_fold_policy.json` beside the standard weights file in `weights/`. If you pass `--weights`, its directory is used to find those two assets.

#### Jelly Playground

**Right-click** where you want to launch a sphere, cube or brick. Left-drag to orbit, scroll to zoom, and Shift+drag to pinch a soft body. Change **Mass** (0.25–3 kg), **Speed** (3–7.5 m/s) or **Shape** between shots without disturbing the scene. The thirteenth shot replaces the oldest one.

The default 7×7 grid holds independent jelly cubes. Set **Grid N x N** from 1 to 12, or select **Ground only** to remove the grid and launch softer jelly shapes instead of the firmer projectiles. Both modes have flat, uphill, downhill and sinusoidal rolling terrain. Changing the grid, mode or terrain resets the scene. **Space** pauses, **R** resets and **H** hides the HUD.

Each solid now normalizes its own gradients and learns its own XYZ step sizes (`body-rms`). An impact on one cube no longer sets the optimizer scale for a projectile in free flight. Contacts still transfer forces between bodies. The playground keeps the stock v3 weights, six iterations and full integration guard. Other scenes are unchanged.

To compare with the previous scene-wide controller:

```bash
env TINYNEDO_VK_PLAYGROUND_SCALE=scene ./build/demo_vulkan --scene playground --max-fps 60
```

##### Experimental impact weights

The playground uses an energy limiter and a ballistic center-of-mass correction with either checkpoint. The optional impact fine-tune uses the same v3 layout; the original weights and six-iteration default are unchanged.

```bash
./build/demo_vulkan --scene playground --max-fps 60 --weights ../../weights/tiny_nedo_v3_impact_w32.f16.bin
env TINYNEDO_VK_PLAYGROUND_SCALE=scene ./build/test_parity_vulkan ../../weights/tiny_nedo_v3_w32.f16.bin build 0 --impact-report
env TINYNEDO_VK_PLAYGROUND_SCALE=scene ./build/test_parity_vulkan ../../weights/tiny_nedo_v3_impact_w32.f16.bin build 0 --impact-report
```

These examples use Repo GLSL (`0`) and the original `scene` controller to reproduce the historical report. Omit the environment override to measure the current default. The diagnostic runs four and six iterations with the guard on and off. Each case settles for 30 frames and then samples 270 substeps at 180 Hz. `late_mps` and `accel_mps2` are peak shot speed and peak increase in speed per second after frame 40 (including collisions); `end_mps` averages the last ten frames. `drift_m` is the largest grid center displacement. `corrections` counts guarded substeps where the shot's RMS vertex correction exceeded 0.1 mm. These are stability diagnostics, not performance measurements.

In the [RTX 4090 comparison](../../weights/benchmark_impact_report.json), seven cases on each of Repo GLSL and CoopMat2 (`3`) needed 133 such corrections in 3,780 substeps with the fine-tune versus 496 with stock v3 at six iterations. However, mean guarded end speed increased from 0.096 to 0.181 m/s. Four iterations did not match six on the separate cloth and solid residual checks. **Keep the guard and six iterations**; the fine-tune is not a general replacement for stock v3.

To train a separate candidate from the repository's FP32 v3 checkpoint, run from `native/vulkan` with PyTorch and NumPy:

```bash
python3 ../../train/finetune_impact.py --out build/impact
python3 -m unittest discover -s ../../train -p test_finetune_impact.py
```

The [trainer](../../train/finetune_impact.py) updates only the scale and direction heads for 4,800 steps. It uses flat 2×2, 4×4 and 6×6 grids with spheres, cubes and bricks (0.25–3 kg). It approximates contact with vertex–triangle pairs frozen for one substep, not Vulkan's full edge–edge handling. It penalizes free-flight center drift and replays cloth and single-solid scenes every third update. The export includes FP32 and FP16 weights, a manifest and `benchmark_impact_residuals.json` (mean remaining gradient norm divided by initial norm across eight seeded problems per scene; lower is better). Use `--evaluate-only` to rerun this comparison on an existing export. GPU reductions can vary between runs.

##### v4 training experiment

This is a data and training change, not a new inference format. The [v4 trainer](../../train/train_tiny_nedo_v4.py) starts from stock v3 FP32 and adapts the two heads. The width, graph network, scene-wide scale controller and 26,768-byte FP16 layout are unchanged. No INT8 or quantization-aware training is involved.

**Experimental only.** In the [RTX 4090 holdout](../../weights/benchmark_v4_report.json) at six iterations, unguarded shots exceeded 4 m/s late in 3 of 16 case/backend runs with v4 versus 7 with v3. The worst v4 case still reached 8.25 m/s. With the guard on, corrections dropped from 306 to 213 of 4,320 substeps, but mean end speed increased from 0.045 to 0.069 m/s. The six-iteration FP32 solid residual also rose from 0.088 to 0.098. Both NVIDIA and RADV passed the native scene suite, but these tradeoffs rule out replacing stock v3. Keep the guard and six iterations. To try the candidate:

```bash
./build/demo_vulkan --scene playground --max-fps 60 --weights ../../weights/tiny_nedo_v4_w32.f16.bin
```

Run from `native/vulkan` after `make all`. The intermediate replay takes about 1.6 GiB and stays under `build/`. Use a machine with enough GPU memory for PyTorch, the replay and the live simulation batches.

```bash
./build/test_parity_vulkan ../../weights/tiny_nedo_v3_w32.f16.bin build 0 --capture-impacts build/v4-replay.bin
python3 ../../train/train_tiny_nedo_v4.py --replay build/v4-replay.bin --out build/v4
cp ../../weights/ppo_fold_policy.json ../../weights/tiny_nedo_v3_smoke_joint_w32.f16.bin build/v4/
./build/test_parity_vulkan build/v4/tiny_nedo_v4_w32.f16.bin build 0
python3 ../../train/benchmark_v4.py --out build/v4 --modes 0 3
```

Use `--modes 0` on devices without CoopMat2. The companion files are needed by the full trajectory suite, not by the trainer. The candidate never overwrites the v3 files.

The 48 Vulkan runs cover grids, four-layer piles, ground-only shots, all four terrain profiles, up to three launches, varied mass, stiffness and speed, and mixed cloth/solid trampoline scenes. Each impact run continues for 270 substeps (1.5 seconds) after the last launch. The capture stores the active graph, gradient, previous gradient/update, log scales, candidate and committed position/mass at one sampled iteration per substep. It replays **optimizer inputs**, not a restartable physics simulation. Native contacts include edge-edge and terrain interactions.

The 12,168 updates alternate between shuffled native examples (two passes over 15,948 states), fresh short impact simulations and anchored cloth/single-solid replay. The run used PyTorch 2.9.1+cu128, seed 4319 and initial scale/direction learning rates of 3e-5 and 7.5e-6. On six-iteration unguarded captures the loss targets per-body momentum balance with frozen external forces, not the potentially unstable final position. On ten-iteration captures it targets the remaining projected displacement, including the playground guard where enabled. Neither is a ground-truth physics solution.

The [comparison script](../../train/benchmark_v4.py) runs `--impact-holdout` with eight separate launch configurations, including repeated shots, and writes paired rows and `benchmark_v4_report.json` to the candidate directory. The sample window starts at the last launch. `rebound_mps` measures peak upward speed between frames 15 and 40; `any_late_mps` includes earlier shots, while correction counts, acceleration and end speed track the last shot. A late speed above 4 m/s flags a case for inspection, not proof of energy injection.

##### Per-body control

`TINYNEDO_VK_PLAYGROUND_SCALE` affects only the Jelly Playground. `body-rms` (default) normalizes gradients and stores controller history independently for each 64-vertex solid. Launching or recycling a shot resets only its own local scale. `body` separates the learned step sizes but shares the gradient RMS. `scene` shares both across the active scene. `body-rms-stop` adds a small-residual check (see below). All modes use the same weights and collision solver. For reproducibility, `--capture-impacts` and `--nedo-scenes` select `scene`, while `--capture-local` selects `body-rms` for playground cases.

```bash
env TINYNEDO_VK_PLAYGROUND_SCALE=body-rms ./build/demo_vulkan --scene playground --max-fps 60 --weights ../../weights/tiny_nedo_v4_w32.f16.bin
python3 ../../train/benchmark_v4.py --compare-scales --out build/scale-experiment --modes 0 3
```

In the isolation test, multiplying all other solids' gradients by 32 changed a fixed solid's proposed update by about 99% in relative L2 norm with both `scene` and `body`, but not at all with `body-rms`. This tests neural coupling, not contact forces or the integration guard.

[RTX 4090 results](../../weights/benchmark_scale_report.json) at six iterations, eight configurations each on Repo GLSL and CoopMat2. These reuse the v4 comparison cases, not a new blind set. The last two columns measure the **last shot with the guard enabled**.

| Weights / scale | Unguarded runs with any late shot >4 m/s (of 16) | Peak unguarded speed (m/s, late) | Corrections (of 4,320) | Mean end speed (m/s) |
|---|---:|---:|---:|---:|
| v3 / scene | 7 | 8.40 | 306 | 0.045 |
| v3 / body | 12 | 8.35 | 2,864 | 0.037 |
| v3 / body-rms | 0 | 2.51 | 572 | 0.253 |
| v4 / scene | 3 | 8.25 | 213 | 0.069 |
| v4 / body | 7 | 8.36 | 2,142 | 0.060 |
| v4 / body-rms | 0 | 1.29 | 587 | 0.334 |

Local scale alone made unguarded instability worse. Fully local control improved unguarded motion at six iterations, but not consistently at four. With the guard, it required more corrections and settled more slowly on this set; one v4 downhill double launch reached 4.94 m/s late on CoopMat2. The default prioritizes preventing runaway with stock v3. Neither checkpoint was trained with local normalization.

##### v5: training with local normalization

The v5 candidate uses `body-rms` during training as well as inference. It starts from the **same stock v3** weights as v4, not from v4. The same 48 launch recipes, seed, 12,168 updates, two trainable heads and legacy replay are used. `--capture-local` records one committed XYZ log scale per active solid before the sampled iteration (`TNREPL05`). The PyTorch model computes gradient RMS, history normalization, pooling and step sizes per solid while contacts still couple solids. Trampoline and legacy replay keep their scene controller. V4 and v5 replays are not interchangeable.

From `native/vulkan` after `make all`:

```bash
./build/test_parity_vulkan ../../weights/tiny_nedo_v3_w32.f16.bin build 0 --capture-local build/v5-replay.bin
python3 ../../train/train_tiny_nedo_v4.py --local --replay build/v5-replay.bin --out build/v5
cp ../../weights/ppo_fold_policy.json ../../weights/tiny_nedo_v3_smoke_joint_w32.f16.bin build/v5/
env TINYNEDO_VK_PLAYGROUND_SCALE=body-rms ./build/test_parity_vulkan build/v5/tiny_nedo_v5_w32.f16.bin build 0
python3 ../../train/benchmark_v4.py --local --out build/v5 --modes 0 3
```

The [v5 report](../../weights/benchmark_v5_report.json) uses **eight new configurations** (`--local-holdout`) on the RTX 4090. Each row below combines Repo GLSL and CoopMat2 at six iterations. The previous eight cases are reported separately under `previous_holdout_v5`.

| Weights / scale | Unguarded runs with any late shot >4 m/s (of 16) | Guard corrections (of 4,320) | Guarded mean end speed (m/s) | Guarded max grid drift (m) |
|---|---:|---:|---:|---:|
| v3 / scene | 7 | 658 | 0.173 | 0.115 |
| v3 / body-rms | 0 | 494 | 0.116 | 0.147 |
| v4 / body-rms | 0 | 433 | 0.298 | 0.192 |
| v5 / body-rms | 0 | 462 | 0.257 | 0.120 |

Compared with v4 under the same controller, v5 reduced guarded end speed and worst grid drift on the new cases, but required more corrections. Stock v3 with local normalization alone matched v5 on the 4 m/s threshold and settled faster. On the previous eight cases, v5 also had no unguarded runs above 4 m/s at six iterations, but one reached 6.40 m/s at four iterations.

The six-iteration FP32 residuals were slightly lower than v3 on all four cloth cases, but rose from 0.107 to 0.110 on the 7x7x7 solid. **V5 is experimental; defaults are unchanged.** To try the exported checkpoint:

```bash
env TINYNEDO_VK_PLAYGROUND_SCALE=body-rms ./build/demo_vulkan --scene playground --max-fps 60 --weights ../../weights/tiny_nedo_v5_w32.f16.bin
```

##### Three-second settling and free-flight corrections

With stock v3 and `body-rms`, a freely falling 0.25 kg sphere can already be close to the correct position **before** the first neural iteration. Normalizing that tiny residual still drives the learned step size up. At substep 40 on RTX 4090 CoopMat2 the input RMS was 0.000147 N, yet the learned X scale had grown from 0.0001 to 0.736 m. The guard removed 48.65 mm RMS from the proposed displacement. This was not 48.65 mm of actual travel.

The experimental `body-rms-stop` mode holds the learned scale and applies zero neural displacement for a solid when its per-component force RMS is at most 0.001 N. It still runs the predictor, checks forces again each iteration and keeps the integration guard. In the same free-flight probe the scale stayed at 0.0001 m and the correction was zero.

```bash
python3 ../../train/benchmark_v4.py --settling --out build/settling --modes 0 3
env TINYNEDO_VK_PLAYGROUND_SCALE=body-rms-stop ./build/demo_vulkan --scene playground --max-fps 60
```

The [settling report](../../weights/benchmark_settling_report.json) combines both earlier eight-case sets at six iterations. Each row below covers 32 runs (16 launches on each of Repo GLSL and CoopMat2). The script compiles a temporary energy-only shader without the free-flight center-of-mass correction. It does not replace the demo shader. Use `--modes 0` on systems without CoopMat2.

| v3 controller / guard | Corrections through 1.5 s | Mean speed at 1.5 s (m/s) | Mean speed at 3 s (m/s) | Peak late speed (m/s) |
|---|---:|---:|---:|---:|
| scene / full | 964 | 0.109 | 0.024 | 3.46 |
| body-rms / off | - | 0.395 | 0.277 | 2.51 |
| body-rms / energy only | 69 | 0.214 | 0.163 | 1.87 |
| body-rms / full | 1,066 | 0.185 | 0.051 | 2.07 |
| body-rms-stop / off | - | 0.403 | 0.312 | 4.57 |
| body-rms-stop / full | 111 | 0.273 | 0.089 | 1.97 |

Speeds at each endpoint average the last shot's final ten frames. Peak late speed includes **all** shots after frame 40 through frame 180. Correction counts use the 0.1 mm threshold above (8,640 substeps per row through 1.5 s). `early_corr`, `late_corr` and `tail_corr` count frames 1–15, 41–90 and 91–180 respectively. Raw rows also record the last shot's path length and net height loss during frames 91–180. `left_terrain` flags any shot center outside the filtered terrain's horizontal bounds.

**Keep the full guard.** With `body-rms` it reduced three-second speed relative to both alternatives. Of its 1,066 corrections, 790 occurred in the first 15 frames; `body-rms-stop` eliminated those, but did not improve overall settling. Its guarded three-second mean was lower on flat ground (0.0014 vs 0.0170 m/s) and higher downhill (0.404 vs 0.203 m/s). A moving sphere losing height on a slope is not necessarily unstable. The 4.57 m/s unguarded run also left the terrain. These are diagnostics, not a reason to change the defaults.

##### Jelly Playground in the official NeDO solver

`--nedo-scenes` exports four flat-ground launches after 0.5 s of settling. [compare_nedo.py](compare_nedo.py) replays them headlessly for 1.5 s in [upstream NeDO](https://github.com/zhojyu/nedo/tree/7fdfb8c074c44d8257089f992e37cb431ed58933), including its CUDA contact detection, DAT, tetrahedral forces, learned updates and integration. This is a trajectory comparison, not a replay of recorded gradients. The native integration guard is **off** for these diagnostics only.

From `native/vulkan`, with a CUDA GPU, the upstream Python dependencies and the normal Vulkan build prerequisites:

```bash
make -j2 build/test_parity_vulkan
mkdir -p build/nedo-replay
git clone https://github.com/zhojyu/nedo.git build/nedo-official
git -C build/nedo-official switch --detach 7fdfb8c074c44d8257089f992e37cb431ed58933
env TINYNEDO_VK_PLAYGROUND_SCALE=scene ./build/test_parity_vulkan ../../weights/tiny_nedo_v3_w32.f16.bin build 0 --nedo-scenes build/nedo-replay
env PYTHONPATH=build/nedo-official python3 compare_nedo.py build/nedo-replay build/nedo-official/checkpoints/2026-12-05.pt --trials 3
```

The main comparison changes the optimizer **inside the same NeDO solver** at 180 Hz and six iterations. Each run starts with fresh optimizer history and the same settled positions, velocities, vertex masses, tet connectivity, rest matrices and shell/core stiffness. NeDO's `TetEnergy` is applied separately to grid and projectile tets to retain both Poisson ratios. `v3-local` uses the same FP32 weights as `v3-fp32`, but computes gradient RMS and learned XYZ step sizes per 64-vertex solid instead of across the scene. Contacts still couple the solids.

Peak projectile center-of-mass speed (m/s) after 2/3 s through 1.5 s, RTX 4090. CUDA columns are medians of three trials; Vulkan is a single Repo GLSL run with fresh history. GPU reductions can change the trajectories substantially.

| Grid / shot | Vulkan v3 | NeDO | NeDO + v3 FP32 | NeDO + v3 FP32 local |
|---|---:|---:|---:|---:|
| 7x7 / 0.25 kg | 8.37 | 1.32 | 19.28 | 1.61 |
| 7x7 / 1 kg | 8.35 | 1.47 | 2.65 | 1.45 |
| 9x9 / 0.25 kg | 8.38 | 1.21 | 56.71 | 0.88 |
| 10x10 / 0.25 kg | 8.35 | 1.17 | 30.06 | 1.31 |

All nine light-shot trials with scene-wide v3 exceeded 4 m/s. None of the 12 official or 12 local-v3 trials did. In the first 9x9 v3 trial, the projectile stayed at least 0.83 m above the highest grid vertex from 2/3 s onward, yet its **upward** speed grew from 5.84 to 37.98 m/s. This cannot be a contact rebound. At 300 Hz and 15 iterations, scene-wide v3 still ran away on both larger grids. FP16 and Vulkan are not required for this failure. The local result implicates shared normalization and step control together; it does not isolate either one, prove stability for other scenes, or justify removing the guard.

The per-case CSVs include `warm` (Vulkan retains settling history), `native` (Vulkan restart), and the CUDA comparisons. `--trials` repeats only the three main CUDA variants; first-trial `.npz` files contain positions and learned scales at each substep. `free_steps` counts late steps with the projectile more than 2 cm above both the grid and floor at both endpoints. `excess_up_mps2` measures peak vertical acceleration above the damped gravity prediction on those steps, blank if none qualify.

The matched runs use gravity prediction, damping 0.26/s, friction 0.65, 9 mm contact radius and 110 mm DAT query radius. The ground and vertex-triangle force coefficients are converted using `k_nedo = 3 * radius * k_vulkan`. Cross-engine contacts are not identical: Vulkan projects against an analytic floor and halves the edge-edge coefficient; NeDO uses a static box and its own contact filters and truncation. `example` and `v3-example` instead use the upstream squishy-ball time budget, adaptive prediction, zero damping, 2 mm contact radius and 5 mm query radius, retaining playground masses, elasticity and friction. These are separate sensitivity checks, not model-only comparisons.

### Standalone benchmark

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
solver destruction, rather than a live mapped buffer. The synchronous step and
profiling APIs still wait once per complete step. The demo uses asynchronous
submission so CPU UI/command recording can overlap simulation.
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

Both non-matrix paths process four independent output channels at a time,
without changing the order of each FP32 dot product. Both matrix updates
use two lanes per vertex to gather 8 (SIMD16) or 16 (SIMD32) CSR rows
concurrently. They read weights directly, and SIMD16 applies biases and
activations in registers. Rebuild shaders and binaries together when updating.

### Asynchronous submission and CUDA-inspired experiments

`tinynedo_vulkan_step_async` submits the same cached, complete solver step and
returns without waiting for completion. `tinynedo_vulkan_wait_step` waits and
retrieves its GPU time later. One submission may be in flight per solver;
subsequent steps, mutations and readbacks wait before reusing its resources.
Callers must serialize access to a shared queue and protect externally consumed
solver buffers. The demo retains its previous-frame fence, submits compute and
rendering on the same queue, and uses a compute-write-to-shader-read barrier.
It collects simulation timestamps on the following frame, not immediately after
submission. Hair ribbon generation still has a separate synchronous submission.
This overlaps CPU work with physics, not dependent solver iterations with each
other. `--sync-step` restores blocking simulation for comparisons.

Set these overrides before solver creation:

| Environment variable | Values | Purpose |
| --- | --- | --- |
| `TINYNEDO_VK_DAT_INIT` | `separate` (default), `fused` | Initialize truncation fractions in predictor/neural-finish producers instead of separate dispatches. Full VT/EE truncation and acceptance remain intact. |
| `TINYNEDO_VK_UPDATE_VERTS` | `32`, `64` | Override the number of vertices per cooperative-matrix update workgroup. |

With no override, SIMD16 CoopMat defaults to **64 vertices** when the device
meets the workgroup, subgroup and shared-memory limits. Otherwise the default
is **32**, including SIMD32 CoopMat and CoopMat2. Forcing 64 on an unsupported
matrix device fails explicitly. Auto selects the backend, not the workgroup size.

| Vertices per update workgroup | Threads | SIMD16 shared memory | SIMD32 shared memory |
| ---: | ---: | ---: | ---: |
| 32 | 64 | 8 KiB | 12 KiB |
| 64 | 128 | 16 KiB | 24 KiB |

`bench_vulkan` (per grid), `bench_scenes_vulkan` and `demo_vulkan` report
the solver's resolved matrix setting as `update_vertices` in JSON. Repo GLSL
and Scalar FP16 do not use this setting.

`bench_scenes_vulkan` benchmarks preset solver workloads without rendering or
CPU animation, using fixed colliders and pins. Each sample resets the complete
simulation, advances `--warmup` frames, then averages `--frames` complete steps.
The reported result is the median across those sample averages; JSON also
contains the individual GPU sample averages. `--snapshot` writes final
`N * vec4` FP32 positions for each sample. Fixed-point integer scatter makes
gradient sums independent of contact ordering. Compare bytes on the same
device, driver and backend, not across different precision or reduction paths.

```powershell
.\build.ps1 all -Jobs 2
$sceneBench = '.\build\windows\bin\Release\bench_scenes_vulkan.exe'
& $sceneBench --scene sphere3 --mode 2 --json sphere-default.json
& $sceneBench --scene sphere3 --mode 2 --warmup 220 --json sphere-settled.json

$env:TINYNEDO_VK_DAT_INIT = 'fused'
& $sceneBench --scene sphere3 --mode 2 --json sphere-fused.json
Remove-Item Env:TINYNEDO_VK_DAT_INIT

$env:TINYNEDO_VK_UPDATE_VERTS = '64'
& $sceneBench --scene stress --mode 2 --json stress-wide.json
Remove-Item Env:TINYNEDO_VK_UPDATE_VERTS

$demo = '.\build\windows\bin\Release\demo_vulkan.exe'
& $demo --scene sphere3 --backend coopmat --smoke-frames 72 --max-fps 60 --benchmark-json async.json
& $demo --scene sphere3 --backend coopmat --smoke-frames 72 --max-fps 60 --benchmark-json sync.json --sync-step
```

For Linux use `./build/bench_scenes_vulkan` with the same options and normal shell
environment-variable syntax. `--async` on the headless benchmark measures enqueue
cost but immediately waits afterward; it is not an end-to-end rendering speedup
test. The demo benchmark waits for each rendered frame to finish, excludes its
first 12 frames, and reports median completed-frame latency, simulation GPU time
and step-call CPU time. The optional FPS cap is excluded from that latency.
It does not measure uncapped steady-state FPS. Repeat comparisons in alternating
order, run serially, and disable validation layers for timings.

## Measured Performance

### CUDA-inspired scheduling experiments (Intel Arc 140V, Windows)

These measurements predate the SIMD16 update changes and used CoopMat,
mapped UMA storage, separate DAT initialization and 32-vertex workgroups.
Four alternating sync/async runs per scene plus a final sphere confirmation
(five sphere runs per mode), each 72 frames with the first 12 excluded and a
60 FPS thermal cap. Values below are medians of the per-run median
completed-frame latencies, not an uncapped FPS claim:

| Rendered workload | Synchronous | Asynchronous | Latency reduction |
| --- | ---: | ---: | ---: |
| `sphere3` | 7.82 ms | 7.54 ms | 3.7% |
| `cape` | 7.72 ms | 6.72 ms | 12.9% |
| `trampoline` | 7.66 ms | 7.26 ms | 5.2% |

Median step-call CPU time fell from approximately 5.9-6.4 ms to 0.13-0.15 ms.
GPU simulation time did not consistently decrease; the gain is CPU/GPU overlap.
Individual runs varied with GPU clocks, scheduling and contact trajectories.

The shader experiments were mixed. Across two runs of the fixed-preset
benchmark (12 warmup frames, three samples of 12 measured steps), DAT fusion
changed early-scene GPU time by approximately -0.3% for sphere, +2.4% for Cape,
-0.9% for Trampoline and +0.2% for Hair/Rods (negative is faster). The 64-vertex
variant versus fused 32-vertex workgroups ranged from about 1.4% faster to 1.9%
slower. A settled-sphere run favored fusion, but that did not generalize across
workloads. DAT fusion remains opt-in.
SIMD32/CoopMat2 shaders compile and pass SPIR-V validation, but their performance
was not measured on this SIMD16 Intel host.

### RTX 4090 and integrated Radeon, fixed-point scatter

`bench_vulkan` full-step GPU time in ms, before → after tiled updates and
contact-search optimizations. The baseline is `008b7d2` on NVIDIA and
`8644bee` on Radeon (same shaders, obsolete float-atomic requirement removed).
The optimized build (`d690e02`) uses the full measured contact extent, even
where the baseline capped it.

The synthetic grid uses two levels, two substeps and eight iterations per
substep. Each run takes the median of 15 samples per backend after three
warmups, rotating backend order. The baseline is one run; optimized times
average two run medians with the comparison order reversed. These are
simulation times, not rendered frame times.

| GPU / grid | Repo GLSL | Scalar FP16 | CoopMat | CoopMat2 |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 / 64×64 | 2.16 → 1.53 | 1.96 → 1.55 | 1.52 → 1.19 | 1.51 → 1.19 |
| RTX 4090 / 128×128 | 3.48 → 2.52 | 3.35 → 2.51 | 2.54 → 1.88 | 2.52 → 1.89 |
| RTX 4090 / 181×181 | 5.59 → 3.91 | 5.42 → 3.98 | 4.39 → 2.85 | 4.37 → 2.84 |
| RTX 4090 / 256×256 | 10.40 → 7.21 | 10.08 → 7.32 | 8.42 → 5.37 | 8.35 → 5.31 |
| Ryzen 9 7950X iGPU / 64×64 | 48.53 → 10.35 | 37.05 → 10.98 | — | — |
| Ryzen 9 7950X iGPU / 128×128 | 198.61 → 41.59 | 142.37 → 45.01 | — | — |
| Ryzen 9 7950X iGPU / 181×181 | 413.13 → 88.48 | 298.42 → 97.51 | — | — |
| Ryzen 9 7950X iGPU / 256×256 | 877.59 → 200.26 | 646.95 → 221.02 | — | — |

NVIDIA 580.159.03 used staged device-local storage; RADV RAPHAEL_MENDOCINO
(Mesa 25.2.8) used mapped UMA. At 256×256, `--profile` showed the RTX 4090
CoopMat2 update falling from 1.91 to 0.84 ms and broadphase from 3.62 to
1.65 ms. On Radeon scalar FP16, the update fell from 428.55 to 82.87 ms
and broadphase from 141.01 to 62.93 ms. All six
conformance scenes matched the corresponding pre-optimization result bytes
on each tested backend. Auto still measures the local GPU; the fastest
matrix tile is not universal.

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
- **HUD Panel**: Scene picker, backend selection, scene-specific settings, VSync, pause, step and reset. Press **`H`** to hide or show it.
- **Left-Drag / Scroll**: Orbit / Zoom · **`Shift` + Left-Drag**: Soft Pinch-Pull cloth
- **`B`**: Cycle **Auto** / **Repo GLSL** / **Scalar FP16** / **CoopMat** / **CoopMat2**, skipping unavailable paths. The HUD badge and window title show the active backend.
- **`Space` / `R` / `Esc`**: Pause / Reset / Quit
