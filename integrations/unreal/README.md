# tinyNeDO for Unreal Engine 5 (`RDG` Plugin)

Unreal Engine 5.3+ plugin dispatching Tiny-NeDO v2 (`22.5 KB` `FP16` SRAM) via `FGlobalShader` and `FRDGBuilder` compute passes.

## Setup
1. Copy `integrations/unreal/` to `<YourProject>/Plugins/TinyNedo/`.
2. Enable **tinyNeDO Neural Physics** in Plugins and regenerate project files.
3. Attach `UTinyNedoComponent` to an actor with a `USkeletalMeshComponent` (`TargetSkeleton`, `PinBoneName`, `DynamicCapsules`, `WindVelocity`, `WarpScale`/`WeftScale`).
4. To regenerate all 8 HLSL/USF kernels from single-source Slang, run `shaders/slang/build_shaders.sh`.
