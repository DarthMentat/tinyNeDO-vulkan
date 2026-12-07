# tinyNeDO for Godot 4 (`RenderingDevice`)

Godot 4.3+ `RenderingDevice` compute addon running Tiny-NeDO v2 (`22.5 KB` `FP16` SRAM) on Vulkan, Metal (MoltenVK), and D3D12.

## Setup
1. Copy `addons/tinynedo` into `res://addons/tinynedo` and `weights/tiny_nedo_v2_w32.f16.bin` into `res://weights/`.
2. Add a `TinyNedoCloth` node (`tiny_nedo_cloth.gd`), assign `target_mesh_instance`, optional `capsule_colliders`, and `pin_bone_attachment`.
3. For all 8 V-cycle compute entry points as precompiled SPIR-V, run `shaders/slang/build_shaders.sh`.
