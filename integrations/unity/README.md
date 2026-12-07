# tinyNeDO for Unity (UPM Package)

Zero-readback GPU neural cloth (`22.5 KB` `FP16` weights in `groupshared` SRAM) for Unity ComputeShaders (DX12, Metal, Vulkan).

## Setup
1. Add `integrations/unity` via **Package Manager → Add package from disk (`package.json`)**.
2. Copy `weights/tiny_nedo_v2_w32.f16.bin` into `Assets/` as `tiny_nedo_v2_w32.f16.bytes` (`TextAsset`).
3. Add `TinyNedoCloth` to any `MeshFilter` + `MeshRenderer` object (paint **Vertex Color Red > 0.5** to pin vertices).
4. Assign `weightsF16Bin`, `TinyNedoV2.compute`, `TinyNedoPhysics.compute`, optional `CapsuleCollider[]`, and `pinParentBone`.
5. In URP/HDRP ShaderGraph, sample `_TinyNedoPositions[vertexID].xyz` for zero-copy GPU vertex deformation.
