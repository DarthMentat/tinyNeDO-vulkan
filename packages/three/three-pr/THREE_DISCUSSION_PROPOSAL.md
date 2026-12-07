# Proposal: Add `TinyNedoPhysics` WebGPU Deformable Cloth Addon & Example (Following `RapierPhysics` / `JoltPhysics` Pattern)

> **Where to post:** `https://github.com/mrdoob/three.js/discussions` (Category: **Ideas / Feature Requests**) — wait for maintainer feedback before opening the PR.

---

## Summary

Would the Three.js team welcome a thin, **MIT-licensed** WebGPU physics addon (`examples/jsm/physics/TinyNedoPhysics.js`, ~95 lines) + example (`examples/webgpu_physics_tinynedo.html`) modeled on `RapierPhysics.js` and `JoltPhysics.js`?

It integrates [`tinynedo-three`](https://github.com/wrong-nebula/tinyNeDO/tree/main/packages/three) — a **65.8 KB packed**, zero-dependency WebGPU neural cloth & soft-body solver (**Tiny-NeDO v3**, 3-level multigrid V-cycle, **26.8 KB FP16** weights fitting inside GPU on-chip SRAM) that updates Three.js `StorageBufferAttribute` buffers directly on the GPU with zero CPU readbacks.

## Live Demos & Reference

- **Live Preview of This Exact PR Example (`webgpu_physics_tinynedo.html` via jsDelivr CDN):**
  https://wrong-nebula.github.io/tinyNeDO/packages/three/three-pr/examples/webgpu_physics_tinynedo.html
- **Live Three.js WebGPU Demo (bone-pinned cape, 7 dynamic capsules, wind & anisotropy):**
  https://wrong-nebula.github.io/tinyNeDO/examples/three/
- **Full 11-Scene WebGPU Sandbox (cloth, tearing, 2-way rigid, 64³ SDF, Cosserat hair, PPO folding):**
  https://wrong-nebula.github.io/tinyNeDO/
- **Technical Write-Up & Benchmarks:**
  https://wrong-nebula.github.io/tinyNeDO/paper.html
- **Repository (Apache-2.0):**
  https://github.com/wrong-nebula/tinyNeDO

## Why This Fits Three.js Cleanly

- **Zero core changes & zero vendored third-party code:** Like `RapierPhysics.js` (whose upstream Rust/WASM engine is also Apache-2.0), Three.js only hosts a tiny MIT wrapper (~95 LOC) that dynamically imports the immutable tagged `v0.3.0` bundle (`58.9 KB` gzipped, zero extra fetches) from `cdn.jsdelivr.net`.
- **Zero CPU–GPU readback:** Deformed vertex positions and smooth normals blit GPU-to-GPU straight into Three.js `StorageBufferAttribute` nodes (`positionNode` / `normalNode` on `MeshStandardNodeMaterial`) so Three.js PBR shadows, lighting, and tone mapping work out of the box at 60 FPS.
- **Complements existing physics addons:** `RapierPhysics`, `JoltPhysics`, and `AmmoPhysics` cover CPU/WASM rigid bodies; `TinyNedoPhysics` adds stable, high-stiffness WebGPU deformable cloth with Planar-DAT self-contact safety and arbitrary indexed `BufferGeometry` support.

## Proposed API (Matches `RapierPhysics` / `JoltPhysics`)

```js
import { TinyNedoPhysics } from 'three/addons/physics/TinyNedoPhysics.js';

const physics = await TinyNedoPhysics( renderer );
const cloth = await physics.addCloth( clothMesh, { pinTop: true, wind: [ 0, 0, - 3.2 ] } );
physics.addCollider( sphereMesh );

// inside animation loop:
physics.step( 1 / 60 );
```

## Proposed PR Scope

- `examples/jsm/physics/TinyNedoPhysics.js` (MIT, ~95 LOC, dynamic CDN import of `tinynedo-three`)
- `examples/webgpu_physics_tinynedo.html` (hanging silk cloth + sweeping metallic sphere collider + `lil-gui` wind & weave presets)
- `examples/files.json` + screenshot entry

Happy to adjust the API, example scene, or publish to npm as well if preferred!
