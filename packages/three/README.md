# `@tinynedo/three`

Drop-in 60 FPS WebGPU neural cloth & soft-body physics for **Three.js `WebGPURenderer`** (`three >= 0.170`).

## Usage

```js
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import { TinyNedoThreeCloth } from "@tinynedo/three";

await renderer.init();

const mat = new THREE.MeshPhysicalNodeMaterial({ color: 0xb91c1c, side: THREE.DoubleSide });
const cloth = await TinyNedoThreeCloth.fromBufferGeometry(renderer, THREE, TSL, geometry, {
  baseUrl: "https://wrong-nebula.github.io/tinyNeDO",
  pinMask: (x, y) => y > 1.38,
  material: mat,
});

cloth.attachVerticesToObject(shoulderPinIndices, characterTorsoBone, THREE);
cloth.setWind(1.2, 0.1, -4.5, 0.25, 0.12);
cloth.setAnisotropy(3.0, 1.0);

// In animation loop (zero CPU-GPU readbacks):
cloth.setCapsules(limbCapsules);
cloth.step(renderer, 1 / 60, THREE);
renderer.render(scene, camera);
```

See the live zero-build demo in [examples/three/index.html](../../examples/three/index.html).
