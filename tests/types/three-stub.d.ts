// The parts of "three/webgpu" the packages/three typings name, so they can be checked without
// installing three. Only these names are checked, not that they match three's own types.
// The private fields keep the classes apart (empty classes would all be interchangeable).
declare module "three/webgpu" {
  export class Object3D { private stubObject3D: true }
  export class Mesh extends Object3D { private stubMesh: true }
  export class Material { private stubMaterial: true }
  export class BufferGeometry { private stubBufferGeometry: true }
  export class StorageBufferAttribute { private stubStorageBufferAttribute: true }
  export class WebGPURenderer { private stubWebGPURenderer: true }
}
