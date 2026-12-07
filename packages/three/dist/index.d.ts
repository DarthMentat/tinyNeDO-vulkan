import type * as THREE from "three/webgpu";

export interface CapsuleCollider {
  a: [number, number, number];
  b: [number, number, number];
  radius: number;
  vel?: [number, number, number];
}

export interface TinyNedoClothOptions {
  /** Override base URL for external weights/shaders; omit to use embedded 26.8 KB v3 assets. */
  baseUrl?: string;
  preferF16?: boolean;
  preferSubgroups?: boolean;
  density?: number;
  kb?: number;
  mu?: number;
  ka?: number;
  damping?: number;
  floorY?: number;
  iterations?: number;
  substeps?: number;
  layerId?: number;
  clusterSize?: number;
  pinTop?: boolean;
  pinCorners?: boolean;
  pinTolerance?: number;
  pinMask?: Uint8Array | Float32Array | ((x: number, y: number, z: number, index: number) => boolean);
  attachTo?: THREE.Object3D;
  wind?: [number, number, number];
  windDrag?: number;
  windLift?: number;
  anisotropy?: [number, number];
  material?: THREE.Material;
}

export interface TinyNedoColliderOptions {
  type?: "sphere" | "capsule" | "box";
  radius?: number;
  height?: number;
  halfExtents?: [number, number, number];
}

export interface TinyNedoMeshData {
  positions: Float32Array;
  restPos: Float32Array;
  restExclR2: number;
  pinned: Float32Array;
  faces: Uint32Array;
  faceDmInv: Float32Array;
  faceArea: Float32Array;
  hinges: Uint32Array;
  hingeWeight: Float32Array;
  edges: Uint32Array;
  csrRowPtr: Uint32Array;
  csrNeighbors: Uint32Array;
  clusterId: Uint32Array;
  clusterInvSize: Float32Array;
  coarseRowPtr: Uint32Array;
  coarseNeighbors: Uint32Array;
  numSupers?: number;
  superId?: Uint32Array;
  superInvSize?: Float32Array;
  superRowPtr?: Uint32Array;
  superNeighbors?: Uint32Array;
  avgEdge: number;
}

export declare const EMBEDDED_SHADERS: Record<string, string>;
export declare function decodeEmbeddedV3Weights(asFloat32?: boolean): Uint8Array | Float32Array;

export declare function buildClothFromIndexedMesh(
  rawPositions: Float32Array | number[],
  rawIndices: Uint32Array | Uint16Array | number[],
  opts?: Partial<TinyNedoClothOptions>
): TinyNedoMeshData;

export declare function buildClothGrid(
  nx: number,
  ny: number,
  width: number,
  height: number,
  opts?: { origin?: [number, number, number]; plane?: "xy" | "xz" } & Partial<TinyNedoClothOptions>
): TinyNedoMeshData;

export declare function buildTetMesh(
  rawPositions: Float32Array | number[],
  rawTets: Uint32Array | number[],
  opts?: Record<string, unknown>
): TinyNedoMeshData;

export declare class TinyNedoWebGPUSolver {
  readonly device: GPUDevice;
  readonly isV3: boolean;
  readonly hasF16: boolean;
  readonly hasSubgroups: boolean;
  readonly numVerts: number;
  readonly numFaces: number;
  readonly numClusters: number;
  readonly numSupers: number;
  readonly posCurrBuf: GPUBuffer;
  static load(
    device: GPUDevice,
    mesh: TinyNedoMeshData,
    baseUrl?: string,
    opts?: { preferF16?: boolean; preferSubgroups?: boolean }
  ): Promise<TinyNedoWebGPUSolver>;
  setCapsules(capsules: CapsuleCollider[]): void;
  setPinTargets(targets: Float32Array): void;
  encodeStep(encoder: GPUCommandEncoder, opts?: Record<string, unknown>): void;
}

export declare function createEmbeddedSolver(
  device: GPUDevice,
  meshData: TinyNedoMeshData,
  opts?: { preferF16?: boolean; preferSubgroups?: boolean }
): TinyNedoWebGPUSolver;

export declare class TinyNedoThreeCloth {
  readonly solver: TinyNedoWebGPUSolver;
  readonly geometry: THREE.BufferGeometry;
  readonly posStorageAttr: THREE.StorageBufferAttribute;
  readonly normStorageAttr: THREE.StorageBufferAttribute;
  stepOptions: Record<string, unknown>;

  static fromBufferGeometry(
    renderer: THREE.WebGPURenderer,
    threeNs: typeof THREE,
    tslNs: Record<string, unknown>,
    geometry: THREE.BufferGeometry,
    opts?: TinyNedoClothOptions
  ): Promise<TinyNedoThreeCloth>;

  bindMaterial(material: THREE.Material, tslNs: Record<string, unknown>): THREE.Material;
  attachVerticesToObject(vertexIndices: number[], object3D: THREE.Object3D, threeNs: typeof THREE): void;
  setWind(vx: number, vy: number, vz: number, drag?: number, lift?: number): void;
  setAnisotropy(warpScale?: number, weftScale?: number): void;
  setSphereCollider(
    x: number,
    y: number,
    z: number,
    radius: number,
    vx?: number,
    vy?: number,
    vz?: number,
    stiffness?: number
  ): void;
  setBoxCollider(
    pos: [number, number, number],
    halfExtents: [number, number, number],
    rotRows?: [[number, number, number], [number, number, number], [number, number, number]],
    vel?: [number, number, number]
  ): void;
  setCapsules(capsules: CapsuleCollider[]): void;
  step(renderer: THREE.WebGPURenderer, dt?: number, threeNs?: typeof THREE | null, overrideOpts?: Record<string, unknown>): void;
  dispose(): void;
}

export interface TinyNedoPhysicsInstance {
  addCloth(mesh: THREE.Mesh, opts?: TinyNedoClothOptions): Promise<TinyNedoThreeCloth>;
  addCollider(object3D: THREE.Object3D, opts?: TinyNedoColliderOptions): Record<string, unknown>;
  setWind(vx: number, vy: number, vz: number, drag?: number, lift?: number): void;
  step(dt?: number): void;
  dispose(): void;
  readonly cloths: TinyNedoThreeCloth[];
  readonly colliders: Record<string, unknown>[];
}

export declare function TinyNedoPhysics(
  renderer: THREE.WebGPURenderer,
  threeNs: typeof THREE,
  tslNs: Record<string, unknown>,
  options?: TinyNedoClothOptions
): Promise<TinyNedoPhysicsInstance>;
