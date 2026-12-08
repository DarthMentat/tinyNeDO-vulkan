/**
 * Types for the tinynedo-three package. The solver types come from ../../../engine.d.ts;
 * build.mjs puts both into dist/index.d.ts.
 */
import type * as THREE from "three/webgpu";
import type { TinyNedoCapsule, TinyNedoMeshData, TinyNedoStepOptions, TinyNedoWebGPUSolver } from "../../../engine.js";

export type CapsuleCollider = TinyNedoCapsule;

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
  stepOptions: TinyNedoStepOptions;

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
  step(
    renderer: THREE.WebGPURenderer,
    dt?: number,
    threeNs?: typeof THREE | null,
    overrideOpts?: Partial<TinyNedoStepOptions>
  ): void;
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

export type { TinyNedoCapsule, TinyNedoMeshData, TinyNedoStepOptions } from "../../../engine.js";
export { TinyNedoWebGPUSolver } from "../../../engine.js";
