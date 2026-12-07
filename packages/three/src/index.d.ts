import type * as THREE_WEBGPU from "three/webgpu";
import type { TinyNedoCapsule, TinyNedoMeshData, TinyNedoStepOptions, TinyNedoWebGPUSolver } from "../../../engine.js";

export interface TinyNedoThreeClothOptions {
  baseUrl?: string;
  density?: number;
  kb?: number;
  layerId?: number;
  clusterSize?: number;
  preferF16?: boolean;
  preferSubgroups?: boolean;
  pinMask?: Float32Array | Uint8Array | ((x: number, y: number, z: number, index: number) => boolean);
  material?: unknown;
}

export declare class TinyNedoThreeCloth {
  readonly solver: TinyNedoWebGPUSolver;
  readonly geometry: THREE_WEBGPU.BufferGeometry;
  stepOptions: TinyNedoStepOptions;

  static fromBufferGeometry(
    renderer: THREE_WEBGPU.WebGPURenderer,
    THREE: typeof THREE_WEBGPU,
    TSL: Record<string, unknown>,
    geometry: THREE_WEBGPU.BufferGeometry,
    opts?: TinyNedoThreeClothOptions
  ): Promise<TinyNedoThreeCloth>;

  bindMaterial(material: unknown, TSL: Record<string, unknown>): unknown;
  attachVerticesToObject(vertexIndices: number[], object3D: THREE_WEBGPU.Object3D, THREE: typeof THREE_WEBGPU): void;
  setWind(vx: number, vy: number, vz: number, drag?: number, lift?: number): void;
  setAnisotropy(warpScale?: number, weftScale?: number): void;
  setCapsules(capsules: TinyNedoCapsule[]): void;
  step(
    renderer: THREE_WEBGPU.WebGPURenderer,
    dt?: number,
    THREE?: typeof THREE_WEBGPU | null,
    overrideOpts?: Partial<TinyNedoStepOptions>
  ): void;
}

export { TinyNedoMeshData, TinyNedoStepOptions, TinyNedoCapsule, TinyNedoWebGPUSolver };
