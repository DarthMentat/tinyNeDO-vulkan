/** Types for uniforms.js (GPU uniform layouts shared by engine.js / engine.ts and demo.js). */
export type UniformType = "u32" | "f32" | "vec4u" | "vec4f";
export interface UniformField { readonly name: string; readonly type: UniformType; readonly offset: number }
export interface UniformLayout { readonly name: string; readonly shader: string; readonly size: number; readonly fields: readonly UniformField[] }
export declare const SIM_PARAMS: UniformLayout;
export declare const DAT_PARAMS: UniformLayout;
export declare function packUniforms(layout: UniformLayout, values: Record<string, number | undefined | ArrayLike<number | undefined>>): ArrayBuffer;
