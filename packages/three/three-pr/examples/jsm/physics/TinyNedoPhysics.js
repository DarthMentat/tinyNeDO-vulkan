/**
 * @license MIT
 * Thin Three.js WebGPU physics addon wrapper for `tinynedo-three`
 * (Tiny-NeDO v3 — 26.8 KB FP16 3-level multigrid neural cloth & soft-body solver).
 *
 * Mirrors the external CDN dynamic-import pattern of `RapierPhysics.js` and `JoltPhysics.js`
 * so Three.js ships zero third-party engine source code or binary weights.
 */

import * as THREE from 'three/webgpu';
import * as TSL from 'three/tsl';

const TINYNEDO_PATH = 'https://cdn.jsdelivr.net/gh/wrong-nebula/tinyNeDO@v0.3.0/packages/three/dist/index.js';

let cachedModule = null;

async function loadTinyNedo( moduleUrl = TINYNEDO_PATH ) {

	if ( moduleUrl === TINYNEDO_PATH && cachedModule ) return cachedModule;

	const mod = await import( /* @vite-ignore */ moduleUrl );

	if ( moduleUrl === TINYNEDO_PATH ) cachedModule = mod;

	return mod;

}

/**
 * Initialize a Tiny-NeDO v3 WebGPU deformable physics world for Three.js `WebGPURenderer`.
 *
 * @param {THREE.WebGPURenderer} renderer - An initialized Three.js WebGPURenderer (`await renderer.init()`).
 * @param {Object} [options]
 * @param {string} [options.moduleUrl] - Optional custom CDN/local URL for `tinynedo-three`.
 * @param {boolean} [options.preferF16=true] - Use `shader-f16` on-chip SRAM kernels when supported.
 * @param {boolean} [options.preferSubgroups=true] - Use WebGPU `subgroups` reductions when supported.
 * @returns {Promise<{addCloth: Function, addCollider: Function, setWind: Function, step: Function, dispose: Function}>}
 */
async function TinyNedoPhysics( renderer, options = {} ) {

	const { TinyNedoPhysics: createWorld } = await loadTinyNedo( options.moduleUrl );

	const world = await createWorld( renderer, THREE, TSL, options );

	return {

		/**
		 * Convert a Three.js cloth Mesh (`PlaneGeometry`, glTF garment, etc.) into a
		 * zero-readback GPU-simulated cloth bound to `StorageBufferAttribute`.
		 */
		addCloth( mesh, clothOptions = {} ) {

			return world.addCloth( mesh, clothOptions );

		},

		/**
		 * Track a Three.js Sphere, Capsule, or Box Object3D as a dynamic kinematic collider.
		 */
		addCollider( object3D, colliderOptions = {} ) {

			return world.addCollider( object3D, colliderOptions );

		},

		/**
		 * Update aerodynamic wind vector and drag/lift coefficients across all cloths.
		 */
		setWind( vx, vy, vz, drag = 0.25, lift = 0.16 ) {

			world.setWind( vx, vy, vz, drag, lift );

		},

		/**
		 * Step GPU neural physics and copy deformed positions + smooth normals into Three.js buffers.
		 */
		step( dt = 1 / 60 ) {

			world.step( dt );

		},

		/**
		 * Destroy GPU storage buffers allocated by the solver.
		 */
		dispose() {

			world.dispose();

		}

	};

}

export { TinyNedoPhysics };
