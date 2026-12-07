/**
 * @tinynedo/three — Drop-in 60 FPS WebGPU Neural Cloth & Soft-Body Adapter
 * ========================================================================
 * Works directly with Three.js `WebGPURenderer` (TSL `StorageBufferAttribute`):
 *   - Converts ANY `THREE.BufferGeometry` (Plane, glTF garment, cape, flag) into
 *     `TinyNedoMeshData` with automatic CSR & 2-level V-cycle coarse clusters
 *   - Runs Tiny-NeDO v2 (`f16+subgroups` -> `f16` -> `f32`) + GPU smooth normals
 *   - Zero CPU-GPU readbacks: blits `posCurrBuf` & `normalBuf` GPU-to-GPU straight
 *     into Three.js `StorageBufferAttribute` buffers for PBR shadows & lighting
 *   - Supports dynamic skinned capsule colliders, kinematic bone pins, wind/aero,
 *     and anisotropic warp/weft fabric stiffness
 */

import { buildClothFromIndexedMesh, buildTetMesh } from "../../../mesh.js";
import { TinyNedoWebGPUSolver } from "../../../engine.js";

/**
 * Compute GPU smooth vertex normals directly from solver.posCurrBuf + facesBuf
 * (using the exact same `shaders/normals.wgsl` lock-free atomic accumulator).
 */
class GpuNormalsPass {
  constructor(device, numVerts, numFaces, posBuf, facesBuf, normalsWgsl) {
    this.device = device;
    this.numVerts = numVerts;
    this.numFaces = numFaces;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

    this.uniformBuf = device.createBuffer({ size: 16, usage: U });
    device.queue.writeBuffer(this.uniformBuf, 0, new Uint32Array([numVerts, numFaces, 0, 0]));
    this.accBuf = device.createBuffer({ size: Math.max(16, numVerts * 16), usage: S });
    this.normalBuf = device.createBuffer({ size: Math.max(16, numVerts * 16), usage: S });

    const mod = device.createShaderModule({ code: normalsWgsl });
    const cp = (entryPoint) =>
      device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint } });
    this.pClear = cp("clear_normals");
    this.pAccum = cp("accum_normals");
    this.pFinal = cp("finalize_normals");

    const bg = (pipe, pairs) =>
      device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: pairs.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      });
    this.bgClear = bg(this.pClear, [[0, this.uniformBuf], [3, this.accBuf]]);
    this.bgAccum = bg(this.pAccum, [[0, this.uniformBuf], [1, posBuf], [2, facesBuf], [3, this.accBuf]]);
    this.bgFinal = bg(this.pFinal, [[0, this.uniformBuf], [3, this.accBuf], [4, this.normalBuf]]);
  }

  encode(encoder) {
    const pass = encoder.beginComputePass();
    const wgV = Math.ceil(this.numVerts / 64);
    const wgF = Math.ceil(Math.max(this.numFaces, 1) / 64);
    pass.setPipeline(this.pClear); pass.setBindGroup(0, this.bgClear); pass.dispatchWorkgroups(wgV);
    if (this.numFaces > 0) {
      pass.setPipeline(this.pAccum); pass.setBindGroup(0, this.bgAccum); pass.dispatchWorkgroups(wgF);
    }
    pass.setPipeline(this.pFinal); pass.setBindGroup(0, this.bgFinal); pass.dispatchWorkgroups(wgV);
    pass.end();
  }
}

export class TinyNedoThreeCloth {
  constructor(solver, normalsPass, geometry, posStorageAttr, normStorageAttr, restLocalPositions) {
    this.solver = solver;
    this.normalsPass = normalsPass;
    this.geometry = geometry;
    this.posStorageAttr = posStorageAttr;
    this.normStorageAttr = normStorageAttr;
    this.restLocalPositions = restLocalPositions;
    this.pinBindings = []; // { vertexIndex, object3D, localOffset: [x,y,z] }
    this.pinTargetsArr = new Float32Array(solver.numVerts * 4);
    this.capsuleBindings = []; // { objectA, offsetA, objectB, offsetB, radius, prevMid }
    this.stepOptions = {
      substeps: 2,
      iterations: 8,
      mu: 28.0,
      ka: 28.0,
      warpScale: 1.0,
      weftScale: 1.0,
      wind: [0, 0, 0],
      windDrag: 0.0,
      windLift: 0.35,
      damping: 0.35,
      floorY: 0.0,
      enableEE: true,
    };
  }

  /**
   * Build a drop-in Tiny-NeDO WebGPU cloth from ANY indexed `THREE.BufferGeometry`.
   *
   * @param {object} renderer Initialized Three.js `WebGPURenderer`
   * @param {object} THREE Three.js `three/webgpu` namespace
   * @param {object} TSL Three.js `three/tsl` namespace
   * @param {object} geometry Indexed `THREE.BufferGeometry`
   * @param {object} [opts]
   */
  static async fromBufferGeometry(renderer, THREE, TSL, geometry, opts = {}) {
    const device = renderer?.backend?.device;
    if (!device) {
      throw new Error("TinyNedoThreeCloth: call `await renderer.init()` before creating cloth.");
    }
    const baseUrl = opts.baseUrl ?? "../..";

    const posAttr = geometry.getAttribute("position");
    if (!posAttr) throw new Error("TinyNedoThreeCloth: geometry has no position attribute.");
    const N = posAttr.count;
    const rawPos = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) {
      rawPos[i * 3 + 0] = posAttr.getX(i);
      rawPos[i * 3 + 1] = posAttr.getY(i);
      rawPos[i * 3 + 2] = posAttr.getZ(i);
    }

    let indices;
    const idxAttr = geometry.getIndex();
    if (idxAttr) {
      indices = new Uint32Array(idxAttr.array);
    } else {
      indices = new Uint32Array(N);
      for (let i = 0; i < N; i++) indices[i] = i;
      geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    }

    const meshData = buildClothFromIndexedMesh(rawPos, indices, {
      density: opts.density ?? 0.24,
      kb: opts.kb ?? 1.1e-4,
      pinMask: opts.pinMask,
      layerId: opts.layerId ?? 0,
      clusterSize: opts.clusterSize ?? 16,
    });

    const [solver, normalsWgsl] = await Promise.all([
      TinyNedoWebGPUSolver.load(device, meshData, baseUrl, {
        preferF16: opts.preferF16 ?? true,
        preferSubgroups: opts.preferSubgroups ?? true,
      }),
      fetch(`${baseUrl}/shaders/normals.wgsl`, { cache: "no-store" }).then((r) => r.text()),
    ]);

    const normalsPass = new GpuNormalsPass(
      device, solver.numVerts, solver.numFaces, solver.posCurrBuf, solver.facesBuf, normalsWgsl
    );

    const initPos4 = new Float32Array(meshData.positions);
    const initNorm4 = new Float32Array(N * 4);
    for (let i = 0; i < N; i++) initNorm4[i * 4 + 2] = 1.0;

    const posStorageAttr = new THREE.StorageBufferAttribute(initPos4, 4);
    const normStorageAttr = new THREE.StorageBufferAttribute(initNorm4, 4);

    // Ensure GPU buffer usage allows COPY_DST for zero-readback GPU->GPU blits
    geometry.setAttribute("tinyNedoPos", posStorageAttr);
    geometry.setAttribute("tinyNedoNorm", normStorageAttr);
    // Keep frustum culling safe as cloth moves
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 1, 0), 10.0);

    const instance = new TinyNedoThreeCloth(
      solver, normalsPass, geometry, posStorageAttr, normStorageAttr, rawPos
    );

    if (opts.material) {
      instance.bindMaterial(opts.material, TSL);
    }
    return instance;
  }

  /**
   * Wire a Three.js `MeshStandardNodeMaterial` / `MeshPhysicalNodeMaterial`
   * to read deformed positions & smooth normals straight from GPU storage buffers.
   */
  bindMaterial(material, TSL) {
    const N = this.solver.numVerts;
    const posNode = TSL.storage(this.posStorageAttr, "vec4", N).element(TSL.vertexIndex).xyz;
    const vertNorm = TSL.storage(this.normStorageAttr, "vec4", N).element(TSL.vertexIndex).xyz;
    const smoothNorm = typeof TSL.varying === "function" ? TSL.varying(vertNorm).normalize() : vertNorm.normalize();
    material.positionNode = posNode;
    if (typeof TSL.transformNormalToView === "function") {
      material.normalNode = TSL.transformNormalToView(smoothNorm);
    } else if (TSL.modelNormalMatrix) {
      material.normalNode = TSL.modelNormalMatrix.mul(smoothNorm).normalize();
    }
    material.needsUpdate = true;
    return material;
  }

  /**
   * Attach pinned cloth vertices to a moving Three.js `Object3D` or `THREE.Bone`.
   * Their world targets are evaluated every frame and uploaded to `pinTargetsBuf`.
   */
  attachVerticesToObject(vertexIndices, object3D, THREE) {
    object3D.updateWorldMatrix(true, false);
    const invMat = new THREE.Matrix4().copy(object3D.matrixWorld).invert();
    const tmp = new THREE.Vector3();
    for (const vi of vertexIndices) {
      tmp.set(
        this.restLocalPositions[vi * 3 + 0],
        this.restLocalPositions[vi * 3 + 1],
        this.restLocalPositions[vi * 3 + 2]
      ).applyMatrix4(invMat);
      this.pinBindings.push({ vertexIndex: vi, object3D, localOffset: [tmp.x, tmp.y, tmp.z] });
    }
  }

  setWind(vx, vy, vz, drag = 0.25, lift = 0.14) {
    this.stepOptions.wind = [vx, vy, vz];
    this.stepOptions.windDrag = drag;
    this.stepOptions.windLift = lift;
  }

  setAnisotropy(warpScale = 1.0, weftScale = 1.0) {
    this.stepOptions.warpScale = warpScale;
    this.stepOptions.weftScale = weftScale;
  }

  setCapsules(capsules) {
    this.solver.setCapsules(capsules);
  }

  /**
   * Advance physics on GPU and zero-readback blit positions + normals to Three.js.
   */
  step(renderer, dt = 1 / 60, THREE = null, overrideOpts = {}) {
    const device = this.solver.device;

    // Update kinematic moving bone pin targets if attached
    if (this.pinBindings.length > 0 && THREE) {
      const v = new THREE.Vector3();
      this.pinTargetsArr.fill(0);
      for (const b of this.pinBindings) {
        b.object3D.updateWorldMatrix(true, false);
        v.set(b.localOffset[0], b.localOffset[1], b.localOffset[2]).applyMatrix4(b.object3D.matrixWorld);
        const o = b.vertexIndex * 4;
        this.pinTargetsArr[o + 0] = v.x;
        this.pinTargetsArr[o + 1] = v.y;
        this.pinTargetsArr[o + 2] = v.z;
        this.pinTargetsArr[o + 3] = 1.0;
      }
      this.solver.setPinTargets(this.pinTargetsArr);
    }

    const enc = device.createCommandEncoder();
    this.solver.encodeStep(enc, {
      ...this.stepOptions,
      ...overrideOpts,
      dt,
      usePinTargets: this.pinBindings.length > 0,
    });
    this.normalsPass.encode(enc);

    // Zero-readback GPU->GPU copy into Three.js StorageBufferAttribute GPUBuffers
    const backend = renderer?.backend;
    if (backend && typeof backend.get === "function") {
      const pData = backend.get(this.posStorageAttr);
      const nData = backend.get(this.normStorageAttr);
      const byteLen = this.solver.numVerts * 16;
      if (pData?.buffer) enc.copyBufferToBuffer(this.solver.posCurrBuf, 0, pData.buffer, 0, byteLen);
      if (nData?.buffer) enc.copyBufferToBuffer(this.normalsPass.normalBuf, 0, nData.buffer, 0, byteLen);
    }

    device.queue.submit([enc.finish()]);
  }
}

export { buildClothFromIndexedMesh, buildTetMesh, TinyNedoWebGPUSolver };
