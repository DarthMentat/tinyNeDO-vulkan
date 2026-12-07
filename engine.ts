/**
 * Zero-Readback 60 FPS WebGPU Tiny-NeDO v2 Engine Orchestrator
 * ============================================================
 * - 2-Level Geometric Multigrid V-Cycle (11,272 weights: 22.5 KB f16 / 45.1 KB f32)
 * - Automatic `shader-f16` workgroup SRAM caching (with `f32` accumulation & fallback)
 * - Zero-readback GPU VT + EE self-contact & VT + EE Planar-DAT truncation
 * - Unified Cloth Membranes + Volumetric Heterogeneous Neo-Hookean Tets + Oriented ABD Box
 */

export interface TinyNedoMeshData {
  positions: Float32Array;        // [N * 4] (xyz, mass)
  restPos?: Float32Array;         // [N * 4] (rx, ry, rz, layer_id)
  restExclR2?: number;            // Squared same-layer rest-pose exclusion radius
  pinned: Float32Array;           // [N] (0 or 1)
  faces: Uint32Array;             // [F * 4] (i, j, k, 0)
  faceDmInv: Float32Array;        // [F * 4] (dm00, dm10, dm01, dm11)
  faceArea: Float32Array;         // [F] (0 for non-cloth tet surface faces)
  hinges: Uint32Array;            // [H * 4] (x0, x1, x2, x3)
  hingeWeight: Float32Array;      // [H]
  edges: Uint32Array;             // [E * 2] surface edges for EE contact
  tets?: Uint32Array;             // [T * 4] optional volumetric tetrahedra
  tetDmInv?: Float32Array;        // [T * 12] 3 vec4 rows per tet
  tetMat?: Float32Array;          // [T * 4] (vol, mu, lam, 0)
  csrRowPtr: Uint32Array;         // [N + 1] fine 1-ring + self-loops
  csrNeighbors: Uint32Array;      // [nnz]
  clusterId: Uint32Array;         // [N] coarse cluster index in [0, C)
  clusterInvSize: Float32Array;   // [C] 1 / cluster_size
  coarseRowPtr: Uint32Array;      // [C + 1] coarse cluster CSR
  coarseNeighbors: Uint32Array;   // [c_nnz]
}

export interface TinyNedoStepOptions {
  substeps?: number;
  iterations?: number;
  dt?: number;
  gravity?: number;
  damping?: number;
  mu?: number;
  ka?: number;
  contactRadius?: number;
  contactStiffness?: number;
  friction?: number;
  queryRadius?: number;
  enableEE?: boolean;
  pinchRadius?: number;
  pullVertex?: number;
  pullTarget?: [number, number, number];
  pullStiffness?: number;
  spherePos?: [number, number, number, number];
  sphereVel?: [number, number, number, number];
  boxPos?: [number, number, number, number];    // xyz, active (>0.5)
  boxHalf?: [number, number, number];
  boxRot0?: [number, number, number];
  boxRot1?: [number, number, number];
  boxRot2?: [number, number, number];
  boxVel?: [number, number, number];
}

const EXPECTED_V2_WEIGHTS = 11272;
const HASH_TABLE_SIZE = 16384;
const MAX_VT_PAIRS = 65536;
const MAX_EE_PAIRS = 65536;

export class TinyNedoWebGPUSolver {
  readonly device: GPUDevice;
  readonly hasF16: boolean;
  readonly numVerts: number;
  readonly numFaces: number;
  readonly numHinges: number;
  readonly numEdges: number;
  readonly numTets: number;
  readonly numClusters: number;
  readonly reduceParts: number;
  readonly restExclR2: number;

  readonly simUniformBuf: GPUBuffer;
  readonly tetUniformBuf: GPUBuffer;
  readonly nedoUniformBuf: GPUBuffer;
  readonly datUniformBuf: GPUBuffer;
  readonly posCurrBuf: GPUBuffer;
  readonly velCurrBuf: GPUBuffer;
  readonly inertialBuf: GPUBuffer;
  readonly candidateBuf: GPUBuffer;
  readonly gradBuf: GPUBuffer;
  readonly rawGradBuf: GPUBuffer;
  readonly lastGradBuf: GPUBuffer;
  readonly lastUpdateBuf: GPUBuffer;
  readonly logScaleBuf: GPUBuffer;
  readonly updateOutBuf: GPUBuffer;
  readonly indirectBuf: GPUBuffer;

  private pPrepare: GPUComputePipeline;
  private pVertexGrad: GPUComputePipeline;
  private pElasticGrad: GPUComputePipeline;
  private pTetElastic: GPUComputePipeline;
  private pHashClear: GPUComputePipeline;
  private pHashClearEE: GPUComputePipeline;
  private pHashInsert: GPUComputePipeline;
  private pHashQuery: GPUComputePipeline;
  private pHashInsertEE: GPUComputePipeline;
  private pHashQueryEE: GPUComputePipeline;
  private pBuildIndirect: GPUComputePipeline;
  private pVtContactGrad: GPUComputePipeline;
  private pEeContactGrad: GPUComputePipeline;

  private pNedoReduce: GPUComputePipeline;
  private pNedoEncode: GPUComputePipeline;
  private pNedoRestrict: GPUComputePipeline;
  private pNedoCoarse1: GPUComputePipeline;
  private pNedoCoarse2: GPUComputePipeline;
  private pNedoProlong: GPUComputePipeline;
  private pNedoUpdate: GPUComputePipeline;
  private pNedoFinish: GPUComputePipeline;

  private pDatInit: GPUComputePipeline;
  private pDatVtTrunc: GPUComputePipeline;
  private pDatEeTrunc: GPUComputePipeline;
  private pDatApplyPred: GPUComputePipeline;
  private pDatApply: GPUComputePipeline;
  private pDatCommitScale: GPUComputePipeline;
  private pFinishStep: GPUComputePipeline;

  private bgs: Record<string, GPUBindGroup[]>;

  private constructor(
    device: GPUDevice,
    mesh: TinyNedoMeshData,
    weightBytes: ArrayBuffer,
    hasF16: boolean,
    shaders: { physics: string; tet: string; nedo: string; dat: string },
  ) {
    const expectedBytes = EXPECTED_V2_WEIGHTS * (hasF16 ? 2 : 4);
    if (weightBytes.byteLength !== expectedBytes) {
      throw new Error(`Expected ${expectedBytes} bytes (${hasF16 ? "f16" : "f32"}), got ${weightBytes.byteLength}`);
    }
    this.device = device;
    this.hasF16 = hasF16;
    this.numVerts = mesh.positions.length / 4;
    this.numFaces = mesh.faces.length / 4;
    this.numHinges = mesh.hinges.length / 4;
    this.numEdges = mesh.edges.length / 2;
    this.numTets = mesh.tets ? mesh.tets.length / 4 : 0;
    this.numClusters = mesh.clusterInvSize.length;
    this.reduceParts = Math.ceil(this.numVerts / 64);
    this.restExclR2 = mesh.restExclR2 ?? 0.005;

    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

    const mkBuf = (data: ArrayBuffer | ArrayBufferView, usage: GPUBufferUsageFlags) => {
      const buf = device.createBuffer({
        size: Math.max(16, Math.ceil(data.byteLength / 16) * 16),
        usage,
        mappedAtCreation: true,
      });
      const src = data instanceof ArrayBuffer
        ? new Uint8Array(data)
        : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      new Uint8Array(buf.getMappedRange()).set(src);
      buf.unmap();
      return buf;
    };
    const mkEmpty = (bytes: number, usage: GPUBufferUsageFlags) =>
      device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage });

    this.simUniformBuf = mkEmpty(224, U);
    this.tetUniformBuf = mkBuf(new Uint32Array([this.numTets, 0, 0, 0]), U);
    this.nedoUniformBuf = mkBuf(new Uint32Array([this.numVerts, this.reduceParts, this.numClusters, 0]), U);
    this.datUniformBuf = mkEmpty(128, U);

    const velInit = new Float32Array(this.numVerts * 4);
    for (let i = 0; i < this.numVerts; i++) velInit[i * 4 + 3] = mesh.pinned[i];
    const initLogS = Math.log(1e-4);

    this.posCurrBuf = mkBuf(mesh.positions, S | GPUBufferUsage.VERTEX);
    this.velCurrBuf = mkBuf(velInit, S);
    this.inertialBuf = mkEmpty(this.numVerts * 16, S);
    this.candidateBuf = mkBuf(mesh.positions, S);
    this.gradBuf = mkEmpty(this.numVerts * 16, S);
    this.rawGradBuf = mkEmpty(this.numVerts * 16, S);
    this.lastGradBuf = mkEmpty(this.numVerts * 16, S);
    this.lastUpdateBuf = mkEmpty(this.numVerts * 16, S);
    this.logScaleBuf = mkBuf(new Float32Array([initLogS, initLogS, initLogS, 0, initLogS, initLogS, initLogS, 0]), S);
    this.updateOutBuf = mkEmpty(this.numVerts * 16, S);

    const weightsBuf = mkBuf(weightBytes, S);
    const facesBuf = mkBuf(mesh.faces, S);
    const restPosBuf = mkBuf(mesh.restPos ?? mesh.positions, S);
    const dmBuf = mkBuf(mesh.faceDmInv, S);
    const areaBuf = mkBuf(mesh.faceArea, S);
    const hingesBuf = mkBuf(mesh.hinges, S);
    const hingeWBuf = mkBuf(mesh.hingeWeight, S);
    const edgesBuf = mkBuf(mesh.edges, S);
    const tetsBuf = mkBuf(mesh.tets ?? new Uint32Array(4), S);
    const tetDmBuf = mkBuf(mesh.tetDmInv ?? new Float32Array(12), S);
    const tetMatBuf = mkBuf(mesh.tetMat ?? new Float32Array(4), S);

    const csrRowBuf = mkBuf(mesh.csrRowPtr, S);
    const csrNbrBuf = mkBuf(mesh.csrNeighbors, S);
    const clusterIdBuf = mkBuf(mesh.clusterId, S);
    const clusterInvBuf = mkBuf(mesh.clusterInvSize, S);
    const coarseRowBuf = mkBuf(mesh.coarseRowPtr, S);
    const coarseNbrBuf = mkBuf(mesh.coarseNeighbors, S);

    const reduceStatsBuf = mkEmpty(this.reduceParts * 16, S);
    const h0Buf = mkEmpty(this.numVerts * 32 * 4, S);
    const vBuf = mkEmpty(this.numVerts * 32 * 4, S);
    const dirBuf = mkEmpty(this.numVerts * 16, S);
    const poolAccBuf = mkEmpty(32 * 4, S);
    const coarseAccBuf = mkEmpty(this.numClusters * 32 * 4, S);
    const coarseHBuf = mkEmpty(this.numClusters * 32 * 4, S);
    const coarseOutBuf = mkEmpty(this.numClusters * 32 * 4, S);

    const hashHeadBuf = mkEmpty(HASH_TABLE_SIZE * 4, S);
    const primNextBuf = mkEmpty(Math.max(this.numFaces, this.numEdges, 1) * 4, S);
    const vtPairsBuf = mkEmpty(MAX_VT_PAIRS * 8, S);
    const eePairsBuf = mkEmpty(MAX_EE_PAIRS * 8, S);
    const pairCountsBuf = mkEmpty(16, S);
    this.indirectBuf = mkEmpty(32, S | GPUBufferUsage.INDIRECT);
    const indUniformBuf = mkBuf(new Uint32Array([MAX_VT_PAIRS, MAX_EE_PAIRS, 0, 0]), U);
    const fracU32Buf = mkEmpty(this.numVerts * 4, S);

    const mPhys = device.createShaderModule({ code: shaders.physics });
    const mTet = device.createShaderModule({ code: shaders.tet });
    const mNedo = device.createShaderModule({ code: shaders.nedo });
    const mDat = device.createShaderModule({ code: shaders.dat });
    const mInd = device.createShaderModule({
      code: `
        struct IndParams { max_vt: u32, max_ee: u32, _p0: u32, _p1: u32 };
        @group(0) @binding(0) var<uniform> ip: IndParams;
        @group(0) @binding(1) var<storage, read_write> pair_counts: array<atomic<u32>>;
        @group(0) @binding(2) var<storage, read_write> indirect_args: array<u32>;
        @compute @workgroup_size(1)
        fn build_indirect_args() {
          let vt_n = min(atomicLoad(&pair_counts[0]), ip.max_vt);
          atomicStore(&pair_counts[0], vt_n);
          indirect_args[0] = (vt_n + 63u) / 64u; indirect_args[1] = 1u; indirect_args[2] = 1u; indirect_args[3] = 0u;
          let ee_n = min(atomicLoad(&pair_counts[1]), ip.max_ee);
          atomicStore(&pair_counts[1], ee_n);
          indirect_args[4] = (ee_n + 63u) / 64u; indirect_args[5] = 1u; indirect_args[6] = 1u; indirect_args[7] = 0u;
        }
      `,
    });

    const pipe = (module: GPUShaderModule, entryPoint: string) =>
      device.createComputePipeline({ layout: "auto", compute: { module, entryPoint } });

    this.pPrepare = pipe(mPhys, "prepare_step");
    this.pVertexGrad = pipe(mPhys, "vertex_grad_sdf");
    this.pElasticGrad = pipe(mPhys, "cloth_elastic_grad");
    this.pTetElastic = pipe(mTet, "tet_elastic_grad");
    this.pHashClear = pipe(mPhys, "hash_clear");
    this.pHashClearEE = pipe(mPhys, "hash_clear_ee");
    this.pHashInsert = pipe(mPhys, "hash_insert_faces");
    this.pHashQuery = pipe(mPhys, "hash_query_vt");
    this.pHashInsertEE = pipe(mPhys, "hash_insert_edges");
    this.pHashQueryEE = pipe(mPhys, "hash_query_ee");
    this.pBuildIndirect = pipe(mInd, "build_indirect_args");
    this.pVtContactGrad = pipe(mPhys, "cloth_vt_contact_grad");
    this.pEeContactGrad = pipe(mPhys, "cloth_ee_contact_grad");

    this.pNedoReduce = pipe(mNedo, "nedo_reduce");
    this.pNedoEncode = pipe(mNedo, "nedo_encode");
    this.pNedoRestrict = pipe(mNedo, "nedo_restrict");
    this.pNedoCoarse1 = pipe(mNedo, "nedo_coarse1");
    this.pNedoCoarse2 = pipe(mNedo, "nedo_coarse2");
    this.pNedoProlong = pipe(mNedo, "nedo_prolong");
    this.pNedoUpdate = pipe(mNedo, "nedo_update");
    this.pNedoFinish = pipe(mNedo, "nedo_finish");

    this.pDatInit = pipe(mDat, "dat_init");
    this.pDatVtTrunc = pipe(mDat, "dat_vt_truncate");
    this.pDatEeTrunc = pipe(mDat, "dat_ee_truncate");
    this.pDatApplyPred = pipe(mDat, "dat_apply_pred");
    this.pDatApply = pipe(mDat, "dat_apply_and_accept");
    this.pDatCommitScale = pipe(mDat, "dat_commit_scale");
    this.pFinishStep = pipe(mDat, "finish_step");

    const bgAuto = (p: GPUComputePipeline, group: number, pairs: [number, GPUBuffer][]) =>
      device.createBindGroup({
        layout: p.getBindGroupLayout(group),
        entries: pairs.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      });

    this.bgs = {
      prepare: [
        bgAuto(this.pPrepare, 0, [[0, this.simUniformBuf]]),
        bgAuto(this.pPrepare, 1, [[0, this.posCurrBuf], [1, this.velCurrBuf], [2, this.inertialBuf], [3, this.candidateBuf], [5, this.updateOutBuf]]),
      ],
      hashClear: [
        bgAuto(this.pHashClear, 0, [[0, this.simUniformBuf]]),
        bgAuto(this.pHashClear, 1, []),
        bgAuto(this.pHashClear, 2, [[0, hashHeadBuf], [3, pairCountsBuf]]),
      ],
      hashClearEE: [
        bgAuto(this.pHashClearEE, 0, [[0, this.simUniformBuf]]),
        bgAuto(this.pHashClearEE, 1, []),
        bgAuto(this.pHashClearEE, 2, [[0, hashHeadBuf], [3, pairCountsBuf]]),
      ],
      hashInsert: [
        bgAuto(this.pHashInsert, 0, [[0, this.simUniformBuf], [1, facesBuf]]),
        bgAuto(this.pHashInsert, 1, [[3, this.candidateBuf]]),
        bgAuto(this.pHashInsert, 2, [[0, hashHeadBuf], [1, primNextBuf]]),
      ],
      hashQuery: [
        bgAuto(this.pHashQuery, 0, [[0, this.simUniformBuf], [1, facesBuf], [7, restPosBuf]]),
        bgAuto(this.pHashQuery, 1, [[3, this.candidateBuf]]),
        bgAuto(this.pHashQuery, 2, [[0, hashHeadBuf], [1, primNextBuf], [2, vtPairsBuf], [3, pairCountsBuf]]),
      ],
      hashInsertEE: [
        bgAuto(this.pHashInsertEE, 0, [[0, this.simUniformBuf], [6, edgesBuf]]),
        bgAuto(this.pHashInsertEE, 1, [[3, this.candidateBuf]]),
        bgAuto(this.pHashInsertEE, 2, [[0, hashHeadBuf], [1, primNextBuf]]),
      ],
      hashQueryEE: [
        bgAuto(this.pHashQueryEE, 0, [[0, this.simUniformBuf], [6, edgesBuf], [7, restPosBuf]]),
        bgAuto(this.pHashQueryEE, 1, [[3, this.candidateBuf]]),
        bgAuto(this.pHashQueryEE, 2, [[0, hashHeadBuf], [1, primNextBuf], [3, pairCountsBuf], [4, eePairsBuf]]),
      ],
      buildIndirect: [
        bgAuto(this.pBuildIndirect, 0, [[0, indUniformBuf], [1, pairCountsBuf], [2, this.indirectBuf]]),
      ],
      vertexGrad: [
        bgAuto(this.pVertexGrad, 0, [[0, this.simUniformBuf], [7, restPosBuf]]),
        bgAuto(this.pVertexGrad, 1, [[0, this.posCurrBuf], [1, this.velCurrBuf], [2, this.inertialBuf], [3, this.candidateBuf], [4, this.gradBuf]]),
      ],
      elasticGrad: [
        bgAuto(this.pElasticGrad, 0, [[0, this.simUniformBuf], [1, facesBuf], [2, dmBuf], [3, areaBuf], [4, hingesBuf], [5, hingeWBuf]]),
        bgAuto(this.pElasticGrad, 1, [[3, this.candidateBuf], [4, this.gradBuf]]),
      ],
      tetElastic: [
        bgAuto(this.pTetElastic, 0, [[0, this.tetUniformBuf], [1, tetsBuf], [2, tetDmBuf], [3, tetMatBuf], [4, this.candidateBuf], [5, this.gradBuf]]),
      ],
      vtContactGrad: [
        bgAuto(this.pVtContactGrad, 0, [[0, this.simUniformBuf], [1, facesBuf]]),
        bgAuto(this.pVtContactGrad, 1, [[0, this.posCurrBuf], [3, this.candidateBuf], [4, this.gradBuf]]),
        bgAuto(this.pVtContactGrad, 2, [[2, vtPairsBuf], [3, pairCountsBuf]]),
      ],
      eeContactGrad: [
        bgAuto(this.pEeContactGrad, 0, [[0, this.simUniformBuf], [6, edgesBuf]]),
        bgAuto(this.pEeContactGrad, 1, [[0, this.posCurrBuf], [3, this.candidateBuf], [4, this.gradBuf]]),
        bgAuto(this.pEeContactGrad, 2, [[3, pairCountsBuf], [4, eePairsBuf]]),
      ],
      nedoReduce: [
        bgAuto(this.pNedoReduce, 0, [[0, this.nedoUniformBuf]]),
        bgAuto(this.pNedoReduce, 1, [[0, this.gradBuf], [1, this.rawGradBuf]]),
        bgAuto(this.pNedoReduce, 2, [[0, reduceStatsBuf], [4, poolAccBuf], [5, coarseAccBuf]]),
      ],
      nedoEncode: [
        bgAuto(this.pNedoEncode, 0, [[0, this.nedoUniformBuf], [1, weightsBuf]]),
        bgAuto(this.pNedoEncode, 1, [[1, this.rawGradBuf], [2, this.lastGradBuf], [3, this.lastUpdateBuf], [4, this.logScaleBuf]]),
        bgAuto(this.pNedoEncode, 2, [[0, reduceStatsBuf], [1, h0Buf], [2, vBuf]]),
      ],
      nedoRestrict: [
        bgAuto(this.pNedoRestrict, 0, [[0, this.nedoUniformBuf], [4, clusterIdBuf]]),
        bgAuto(this.pNedoRestrict, 1, []),
        bgAuto(this.pNedoRestrict, 2, [[2, vBuf], [5, coarseAccBuf]]),
      ],
      nedoCoarse1: [
        bgAuto(this.pNedoCoarse1, 0, [[0, this.nedoUniformBuf], [1, weightsBuf], [5, clusterInvBuf], [6, coarseRowBuf], [7, coarseNbrBuf]]),
        bgAuto(this.pNedoCoarse1, 1, []),
        bgAuto(this.pNedoCoarse1, 2, [[5, coarseAccBuf], [6, coarseHBuf]]),
      ],
      nedoCoarse2: [
        bgAuto(this.pNedoCoarse2, 0, [[0, this.nedoUniformBuf], [1, weightsBuf], [6, coarseRowBuf], [7, coarseNbrBuf]]),
        bgAuto(this.pNedoCoarse2, 1, []),
        bgAuto(this.pNedoCoarse2, 2, [[6, coarseHBuf], [7, coarseOutBuf]]),
      ],
      nedoProlong: [
        bgAuto(this.pNedoProlong, 0, [[0, this.nedoUniformBuf], [4, clusterIdBuf]]),
        bgAuto(this.pNedoProlong, 1, []),
        bgAuto(this.pNedoProlong, 2, [[1, h0Buf], [7, coarseOutBuf]]),
      ],
      nedoUpdate: [
        bgAuto(this.pNedoUpdate, 0, [[0, this.nedoUniformBuf], [1, weightsBuf], [2, csrRowBuf], [3, csrNbrBuf]]),
        bgAuto(this.pNedoUpdate, 1, []),
        bgAuto(this.pNedoUpdate, 2, [[1, h0Buf], [2, vBuf], [3, dirBuf], [4, poolAccBuf]]),
      ],
      nedoFinish: [
        bgAuto(this.pNedoFinish, 0, [[0, this.nedoUniformBuf], [1, weightsBuf]]),
        bgAuto(this.pNedoFinish, 1, [[1, this.rawGradBuf], [4, this.logScaleBuf], [5, this.updateOutBuf]]),
        bgAuto(this.pNedoFinish, 2, [[3, dirBuf], [4, poolAccBuf]]),
      ],
      datInit: [
        bgAuto(this.pDatInit, 0, [[0, this.datUniformBuf]]),
        bgAuto(this.pDatInit, 1, [[8, fracU32Buf]]),
      ],
      datVtTrunc: [
        bgAuto(this.pDatVtTrunc, 0, [[0, this.datUniformBuf], [1, facesBuf], [2, vtPairsBuf], [3, pairCountsBuf]]),
        bgAuto(this.pDatVtTrunc, 1, [[2, this.candidateBuf], [3, this.updateOutBuf], [8, fracU32Buf]]),
      ],
      datEeTrunc: [
        bgAuto(this.pDatEeTrunc, 0, [[0, this.datUniformBuf], [3, pairCountsBuf], [4, edgesBuf], [5, eePairsBuf]]),
        bgAuto(this.pDatEeTrunc, 1, [[2, this.candidateBuf], [3, this.updateOutBuf], [8, fracU32Buf]]),
      ],
      datApplyPred: [
        bgAuto(this.pDatApplyPred, 0, [[0, this.datUniformBuf]]),
        bgAuto(this.pDatApplyPred, 1, [[0, this.posCurrBuf], [1, this.velCurrBuf], [2, this.candidateBuf], [3, this.updateOutBuf], [8, fracU32Buf]]),
      ],
      datApply: [
        bgAuto(this.pDatApply, 0, [[0, this.datUniformBuf]]),
        bgAuto(this.pDatApply, 1, [[0, this.posCurrBuf], [1, this.velCurrBuf], [2, this.candidateBuf], [3, this.updateOutBuf], [4, this.rawGradBuf], [5, this.lastGradBuf], [6, this.lastUpdateBuf], [8, fracU32Buf]]),
      ],
      datCommitScale: [
        bgAuto(this.pDatCommitScale, 0, []),
        bgAuto(this.pDatCommitScale, 1, [[7, this.logScaleBuf]]),
      ],
      finishStep: [
        bgAuto(this.pFinishStep, 0, [[0, this.datUniformBuf]]),
        bgAuto(this.pFinishStep, 1, [[0, this.posCurrBuf], [1, this.velCurrBuf], [2, this.candidateBuf]]),
      ],
    };
  }

  static async create(
    device: GPUDevice,
    mesh: TinyNedoMeshData,
    weightsUrl: string,
    shaderUrls: { physics: string; tet: string; nedo: string; dat: string },
    hasF16 = device.features.has("shader-f16"),
  ): Promise<TinyNedoWebGPUSolver> {
    const [wBuf, physics, tet, nedo, dat] = await Promise.all([
      fetch(weightsUrl).then((r) => r.arrayBuffer()),
      fetch(shaderUrls.physics).then((r) => r.text()),
      fetch(shaderUrls.tet).then((r) => r.text()),
      fetch(shaderUrls.nedo).then((r) => r.text()),
      fetch(shaderUrls.dat).then((r) => r.text()),
    ]);
    return new TinyNedoWebGPUSolver(device, mesh, wBuf, hasF16, { physics, tet, nedo, dat });
  }

  encodeFrame(encoder: GPUCommandEncoder, opts: TinyNedoStepOptions = {}): void {
    const substeps = opts.substeps ?? 2;
    const iterations = opts.iterations ?? 6;
    const dt = opts.dt ?? 1 / 120;
    const mu = opts.mu ?? 24.0;
    const bulk = mu + (opts.ka ?? 40.0);
    const slope = (bulk * (1e-10 - 1.0) - mu) / 2e-10;
    const queryRadius = opts.queryRadius ?? 0.020;
    const gamma = 0.85;
    const enableEE = (opts.enableEE ?? true) && this.numEdges > 0;

    const simBuf = new ArrayBuffer(224);
    const u32 = new Uint32Array(simBuf), f32 = new Float32Array(simBuf);
    u32[0] = this.numVerts; u32[1] = this.numFaces; u32[2] = this.numHinges; u32[3] = this.numEdges;
    f32[4] = dt; f32[5] = opts.gravity ?? 9.81; f32[6] = opts.damping ?? 0.55; f32[7] = mu;
    f32[8] = bulk; f32[9] = slope; f32[10] = opts.contactRadius ?? 0.0085; f32[11] = opts.contactStiffness ?? 3200.0;
    f32[12] = opts.friction ?? 0.68; f32[13] = 0.01; f32[14] = queryRadius; f32[15] = 0.0;
    const pt = opts.pullTarget ?? [0, 0, 0];
    f32[16] = pt[0]; f32[17] = pt[1]; f32[18] = pt[2]; f32[19] = opts.pullStiffness ?? 0.0;
    u32[20] = opts.pullVertex ?? 0; u32[21] = MAX_VT_PAIRS; f32[22] = this.restExclR2; u32[23] = HASH_TABLE_SIZE - 1;
    const sp = opts.spherePos ?? [0, 0.23, 0, 0.21];
    const sv = opts.sphereVel ?? [0, 0, 0, 5000.0];
    f32.set(sp, 24); f32.set(sv, 28);
    const bp = opts.boxPos ?? [0, 0, 0, 0];
    const bh = opts.boxHalf ?? [0.2, 0.14, 0.2];
    const r0 = opts.boxRot0 ?? [1, 0, 0];
    const r1 = opts.boxRot1 ?? [0, 1, 0];
    const r2 = opts.boxRot2 ?? [0, 0, 1];
    const bv = opts.boxVel ?? [0, 0, 0];
    f32.set(bp, 32);
    f32.set([bh[0], bh[1], bh[2], opts.pinchRadius ?? 0.085], 36);
    f32.set([r0[0], r0[1], r0[2], bv[0]], 40);
    f32.set([r1[0], r1[1], r1[2], bv[1]], 44);
    f32.set([r2[0], r2[1], r2[2], bv[2]], 48);
    u32[52] = MAX_EE_PAIRS; u32[53] = enableEE ? 1 : 0; u32[54] = 0; u32[55] = 0;
    this.device.queue.writeBuffer(this.simUniformBuf, 0, simBuf);

    const datBuf = new ArrayBuffer(128);
    const du32 = new Uint32Array(datBuf), df32 = new Float32Array(datBuf);
    du32[0] = this.numVerts; du32[1] = this.numFaces;
    df32[2] = dt; df32[3] = gamma; df32[4] = 0.5 * gamma * queryRadius; df32[5] = sp[3];
    df32.set([sp[0], sp[1], sp[2], 0], 8);
    df32.set(bp, 12);
    df32.set([bh[0], bh[1], bh[2], 0], 16);
    df32.set([r0[0], r0[1], r0[2], 0], 20);
    df32.set([r1[0], r1[1], r1[2], 0], 24);
    df32.set([r2[0], r2[1], r2[2], 0], 28);
    this.device.queue.writeBuffer(this.datUniformBuf, 0, datBuf);

    const wgV = Math.ceil(this.numVerts / 64);
    const wgF = Math.ceil(this.numFaces / 64);
    const wgE = Math.ceil(Math.max(this.numFaces, this.numHinges) / 64);
    const wgEdge = Math.ceil(this.numEdges / 64);
    const wgT = Math.ceil(this.numTets / 64);
    const wgC = Math.ceil(this.numClusters / 64);
    const wgH = Math.ceil(HASH_TABLE_SIZE / 64);

    const pass = encoder.beginComputePass();
    const run = (p: GPUComputePipeline, bgs: GPUBindGroup[], wg: number) => {
      if (wg <= 0) return;
      pass.setPipeline(p);
      for (let g = 0; g < bgs.length; g++) pass.setBindGroup(g, bgs[g]);
      pass.dispatchWorkgroups(wg);
    };
    const runInd = (p: GPUComputePipeline, bgs: GPUBindGroup[], off: number) => {
      pass.setPipeline(p);
      for (let g = 0; g < bgs.length; g++) pass.setBindGroup(g, bgs[g]);
      pass.dispatchWorkgroupsIndirect(this.indirectBuf, off);
    };

    for (let s = 0; s < substeps; s++) {
      run(this.pPrepare, this.bgs.prepare, wgV);
      run(this.pHashClear, this.bgs.hashClear, wgH);
      run(this.pHashInsert, this.bgs.hashInsert, wgF);
      run(this.pHashQuery, this.bgs.hashQuery, wgV);
      if (enableEE) {
        run(this.pHashClearEE, this.bgs.hashClearEE, wgH);
        run(this.pHashInsertEE, this.bgs.hashInsertEE, wgEdge);
        run(this.pHashQueryEE, this.bgs.hashQueryEE, wgEdge);
      }
      run(this.pBuildIndirect, this.bgs.buildIndirect, 1);

      run(this.pDatInit, this.bgs.datInit, wgV);
      runInd(this.pDatVtTrunc, this.bgs.datVtTrunc, 0);
      if (enableEE) runInd(this.pDatEeTrunc, this.bgs.datEeTrunc, 16);
      run(this.pDatApplyPred, this.bgs.datApplyPred, wgV);

      for (let k = 0; k < iterations; k++) {
        run(this.pVertexGrad, this.bgs.vertexGrad, wgV);
        run(this.pElasticGrad, this.bgs.elasticGrad, wgE);
        if (this.numTets > 0) run(this.pTetElastic, this.bgs.tetElastic, wgT);
        runInd(this.pVtContactGrad, this.bgs.vtContactGrad, 0);
        if (enableEE) runInd(this.pEeContactGrad, this.bgs.eeContactGrad, 16);

        run(this.pNedoReduce, this.bgs.nedoReduce, wgV);
        run(this.pNedoEncode, this.bgs.nedoEncode, wgV);
        run(this.pNedoRestrict, this.bgs.nedoRestrict, wgV);
        run(this.pNedoCoarse1, this.bgs.nedoCoarse1, wgC);
        run(this.pNedoCoarse2, this.bgs.nedoCoarse2, wgC);
        run(this.pNedoProlong, this.bgs.nedoProlong, wgV);
        run(this.pNedoUpdate, this.bgs.nedoUpdate, wgV);
        run(this.pNedoFinish, this.bgs.nedoFinish, wgV);

        run(this.pDatInit, this.bgs.datInit, wgV);
        runInd(this.pDatVtTrunc, this.bgs.datVtTrunc, 0);
        if (enableEE) runInd(this.pDatEeTrunc, this.bgs.datEeTrunc, 16);
        run(this.pDatApply, this.bgs.datApply, wgV);
        run(this.pDatCommitScale, this.bgs.datCommitScale, 1);
      }
      run(this.pFinishStep, this.bgs.finishStep, wgV);
    }
    pass.end();
  }
}
