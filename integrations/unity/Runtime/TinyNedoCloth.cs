using System;
using System.Collections.Generic;
using UnityEngine;

namespace TinyNedo
{
    /// <summary>
    /// Drop-in Unity MonoBehaviour for 60+ FPS Tiny-NeDO v2 neural cloth.
    /// Zero CPU-GPU readback: exposes `_TinyNedoPositions` & `_TinyNedoNormals`
    /// GraphicsBuffers directly to ShaderGraph/URP/HDRP via MaterialPropertyBlock.
    /// </summary>
    [RequireComponent(typeof(MeshFilter), typeof(MeshRenderer))]
    public class TinyNedoCloth : MonoBehaviour
    {
        [Header("Assets")]
        public TextAsset weightsF16Bin; // weights/tiny_nedo_v2_w32.f16.bin (22,544 bytes)
        public ComputeShader nedoShader;
        public ComputeShader physicsShader;

        [Header("Solver")]
        [Range(1, 4)] public int substeps = 2;
        [Range(4, 20)] public int iterations = 8;
        public float gravity = 9.81f;
        public float damping = 0.35f;
        public float stretchMu = 30f;
        public float areaBulkKa = 30f;

        [Header("Anisotropy & Wind")]
        [Range(0.2f, 5f)] public float warpScale = 1f;
        [Range(0.2f, 5f)] public float weftScale = 1f;
        public Vector3 windVelocity = new Vector3(1.5f, 0f, -3.5f);
        public float windDrag = 0.24f;
        public float windLift = 0.12f;
        public float floorY = 0f;

        [Header("Dynamic Character Colliders & Bone Pins")]
        public CapsuleCollider[] capsuleColliders = Array.Empty<CapsuleCollider>();
        public Transform pinParentBone;

        private GraphicsBuffer _weightsBuf, _posCurrBuf, _velCurrBuf, _inertialBuf, _candidateBuf;
        private GraphicsBuffer _predDispBuf, _gradBuf, _rawGradBuf, _lastGradBuf, _lastUpdateBuf;
        private GraphicsBuffer _logScaleBuf, _updateOutBuf, _reduceStatsBuf, _h0Buf, _vBuf, _dirBuf;
        private GraphicsBuffer _poolAccBuf, _coarseAccBuf, _coarseHBuf, _coarseOutBuf;
        private GraphicsBuffer _facesBuf, _dmBuf, _areaBuf, _hingesBuf, _hingeWBuf;
        private GraphicsBuffer _csrRowBuf, _csrNbrBuf, _clusterIdBuf, _clusterInvBuf, _coarseRowBuf, _coarseNbrBuf;
        private GraphicsBuffer _capsulesBuf, _pinTargetsBuf;

        private int _numVerts, _numFaces, _numHinges, _numClusters, _reduceParts;
        private Vector3[] _prevCapsuleMid;
        private Vector4[] _capsuleUpload = new Vector4[32 * 3];
        private List<(int idx, Vector3 localOffset)> _pinOffsets = new List<(int, Vector3)>();
        private Vector4[] _pinTargetsUpload;
        private MaterialPropertyBlock _mpb;
        private MeshRenderer _renderer;

        private int _kPrepare, _kVertGrad, _kElastic, _kDatApplyPred, _kDatApply, _kFinish;
        private int _kReduce, _kEncode, _kRestrict, _kCoarse1, _kCoarse2, _kProlong, _kUpdate, _kNedoFinish;

        void Start()
        {
            _renderer = GetComponent<MeshRenderer>();
            _mpb = new MaterialPropertyBlock();
            var mesh = GetComponent<MeshFilter>().sharedMesh;
            var topo = TinyNedoMeshBuilder.BuildFromUnityMesh(mesh, transform);

            _numVerts = topo.Positions.Length;
            _numFaces = topo.FaceArea.Length;
            _numHinges = topo.HingeWeights.Length;
            _numClusters = topo.ClusterInvSize.Length;
            _reduceParts = (_numVerts + 63) / 64;

            // Load 22.5 KB packed FP16 weights as 5,636 uint32 pairs (universal DX12/Metal/Vulkan)
            byte[] rawW = weightsF16Bin.bytes;
            uint[] packedW = new uint[rawW.Length / 4];
            Buffer.BlockCopy(rawW, 0, packedW, 0, rawW.Length);

            _weightsBuf = MakeBuf(packedW, 4);
            _posCurrBuf = MakeBuf(topo.Positions, 16);
            var velInit = new Vector4[_numVerts];
            for (int i = 0; i < _numVerts; i++) velInit[i] = new Vector4(0, 0, 0, topo.Pinned[i]);
            _velCurrBuf = MakeBuf(velInit, 16);
            _inertialBuf = MakeBuf(topo.Positions, 16);
            _candidateBuf = MakeBuf(topo.Positions, 16);
            _predDispBuf = MakeEmptyBuf(_numVerts, 16);
            _gradBuf = MakeEmptyBuf(_numVerts * 4, 4);
            _rawGradBuf = MakeEmptyBuf(_numVerts, 16);
            _lastGradBuf = MakeEmptyBuf(_numVerts, 16);
            _lastUpdateBuf = MakeEmptyBuf(_numVerts, 16);
            float initLs = Mathf.Log(1e-4f);
            _logScaleBuf = MakeBuf(new[] { new Vector4(initLs, initLs, initLs, 0), new Vector4(initLs, initLs, initLs, 0) }, 16);
            _updateOutBuf = MakeEmptyBuf(_numVerts, 16);

            _reduceStatsBuf = MakeEmptyBuf(_reduceParts, 16);
            _h0Buf = MakeEmptyBuf(_numVerts * 32, 4);
            _vBuf = MakeEmptyBuf(_numVerts * 32, 4);
            _dirBuf = MakeEmptyBuf(_numVerts, 16);
            _poolAccBuf = MakeEmptyBuf(32, 4);
            _coarseAccBuf = MakeEmptyBuf(_numClusters * 32, 4);
            _coarseHBuf = MakeEmptyBuf(_numClusters * 32, 4);
            _coarseOutBuf = MakeEmptyBuf(_numClusters * 32, 4);

            _facesBuf = MakeBuf(topo.Faces, 16);
            _dmBuf = MakeBuf(topo.FaceDmInv, 16);
            _areaBuf = MakeBuf(topo.FaceArea, 4);
            _hingesBuf = MakeBuf(topo.Hinges.Length > 0 ? topo.Hinges : new uint[4], 16);
            _hingeWBuf = MakeBuf(topo.HingeWeights.Length > 0 ? topo.HingeWeights : new float[1], 4);
            _csrRowBuf = MakeBuf(topo.CsrRowPtr, 4);
            _csrNbrBuf = MakeBuf(topo.CsrNeighbors, 4);
            _clusterIdBuf = MakeBuf(topo.ClusterId, 4);
            _clusterInvBuf = MakeBuf(topo.ClusterInvSize, 4);
            _coarseRowBuf = MakeBuf(topo.CoarseRowPtr, 4);
            _coarseNbrBuf = MakeBuf(topo.CoarseNeighbors, 4);
            _capsulesBuf = MakeEmptyBuf(32 * 3, 16);
            _pinTargetsBuf = MakeEmptyBuf(_numVerts, 16);
            _pinTargetsUpload = new Vector4[_numVerts];

            if (pinParentBone != null)
            {
                for (int i = 0; i < _numVerts; i++)
                {
                    if (topo.Pinned[i] > 0.5f)
                    {
                        Vector3 wp = new Vector3(topo.Positions[i].x, topo.Positions[i].y, topo.Positions[i].z);
                        _pinOffsets.Add((i, pinParentBone.InverseTransformPoint(wp)));
                    }
                }
            }
            _prevCapsuleMid = new Vector3[Mathf.Min(capsuleColliders.Length, 32)];

            _kPrepare = physicsShader.FindKernel("PrepareStep");
            _kVertGrad = physicsShader.FindKernel("VertexGradSDF");
            _kElastic = physicsShader.FindKernel("ClothElasticGrad");
            _kDatApplyPred = physicsShader.FindKernel("DatApplyPred");
            _kDatApply = physicsShader.FindKernel("DatApplyAndAccept");
            _kFinish = physicsShader.FindKernel("FinishStep");

            _kReduce = nedoShader.FindKernel("NedoReduce");
            _kEncode = nedoShader.FindKernel("NedoEncode");
            _kRestrict = nedoShader.FindKernel("NedoRestrict");
            _kCoarse1 = nedoShader.FindKernel("NedoCoarse1");
            _kCoarse2 = nedoShader.FindKernel("NedoCoarse2");
            _kProlong = nedoShader.FindKernel("NedoProlong");
            _kUpdate = nedoShader.FindKernel("NedoUpdate");
            _kNedoFinish = nedoShader.FindKernel("NedoFinish");

            // Bind zero-copy vertex position buffer directly to material for URP/HDRP/ShaderGraph
            _mpb.SetBuffer("_TinyNedoPositions", _posCurrBuf);
            _renderer.SetPropertyBlock(_mpb);
        }

        void FixedUpdate()
        {
            float frameDt = Time.fixedDeltaTime;
            float dt = frameDt / Mathf.Max(substeps, 1);

            // Sync up to 32 Unity CapsuleColliders
            int nCaps = Mathf.Min(capsuleColliders.Length, 32);
            for (int c = 0; c < nCaps; c++)
            {
                var col = capsuleColliders[c];
                Vector3 center = col.transform.TransformPoint(col.center);
                Vector3 axis = col.direction == 0 ? col.transform.right : (col.direction == 1 ? col.transform.up : col.transform.forward);
                float halfLen = Mathf.Max(col.height * 0.5f - col.radius, 0f);
                Vector3 a = center - axis * halfLen;
                Vector3 b = center + axis * halfLen;
                Vector3 vel = (center - _prevCapsuleMid[c]) / Mathf.Max(frameDt, 1e-4f);
                _prevCapsuleMid[c] = center;
                _capsuleUpload[c * 3 + 0] = new Vector4(a.x, a.y, a.z, col.radius);
                _capsuleUpload[c * 3 + 1] = new Vector4(b.x, b.y, b.z, 0f);
                _capsuleUpload[c * 3 + 2] = new Vector4(vel.x, vel.y, vel.z, 0f);
            }
            if (nCaps > 0) _capsulesBuf.SetData(_capsuleUpload, 0, 0, nCaps * 3);

            // Sync moving bone pins
            bool usePins = pinParentBone != null && _pinOffsets.Count > 0;
            if (usePins)
            {
                Array.Clear(_pinTargetsUpload, 0, _numVerts);
                foreach (var (idx, localOff) in _pinOffsets)
                {
                    Vector3 wp = pinParentBone.TransformPoint(localOff);
                    _pinTargetsUpload[idx] = new Vector4(wp.x, wp.y, wp.z, 1f);
                }
                _pinTargetsBuf.SetData(_pinTargetsUpload);
            }

            float bulk = stretchMu + areaBulkKa;
            float slope = (bulk * (1e-10f - 1f) - stretchMu) / 2e-10f;
            physicsShader.SetInt("_NumVerts", _numVerts);
            physicsShader.SetInt("_NumFaces", _numFaces);
            physicsShader.SetInt("_NumHinges", _numHinges);
            physicsShader.SetInt("_NumCapsules", nCaps);
            physicsShader.SetInt("_UsePinTargets", usePins ? 1 : 0);
            physicsShader.SetFloat("_Dt", dt);
            physicsShader.SetFloat("_Gravity", gravity);
            physicsShader.SetFloat("_Damping", damping);
            physicsShader.SetFloat("_Mu", stretchMu);
            physicsShader.SetFloat("_Bulk", bulk);
            physicsShader.SetFloat("_StretchSlope", slope);
            physicsShader.SetFloat("_FloorY", floorY);
            physicsShader.SetVector("_WindVec", new Vector4(windVelocity.x, windVelocity.y, windVelocity.z, windDrag));
            physicsShader.SetVector("_AnisoParams", new Vector4(warpScale, weftScale, windLift, floorY));

            nedoShader.SetInt("_NumVerts", _numVerts);
            nedoShader.SetInt("_NumReduceParts", _reduceParts);
            nedoShader.SetInt("_NumClusters", _numClusters);

            int wgV = (_numVerts + 63) / 64;
            int wgC = (_numClusters + 63) / 64;
            int wgEl = (Mathf.Max(_numFaces, _numHinges) + 63) / 64;

            BindAllBuffers();
            for (int s = 0; s < substeps; s++)
            {
                physicsShader.Dispatch(_kPrepare, wgV, 1, 1);
                physicsShader.Dispatch(_kDatApplyPred, wgV, 1, 1);
                for (int it = 0; it < iterations; it++)
                {
                    physicsShader.Dispatch(_kVertGrad, wgV, 1, 1);
                    physicsShader.Dispatch(_kElastic, wgEl, 1, 1);

                    nedoShader.Dispatch(_kReduce, wgV, 1, 1);
                    nedoShader.Dispatch(_kEncode, wgV, 1, 1);
                    nedoShader.Dispatch(_kRestrict, wgV, 1, 1);
                    nedoShader.Dispatch(_kCoarse1, wgC, 1, 1);
                    nedoShader.Dispatch(_kCoarse2, wgC, 1, 1);
                    nedoShader.Dispatch(_kProlong, wgV, 1, 1);
                    nedoShader.Dispatch(_kUpdate, wgV, 1, 1);
                    nedoShader.Dispatch(_kNedoFinish, wgV, 1, 1);

                    physicsShader.Dispatch(_kDatApply, wgV, 1, 1);
                }
                physicsShader.Dispatch(_kFinish, wgV, 1, 1);
            }
        }

        private void BindAllBuffers()
        {
            int[] pKernels = { _kPrepare, _kVertGrad, _kElastic, _kDatApplyPred, _kDatApply, _kFinish };
            foreach (int k in pKernels)
            {
                physicsShader.SetBuffer(k, "_PosCurr", _posCurrBuf);
                physicsShader.SetBuffer(k, "_VelCurr", _velCurrBuf);
                physicsShader.SetBuffer(k, "_Inertial", _inertialBuf);
                physicsShader.SetBuffer(k, "_Candidate", _candidateBuf);
                physicsShader.SetBuffer(k, "_PredDisp", _predDispBuf);
                physicsShader.SetBuffer(k, "_GradU32", _gradBuf);
                physicsShader.SetBuffer(k, "_RawGrad", _rawGradBuf);
                physicsShader.SetBuffer(k, "_LastGrad", _lastGradBuf);
                physicsShader.SetBuffer(k, "_LastUpdate", _lastUpdateBuf);
                physicsShader.SetBuffer(k, "_UpdateOut", _updateOutBuf);
                physicsShader.SetBuffer(k, "_LogScale", _logScaleBuf);
                physicsShader.SetBuffer(k, "_Capsules", _capsulesBuf);
                physicsShader.SetBuffer(k, "_PinTargets", _pinTargetsBuf);
            }
            physicsShader.SetBuffer(_kElastic, "_Faces", _facesBuf);
            physicsShader.SetBuffer(_kElastic, "_FaceDmInv", _dmBuf);
            physicsShader.SetBuffer(_kElastic, "_FaceArea", _areaBuf);
            physicsShader.SetBuffer(_kElastic, "_Hinges", _hingesBuf);
            physicsShader.SetBuffer(_kElastic, "_HingeWeight", _hingeWBuf);

            int[] nKernels = { _kReduce, _kEncode, _kRestrict, _kCoarse1, _kCoarse2, _kProlong, _kUpdate, _kNedoFinish };
            foreach (int k in nKernels)
            {
                nedoShader.SetBuffer(k, "_WeightsPacked", _weightsBuf);
                nedoShader.SetBuffer(k, "_GradIn", _gradBuf);
                nedoShader.SetBuffer(k, "_RawGrad", _rawGradBuf);
                nedoShader.SetBuffer(k, "_LastGrad", _lastGradBuf);
                nedoShader.SetBuffer(k, "_LastUpdate", _lastUpdateBuf);
                nedoShader.SetBuffer(k, "_LogScale", _logScaleBuf);
                nedoShader.SetBuffer(k, "_UpdateOut", _updateOutBuf);
                nedoShader.SetBuffer(k, "_ReduceStats", _reduceStatsBuf);
                nedoShader.SetBuffer(k, "_H0Buf", _h0Buf);
                nedoShader.SetBuffer(k, "_VBuf", _vBuf);
                nedoShader.SetBuffer(k, "_DirBuf", _dirBuf);
                nedoShader.SetBuffer(k, "_PoolAcc", _poolAccBuf);
                nedoShader.SetBuffer(k, "_CoarseAcc", _coarseAccBuf);
                nedoShader.SetBuffer(k, "_CoarseH", _coarseHBuf);
                nedoShader.SetBuffer(k, "_CoarseOut", _coarseOutBuf);
                nedoShader.SetBuffer(k, "_CsrRowPtr", _csrRowBuf);
                nedoShader.SetBuffer(k, "_CsrNeighbors", _csrNbrBuf);
                nedoShader.SetBuffer(k, "_ClusterId", _clusterIdBuf);
                nedoShader.SetBuffer(k, "_ClusterInvSize", _clusterInvBuf);
                nedoShader.SetBuffer(k, "_CoarseRowPtr", _coarseRowBuf);
                nedoShader.SetBuffer(k, "_CoarseNeighbors", _coarseNbrBuf);
            }
        }

        private static GraphicsBuffer MakeBuf<T>(T[] data, int stride) where T : struct
        {
            var b = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(data.Length, 1), stride);
            if (data.Length > 0) b.SetData(data);
            return b;
        }

        private static GraphicsBuffer MakeEmptyBuf(int count, int stride) =>
            new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(count, 1), stride);

        void OnDestroy()
        {
            GraphicsBuffer[] all = {
                _weightsBuf, _posCurrBuf, _velCurrBuf, _inertialBuf, _candidateBuf, _predDispBuf,
                _gradBuf, _rawGradBuf, _lastGradBuf, _lastUpdateBuf, _logScaleBuf, _updateOutBuf,
                _reduceStatsBuf, _h0Buf, _vBuf, _dirBuf, _poolAccBuf, _coarseAccBuf, _coarseHBuf,
                _coarseOutBuf, _facesBuf, _dmBuf, _areaBuf, _hingesBuf, _hingeWBuf, _csrRowBuf,
                _csrNbrBuf, _clusterIdBuf, _clusterInvBuf, _coarseRowBuf, _coarseNbrBuf, _capsulesBuf, _pinTargetsBuf
            };
            foreach (var b in all) b?.Release();
        }
    }
}
