#pragma once
#include "tinynedo_vulkan.h"
#include "tinynedo_smoke.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tn_scene {

struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 vcross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float vlen(Vec3 a) { return std::sqrt(vdot(a, a)); }
inline Vec3 vnorm(Vec3 a) { float l = vlen(a); return (l > 1e-9f) ? a * (1.0f / l) : Vec3{0, 1, 0}; }

inline void eulerBasis(float pitch, float yaw, float roll, Vec3& r0, Vec3& r1, Vec3& r2) {
    float cp = std::cos(pitch), sp = std::sin(pitch);
    float cy = std::cos(yaw),   sy = std::sin(yaw);
    float cr = std::cos(roll),  sr = std::sin(roll);
    r0 = vnorm({cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr});
    r1 = vnorm({-cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr});
    r2 = vnorm({sy * cp, -sp, cy * cp});
}

struct ColliderSphere {
    float x = 0, y = 0.23f, z = 0, r = 0.0f;
    float vx = 0, vy = 0, vz = 0;
    bool spin = false;
    bool swing = false;
    bool dropThrough = false;
};

struct CageBinding {
    uint32_t idx[4];
    float w[4];
    float offset[4];
};

struct HairRoot {
    uint32_t vid;
    float r, theta, phi;
};

inline uint16_t float32ToFloat16(float val) {
    uint32_t x;
    std::memcpy(&x, &val, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xffu) - 112;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return uint16_t(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

inline std::vector<float> sampleTorusKnotCurve(uint32_t samples = 96, float cy = 0.27f, float r0 = 0.20f, float r1 = 0.075f, float r2 = 0.085f) {
    std::vector<float> pts(samples * 3);
    for (uint32_t i = 0; i < samples; ++i) {
        float t = (float(i) / float(samples)) * 6.28318530718f;
        float rad = r0 + r1 * std::cos(3.0f * t);
        pts[i * 3 + 0] = rad * std::cos(2.0f * t);
        pts[i * 3 + 1] = cy + r2 * std::sin(3.0f * t);
        pts[i * 3 + 2] = rad * std::sin(2.0f * t);
    }
    return pts;
}

inline void buildTorusKnotVoxelSdf(uint32_t res, std::vector<uint16_t>& outData, float bmin[3], float bmax[3]) {
    const float tubeR = 0.052f;
    bmin[0] = -0.46f; bmin[1] = 0.02f; bmin[2] = -0.46f;
    bmax[0] =  0.46f; bmax[1] = 0.54f; bmax[2] =  0.46f;
    const uint32_t samples = 96;
    auto pts = sampleTorusKnotCurve(samples);
    outData.resize(size_t(res) * res * res * 4);
    float sx = (bmax[0] - bmin[0]) / float(res);
    float sy = (bmax[1] - bmin[1]) / float(res);
    float sz = (bmax[2] - bmin[2]) / float(res);
    size_t out = 0;
    for (uint32_t iz = 0; iz < res; ++iz) {
        float pz = bmin[2] + (iz + 0.5f) * sz;
        for (uint32_t iy = 0; iy < res; ++iy) {
            float py = bmin[1] + (iy + 0.5f) * sy;
            for (uint32_t ix = 0; ix < res; ++ix) {
                float px = bmin[0] + (ix + 0.5f) * sx;
                float bestD2 = 1e9f, cx = 0, cy = 0, cz = 0;
                for (uint32_t m = 0; m < samples; ++m) {
                    uint32_t m2 = (m + 1) % samples;
                    float ax = pts[m * 3 + 0], ay = pts[m * 3 + 1], az = pts[m * 3 + 2];
                    float abx = pts[m2 * 3 + 0] - ax, aby = pts[m2 * 3 + 1] - ay, abz = pts[m2 * 3 + 2] - az;
                    float ab2 = abx * abx + aby * aby + abz * abz;
                    float t = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / (ab2 + 1e-12f);
                    t = std::clamp(t, 0.0f, 1.0f);
                    float qx = ax + t * abx, qy = ay + t * aby, qz = az + t * abz;
                    float dx = px - qx, dy = py - qy, dz = pz - qz;
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < bestD2) { bestD2 = d2; cx = qx; cy = qy; cz = qz; }
                }
                float d = std::sqrt(bestD2);
                float invD = (d > 1e-6f) ? (1.0f / d) : 0.0f;
                float nx = (d > 1e-6f) ? (px - cx) * invD : 0.0f;
                float ny = (d > 1e-6f) ? (py - cy) * invD : 1.0f;
                float nz = (d > 1e-6f) ? (pz - cz) * invD : 0.0f;
                outData[out++] = float32ToFloat16(nx);
                outData[out++] = float32ToFloat16(ny);
                outData[out++] = float32ToFloat16(nz);
                outData[out++] = float32ToFloat16(d - tubeR);
            }
        }
    }
}

inline std::vector<float> buildTorusKnotRenderMesh(uint32_t segs = 128, uint32_t rings = 20) {
    const float tubeR = 0.052f * 0.96f;
    auto pts = sampleTorusKnotCurve(segs);
    std::vector<std::vector<Vec3>> rp(segs, std::vector<Vec3>(rings));
    std::vector<std::vector<Vec3>> rn(segs, std::vector<Vec3>(rings));
    for (uint32_t i = 0; i < segs; ++i) {
        uint32_t prev = (i + segs - 1) % segs;
        uint32_t next = (i + 1) % segs;
        Vec3 c = {pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2]};
        Vec3 t = vnorm({pts[next * 3] - pts[prev * 3], pts[next * 3 + 1] - pts[prev * 3 + 1], pts[next * 3 + 2] - pts[prev * 3 + 2]});
        Vec3 up = (std::fabs(t.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Vec3 b = vnorm(vcross(t, up));
        Vec3 n0 = vcross(b, t);
        for (uint32_t j = 0; j < rings; ++j) {
            float a = (float(j) / float(rings)) * 6.28318530718f;
            Vec3 v = n0 * std::cos(a) + b * std::sin(a);
            rp[i][j] = c + v * tubeR;
            rn[i][j] = v;
        }
    }
    std::vector<float> verts;
    verts.reserve(segs * rings * 6 * 6);
    auto pushV = [&](Vec3 p, Vec3 n) {
        verts.push_back(p.x); verts.push_back(p.y); verts.push_back(p.z);
        verts.push_back(n.x); verts.push_back(n.y); verts.push_back(n.z);
    };
    for (uint32_t i = 0; i < segs; ++i) {
        uint32_t i2 = (i + 1) % segs;
        for (uint32_t j = 0; j < rings; ++j) {
            uint32_t j2 = (j + 1) % rings;
            pushV(rp[i][j], rn[i][j]); pushV(rp[i2][j2], rn[i2][j2]); pushV(rp[i2][j], rn[i2][j]);
            pushV(rp[i][j], rn[i][j]); pushV(rp[i][j2], rn[i][j2]); pushV(rp[i2][j2], rn[i2][j2]);
        }
    }
    return verts;
}

struct ColliderBox {
    bool active = false;
    float x = 0, y = 0.20f, z = 0;
    float hx = 0.20f, hy = 0.14f, hz = 0.20f;
    float pitch = 0, yaw = 0, roll = 0;
    bool dynamic = false;
};

struct Playground {
    static constexpr int maxGrid = 12, maxShots = 12;
    int grid = 7;
    bool groundOnly = false;
    int terrain = 0;

    // Height and tangent along Z. The initial camera looks towards -Z.
    std::pair<float, float> profile(float z) const {
        if (terrain == 1) return {-0.22f * z, -0.22f};
        if (terrain == 2) return { 0.22f * z,  0.22f};
        if (terrain == 3) return {0.09f * std::sin(4 * z), 0.36f * std::cos(4 * z)};
        return {0, 0};
    }
};

struct ShotSlot {
    uint32_t first, count, firstTet, tetCount;
    uint32_t firstMid = 0, midCount = 0;
};

struct BuiltScene {
    std::string id;
    std::string title;

    uint32_t N = 0, F = 0, H = 0, E = 0, T = 0, C = 0, S = 0;
    std::vector<float> positions;      // [N * 4] x,y,z,mass
    std::vector<float> restPos;        // [N * 4] rx,ry,rz,layer
    std::vector<float> pinned;         // [N]
    std::vector<float> vertMeta;       // [N * 4] r,g,b,mat_type (0.5=cloth, 0.92=jelly)
    std::vector<uint32_t> faces;       // [F * 4]
    std::vector<uint32_t> triIndices;  // [F * 3] for rendering & normals
    std::vector<float> faceDmInv;      // [F * 4]
    std::vector<float> faceArea;       // [F]
    std::vector<uint32_t> hinges;      // [H * 4] (opp0, opp1, lo, hi)
    std::vector<float> hingeWeight;    // [H]
    std::vector<uint32_t> edges;       // [E * 2]
    std::vector<uint32_t> tets;        // [T * 4]
    std::vector<float> tetDmInv;       // [T * 12]
    std::vector<float> tetMat;         // [T * 4] (vol, mu, lam, 0)

    std::vector<uint32_t> csrRowPtr, csrNeighbors;
    std::vector<uint32_t> clusterId, coarseRowPtr, coarseNeighbors;
    std::vector<float> clusterInvSize;
    std::vector<uint32_t> superId, superRowPtr, superNeighbors;
    std::vector<float> superInvSize;

    float restExclR2 = 0.0025f;
    float mu = 24.0f, ka = 40.0f, kb = 1.6e-3f;
    float friction = 0.65f, damping = 0.55f;
    float contactK = 3200.0f, sdfK = 5000.0f, contactR = 0.0085f, queryRadius = 0.020f;
    float floorY = 0.0f;
    float defaultWind[3] = {0.0f, 0.0f, 0.0f};
    float defaultWindDrag = 0.0f;
    uint32_t defaultSubsteps = 2;
    uint32_t defaultIters = 10;
    bool defaultEE = true;

    ColliderSphere sphere;
    ColliderBox box;
    std::vector<TinyNedoVulkanCapsule> capsules;
    bool hasCapsules = false;

    // 2-Way GPU Rigid Bodies (hammock2way)
    bool hasGpuRigid = false;
    std::vector<float> rigidBodies; // [numBodies * 20]

    // 3D voxel SDF and corresponding render mesh
    uint32_t voxelSdfRes = 0;
    std::vector<uint16_t> voxelSdfF16;
    float voxelBmin[3] = {0, 0, 0}, voxelBmax[3] = {1, 1, 1};
    std::vector<float> sdfMeshVerts; // interleaved pos3, norm3
    std::vector<ShotSlot> shots;
    uint32_t nextShot = 0, inactiveTail = 0;

    // Live Plasticity & Tearing (tear)
    bool enableTear = false;
    bool enablePlastic = false;
    float yieldThresh = 1.18f, yieldRate = 0.22f, tearThresh = 1.55f, minDmScale = 0.25f;

    bool isSmoke = false;
    tn_smoke::Params smoke{};

    // RL Cloth Fold (rl_fold)
    bool isRlFold = false;
    uint32_t rlGripV0 = 0, rlGripV1 = 0;

    // Elastic Rods / Hair (hair_rods)
    bool hasRods = false;
    uint32_t numStrands = 0, nodesPerStrand = 0;
    std::vector<uint32_t> rodSegs, rodBends, ribbonDrawIds;
    std::vector<float> rodSegMeta, rodBendMeta, ribbonMeta;
    std::vector<HairRoot> hairRoots;
    float rodWindDrag = 0.0f;

    // 4x Loop Subdivision Render Cage
    uint32_t fineN = 0, fineF = 0;
    std::vector<CageBinding> fineBindings;
    std::vector<uint32_t> fineTriIndices;
    std::vector<float> fineMeta;

    TinyNedoVulkanMeshDesc toMeshDesc() const {
        TinyNedoVulkanMeshDesc d{};
        d.num_verts = N;
        d.num_faces = F;
        d.num_hinges = H;
        d.num_clusters = C;
        d.positions = positions.data();
        d.pinned = pinned.data();
        d.faces = F ? faces.data() : nullptr;
        d.face_dm_inv = F ? faceDmInv.data() : nullptr;
        d.face_area = F ? faceArea.data() : nullptr;
        d.hinges = H ? hinges.data() : nullptr;
        d.hinge_weight = H ? hingeWeight.data() : nullptr;
        d.csr_row_ptr = csrRowPtr.data();
        d.csr_neighbors = csrNeighbors.data();
        d.csr_nnz = uint32_t(csrNeighbors.size());
        d.cluster_id = clusterId.data();
        d.cluster_inv_size = clusterInvSize.data();
        d.coarse_row_ptr = coarseRowPtr.data();
        d.coarse_neighbors = coarseNeighbors.data();
        d.coarse_nnz = uint32_t(coarseNeighbors.size());
        d.num_tets = T;
        d.tets = T ? tets.data() : nullptr;
        d.tet_dm_inv = T ? tetDmInv.data() : nullptr;
        d.tet_mat = T ? tetMat.data() : nullptr;
        d.num_supers = S;
        d.super_id = S ? superId.data() : nullptr;
        d.super_inv_size = S ? superInvSize.data() : nullptr;
        d.super_row_ptr = S ? superRowPtr.data() : nullptr;
        d.super_neighbors = S ? superNeighbors.data() : nullptr;
        d.super_nnz = S ? uint32_t(superNeighbors.size()) : 0u;
        d.num_edges = E;
        d.edges = E ? edges.data() : nullptr;
        d.rest_pos = restPos.data();
        d.rest_excl_r2 = restExclR2;
        d.num_rigid_bodies = hasGpuRigid ? uint32_t(rigidBodies.size() / 20) : 0u;
        d.rigid_bodies = (d.num_rigid_bodies > 0) ? rigidBodies.data() : nullptr;
        d.voxel_sdf_res = voxelSdfRes;
        d.voxel_sdf_f16 = (voxelSdfRes > 0 && !voxelSdfF16.empty()) ? voxelSdfF16.data() : nullptr;
        std::memcpy(d.voxel_sdf_bmin, voxelBmin, 12);
        std::memcpy(d.voxel_sdf_bmax, voxelBmax, 12);
        d.num_rod_segs = uint32_t(rodSegs.size() / 2);
        d.rod_segs = d.num_rod_segs ? rodSegs.data() : nullptr;
        d.rod_seg_meta = d.num_rod_segs ? rodSegMeta.data() : nullptr;
        d.num_rod_bends = uint32_t(rodBends.size() / 4);
        d.rod_bends = d.num_rod_bends ? rodBends.data() : nullptr;
        d.rod_bend_meta = d.num_rod_bends ? rodBendMeta.data() : nullptr;
        d.num_strands = numStrands;
        d.nodes_per_strand = nodesPerStrand;
        if (!shots.empty()) {
            d.verts_per_body = shots.front().count;
            d.tets_per_body = shots.front().tetCount;
            const char* scale = std::getenv("TINYNEDO_VK_PLAYGROUND_SCALE");
            if (!scale || !std::strcmp(scale, "body-rms")) d.scale_mode = TINYNEDO_VK_SCALE_BODY_RMS;
            else if (!std::strcmp(scale, "scene")) d.scale_mode = TINYNEDO_VK_SCALE_SCENE;
            else if (!std::strcmp(scale, "body")) d.scale_mode = TINYNEDO_VK_SCALE_BODY;
            else if (!std::strcmp(scale, "body-rms-stop")) d.scale_mode = TINYNEDO_VK_SCALE_BODY_RMS_STOP;
            else {
                std::fprintf(stderr, "Invalid TINYNEDO_VK_PLAYGROUND_SCALE=%s; expected scene, body, body-rms or body-rms-stop.\n", scale);
                std::abort();
            }
        }
        return d;
    }
};

// Build BFS ~16-node coarse graph with self-loops (exact port of mesh.js::buildCoarseGraph)
inline void buildCoarseGraph(
    uint32_t numNodes,
    const std::vector<uint32_t>& rowPtr,
    const std::vector<uint32_t>& nbrs,
    uint32_t targetSize,
    uint32_t& outC,
    std::vector<uint32_t>& outId,
    std::vector<float>& outInvSize,
    std::vector<uint32_t>& outRowPtr,
    std::vector<uint32_t>& outNbrs
) {
    outId.assign(numNodes, 0xffffffffu);
    std::vector<uint32_t> sizes;
    std::vector<uint32_t> q(numNodes);

    for (uint32_t seed = 0; seed < numNodes; ++seed) {
        if (outId[seed] != 0xffffffffu) continue;
        uint32_t cid = uint32_t(sizes.size());
        uint32_t qh = 0, qt = 0, sz = 1;
        outId[seed] = cid;
        q[qt++] = seed;
        while (qh < qt && sz < targetSize) {
            uint32_t u = q[qh++];
            for (uint32_t k = rowPtr[u]; k < rowPtr[u + 1] && sz < targetSize; ++k) {
                uint32_t nb = nbrs[k];
                if (outId[nb] == 0xffffffffu) {
                    outId[nb] = cid;
                    q[qt++] = nb;
                    sz++;
                }
            }
        }
        sizes.push_back(sz);
    }

    outC = std::max(1u, uint32_t(sizes.size()));
    outInvSize.resize(outC);
    for (uint32_t c = 0; c < outC; ++c) outInvSize[c] = 1.0f / float(std::max(sizes[c], 1u));

    std::vector<std::set<uint32_t>> cSets(outC);
    for (uint32_t c = 0; c < outC; ++c) cSets[c].insert(c);
    for (uint32_t u = 0; u < numNodes; ++u) {
        uint32_t cu = outId[u];
        for (uint32_t k = rowPtr[u]; k < rowPtr[u + 1]; ++k) {
            uint32_t cv = outId[nbrs[k]];
            cSets[cu].insert(cv);
            cSets[cv].insert(cu);
        }
    }

    outRowPtr.resize(outC + 1);
    outNbrs.clear();
    for (uint32_t c = 0; c < outC; ++c) {
        outRowPtr[c] = uint32_t(outNbrs.size());
        for (uint32_t nb : cSets[c]) outNbrs.push_back(nb);
    }
    outRowPtr[outC] = uint32_t(outNbrs.size());
}

// examples/three: shoulder pins and collision capsules share the same walking rig.
inline void poseCape(BuiltScene& sc, float time, std::vector<float>* pins) {
    float phase = time * 3.2f, stride = std::sin(phase);
    float yaw = std::sin(time * 0.65f) * 0.55f;
    float roll = stride * 0.05f, pitch = 0.08f + std::cos(phase * 2) * 0.025f;
    auto root = [&](Vec3 v) -> Vec3 {
        return {v.x*std::cos(yaw) + v.z*std::sin(yaw), v.y + std::abs(stride)*0.045f,
                v.z*std::cos(yaw) - v.x*std::sin(yaw)};
    };
    auto torso = [&](float x, float y, float z) {
        float h = x*std::sin(roll) + y*std::cos(roll);
        return root({x*std::cos(roll) - y*std::sin(roll),
                     1.05f + h*std::cos(pitch) - z*std::sin(pitch),
                     h*std::sin(pitch) + z*std::cos(pitch)});
    };
    auto capsule = [&](int index, Vec3 a, Vec3 b, float radius) {
        auto& cap = sc.capsules[index];
        Vec3 prev{cap.p0[0]+cap.p1[0], cap.p0[1]+cap.p1[1], cap.p0[2]+cap.p1[2]};
        Vec3 velocity = time > 0 ? (a + b - prev) * 30.0f : Vec3{};
        cap = {{a.x,a.y,a.z}, radius, {b.x,b.y,b.z}, 0, {velocity.x,velocity.y,velocity.z}, 0};
    };
    capsule(0, torso(0,0.02f,0), torso(0,0.36f,0), 0.162f);
    capsule(1, torso(-0.18f,0.36f,0), torso(0.18f,0.36f,0), 0.085f);
    Vec3 head = torso(0,0.56f,0.02f);
    capsule(2, head, head, 0.125f);
    for (int side = 0; side < 2; ++side) {
        float angle = (side ? -0.48f : 0.48f) * stride;
        auto leg = [&](float y) {
            return root({side ? 0.095f : -0.095f, 0.96f + y*std::cos(angle), y*std::sin(angle)});
        };
        capsule(3+2*side, leg(-0.05f), leg(-0.39f), 0.088f);
        capsule(4+2*side, leg(-0.45f), leg(-0.79f), 0.075f);
    }
    if (!pins) return;
    pins->assign(sc.N * 4, 0);
    for (uint32_t i = 0; i < sc.N; ++i) {
        if (!sc.pinned[i]) continue;
        const float* rest = sc.positions.data() + i * 4;
        Vec3 q = torso(rest[0], rest[1]-1.05f, rest[2]);
        float* target = pins->data() + i * 4;
        target[0] = q.x; target[1] = q.y; target[2] = q.z; target[3] = 1;
    }
}

// Match smoke.js: self first, then -/+ neighbors in axis order at every level.
inline BuiltScene buildSmokeGrid(bool volume) {
    BuiltScene sc{};
    sc.id = volume ? "smoke3d" : "smoke2d";
    sc.isSmoke = true;
    sc.smoke = tn_smoke::Params(volume);
    sc.defaultSubsteps = 1;
    sc.defaultIters = 6;
    sc.defaultEE = false;
    const uint32_t step = volume ? 2 : 4;
    auto count = [=](uint32_t n) { return n * n * (volume ? n : 1u); };
    auto level = [&](uint32_t n, std::vector<uint32_t>& rows, std::vector<uint32_t>& neighbors,
                     std::vector<uint32_t>* parent, std::vector<float>* inv) {
        const uint32_t m = n / step;
        if (inv) inv->assign(count(m), 1.0f / count(step));
        for (uint32_t i = 0; i < count(n); ++i) {
            uint32_t x = i % n, y = (i / n) % n, z = i / (n * n);
            rows.push_back(uint32_t(neighbors.size()));
            neighbors.push_back(i);
            if (x) neighbors.push_back(i - 1);
            if (x + 1 < n) neighbors.push_back(i + 1);
            if (y) neighbors.push_back(i - n);
            if (y + 1 < n) neighbors.push_back(i + n);
            if (z) neighbors.push_back(i - n * n);
            if (volume && z + 1 < n) neighbors.push_back(i + n * n);
            if (parent) parent->push_back(((z / step) * m + y / step) * m + x / step);
        }
        rows.push_back(uint32_t(neighbors.size()));
    };
    const uint32_t n = sc.smoke.nx;
    level(n, sc.csrRowPtr, sc.csrNeighbors, &sc.clusterId, &sc.clusterInvSize);
    level(n / step, sc.coarseRowPtr, sc.coarseNeighbors, &sc.superId, &sc.superInvSize);
    level(n / step / step, sc.superRowPtr, sc.superNeighbors, nullptr, nullptr);
    sc.N = count(n);
    sc.C = count(n / step);
    sc.S = count(n / step / step);
    sc.positions.resize(sc.N * 4);
    sc.pinned.resize(sc.N);
    return sc;
}

inline void buildPlaygroundGround(BuiltScene& sc, const Playground& play) {
    if (play.terrain == 0) return;
    sc.floorY = -2.0f;
    constexpr uint32_t res = 96;
    sc.voxelSdfRes = res;
    sc.voxelBmin[0] = sc.voxelBmin[2] = -5;
    sc.voxelBmax[0] = sc.voxelBmax[2] = 5;
    sc.voxelBmin[1] = -1.5f;
    sc.voxelBmax[1] = 1.5f;
    sc.voxelSdfF16.resize(res * res * res * 4);
    size_t out = 0;
    // Use the same cross-sections for the ground mesh and the filtered SDF.
    auto section = [&](uint32_t i, float x) {
        float z = -5 + (i + 0.5f) * (10.0f / res);
        auto [h, slope] = play.profile(z);
        Vec3 n = vnorm({0, 1, -slope});
        return std::array<float, 6>{x, h, z, n.x, n.y, n.z};
    };
    for (uint32_t i = 0; i < res; ++i) {
        auto row = section(i, 0);
        for (uint32_t j = 0; j < res; ++j) {
            float y = -1.5f + (j + 0.5f) * (3.0f / res);
            uint16_t d = float32ToFloat16((y - row[1]) * row[4]);
            for (uint32_t k = 0; k < res; ++k) {
                sc.voxelSdfF16[out++] = 0;
                sc.voxelSdfF16[out++] = float32ToFloat16(row[4]);
                sc.voxelSdfF16[out++] = float32ToFloat16(row[5]);
                sc.voxelSdfF16[out++] = d;
            }
        }
        if (i == 0) continue;
        auto a = section(i - 1, -4.9f), b = section(i - 1, 4.9f);
        auto c = section(i, -4.9f), d = section(i, 4.9f);
        for (auto v : {a, c, b, b, c, d})
            sc.sdfMeshVerts.insert(sc.sdfMeshVerts.end(), v.begin(), v.end());
    }
}

inline void launchShot(TinyNedoVulkanSolver* solver, BuiltScene& sc, int shape, Vec3 origin, Vec3 velocity,
                       float mass, CageBinding* renderBindings = nullptr) {
    // The first three rest meshes are templates with identical lattice connectivity.
    // Allocate in order so dormant slots never contribute to the learned global scale.
    const auto& src = sc.shots.at(shape);
    const auto& slot = sc.shots.at(sc.nextShot);
    std::vector<float> pos(slot.count * 4), vel(slot.count * 4), rest(slot.count * 4);
    float total = 0;
    for (uint32_t i = src.first; i < src.first + src.count; ++i) total += sc.positions[i * 4 + 3];
    for (uint32_t i = 0; i < slot.count; ++i) {
        const float* p = &sc.restPos[(src.first + i) * 4];
        rest[4*i] = p[0]; rest[4*i+1] = p[1]; rest[4*i+2] = p[2];
        rest[4*i+3] = sc.restPos[slot.first * 4 + 3];
        pos[4*i] = origin.x + p[0]; pos[4*i+1] = origin.y + p[1]; pos[4*i+2] = origin.z + p[2];
        pos[4*i+3] = mass * sc.positions[(src.first + i) * 4 + 3] / total;
        vel[4*i] = velocity.x; vel[4*i+1] = velocity.y; vel[4*i+2] = velocity.z;
    }
    tinynedo_vulkan_reset_tet_body(solver, slot.first, slot.count, pos.data(), vel.data(), rest.data(),
        slot.firstTet, slot.tetCount, sc.tetDmInv.data() + src.firstTet * 12, sc.tetMat.data() + src.firstTet * 4);
    // Spheres smooth across lattice edges that are sharp creases on the box shapes.
    if (renderBindings) {
        for (uint32_t i = 0; i < src.midCount; ++i) {
            auto binding = sc.fineBindings[src.firstMid + i];
            for (auto& index : binding.idx) index = slot.first + (index - src.first);
            renderBindings[slot.firstMid + i] = binding;
        }
    }
    sc.nextShot = (sc.nextShot + 1) % sc.shots.size();
    if (sc.inactiveTail) sc.inactiveTail -= slot.count;
}

inline BuiltScene buildPresetScene(const std::string& preset, const Playground& play = {}) {
    if (preset == "smoke2d" || preset == "smoke3d") return buildSmokeGrid(preset == "smoke3d");
    BuiltScene sc;
    sc.id = preset;

    static const float LAYER_PALETTE[3][3] = {
        {0.82f, 0.36f, 0.28f}, // Terracotta
        {0.32f, 0.56f, 0.80f}, // Studio cobalt
        {0.88f, 0.84f, 0.74f}, // Warm linen ivory
    };

    struct FaceRec { uint32_t a, b, c; bool isCloth; };
    struct TetRec  { uint32_t v[4]; float E, nu; };
    std::vector<FaceRec> faceList;
    std::vector<TetRec> tetList;
    std::vector<std::pair<uint32_t, uint32_t>> graphEdges;
    uint32_t layerCounter = 0;
    uint32_t clusterOffset = 0;
    float maxEdgeStep = 0.036f;

    auto getP = [&](uint32_t i) -> Vec3 {
        return {sc.positions[i * 4 + 0], sc.positions[i * 4 + 1], sc.positions[i * 4 + 2]};
    };

    auto addClothGrid = [&](
        uint32_t nx, uint32_t ny, float sizeX, float sizeY, float y0,
        bool vertical, const float color[3],
        auto pinFn, float density = 0.22f, float yaw = 0.0f, float scale = 1.0f
    ) {
        uint32_t vOff = uint32_t(sc.positions.size() / 4);
        uint32_t layerId = layerCounter++;
        const uint32_t patch = 4;
        uint32_t cx = (nx + patch - 1) / patch, cy = (ny + patch - 1) / patch;
        float cosY = std::cos(yaw), sinY = std::sin(yaw);
        maxEdgeStep = std::max({maxEdgeStep, (sizeX * scale) / float(nx - 1), (sizeY * scale) / float(ny - 1)});

        for (uint32_t ix = 0; ix < nx; ++ix) {
            for (uint32_t iz = 0; iz < ny; ++iz) {
                float u = float(ix) / float(nx - 1) - 0.5f;
                float w = float(iz) / float(ny - 1) - 0.5f;
                float px, py, pz;
                if (!vertical) {
                    float rx = u * sizeX * scale;
                    float rz = w * sizeY * scale;
                    px = cosY * rx - sinY * rz;
                    py = y0;
                    pz = sinY * rx + cosY * rz;
                } else if (preset == "cape_walk") {
                    float t = w + 0.5f;
                    px = u * sizeX * (0.56f + 0.58f*t);
                    py = y0 - t*sizeY;
                    pz = -0.175f - 0.03f*std::sin(t*3.14159265f);
                } else {
                    px = u * sizeX * scale;
                    py = y0 - (float(iz) / float(ny - 1)) * sizeY * scale;
                    pz = 0.02f * std::sin(u * 6.0f);
                }
                sc.positions.insert(sc.positions.end(), {px, py, pz, 0.0f});
                sc.restPos.insert(sc.restPos.end(), {px, py, pz, float(layerId)});
                sc.pinned.push_back(pinFn(ix, iz, nx, ny) ? 1.0f : 0.0f);
                sc.vertMeta.insert(sc.vertMeta.end(), {color[0], color[1], color[2], 0.5f});
                sc.clusterId.push_back(clusterOffset + (ix / patch) * cy + (iz / patch));
            }
        }
        clusterOffset += cx * cy;

        std::vector<std::array<uint32_t, 3>> localFaces;
        for (uint32_t ix = 0; ix < nx - 1; ++ix) {
            for (uint32_t iz = 0; iz < ny - 1; ++iz) {
                uint32_t i00 = vOff + ix * ny + iz;
                uint32_t i10 = vOff + (ix + 1) * ny + iz;
                uint32_t i01 = vOff + ix * ny + (iz + 1);
                uint32_t i11 = vOff + (ix + 1) * ny + (iz + 1);
                if ((ix + iz) % 2 == 0) {
                    localFaces.push_back({i00, i10, i11});
                    localFaces.push_back({i00, i11, i01});
                } else {
                    localFaces.push_back({i00, i10, i01});
                    localFaces.push_back({i10, i11, i01});
                }
            }
        }
        for (auto& lf : localFaces) {
            faceList.push_back({lf[0], lf[1], lf[2], true});
            float area = std::max(0.5f * vlen(vcross(getP(lf[1]) - getP(lf[0]), getP(lf[2]) - getP(lf[0]))), 1e-8f);
            float m3 = (area / 3.0f) * density;
            sc.positions[lf[0] * 4 + 3] += m3;
            sc.positions[lf[1] * 4 + 3] += m3;
            sc.positions[lf[2] * 4 + 3] += m3;
        }
        for (uint32_t i = vOff; i < sc.positions.size() / 4; ++i) {
            sc.positions[i * 4 + 3] = std::max(sc.positions[i * 4 + 3], 1e-5f);
        }
    };

    auto addTetCube = [&](
        uint32_t nx, uint32_t ny, uint32_t nz,
        float sizeX, float sizeY, float sizeZ,
        Vec3 center, float density, float E_outer, float E_core, float nu,
        const float outerCol[3], const float coreCol[3], Vec3 tilt, bool sphere = false
    ) {
        uint32_t vOff = uint32_t(sc.positions.size() / 4);
        uint32_t layerId = layerCounter++;
        const uint32_t patch = 2;
        uint32_t cy = (ny + patch - 1) / patch, cz = (nz + patch - 1) / patch;
        Vec3 ax, ay, az;
        eulerBasis(tilt.x, tilt.y, tilt.z, ax, ay, az);
        maxEdgeStep = std::max({maxEdgeStep, sizeX / float(nx - 1), sizeY / float(ny - 1), sizeZ / float(nz - 1)});

        auto idx = [&](uint32_t i, uint32_t j, uint32_t k) {
            return vOff + i * (ny * nz) + j * nz + k;
        };

        for (uint32_t i = 0; i < nx; ++i) {
            for (uint32_t j = 0; j < ny; ++j) {
                for (uint32_t k = 0; k < nz; ++k) {
                    float lx = (float(i) / float(nx - 1) - 0.5f) * sizeX;
                    float ly = (float(j) / float(ny - 1) - 0.5f) * sizeY;
                    float lz = (float(k) / float(nz - 1) - 0.5f) * sizeZ;
                    Vec3 p = center + ax * lx + ay * ly + az * lz;
                    if (sphere) {
                        // Map concentric cube shells onto spheres before computing rest volumes.
                        Vec3 local{lx, ly, lz};
                        p = center + vnorm(local) * std::max({std::abs(lx), std::abs(ly), std::abs(lz)});
                    }
                    sc.positions.insert(sc.positions.end(), {p.x, p.y, p.z, 0.0f});
                    sc.restPos.insert(sc.restPos.end(), {p.x, p.y, p.z, float(layerId)});
                    sc.pinned.push_back(0.0f);
                    float rx = float(i) / float(nx - 1) - 0.5f;
                    float ry = float(j) / float(ny - 1) - 0.5f;
                    float rz = float(k) / float(nz - 1) - 0.5f;
                    float radial = std::sqrt(rx * rx + ry * ry + rz * rz);
                    float blend = std::clamp((radial - 0.22f) * 2.5f, 0.0f, 1.0f);
                    float cr = coreCol[0] * (1.0f - blend) + outerCol[0] * blend;
                    float cg = coreCol[1] * (1.0f - blend) + outerCol[1] * blend;
                    float cb = coreCol[2] * (1.0f - blend) + outerCol[2] * blend;
                    sc.vertMeta.insert(sc.vertMeta.end(), {cr, cg, cb, 0.92f});
                    sc.clusterId.push_back(clusterOffset + (i / patch) * (cy * cz) + (j / patch) * cz + (k / patch));
                }
            }
        }
        clusterOffset += ((nx + patch - 1) / patch) * cy * cz;

        struct BFace { uint32_t a, b, c, opp, count; };
        std::map<std::array<uint32_t, 3>, BFace> bFaceMap;

        auto regTet = [&](uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
            Vec3 p0 = getP(v0), p1 = getP(v1), p2 = getP(v2), p3 = getP(v3);
            float det = vdot(p1 - p0, vcross(p2 - p0, p3 - p0));
            if (det < 0.0f) { std::swap(v1, v2); std::swap(p1, p2); det = -det; }
            float vol = std::max(det / 6.0f, 1e-8f);
            Vec3 c = (p0 + p1 + p2 + p3) * 0.25f - center;
            float rNorm = std::sqrt(
                (c.x / (sizeX * 0.5f)) * (c.x / (sizeX * 0.5f)) +
                (c.y / (sizeY * 0.5f)) * (c.y / (sizeY * 0.5f)) +
                (c.z / (sizeZ * 0.5f)) * (c.z / (sizeZ * 0.5f))
            );
            float E = (rNorm < 0.52f) ? E_core : E_outer;
            tetList.push_back({{v0, v1, v2, v3}, E, nu});

            float mShare = (vol * density) * 0.25f;
            sc.positions[v0 * 4 + 3] += mShare;
            sc.positions[v1 * 4 + 3] += mShare;
            sc.positions[v2 * 4 + 3] += mShare;
            sc.positions[v3 * 4 + 3] += mShare;

            uint32_t vs[4] = {v0, v1, v2, v3};
            for (int a = 0; a < 4; ++a)
                for (int b = a + 1; b < 4; ++b)
                    graphEdges.push_back({vs[a], vs[b]});

            uint32_t tFaces[4][4] = {
                {v0, v1, v2, v3}, {v0, v3, v1, v2}, {v0, v2, v3, v1}, {v1, v3, v2, v0}
            };
            for (int f = 0; f < 4; ++f) {
                std::array<uint32_t, 3> key = {tFaces[f][0], tFaces[f][1], tFaces[f][2]};
                std::sort(key.begin(), key.end());
                auto it = bFaceMap.find(key);
                if (it != bFaceMap.end()) it->second.count++;
                else bFaceMap[key] = {tFaces[f][0], tFaces[f][1], tFaces[f][2], tFaces[f][3], 1};
            }
        };

        for (uint32_t i = 0; i < nx - 1; ++i) {
            for (uint32_t j = 0; j < ny - 1; ++j) {
                for (uint32_t k = 0; k < nz - 1; ++k) {
                    uint32_t v000 = idx(i, j, k),     v100 = idx(i + 1, j, k);
                    uint32_t v010 = idx(i, j + 1, k), v110 = idx(i + 1, j + 1, k);
                    uint32_t v001 = idx(i, j, k + 1), v101 = idx(i + 1, j, k + 1);
                    uint32_t v011 = idx(i, j + 1, k + 1), v111 = idx(i + 1, j + 1, k + 1);
                    if ((i + j + k) % 2 == 0) {
                        regTet(v000, v100, v110, v101); regTet(v000, v110, v010, v011);
                        regTet(v000, v001, v101, v011); regTet(v111, v110, v101, v011);
                        regTet(v000, v110, v101, v011);
                    } else {
                        regTet(v100, v110, v010, v111); regTet(v000, v100, v010, v001);
                        regTet(v100, v101, v111, v001); regTet(v010, v011, v111, v001);
                        regTet(v100, v010, v111, v001);
                    }
                }
            }
        }
        for (uint32_t i = vOff; i < sc.positions.size() / 4; ++i) {
            sc.positions[i * 4 + 3] = std::max(sc.positions[i * 4 + 3], 1e-4f);
        }
        for (auto& kv : bFaceMap) {
            auto bf = kv.second;
            if (bf.count != 1) continue;
            Vec3 pa = getP(bf.a), pb = getP(bf.b), pc = getP(bf.c), po = getP(bf.opp);
            Vec3 n = vcross(pb - pa, pc - pa);
            if (vdot(n, pa - po) < 0.0f) std::swap(bf.b, bf.c);
            faceList.push_back({bf.a, bf.b, bf.c, false});
        }
    };

    auto noPin = [](uint32_t, uint32_t, uint32_t, uint32_t) { return false; };

    // --- Scene Presets (exact match to demo.js) ---
    if (preset == "sphere3") {
        sc.title = "3-Layer Sphere";
        sc.sphere = {0.0f, 0.23f, 0.0f, 0.21f, 0, 0, 0, true, false};
        sc.mu = 24.0f; sc.ka = 40.0f; sc.kb = 1.8e-3f; sc.friction = 0.72f; sc.damping = 0.55f;
        for (int l = 0; l < 3; ++l) {
            addClothGrid(27, 27, 1.02f, 1.02f, 0.46f + l * 0.015f, false,
                         LAYER_PALETTE[l], noPin, 0.22f, l * 0.26f, 1.0f - l * 0.08f);
        }
    } else if (preset == "trampoline") {
        sc.title = "Cloth + Jelly";
        sc.mu = 52.0f; sc.ka = 85.0f; sc.kb = 2.4e-3f; sc.friction = 0.60f; sc.damping = 0.55f;
        sc.contactK = 6500.0f; sc.sdfK = 8000.0f; sc.contactR = 0.010f; sc.queryRadius = 0.024f;
        float clothCol[3] = {0.34f, 0.56f, 0.82f};
        float jOut[3] = {0.92f, 0.42f, 0.32f}, jCore[3] = {1.0f, 0.78f, 0.32f};
        addClothGrid(25, 25, 1.12f, 1.12f, 0.34f, false, clothCol,
            [](uint32_t ix, uint32_t iz, uint32_t nx, uint32_t ny) {
                return (ix <= 1 || ix >= nx - 2) && (iz <= 1 || iz >= ny - 2);
            }, 0.32f);
        addTetCube(6, 6, 6, 0.28f, 0.28f, 0.28f, {0.0f, 0.64f, 0.0f},
                   42.0f, 5200.0f, 52000.0f, 0.36f, jOut, jCore, {0.22f, 0.45f, -0.18f});
    } else if (preset == "jelly") {
        sc.title = "Soft Jelly";
        sc.friction = 0.25f; sc.damping = 0.22f; sc.contactK = 8000.0f; sc.sdfK = 28000.0f; sc.contactR = 0.009f;
        sc.box = {true, 0.05f, 0.14f, 0.0f, 0.26f, 0.07f, 0.26f, 0.12f, 0.35f, -0.34f, false};
        float jOut[3] = {0.20f, 0.80f, 0.64f}, jCore[3] = {0.95f, 0.68f, 0.25f};
        addTetCube(8, 8, 8, 0.34f, 0.34f, 0.34f, {-0.04f, 0.72f, 0.0f},
                   520.0f, 4800.0f, 48000.0f, 0.37f, jOut, jCore, {0.24f, 0.55f, -0.18f});
    } else if (preset == "playground") {
        sc.title = "Jelly Playground";
        sc.defaultSubsteps = 3;
        sc.defaultIters = 6;
        sc.damping = 0.26f;
        sc.contactK = 18000;
        sc.sdfK = 28000;
        sc.contactR = 0.009f;
        sc.queryRadius = 0.11f; // DAT allows 0.425 * radius per 1/180 s substep.
        buildPlaygroundGround(sc, play);
        const float colors[][3] = {{0.08f, 0.84f, 0.62f}, {0.10f, 0.45f, 1.0f},
                                    {0.56f, 0.22f, 0.94f}, {0.97f, 0.20f, 0.42f}};
        int n = play.groundOnly ? 0 : std::clamp(play.grid, 1, Playground::maxGrid);
        for (int row = 0; row < n; ++row) {
            float z = (row - (n - 1) * 0.5f) * 0.24f;
            auto [height, slope] = play.profile(z);
            Vec3 normal = vnorm({0, 1, -slope});
            for (int col = 0; col < n; ++col) {
                float x = (col - (n - 1) * 0.5f) * 0.24f;
                Vec3 center = Vec3{x, height, z} + normal * (play.terrain == 3 ? 0.098f : 0.092f);
                auto color = colors[(row + col) % 4];
                addTetCube(4, 4, 4, 0.17f, 0.17f, 0.17f, center, 220, 4800, 18000, 0.37f,
                           color, color, {-std::atan(slope), 0, 0});
            }
        }
        // Keep unused shots pinned beyond the far plane. Reuse their topology on launch.
        const Vec3 sizes[] = {{0.19f, 0.19f, 0.19f}, {0.15f, 0.15f, 0.15f}, {0.24f, 0.11f, 0.13f}};
        const float gold[] = {1.0f, 0.55f, 0.055f};
        float stiffness = play.groundOnly ? 4800.0f : 22000.0f;
        for (int k = 0; k < Playground::maxShots; ++k) {
            Vec3 size = sizes[k < 3 ? k : 1];
            uint32_t first = uint32_t(sc.pinned.size()), tet = uint32_t(tetList.size());
            addTetCube(4, 4, 4, size.x, size.y, size.z, {}, 300, stiffness, stiffness * 2, 0.36f,
                       gold, gold, {}, k == 0);
            std::fill(sc.pinned.begin() + first, sc.pinned.end(), 1.0f);
            sc.shots.push_back({first, uint32_t(sc.pinned.size()) - first, tet, uint32_t(tetList.size()) - tet});
            sc.inactiveTail += sc.shots.back().count;
        }
    } else if (preset == "abd_box") {
        sc.title = "ABD Box + Cloth";
        sc.mu = 24.0f; sc.ka = 42.0f; sc.kb = 1.6e-3f; sc.friction = 0.68f;
        sc.box = {true, 0.0f, 0.20f, 0.0f, 0.22f, 0.16f, 0.22f, 0.18f, 0.42f, 0.10f, true};
        for (int l = 0; l < 2; ++l) {
            addClothGrid(25, 25, 1.04f, 1.04f, 0.44f + l * 0.016f, false,
                         LAYER_PALETTE[l + 1], noPin, 0.22f, l * 0.32f, 1.0f - l * 0.08f);
        }
    } else if (preset == "pull") {
        sc.title = "Cloth Table";
        sc.sphere = {0.0f, 0.08f, 0.0f, 0.14f, 0, 0, 0, false, false};
        sc.mu = 20.0f; sc.ka = 32.0f; sc.kb = 1.2e-3f; sc.friction = 0.55f;
        addClothGrid(37, 37, 1.10f, 1.10f, 0.28f, false, LAYER_PALETTE[0], noPin);
    } else if (preset == "hammock2way") {
        sc.title = "2-Way Rigid";
        sc.mu = 64.0f; sc.ka = 96.0f; sc.kb = 2.0e-3f; sc.friction = 0.62f; sc.damping = 0.36f;
        sc.contactK = 5500.0f; sc.sdfK = 8500.0f; sc.contactR = 0.011f; sc.queryRadius = 0.022f;
        float col[3] = {0.30f, 0.54f, 0.82f};
        addClothGrid(27, 27, 1.16f, 0.90f, 0.36f, false, col,
            [](uint32_t ix, uint32_t iz, uint32_t nx, uint32_t ny) {
                return (ix == 0 || ix == nx - 1) &&
                       (iz <= 3 || iz >= ny - 4 || std::abs(int(iz) - int((ny - 1) / 2)) <= 2);
            }, 0.28f);
        sc.hasGpuRigid = true;
        float qx = 0.14f, qy = 0.24f, qz = -0.09f, qw = 0.95f;
        float ql = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        qx /= ql; qy /= ql; qz /= ql; qw /= ql;
        sc.rigidBodies = {
            0.04f, 0.68f, 0.02f, 1.0f / 0.95f,
            0.0f,  0.0f,  0.0f,  0.14f,
            qx,    qy,    qz,    qw,
            0.0f,  0.0f,  0.0f,  1.0f / 0.022f,
            0.14f, 0.095f, 0.14f, 2.0f
        };
    } else if (preset == "torusknot") {
        sc.title = "Torus-Knot SDF";
        sc.mu = 22.0f; sc.ka = 36.0f; sc.kb = 1.3e-3f; sc.friction = 0.48f; sc.damping = 0.46f;
        sc.contactK = 3600.0f; sc.sdfK = 7500.0f; sc.contactR = 0.011f; sc.queryRadius = 0.022f;
        addClothGrid(33, 33, 0.94f, 0.94f, 0.54f, false, LAYER_PALETTE[0], noPin, 0.21f);
        sc.voxelSdfRes = 64u;
        buildTorusKnotVoxelSdf(sc.voxelSdfRes, sc.voxelSdfF16, sc.voxelBmin, sc.voxelBmax);
        sc.sdfMeshVerts = buildTorusKnotRenderMesh(128u, 20u);
    } else if (preset == "tear") {
        sc.title = "Tearable Silk";
        sc.enableTear = true; sc.enablePlastic = true;
        sc.yieldThresh = 1.18f; sc.yieldRate = 0.22f; sc.tearThresh = 1.55f; sc.minDmScale = 0.25f;
        sc.mu = 28.0f; sc.ka = 44.0f; sc.kb = 1.3e-3f; sc.friction = 0.42f; sc.damping = 0.32f;
        sc.contactK = 4500.0f; sc.sdfK = 14000.0f; sc.contactR = 0.010f; sc.queryRadius = 0.022f;
        sc.sphere = {0.0f, 0.62f, 0.0f, 0.14f, 0.0f, -0.8f, 0.0f, false, false, true};
        float col[3] = {0.88f, 0.28f, 0.36f};
        addClothGrid(31, 31, 1.00f, 1.00f, 0.36f, false, col,
            [](uint32_t ix, uint32_t iz, uint32_t nx, uint32_t ny) {
                return ix == 0 || ix == nx - 1 || iz == 0 || iz == ny - 1;
            }, 0.18f);
    } else if (preset == "rl_fold") {
        sc.title = "RL Cloth Fold";
        sc.isRlFold = true;
        sc.rlGripV0 = 0u;
        sc.rlGripV1 = 15u * 16u;
        sc.mu = 30.0f; sc.ka = 36.0f; sc.kb = 1.2e-3f; sc.friction = 0.52f; sc.damping = 0.46f;
        sc.contactK = 4200.0f; sc.sdfK = 6000.0f; sc.contactR = 0.009f; sc.queryRadius = 0.020f;
        float col[3] = {0.22f, 0.76f, 0.62f};
        addClothGrid(16, 16, 0.60f, 0.60f, 0.03f, false, col,
            [](uint32_t ix, uint32_t iz, uint32_t nx, uint32_t) {
                return iz == 0 && (ix == 0 || ix == nx - 1);
            }, 0.28f);
    } else if (preset == "hair_rods") {
        sc.title = "Hair / Rods";
        sc.hasRods = true;
        sc.numStrands = 96u;
        sc.nodesPerStrand = 20u;
        sc.rodWindDrag = 0.28f;
        sc.defaultWind[0] = 1.8f; sc.defaultWind[1] = 0.0f; sc.defaultWind[2] = 0.4f;
        sc.defaultWindDrag = 0.28f;
        sc.mu = 20.0f; sc.ka = 30.0f; sc.kb = 1.0e-3f; sc.friction = 0.35f; sc.damping = 0.42f;
        sc.contactK = 3200.0f; sc.sdfK = 9000.0f; sc.contactR = 0.0085f; sc.queryRadius = 0.018f;
        sc.sphere = {0.0f, 0.34f, 0.0f, 0.18f, 0.0f, 0.0f, 0.0f, true, false, false};
        const float segLen = 0.021f;
        const float rootR = sc.sphere.r + 0.004f;
        for (uint32_t s = 0; s < sc.numStrands; ++s) {
            float u = (float(s) + 0.5f) / float(sc.numStrands);
            float theta = 0.12f + 1.06f * std::sqrt(u);
            float phi = float(s) * 2.39996323f;
            float rx = std::sin(theta) * std::cos(phi);
            float ry = std::cos(theta);
            float rz = std::sin(theta) * std::sin(phi);
            uint32_t vBase = uint32_t(sc.positions.size() / 4);
            sc.hairRoots.push_back({vBase, rootR, theta, phi});
            float tint = 0.85f + 0.25f * std::sin(float(s) * 1.7f);
            for (uint32_t k = 0; k < sc.nodesPerStrand; ++k) {
                float t = float(k) / float(sc.nodesPerStrand - 1);
                float outD = rootR + 0.015f * float(k) * segLen;
                float px = sc.sphere.x + rx * outD + rx * 0.22f * float(k) * segLen;
                float py = sc.sphere.y + ry * rootR - float(k) * segLen * (0.88f + 0.12f * (1.0f - ry));
                float pz = sc.sphere.z + rz * outD + rz * 0.22f * float(k) * segLen;
                float mass = 0.0012f * (1.0f - 0.35f * t);
                sc.positions.insert(sc.positions.end(), {px, py, pz, mass});
                sc.restPos.insert(sc.restPos.end(), {px, py, pz, float(s)});
                sc.pinned.push_back(k == 0 ? 1.0f : 0.0f);
                float cr = std::min(1.0f, (0.42f + 0.30f * t) * tint);
                float cg = std::min(1.0f, (0.24f + 0.22f * t) * tint);
                float cb = std::min(1.0f, (0.14f + 0.10f * t) * tint);
                sc.vertMeta.insert(sc.vertMeta.end(), {cr, cg, cb, 0.15f});
                sc.ribbonMeta.insert(sc.ribbonMeta.end(), {cr, cg, cb, 0.15f, cr, cg, cb, 0.15f});
                sc.clusterId.push_back(clusterOffset + k / 4);
                if (k > 0) {
                    uint32_t u0 = vBase + k - 1, v0 = vBase + k;
                    sc.rodSegs.push_back(u0); sc.rodSegs.push_back(v0);
                    sc.rodSegMeta.insert(sc.rodSegMeta.end(), {segLen, 42.0f, 0.0f, 0.0f});
                    graphEdges.push_back({u0, v0});
                    uint32_t r00 = u0 * 2, r01 = u0 * 2 + 1, r10 = v0 * 2, r11 = v0 * 2 + 1;
                    sc.ribbonDrawIds.insert(sc.ribbonDrawIds.end(), {r00, r10, r11, r00, r11, r01});
                }
                if (k >= 2) {
                    sc.rodBends.insert(sc.rodBends.end(), {vBase + k - 2, vBase + k - 1, vBase + k, 0u});
                    sc.rodBendMeta.insert(sc.rodBendMeta.end(), {0.018f * (1.0f - 0.45f * t), segLen, segLen, 0.0f});
                    graphEdges.push_back({vBase + k - 2, vBase + k});
                }
            }
            clusterOffset += (sc.nodesPerStrand + 3) / 4;
        }
    } else if (preset == "hammock") {
        sc.title = "Hammock";
        sc.mu = 64.0f; sc.ka = 96.0f; sc.kb = 2.0e-3f; sc.friction = 0.62f; sc.damping = 0.36f;
        sc.contactK = 5500.0f; sc.sdfK = 8500.0f; sc.contactR = 0.011f; sc.queryRadius = 0.022f;
        sc.sphere = {0.08f, 0.52f, 0.04f, 0.13f, 0, 0, 0, false, false};
        float col[3] = {0.30f, 0.54f, 0.82f};
        addClothGrid(27, 27, 1.16f, 0.90f, 0.36f, false, col,
            [](uint32_t ix, uint32_t iz, uint32_t nx, uint32_t ny) {
                return (ix == 0 || ix == nx - 1) &&
                       (iz <= 3 || iz >= ny - 4 || std::abs(int(iz) - int((ny - 1) / 2)) <= 2);
            }, 0.28f);
    } else if (preset == "cape_walk") {
        sc.title = "Walking Cape";
        sc.mu = 24.0f; sc.ka = 40.0f; sc.kb = 1.3e-4f;
        sc.defaultWind[2] = -3.4f;
        sc.defaultWindDrag = 0.22f;
        sc.hasCapsules = true;
        sc.capsules.resize(7);
        poseCape(sc, 0, nullptr);
        addClothGrid(29, 35, 0.76f, 1.12f, 1.43f, true, LAYER_PALETTE[0],
            [](uint32_t, uint32_t iz, uint32_t, uint32_t) { return iz == 0; }, 0.24f);
    } else if (preset == "cape") {
        sc.title = "Cape + Capsules";
        sc.mu = 24.0f; sc.ka = 40.0f; sc.kb = 1.4e-3f; sc.friction = 0.48f; sc.damping = 0.45f;
        sc.defaultWind[0] = 0.0f; sc.defaultWind[1] = 0.0f; sc.defaultWind[2] = 2.6f;
        sc.defaultWindDrag = 0.55f;
        sc.hasCapsules = true;
        sc.capsules.resize(3);
        sc.capsules[0] = {{0.0f, 0.68f, 0.02f}, 0.13f, {0.0f, 0.36f, 0.02f}, 0.0f, {0, 0, 0}, 0};
        sc.capsules[1] = {{-0.15f, 0.66f, 0.02f}, 0.07f, {-0.26f, 0.40f, 0.06f}, 0.0f, {0, 0, 0}, 0};
        sc.capsules[2] = {{ 0.15f, 0.66f, 0.02f}, 0.07f, { 0.26f, 0.40f, 0.06f}, 0.0f, {0, 0, 0}, 0};
        addClothGrid(33, 33, 0.92f, 0.88f, 0.96f, true, LAYER_PALETTE[0],
            [](uint32_t ix, uint32_t iz, uint32_t nx, uint32_t) {
                return iz == 0 && (ix >= nx / 4 && ix <= (3 * nx) / 4);
            }, 0.20f);
    } else if (preset == "stress") {
        sc.title = "128x128 Stress";
        sc.sphere = {0.0f, 0.23f, 0.0f, 0.21f, 0, 0, 0, false, false};
        sc.mu = 24.0f; sc.ka = 40.0f; sc.kb = 1.6e-3f; sc.friction = 0.65f;
        sc.defaultSubsteps = 1; sc.defaultIters = 6; sc.defaultEE = false;
        addClothGrid(128, 128, 1.10f, 1.10f, 0.48f, false, LAYER_PALETTE[1], noPin);
    } else {
        // "curtain"
        sc.id = "curtain";
        sc.title = "Curtain";
        sc.sphere = {0.0f, 0.48f, -0.22f, 0.17f, 0, 0, 0, false, true};
        sc.mu = 26.0f; sc.ka = 42.0f; sc.kb = 1.4e-3f; sc.friction = 0.45f;
        sc.defaultWind[0] = 0.0f; sc.defaultWind[1] = 0.0f; sc.defaultWind[2] = 1.2f;
        sc.defaultWindDrag = 0.35f;
        addClothGrid(33, 33, 1.05f, 0.95f, 1.08f, true, LAYER_PALETTE[0],
            [](uint32_t ix, uint32_t iz, uint32_t nx, uint32_t) {
                return iz == 0 && (ix == 0 || ix == nx - 1 || ix == nx / 2);
            });
    }

    // --- Finalize Topology: Dm^-1, Hinges, Edges, Tets, CSR, Coarse, Super ---
    sc.N = uint32_t(sc.positions.size() / 4);
    sc.F = uint32_t(faceList.size());
    sc.T = uint32_t(tetList.size());
    sc.C = std::max(1u, clusterOffset);
    sc.restExclR2 = (maxEdgeStep * 2.25f) * (maxEdgeStep * 2.25f);

    sc.faces.resize(sc.F * 4);
    sc.triIndices.resize(sc.F * 3);
    sc.faceDmInv.assign(sc.F * 4, 0.0f);
    sc.faceArea.assign(sc.F, 0.0f);

    std::vector<std::set<uint32_t>> adjSets(sc.N);
    for (uint32_t i = 0; i < sc.N; ++i) adjSets[i].insert(i); // Self-loop!

    struct EdgeUse { uint32_t opp; bool isCloth; uint32_t faceIdx; };
    std::map<uint64_t, std::vector<EdgeUse>> surfEdgeMap;

    for (uint32_t fi = 0; fi < sc.F; ++fi) {
        auto& fl = faceList[fi];
        sc.faces[fi * 4 + 0] = fl.a;
        sc.faces[fi * 4 + 1] = fl.b;
        sc.faces[fi * 4 + 2] = fl.c;
        sc.faces[fi * 4 + 3] = 0u;
        sc.triIndices[fi * 3 + 0] = fl.a;
        sc.triIndices[fi * 3 + 1] = fl.b;
        sc.triIndices[fi * 3 + 2] = fl.c;

        if (fl.isCloth) {
            Vec3 p0 = getP(fl.a), p1 = getP(fl.b), p2 = getP(fl.c);
            Vec3 a = p1 - p0, b = p2 - p0;
            float l1 = vlen(a);
            Vec3 u1 = (l1 > 1e-9f) ? a * (1.0f / l1) : Vec3{1, 0, 0};
            float q = vdot(b, u1);
            Vec3 perp = b - u1 * q;
            float h = vlen(perp);
            sc.faceArea[fi] = 0.5f * l1 * h;
            if (l1 > 1e-8f && h > 1e-8f) {
                sc.faceDmInv[fi * 4 + 0] = 1.0f / l1;
                sc.faceDmInv[fi * 4 + 1] = 0.0f;
                sc.faceDmInv[fi * 4 + 2] = -q / (l1 * h);
                sc.faceDmInv[fi * 4 + 3] = 1.0f / h;
            }
        }

        uint32_t tri[3][3] = {
            {fl.a, fl.b, fl.c}, {fl.b, fl.c, fl.a}, {fl.c, fl.a, fl.b}
        };
        for (int k = 0; k < 3; ++k) {
            uint32_t u = tri[k][0], v = tri[k][1], opp = tri[k][2];
            adjSets[u].insert(v);
            adjSets[v].insert(u);
            uint32_t lo = std::min(u, v), hi = std::max(u, v);
            uint64_t key = (uint64_t(lo) << 32) | uint64_t(hi);
            surfEdgeMap[key].push_back({opp, fl.isCloth, fi});
        }
    }

    for (auto& ge : graphEdges) {
        adjSets[ge.first].insert(ge.second);
        adjSets[ge.second].insert(ge.first);
    }

    for (auto& kv : surfEdgeMap) {
        uint32_t lo = uint32_t(kv.first >> 32);
        uint32_t hi = uint32_t(kv.first & 0xffffffffu);
        sc.edges.push_back(lo);
        sc.edges.push_back(hi);
        auto& list = kv.second;
        if (list.size() == 2 && list[0].isCloth && list[1].isCloth) {
            float elen = vlen(getP(hi) - getP(lo));
            // Order: (opp0, opp1, lo, hi) — exact match to physics_cloth_grad.comp!
            sc.hinges.push_back(list[0].opp);
            sc.hinges.push_back(list[1].opp);
            sc.hinges.push_back(lo);
            sc.hinges.push_back(hi);
            sc.hingeWeight.push_back(sc.kb * elen);
        }
    }
    sc.E = uint32_t(sc.edges.size() / 2);
    sc.H = uint32_t(sc.hingeWeight.size());

    // Volumetric Tetrahedra
    sc.tets.resize(sc.T * 4);
    sc.tetDmInv.assign(sc.T * 12, 0.0f);
    sc.tetMat.resize(sc.T * 4);
    for (uint32_t ti = 0; ti < sc.T; ++ti) {
        auto& tr = tetList[ti];
        uint32_t i0 = tr.v[0], i1 = tr.v[1], i2 = tr.v[2], i3 = tr.v[3];
        Vec3 p0 = getP(i0);
        Vec3 d1 = getP(i1) - p0, d2 = getP(i2) - p0, d3 = getP(i3) - p0;
        float det = vdot(d1, vcross(d2, d3));
        if (det < 0.0f) { std::swap(i2, i3); std::swap(d2, d3); det = -det; }
        sc.tets[ti * 4 + 0] = i0; sc.tets[ti * 4 + 1] = i1;
        sc.tets[ti * 4 + 2] = i2; sc.tets[ti * 4 + 3] = i3;

        float vol = std::max(det / 6.0f, 1e-10f);
        float invD = 1.0f / std::max(det, 1e-12f);
        Vec3 r0 = vcross(d2, d3) * invD;
        Vec3 r1 = vcross(d3, d1) * invD;
        Vec3 r2 = vcross(d1, d2) * invD;
        uint32_t b = ti * 12;
        sc.tetDmInv[b + 0] = r0.x; sc.tetDmInv[b + 1] = r0.y; sc.tetDmInv[b + 2] = r0.z;
        sc.tetDmInv[b + 4] = r1.x; sc.tetDmInv[b + 5] = r1.y; sc.tetDmInv[b + 6] = r1.z;
        sc.tetDmInv[b + 8] = r2.x; sc.tetDmInv[b + 9] = r2.y; sc.tetDmInv[b + 10] = r2.z;

        float mu_t = tr.E / (2.0f * (1.0f + tr.nu));
        float lam_t = (tr.E * tr.nu) / ((1.0f + tr.nu) * (1.0f - 2.0f * tr.nu));
        sc.tetMat[ti * 4 + 0] = vol;
        sc.tetMat[ti * 4 + 1] = mu_t;
        sc.tetMat[ti * 4 + 2] = lam_t;
        sc.tetMat[ti * 4 + 3] = 0.0f;
    }

    // Fine CSR (with self-loops)
    sc.csrRowPtr.resize(sc.N + 1);
    for (uint32_t i = 0; i < sc.N; ++i) {
        sc.csrRowPtr[i] = uint32_t(sc.csrNeighbors.size());
        for (uint32_t nb : adjSets[i]) sc.csrNeighbors.push_back(nb);
    }
    sc.csrRowPtr[sc.N] = uint32_t(sc.csrNeighbors.size());

    // Coarse CSR (with self-loops)
    std::vector<uint32_t> cSizes(sc.C, 0u);
    std::vector<std::set<uint32_t>> cSets(sc.C);
    for (uint32_t c = 0; c < sc.C; ++c) cSets[c].insert(c);
    for (uint32_t u = 0; u < sc.N; ++u) {
        uint32_t cu = sc.clusterId[u];
        cSizes[cu]++;
        for (uint32_t k = sc.csrRowPtr[u]; k < sc.csrRowPtr[u + 1]; ++k) {
            uint32_t cv = sc.clusterId[sc.csrNeighbors[k]];
            cSets[cu].insert(cv);
            cSets[cv].insert(cu);
        }
    }
    sc.clusterInvSize.resize(sc.C);
    for (uint32_t c = 0; c < sc.C; ++c) sc.clusterInvSize[c] = 1.0f / float(std::max(cSizes[c], 1u));
    sc.coarseRowPtr.resize(sc.C + 1);
    for (uint32_t c = 0; c < sc.C; ++c) {
        sc.coarseRowPtr[c] = uint32_t(sc.coarseNeighbors.size());
        for (uint32_t nb : cSets[c]) sc.coarseNeighbors.push_back(nb);
    }
    sc.coarseRowPtr[sc.C] = uint32_t(sc.coarseNeighbors.size());

    // Level-3 Super-Cluster CSR (for Tiny-NeDO v3 3-level V-cycle)
    buildCoarseGraph(sc.C, sc.coarseRowPtr, sc.coarseNeighbors, 16u,
                     sc.S, sc.superId, sc.superInvSize, sc.superRowPtr, sc.superNeighbors);

    // 4x Crease-Preserving Loop Subdivision Cage (for cloth / jelly meshes with F > 0)
    if (sc.F > 0 && !sc.hasRods) {
        sc.fineBindings.resize(sc.N);
        sc.fineMeta = sc.vertMeta;
        for (uint32_t i = 0; i < sc.N; ++i) {
            sc.fineBindings[i] = {{i, i, i, i}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        }
        std::unordered_map<uint64_t, uint32_t> edgeMid;
        edgeMid.reserve(sc.E * 2 + 1);
        auto getMid = [&](uint32_t a, uint32_t b) -> uint32_t {
            uint32_t lo = std::min(a, b), hi = std::max(a, b);
            uint64_t key = (uint64_t(lo) << 32) | uint64_t(hi);
            auto it = edgeMid.find(key);
            if (it != edgeMid.end()) return it->second;
            uint32_t midIdx = uint32_t(sc.fineBindings.size());
            edgeMid[key] = midIdx;
            if (!sc.shots.empty() && lo >= sc.shots.front().first) {
                auto& slot = sc.shots[(lo - sc.shots.front().first) / sc.shots.front().count];
                if (!slot.midCount) slot.firstMid = midIdx;
                ++slot.midCount;
            }
            auto seIt = surfEdgeMap.find(key);
            CageBinding cb{};
            bool smooth = false;
            if (seIt != surfEdgeMap.end() && seIt->second.size() == 2) {
                auto faceNorm = [&](uint32_t fi) -> Vec3 {
                    Vec3 p0 = getP(sc.triIndices[fi * 3 + 0]);
                    Vec3 p1 = getP(sc.triIndices[fi * 3 + 1]);
                    Vec3 p2 = getP(sc.triIndices[fi * 3 + 2]);
                    return vnorm(vcross(p1 - p0, p2 - p0));
                };
                Vec3 n0 = faceNorm(seIt->second[0].faceIdx);
                Vec3 n1 = faceNorm(seIt->second[1].faceIdx);
                smooth = (vdot(n0, n1) > 0.72f);
            }
            if (smooth) {
                cb = {{lo, hi, seIt->second[0].opp, seIt->second[1].opp},
                      {0.375f, 0.375f, 0.125f, 0.125f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            } else {
                cb = {{lo, hi, lo, hi}, {0.5f, 0.5f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            }
            sc.fineBindings.push_back(cb);
            for (int c = 0; c < 4; ++c) {
                sc.fineMeta.push_back(0.5f * (sc.vertMeta[lo * 4 + c] + sc.vertMeta[hi * 4 + c]));
            }
            return midIdx;
        };
        sc.fineTriIndices.reserve(sc.F * 12);
        for (uint32_t fi = 0; fi < sc.F; ++fi) {
            uint32_t a = sc.triIndices[fi * 3 + 0];
            uint32_t b = sc.triIndices[fi * 3 + 1];
            uint32_t c = sc.triIndices[fi * 3 + 2];
            uint32_t mab = getMid(a, b), mbc = getMid(b, c), mca = getMid(c, a);
            sc.fineTriIndices.insert(sc.fineTriIndices.end(), {
                a, mab, mca,
                mab, b, mbc,
                mca, mbc, c,
                mab, mbc, mca
            });
        }
        sc.fineN = uint32_t(sc.fineBindings.size());
        sc.fineF = sc.F * 4u;
    }

    for (size_t k = 0; k < sc.shots.size(); ++k) {
        const auto& slot = sc.shots[k];
        for (uint32_t i = slot.first; i < slot.first + slot.count; ++i) {
            sc.positions[i*4] += 0.5f * k;
            sc.positions[i*4+1] += 50;
        }
    }
    return sc;
}

} // namespace tn_scene
