#include "tinynedo_vulkan.h"
#include "tinynedo_scenes.h"
#include "tinynedo_app_paths.h"
#include "tinynedo_fold.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static TinyNedoVulkanStepParams makeStepParams(const tn_scene::BuiltScene& sc, int mode) {
    TinyNedoVulkanStepParams p{};
    p.substeps = sc.defaultSubsteps;
    p.iterations = sc.defaultIters;
    p.dt = 1.0f / 60.0f;
    p.gravity = 9.81f;
    p.damping = sc.damping;
    p.mu = sc.mu;
    p.ka = sc.ka;
    p.warp_scale = 1.0f;
    p.weft_scale = 1.0f;
    p.wind[0] = sc.defaultWind[0];
    p.wind[1] = sc.defaultWind[1];
    p.wind[2] = sc.defaultWind[2];
    p.wind_drag = sc.defaultWindDrag;
    p.wind_lift = 0.0f;
    p.floor_y = sc.floorY;
    p.inactive_tail = sc.inactiveTail;
    p.contact_r = sc.contactR;
    p.contact_k = sc.contactK;
    p.sdf_k = sc.sdfK;
    p.friction = sc.friction;
    p.friction_eps = 0.01f;
    p.query_radius = sc.queryRadius;
    p.sphere_pos[0] = sc.sphere.x;
    p.sphere_pos[1] = sc.sphere.y;
    p.sphere_pos[2] = sc.sphere.z;
    p.sphere_pos[3] = sc.sphere.r;
    if (sc.sphere.spin) {
        p.sphere_vel[1] = 0.7f;
        p.sphere_is_spin = 1;
    }
    if (sc.box.active) {
        p.box_pos[0] = sc.box.x;
        p.box_pos[1] = sc.box.y;
        p.box_pos[2] = sc.box.z;
        p.box_pos[3] = 1.0f;
        p.box_half[0] = sc.box.hx;
        p.box_half[1] = sc.box.hy;
        p.box_half[2] = sc.box.hz;
        tn_scene::Vec3 r0, r1, r2;
        tn_scene::eulerBasis(sc.box.pitch, sc.box.yaw, sc.box.roll, r0, r1, r2);
        p.box_rot0[0] = r0.x; p.box_rot0[1] = r0.y; p.box_rot0[2] = r0.z;
        p.box_rot1[0] = r1.x; p.box_rot1[1] = r1.y; p.box_rot1[2] = r1.z;
        p.box_rot2[0] = r2.x; p.box_rot2[1] = r2.y; p.box_rot2[2] = r2.z;
    }
    p.pull_vertex = 0xFFFFFFFFu;
    p.ee_enabled = sc.defaultEE ? 1 : 0;
    p.enable_tear = sc.enableTear ? 1 : 0;
    p.enable_plastic = sc.enablePlastic ? 1 : 0;
    p.yield_thresh = sc.yieldThresh;
    p.yield_rate = sc.yieldRate;
    p.tear_thresh = sc.tearThresh;
    p.min_dm_scale = sc.minDmScale;
    p.use_pin_targets = (sc.isRlFold || sc.hasRods || sc.id == "cape_walk") ? 1 : 0;
    p.use_voxel_sdf = (sc.voxelSdfRes > 0) ? 1 : 0;
    p.use_rigid_bodies = sc.hasGpuRigid ? 1 : 0;
    p.use_rods = sc.hasRods ? 1 : 0;
    p.rod_wind_drag = sc.rodWindDrag;
    p.mode = mode;
    return p;
}

static bool testRestPoseZeroForce(const std::string& preset, const char* weights, const char* spv, float tol) {
    auto sc = tn_scene::buildPresetScene(preset);
    auto desc = sc.toMeshDesc();
    auto* solver = tinynedo_vulkan_create(&desc, weights, spv);
    if (!solver) return false;

    TinyNedoVulkanStepParams p = makeStepParams(sc, TINYNEDO_VK_MODE_AUTO);
    p.gravity = 0.0f;
    p.sphere_pos[3] = 0.0f;
    p.box_pos[3] = 0.0f;
    p.floor_y = -100.0f;
    p.wind_drag = 0.0f;

    std::vector<float> grad(sc.N * 4, 0.0f);
    tinynedo_vulkan_eval_grad_only(solver, &p, grad.data());

    float maxG = 0.0f;
    for (uint32_t i = 0; i < sc.N; ++i) {
        for (int k = 0; k < 3; ++k) {
            float v = std::fabs(grad[i * 4 + k]);
            if (!std::isfinite(v)) maxG = 1e30f;
            if (v > maxG) maxG = v;
        }
    }
    bool ok = (maxG < tol);
    std::printf("[%s] Rest-pose zero force %-12s (N=%4u F=%4u H=%4u T=%4u S=%2u): max|grad| = %.3e (tol=%.1e)\n",
                ok ? "PASS" : "FAIL", preset.c_str(), sc.N, sc.F, sc.H, sc.T, sc.S, maxG, tol);
    tinynedo_vulkan_destroy(solver);
    return ok;
}

static bool testForwardModes(const TinyNedoVulkanMeshDesc& desc, const char* weights, const char* spv, const char* label) {
    auto* solver = tinynedo_vulkan_create(&desc, weights, spv);
    if (!solver) return false;
    uint32_t n = desc.num_verts;
    std::vector<float> g(n * 4, 0.0f), lg(n * 4, 0.0f), lu(n * 4, 0.0f);
    for (uint32_t i = 0; i < n; ++i) {
        g[i * 4 + 0] = std::sin(float(i) * 0.13f) * 2.5f;
        g[i * 4 + 1] = std::cos(float(i) * 0.29f) * 2.5f;
        g[i * 4 + 2] = std::sin(float(i) * 0.47f) * 2.5f;
        g[i * 4 + 3] = desc.pinned ? desc.pinned[i] : 0.0f;
        lg[i * 4 + 0] = std::cos(float(i) * 0.17f) * 1.1f;
        lu[i * 4 + 1] = std::sin(float(i) * 0.23f) * 0.002f;
    }
    float lsIn[3] = {-9.21034037f, -9.21034037f, -9.21034037f};
    std::vector<float> out0(n * 4), out1(n * 4), out2(n * 4), selected(n * 4);
    float ls0[3], ls1[3], ls2[3];

    tinynedo_vulkan_forward_only(solver, g.data(), lg.data(), lu.data(), lsIn, TINYNEDO_VK_MODE_REPO_GLSL450, out0.data(), ls0, nullptr);
    tinynedo_vulkan_forward_only(solver, g.data(), lg.data(), lu.data(), lsIn, TINYNEDO_VK_MODE_SCALAR_F16,   out1.data(), ls1, nullptr);
    float diff01 = 0.0f;
    bool ok = true;
    for (size_t i = 0; i < out0.size(); ++i) {
        ok &= std::isfinite(out0[i]) && std::isfinite(out1[i]);
        diff01 = std::max(diff01, std::fabs(out0[i] - out1[i]));
    }
    ok &= diff01 < 1e-6f;
    for (int mode : {TINYNEDO_VK_MODE_COOPMAT, TINYNEDO_VK_MODE_COOPMAT2, TINYNEDO_VK_MODE_AUTO}) {
        if ((mode == TINYNEDO_VK_MODE_COOPMAT && !tinynedo_vulkan_has_coopmat(solver)) ||
            (mode == TINYNEDO_VK_MODE_COOPMAT2 && !tinynedo_vulkan_has_coopmat2(solver))) {
            std::printf("[SKIP] %s / %s unavailable\n", label, tinynedo_vulkan_mode_name(mode));
            continue;
        }
        tinynedo_vulkan_forward_only(solver, g.data(), lg.data(), lu.data(), lsIn, mode, out2.data(), ls2, nullptr);
        float diff = 0.0f, scaleDiff = 0.0f;
        bool modeOk = true;
        for (size_t i = 0; i < out2.size(); ++i) {
            modeOk &= std::isfinite(out2[i]);
            diff = std::max(diff, std::fabs(out0[i] - out2[i]));
        }
        for (int i = 0; i < 3; ++i) {
            modeOk &= std::isfinite(ls2[i]) && std::isfinite(ls0[i]);
            scaleDiff = std::max(scaleDiff, std::fabs(ls0[i] - ls2[i]));
        }
        modeOk &= diff < 1e-4f && scaleDiff < 1e-3f;
        if (mode == TINYNEDO_VK_MODE_AUTO) {
            float selectedScale[3];
            tinynedo_vulkan_forward_only(solver, g.data(), lg.data(), lu.data(), lsIn,
                tinynedo_vulkan_preferred_mode(solver), selected.data(), selectedScale, nullptr);
            modeOk &= std::memcmp(selected.data(), out2.data(), out2.size() * sizeof(float)) == 0 &&
                      std::memcmp(selectedScale, ls2, sizeof(ls2)) == 0;
        }
        ok &= modeOk;
        std::printf("[%s] %s / %s (N=%u S=%u): max_update_diff=%.3e max_logscale_diff=%.3e\n",
            modeOk ? "PASS" : "FAIL", label, tinynedo_vulkan_mode_name(mode), n, desc.num_supers, diff, scaleDiff);
    }
    tinynedo_vulkan_destroy(solver);
    return ok;
}

static bool testStorageTransfers(const TinyNedoVulkanMeshDesc& desc, const char* weights, const char* spv) {
    auto* solver = tinynedo_vulkan_create(&desc, weights, spv);
    if (!solver) return false;
    const size_t count = size_t(desc.num_verts) * 4;
    const size_t bytes = count * sizeof(float);
    TinyNedoVulkanMemoryInfo memory{};
    tinynedo_vulkan_memory_info(solver, &memory);
    bool ok = memory.device_local_bytes > 0;
    const char* policy = std::getenv("TINYNEDO_VK_MEMORY");
    if (policy && std::strcmp(policy, "device") == 0) ok &= memory.mapped_storage_bytes == 0;
    if (policy && std::strcmp(policy, "mapped") == 0)
        ok &= memory.mapped_storage_bytes == memory.device_local_bytes;

    const float* snapshot = tinynedo_vulkan_get_pos_ptr(solver);
    ok &= std::memcmp(snapshot, desc.positions, bytes) == 0;
    std::vector<float> moved(desc.positions, desc.positions + count);
    for (uint32_t i = 0; i < desc.num_verts; ++i) moved[i * 4 + 1] += 0.25f;
    tinynedo_vulkan_reset(solver, moved.data(), desc.pinned);
    // A snapshot remains valid across solver updates, until the next readback.
    ok &= std::memcmp(snapshot, desc.positions, bytes) == 0;
    ok &= std::memcmp(tinynedo_vulkan_get_pos_ptr(solver), moved.data(), bytes) == 0;
    ok &= std::memcmp(tinynedo_vulkan_get_pos_ptr(solver), moved.data(), bytes) == 0;

    TinyNedoVulkanStepParams p{};
    p.substeps = 1;
    p.iterations = 2;
    p.dt = 1.0f / 60.0f;
    p.floor_y = -100.0f;
    p.mode = TINYNEDO_VK_MODE_SCALAR_F16;
    p.use_pin_targets = 1;
    std::vector<float> grad(count, 1.0f);
    tinynedo_vulkan_eval_grad_only(solver, &p, grad.data());
    for (uint32_t i = 0; i < desc.num_verts; ++i)
        for (uint32_t k = 0; k < 3; ++k)
            ok &= std::isfinite(grad[i * 4 + k]) && std::fabs(grad[i * 4 + k]) < 1e-6f;

    std::vector<float> targets(count, 0.0f);
    targets[0] = moved[0];
    targets[1] = 2.0f;
    targets[2] = moved[2];
    targets[3] = 1.0f;
    float expectedPin[3] = {targets[0], targets[1], targets[2]};
    tinynedo_vulkan_set_pin_targets(solver, targets.data(), desc.num_verts);
    std::fill(targets.begin(), targets.end(), 0.0f);
    tinynedo_vulkan_step(solver, &p, nullptr);
    snapshot = tinynedo_vulkan_get_pos_ptr(solver);
    for (uint32_t k = 0; k < 3; ++k)
        ok &= std::isfinite(snapshot[k]) && std::fabs(snapshot[k] - expectedPin[k]) < 1e-6f;

    p.gravity = 9.81f;
    tinynedo_vulkan_reset(solver, moved.data(), desc.pinned);
    tinynedo_vulkan_step(solver, &p, nullptr);
    snapshot = tinynedo_vulkan_get_pos_ptr(solver);
    std::vector<float> stepped(snapshot, snapshot + count);
    for (uint32_t k = 0; k < 3; ++k) ok &= stepped[k] == moved[k];
    tinynedo_vulkan_reset(solver, moved.data(), desc.pinned);
    TinyNedoVulkanProfile profile{};
    tinynedo_vulkan_profile_step(solver, &p, &profile);
    ok &= std::memcmp(stepped.data(), tinynedo_vulkan_get_pos_ptr(solver), bytes) == 0;
    std::vector<float> syncPositions;
    for (bool async : {false, true}) {
        tinynedo_vulkan_reset(solver, moved.data(), desc.pinned);
        for (uint32_t frame = 0; frame < 5; ++frame) {
            p.substeps = frame % 2 + 1;
            p.iterations = frame % 3 + 1;
            p.dt = (frame % 2 ? 1.0f : 2.0f) / 120.0f;
            p.mode = int(frame % TINYNEDO_VK_MODE_COUNT);
            p.sphere_pos[0] = 100.0f + float(frame);
            p.sphere_pos[3] = 0.1f;
            if (async) tinynedo_vulkan_step_async(solver, &p);
            else tinynedo_vulkan_step(solver, &p, nullptr);
        }
        snapshot = tinynedo_vulkan_get_pos_ptr(solver);
        if (!async) syncPositions.assign(snapshot, snapshot + count);
        else ok &= std::memcmp(syncPositions.data(), snapshot, bytes) == 0;
    }
    double deferredMs = tinynedo_vulkan_wait_step(solver);
    ok &= std::isfinite(deferredMs) && deferredMs > 0.0;
    tinynedo_vulkan_step_async(solver, &p);
    TinyNedoVulkanCapsule cap{};
    tinynedo_vulkan_set_capsules(solver, &cap, 1);
    tinynedo_vulkan_step_async(solver, &p);
    tinynedo_vulkan_reset(solver, moved.data(), desc.pinned);
    ok &= std::memcmp(tinynedo_vulkan_get_pos_ptr(solver), moved.data(), bytes) == 0;
    std::printf("[%s] Storage/reset/pins/readback/profile (N=%u): %llu device-local bytes, %llu mapped\n",
        ok ? "PASS" : "FAIL", desc.num_verts,
        static_cast<unsigned long long>(memory.device_local_bytes),
        static_cast<unsigned long long>(memory.mapped_storage_bytes));
    tinynedo_vulkan_step_async(solver, &p);
    tinynedo_vulkan_destroy(solver);
    return ok;
}

static bool testStretchedBroadphase(const char* weights, const char* spv) {
    // Stretch a 1 cm triangle to 1 m. A short edge crosses near its far tip,
    // well outside a query window sized from the rest pose.
    tn_scene::BuiltScene sc;
    sc.N = 5; sc.F = 1; sc.E = 2; sc.C = 1;
    sc.restPos = {0, 0, 0, 0,  0.01f, 0, 0, 0,  0, 0, 0.01f, 0,
                  0.99f, 0.005f, -0.005f, 1,  0.99f, 0.005f, 0.005f, 1};
    sc.positions = sc.restPos;
    sc.positions[4] = 1.0f;
    for (uint32_t i = 0; i < sc.N; ++i) sc.positions[4 * i + 3] = 1.0f;
    sc.pinned.assign(sc.N, 1.0f);
    sc.faces = {0, 1, 2, 0};
    sc.faceDmInv = {100, 0, 0, 100};
    sc.faceArea = {0.00005f};
    sc.csrRowPtr = {0, 1, 2, 3, 4, 5};
    sc.csrNeighbors = {0, 1, 2, 3, 4};
    sc.clusterId.assign(sc.N, 0);
    sc.clusterInvSize = {0.2f};
    sc.coarseRowPtr = {0, 1};
    sc.coarseNeighbors = {0};
    auto p = makeStepParams(sc, TINYNEDO_VK_MODE_SCALAR_F16);
    p.substeps = p.iterations = 1;
    bool ok = true;
    for (int trial = 0; trial < 3; ++trial) {
        bool longFirst = trial != 1;
        if (trial == 2) {
            // Rotate the stretch onto Y and pad with disabled faces to exercise half-pitch
            // buckets. The vertices at the tip are two cells from the triangle centre.
            for (uint32_t i = 0; i < sc.N; ++i) {
                std::swap(sc.restPos[4 * i], sc.restPos[4 * i + 1]);
                std::swap(sc.positions[4 * i], sc.positions[4 * i + 1]);
            }
            sc.F = 32769;
            sc.faces.resize(4 * sc.F, 1u);
            sc.faceDmInv.resize(4 * sc.F);
            sc.faceArea.resize(sc.F);
        }
        sc.edges = longFirst ? std::vector<uint32_t>{0, 1, 3, 4} : std::vector<uint32_t>{3, 4, 0, 1};
        auto desc = sc.toMeshDesc();
        auto* solver = tinynedo_vulkan_create(&desc, weights, spv);
        if (!solver) return false;
        tinynedo_vulkan_step(solver, &p, nullptr);
        TinyNedoVulkanBroadphaseStats stats{};
        tinynedo_vulkan_read_broadphase_stats(solver, &stats);
        tinynedo_vulkan_destroy(solver);
        bool pass = stats.vt.max_total == 2 && stats.ee.max_total == 1 && stats.vt.max_half_extent == 0.5f &&
            stats.vt.over_limit == stats.vt.broadphases && stats.ee.over_limit == stats.ee.broadphases;
        std::printf("[%s] Stretched broadphase (%s edge first, F=%u): VT %u, EE %u\n",
            pass ? "PASS" : "FAIL", longFirst ? "long" : "short", sc.F, stats.vt.max_total, stats.ee.max_total);
        ok &= pass;
    }
    return ok;
}

static bool testBroadphaseStorage(const char* weights, const char* spv) {
    // Disjoint, pinned triangles within query range force both pair buffers to overflow.
    constexpr uint32_t f = 385, n = f * 3;  // Partial final VT prefetch.
    std::vector<float> positions(n * 4, 0.0f), rest(n * 4, 0.0f), pinned(n, 1.0f);
    std::vector<float> dm(f * 4, 0.0f), area(f, 5e-9f);
    std::vector<uint32_t> faces(f * 4, 0u), edges(f * 2), row(n + 1), neighbors(n), clusters(n, 0u);
    for (uint32_t t = 0; t < f; ++t) {
        for (uint32_t v = 0; v < 3; ++v) {
            uint32_t i = t * 3 + v;
            positions[i * 4] = float(t % 16) * 0.0003f + (v == 1 ? 0.0001f : 0.0f);
            positions[i * 4 + 1] = 1.0f + float(t / 16) * 0.0003f;
            positions[i * 4 + 2] = v == 2 ? 0.0001f : 0.0f;
            positions[i * 4 + 3] = 1.0f;
            faces[t * 4 + v] = i;
            row[i] = neighbors[i] = i;
        }
        edges[t * 2] = t * 3;
        edges[t * 2 + 1] = t * 3 + 1;
        dm[t * 4] = dm[t * 4 + 3] = 10000.0f;
    }
    row[n] = n;
    rest = positions;
    // Only the first two triangles share a rest group: exclude six VT pairs and one EE pair.
    for (uint32_t i = 0; i < n; ++i) rest[i * 4 + 3] = i < 6 ? 0.0f : float(i / 3);
    uint32_t coarseRow[2] = {0, 1}, coarseNeighbor = 0;
    float clusterInv = 1.0f / float(n);
    TinyNedoVulkanMeshDesc desc{};
    desc.num_verts = n; desc.num_faces = f; desc.num_edges = f; desc.num_clusters = 1;
    desc.positions = positions.data(); desc.rest_pos = rest.data(); desc.pinned = pinned.data();
    desc.faces = faces.data(); desc.edges = edges.data(); desc.face_dm_inv = dm.data(); desc.face_area = area.data();
    desc.csr_row_ptr = row.data(); desc.csr_neighbors = neighbors.data(); desc.csr_nnz = n;
    desc.cluster_id = clusters.data(); desc.cluster_inv_size = &clusterInv;
    desc.coarse_row_ptr = coarseRow; desc.coarse_neighbors = &coarseNeighbor; desc.coarse_nnz = 1;
    auto* solver = tinynedo_vulkan_create(&desc, weights, spv);
    if (!solver) return false;

    TinyNedoVulkanMemoryInfo initialMemory{};
    tinynedo_vulkan_memory_info(solver, &initialMemory);
    TinyNedoVulkanBroadphaseStats initial{};
    tinynedo_vulkan_read_broadphase_stats(solver, &initial);
    bool ok = initial.vt.capacity > 0 && initial.vt.broadphases == 0 &&
        initial.ee.capacity == 0 && initial.ee.broadphases == 0 &&
        std::fabs(initial.vt.half_extent_limit - 0.0002f) < 1e-7f;
    ok &= tinynedo_vulkan_grow_broadphase(solver) == 0;

    TinyNedoVulkanStepParams p{};
    p.substeps = p.iterations = 1;
    p.dt = 1.0f / 60.0f;
    p.floor_y = -100.0f;
    p.query_radius = 0.02f;
    p.pull_vertex = 0xffffffffu;
    p.mode = TINYNEDO_VK_MODE_SCALAR_F16;
    tinynedo_vulkan_step_async(solver, &p);
    TinyNedoVulkanBroadphaseStats vt{};
    tinynedo_vulkan_read_broadphase_stats(solver, &vt);
    ok &= vt.vt.max_total == n * (f - 1) - 6 && vt.vt.overflows > 0 && vt.vt.broadphases > 0 &&
        vt.ee.capacity == 0 && vt.vt.over_limit == 0;
    ok &= tinynedo_vulkan_grow_broadphase(solver) == 1;
    TinyNedoVulkanBroadphaseStats vtGrown{};
    tinynedo_vulkan_read_broadphase_stats(solver, &vtGrown);
    ok &= vtGrown.vt.capacity == 2 * vt.vt.max_total;

    // Enable lazy EE allocation while a previous step is still pending.
    tinynedo_vulkan_step_async(solver, &p);
    p.ee_enabled = 1;
    tinynedo_vulkan_step_async(solver, &p);
    TinyNedoVulkanBroadphaseStats ee{};
    tinynedo_vulkan_read_broadphase_stats(solver, &ee);
    ok &= ee.ee.max_total == f * (f - 1) / 2 - 1 && ee.ee.overflows > 0 &&
        ee.ee.broadphases > 0 && ee.ee.over_limit == 0 &&
        std::fabs(ee.ee.half_extent_limit - 0.0002f) < 1e-7f;
    ok &= ee.vt.overflows == vt.vt.overflows;
    ok &= tinynedo_vulkan_grow_broadphase(solver) == 1;
    TinyNedoVulkanBroadphaseStats grown{};
    tinynedo_vulkan_read_broadphase_stats(solver, &grown);
    ok &= grown.ee.capacity == 2 * ee.ee.max_total && grown.vt.capacity == vtGrown.vt.capacity;
    tinynedo_vulkan_step_async(solver, &p);
    TinyNedoVulkanProfile profile{};
    tinynedo_vulkan_profile_step(solver, &p, &profile);
    TinyNedoVulkanBroadphaseStats final{};
    tinynedo_vulkan_read_broadphase_stats(solver, &final);
    TinyNedoVulkanMemoryInfo finalMemory{};
    tinynedo_vulkan_memory_info(solver, &finalMemory);
    ok &= final.vt.overflows == vt.vt.overflows && final.ee.overflows == ee.ee.overflows &&
        final.vt.broadphases > vt.vt.broadphases && final.ee.broadphases > ee.ee.broadphases &&
        final.vt.half_extent_limit == initial.vt.half_extent_limit && final.ee.half_extent_limit == ee.ee.half_extent_limit &&
        finalMemory.device_local_bytes - initialMemory.device_local_bytes == final.bytes - initial.bytes;
    const char* policy = std::getenv("TINYNEDO_VK_MEMORY");
    if (policy && std::strcmp(policy, "device") == 0) ok &= finalMemory.mapped_storage_bytes == 0;
    if (initialMemory.mapped_storage_bytes == initialMemory.device_local_bytes)
        ok &= finalMemory.mapped_storage_bytes == finalMemory.device_local_bytes;
    ok &= tinynedo_vulkan_grow_broadphase(solver) == 0;
    ok &= std::memcmp(tinynedo_vulkan_get_pos_ptr(solver), positions.data(), positions.size() * sizeof(float)) == 0;
    std::printf("[%s] Broadphase storage/lazy EE/overflow/grow: VT %u -> %u, EE %u -> %u\n",
        ok ? "PASS" : "FAIL", initial.vt.capacity, final.vt.capacity, ee.ee.capacity, final.ee.capacity);
    tinynedo_vulkan_destroy(solver);
    return ok;
}

static bool testMatrixTileTails(const char* weights, const char* spv, bool storageOnly) {
    bool ok = true;
    for (uint32_t n : {1u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 1023u, 1024u, 1025u}) {
        if (storageOnly && n != 33u && n != 1025u) continue;
        std::vector<float> positions(n * 4, 0.0f), pinned(n, 0.0f);
        std::vector<uint32_t> row(n + 1), neighbors(n), clusters(n, 0u);
        for (uint32_t i = 0; i < n; ++i) {
            positions[i * 4 + 1] = 1.0f;
            positions[i * 4 + 3] = 0.1f;
            pinned[i] = i % 7 == 0 ? 1.0f : 0.0f;
            row[i] = neighbors[i] = i;
        }
        row[n] = n;
        uint32_t coarseRow[2] = {0, 1}, coarseNeighbor = 0;
        float clusterInv = 1.0f / float(n);
        TinyNedoVulkanMeshDesc desc{};
        desc.num_verts = n;
        desc.num_clusters = 1;
        desc.positions = positions.data();
        desc.pinned = pinned.data();
        desc.csr_row_ptr = row.data();
        desc.csr_neighbors = neighbors.data();
        desc.csr_nnz = n;
        desc.cluster_id = clusters.data();
        desc.cluster_inv_size = &clusterInv;
        desc.coarse_row_ptr = coarseRow;
        desc.coarse_neighbors = &coarseNeighbor;
        desc.coarse_nnz = 1;
        if (n == 33u || n == 1025u) ok &= testStorageTransfers(desc, weights, spv);
        ok &= testForwardModes(desc, weights, spv, "Matrix tile tails");
    }
    return ok;
}

static bool trajectoryModeAvailable(TinyNedoVulkanSolver* solver, int mode) {
    if ((mode == TINYNEDO_VK_MODE_COOPMAT && !tinynedo_vulkan_has_coopmat(solver)) ||
        (mode == TINYNEDO_VK_MODE_COOPMAT2 && !tinynedo_vulkan_has_coopmat2(solver))) {
        std::fprintf(stderr, "Requested trajectory backend %s unavailable.\n", tinynedo_vulkan_mode_name(mode));
        return false;
    }
    return true;
}

static bool testTrajectory(const std::string& preset, const char* weights, const char* spv, int frames, int mode) {
    auto sc = tn_scene::buildPresetScene(preset);
    tn_scene::FoldPolicy fold;
    if (sc.isRlFold && !fold.load(weights)) return false;
    auto desc = sc.toMeshDesc();
    auto* solver = tinynedo_vulkan_create(&desc, weights, spv);
    if (!solver) return false;
    if (!trajectoryModeAvailable(solver, mode)) {
        tinynedo_vulkan_destroy(solver);
        return false;
    }
    auto p = makeStepParams(sc, mode);

    double totalGpuMs = 0.0;
    std::vector<float> pinTargets = sc.positions;
    for (int f = 0; f < frames; ++f) {
        float simTime = float(f) / 60.0f;
        if (sc.sphere.dropThrough) {
            float dropDist = 0.42f;
            float cyc = std::fmod(simTime, 3.2f);
            float frac = std::min(cyc / 1.8f, 1.0f);
            float s = frac * frac * (3.0f - 2.0f * frac);
            p.sphere_pos[1] = sc.sphere.y - dropDist * s;
            p.sphere_vel[1] = (cyc < 1.8f) ? (-dropDist * 6.0f * frac * (1.0f - frac) / 1.8f) : 0.0f;
        }
        if (sc.isRlFold) {
            fold.advance();
            fold.setTargets(pinTargets, sc.rlGripV0, sc.rlGripV1);
            tinynedo_vulkan_set_pin_targets(solver, pinTargets.data(), sc.N);
        }
        if (preset == "cape_walk") {
            tn_scene::poseCape(sc, float(f+1) / 60, &pinTargets);
            tinynedo_vulkan_set_capsules(solver, sc.capsules.data(), uint32_t(sc.capsules.size()));
            tinynedo_vulkan_set_pin_targets(solver, pinTargets.data(), sc.N);
        }
        if (sc.hasRods) {
            float swayX = 0.08f * std::sin(simTime * 2.2f);
            float swayZ = 0.04f * std::sin(simTime * 1.4f);
            float yaw = 0.25f * std::sin(simTime * 1.8f);
            float cy = std::cos(yaw), sy = std::sin(yaw);
            p.sphere_pos[0] = sc.sphere.x + swayX;
            p.sphere_pos[2] = sc.sphere.z + swayZ;
            std::fill(pinTargets.begin(), pinTargets.end(), 0.0f);
            for (uint32_t i = 0; i < sc.N; ++i) {
                if (sc.pinned[i] > 0.5f) {
                    float rx = sc.positions[i * 4 + 0] - sc.sphere.x;
                    float ry = sc.positions[i * 4 + 1];
                    float rz = sc.positions[i * 4 + 2] - sc.sphere.z;
                    pinTargets[i * 4 + 0] = sc.sphere.x + swayX + rx * cy - rz * sy;
                    pinTargets[i * 4 + 1] = ry;
                    pinTargets[i * 4 + 2] = sc.sphere.z + swayZ + rx * sy + rz * cy;
                    pinTargets[i * 4 + 3] = 1.0f;
                }
            }
            tinynedo_vulkan_set_pin_targets(solver, pinTargets.data(), sc.N);
        }
        totalGpuMs += tinynedo_vulkan_step(solver, &p, nullptr);
    }
    if (sc.hasRods) {
        float camPos[3] = {0.0f, 0.55f, 1.35f};
        tinynedo_vulkan_build_rod_ribbons(solver, camPos, 0.0055f);
    }

    const float* pos = tinynedo_vulkan_get_pos_ptr(solver);
    bool finite = true;
    float minY = 1e9f, maxY = -1e9f, maxR = 0.0f;
    for (uint32_t i = 0; i < sc.N; ++i) {
        float x = pos[i * 4 + 0], y = pos[i * 4 + 1], z = pos[i * 4 + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) { finite = false; break; }
        minY = std::min(minY, y);
        maxY = std::max(maxY, y);
        maxR = std::max(maxR, std::sqrt(x * x + y * y + z * z));
    }

    float minJ = 1.0f, meanJ = 1.0f;
    uint32_t negTets = 0;
    if (sc.T > 0) {
        minJ = 1e9f;
        double sumJ = 0.0;
        for (uint32_t ti = 0; ti < sc.T; ++ti) {
            uint32_t i0 = sc.tets[ti * 4 + 0], i1 = sc.tets[ti * 4 + 1],
                     i2 = sc.tets[ti * 4 + 2], i3 = sc.tets[ti * 4 + 3];
            tn_scene::Vec3 x0{pos[i0 * 4], pos[i0 * 4 + 1], pos[i0 * 4 + 2]};
            tn_scene::Vec3 d1{pos[i1 * 4] - x0.x, pos[i1 * 4 + 1] - x0.y, pos[i1 * 4 + 2] - x0.z};
            tn_scene::Vec3 d2{pos[i2 * 4] - x0.x, pos[i2 * 4 + 1] - x0.y, pos[i2 * 4 + 2] - x0.z};
            tn_scene::Vec3 d3{pos[i3 * 4] - x0.x, pos[i3 * 4 + 1] - x0.y, pos[i3 * 4 + 2] - x0.z};
            const float* r0 = &sc.tetDmInv[ti * 12 + 0];
            const float* r1 = &sc.tetDmInv[ti * 12 + 4];
            const float* r2 = &sc.tetDmInv[ti * 12 + 8];
            tn_scene::Vec3 f0 = d1 * r0[0] + d2 * r1[0] + d3 * r2[0];
            tn_scene::Vec3 f1 = d1 * r0[1] + d2 * r1[1] + d3 * r2[1];
            tn_scene::Vec3 f2 = d1 * r0[2] + d2 * r1[2] + d3 * r2[2];
            float J = tn_scene::vdot(f0, tn_scene::vcross(f1, f2));
            if (J < minJ) minJ = J;
            if (J <= 0.0f) negTets++;
            sumJ += J;
        }
        meanJ = float(sumJ / sc.T);
    }
    bool volOk = (sc.T == 0) || (meanJ > 0.85f && meanJ < 1.15f && (float)negTets / (float)sc.T < 0.01f);
    bool ok = finite && (minY >= -0.02f) && (maxR < 5.0f) && volOk;

    if (preset == "trampoline") {
        // Cloth is first 625 verts (25x25), center is index 12*25+12=312; jelly is verts 625..840
        float clothCenterY = pos[312 * 4 + 1];
        float jellyMinY = 1e9f;
        for (uint32_t i = 625; i < sc.N; ++i) jellyMinY = std::min(jellyMinY, pos[i * 4 + 1]);
        bool sagged = (clothCenterY < 0.30f);
        bool noTunnel = (jellyMinY >= clothCenterY - 0.05f);
        ok = ok && sagged && noTunnel && (minJ > 0.20f);
        std::printf("[%s] %3df Trajectory %-12s: avgGPU=%.2fms minY=%.3f meanJ=%.3f minJ=%.3f clothCtrY=%.3f jellyMinY=%.3f\n",
                    ok ? "PASS" : "FAIL", frames, preset.c_str(), totalGpuMs / frames, minY, meanJ, minJ, clothCenterY, jellyMinY);
    } else {
        if (preset == "torusknot") ok = ok && (maxY > 0.25f);
        if (preset == "rl_fold") {
            // Grippers after 48 PPO actions in demo.js, including the hold period.
            const float expected[] = {-0.29447405f, 0.045f, 0.28819401f, 0.29712351f, 0.045f, 0.29288162f};
            for (int g = 0; g < 2; ++g) {
                uint32_t v = g ? sc.rlGripV1 : sc.rlGripV0;
                for (int k = 0; k < 3; ++k)
                    ok &= std::abs(pos[4*v+k] - expected[3*g+k]) < 1e-4f;
            }
        }
        if (preset == "cape_walk") {
            ok &= std::abs(pos[2] - sc.positions[2]) > 0.01f;
            for (uint32_t i = 0; i < sc.N; ++i) {
                if (!sc.pinned[i]) continue;
                for (int k = 0; k < 3; ++k)
                    ok &= std::abs(pos[i*4+k] - pinTargets[i*4+k]) < 1e-4f;
            }
        }
        if (preset == "jelly") {
            uint32_t sharpCount = 0;
            for (uint32_t i = sc.N; i < sc.fineN; ++i) {
                if (sc.fineBindings[i].w[2] == 0.0f && sc.fineBindings[i].w[3] == 0.0f) sharpCount++;
            }
            ok = ok && (sharpCount > 0);
        }
        std::printf("[%s] %3df Trajectory %-12s: avgGPU=%.2fms minY=%.3f maxY=%.3f maxR=%.3f meanJ=%.3f minJ=%.3f neg=%u/%u\n",
                    ok ? "PASS" : "FAIL", frames, preset.c_str(), totalGpuMs / frames, minY, maxY, maxR, meanJ, minJ, negTets, sc.T);
    }

    tinynedo_vulkan_destroy(solver);
    return ok;
}

struct ImpactCase {
    int grid, terrain, shape;
    float mass, offset;
    float speed = 4.8f;
    int shots = 1;
};

// Export the actual settled playground at launch, not a second approximation
// of the lattice, mass lumping and material distribution in Python.
static bool exportNedoCase(const char* weights, const char* spv, int mode, const std::filesystem::path& path,
                           ImpactCase c) {
    if (c.terrain || c.shape || c.shots != 1) {
        std::fprintf(stderr, "NeDO export requires one spherical shot on flat ground.\n");
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "Cannot open %s for writing.\n", path.string().c_str());
        return false;
    }
    auto sc = tn_scene::buildPresetScene("playground", {c.grid, false, c.terrain});
    auto desc = sc.toMeshDesc();
    if (std::getenv("TINYNEDO_VK_PLAYGROUND_SCALE") && desc.scale_mode != TINYNEDO_VK_SCALE_SCENE) {
        std::fprintf(stderr, "NeDO comparison requires scene-wide scale.\n");
        return false;
    }
    desc.scale_mode = TINYNEDO_VK_SCALE_SCENE;
    desc.verts_per_body = desc.tets_per_body = 0;
    auto* solver = tinynedo_vulkan_create(&desc, weights, spv);
    if (!solver) return false;
    if (!trajectoryModeAvailable(solver, mode)) {
        tinynedo_vulkan_destroy(solver);
        return false;
    }
    auto p = makeStepParams(sc, mode);
    const uint32_t settleSteps = 30 * p.substeps;
    p.dt /= p.substeps;
    p.substeps = 1;
    for (uint32_t i = 1; i < settleSteps; ++i) tinynedo_vulkan_step(solver, &p, nullptr);
    const auto& shot = sc.shots.front();
    uint32_t n = shot.first + shot.count, t = shot.firstTet + shot.tetCount;
    const float* before = tinynedo_vulkan_get_pos_ptr(solver);
    std::vector<float> previous(before, before + 4 * shot.first);
    tinynedo_vulkan_step(solver, &p, nullptr);
    tn_scene::Vec3 velocity{0, -1.95f, -c.speed};
    tn_scene::launchShot(solver, sc, 0, {c.offset, 1.28f, 1.61f}, velocity, c.mass);
    p.inactive_tail = sc.inactiveTail;
    const float* launch = tinynedo_vulkan_get_pos_ptr(solver);
    std::vector<float> pos(launch, launch + 4*n), vel(4*n);
    for (uint32_t i = 0; i < shot.first; ++i)
        for (int k = 0; k < 3; ++k) vel[4*i+k] = (pos[4*i+k] - previous[4*i+k]) / p.dt;
    for (uint32_t i = shot.first; i < n; ++i) {
        vel[4*i+1] = velocity.y;
        vel[4*i+2] = velocity.z;
    }

    auto write = [&](const auto* data, size_t count) {
        out.write(reinterpret_cast<const char*>(data), count * sizeof(*data));
    };
    out.write("TNJELLY1", 8);
    uint32_t dims[] = {n, t, sc.clusterId[n-1]+1};
    float params[] = {p.gravity, p.damping, p.contact_r, p.contact_k, p.sdf_k, p.friction, p.query_radius};
    write(dims, 3);
    write(params, 7);
    write(pos.data(), 4*n);
    write(vel.data(), 4*n);
    write(sc.restPos.data(), 4*n);
    write(sc.tets.data(), 4*t);
    write(sc.tetMat.data(), 4*t);
    write(sc.tetDmInv.data(), 12*t);
    write(sc.clusterId.data(), n);
    write(sc.superId.data(), dims[2]);
    auto trace = [&](uint32_t hz, uint32_t iterations) {
        p.dt = (1.0f / 60) / (hz / 60);
        p.iterations = iterations;
        write(&hz, 1);
        write(&iterations, 1);
        for (uint32_t f = 0; f < 3*hz/2 && out; ++f) {
            tinynedo_vulkan_step(solver, &p, nullptr);
            write(tinynedo_vulkan_get_pos_ptr(solver), 4*n);
        }
    };
    // Keep the original warm run, then restart both engines with zero
    // optimizer history and the same physical initial state for each budget.
    trace(180, 6);
    for (uint32_t hz : {180u, 300u}) {
        for (uint32_t iters : {6u, 15u}) {
            tinynedo_vulkan_reset(solver, sc.positions.data(), sc.pinned.data());
            tinynedo_vulkan_reset_tet_body(solver, 0, n, pos.data(), vel.data(), sc.restPos.data(),
                                          0, t, sc.tetDmInv.data(), sc.tetMat.data());
            trace(hz, iters);
        }
    }
    tinynedo_vulkan_destroy(solver);
    out.close();
    if (!out) std::fprintf(stderr, "Failed writing %s\n", path.string().c_str());
    return out.good();
}

static bool captureImpacts(const char* weights, const char* spv, int mode, const char* path, bool local) {
    const char* scale = std::getenv("TINYNEDO_VK_PLAYGROUND_SCALE");
    if (scale && std::strcmp(scale, local ? "body-rms" : "scene")) {
        std::fprintf(stderr, "TINYNEDO_VK_PLAYGROUND_SCALE conflicts with requested replay format.\n");
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "Cannot create replay file %s\n", path);
        return false;
    }
    out.write(local ? "TNREPL05" : "TNREPL04", 8);
    auto write = [&](const void* data, size_t words) {
        out.write(static_cast<const char*>(data), words * 4);
    };
    // Keep the case index as a reproducible reset/launch recipe. Each stage
    // starts with one new launch, so the active graph stays fixed within it.
    const int grids[] = {7, 3, 4, 6, 2, 0, 4, 0};
    const float masses[] = {.25f, .38f, .8f, 1.f, 1.8f, 3.f};
    const float stiffness[] = {1.f, .65f, 1.35f};
    for (int index = 0; index < 48; ++index) {
        int kind = index % 8, variant = index / 8;
        bool mixed = kind == 7, pile = kind == 6;
        int grid = grids[kind], terrain = pile ? 0 : (kind + variant) % 4;
        auto sc = tn_scene::buildPresetScene(mixed ? "trampoline" : "playground", {grid, !grid, terrain});
        for (uint32_t i = 0; i < sc.T; ++i) {
            sc.tetMat[i*4+1] *= stiffness[variant % 3];
            sc.tetMat[i*4+2] *= stiffness[variant % 3];
        }
        if (pile) {
            // Four slightly staggered layers of 2x2 cubes.
            for (uint32_t i = 0; i < sc.shots.front().first; ++i) {
                int b = i / 64, layer = b / 4;
                sc.positions[4*i] += (.5f - (b % 4) / 2) * .48f + .012f * layer;
                sc.positions[4*i+1] += .19f * layer;
                sc.positions[4*i+2] += (1 - layer + (b % 4) / 2) * .24f;
            }
        }
        auto desc = sc.toMeshDesc();
        // The replay format determines how many XYZ histories we serialize.
        desc.scale_mode = local && !mixed ? TINYNEDO_VK_SCALE_BODY_RMS : TINYNEDO_VK_SCALE_SCENE;
        bool raw = !mixed && (variant == 0 || variant == 3);
        if (raw) desc.verts_per_body = desc.tets_per_body = 0;
        auto* solver = tinynedo_vulkan_create(&desc, weights, spv);
        if (!solver) return false;
        if (!trajectoryModeAvailable(solver, mode)) {
            tinynedo_vulkan_destroy(solver);
            return false;
        }
        auto p = makeStepParams(sc, mode);
        if (mixed) p.mu *= .75f + .1f * variant;
        if (!mixed && grid)
            for (int f = 0; f < 30; ++f) tinynedo_vulkan_step(solver, &p, nullptr);
        p.dt /= p.substeps;
        p.substeps = 1;
        p.iterations = raw ? 6 : 10;
        std::vector<float> state(sc.N * 16 + 3 * (local && !mixed ? sc.N / 64 : 1));
        int stages = mixed || index == 0 ? 1 : 1 + (kind + variant) % 3;
        for (int stage = 0; stage < stages; ++stage) {
            if (!mixed) {
                int k = index + stage;
                float offset = .045f * ((k * 3 + 3) % 7 - 3);
                float speed = 4.8f + .45f * ((k * 7 + 3) % 5 - 3);
                tn_scene::launchShot(solver, sc, (kind + variant + stage) % 3, {offset, 1.28f, 1.61f},
                                     {0, -1.95f, -speed}, masses[(kind + 2 * variant + 3 * stage) % 6]);
                p.inactive_tail = sc.inactiveTail;
            }
            uint32_t n = sc.N - p.inactive_tail, c = sc.clusterId[n-1] + 1;
            uint32_t steps = stage + 1 < stages ? 84 : (mixed ? 180 : 270);
            uint32_t header[] = {uint32_t(index), uint32_t(stage), n, c, sc.csrRowPtr[n], steps, p.iterations};
            write(header, 7);
            uint32_t scales = local && !mixed ? n / 64 : 1;
            if (local) write(&scales, 1);
            write(sc.csrRowPtr.data(), n + 1);
            write(sc.csrNeighbors.data(), sc.csrRowPtr[n]);
            write(sc.clusterId.data(), n);
            write(sc.superId.data(), c);
            for (uint32_t f = 0; f < steps; ++f) {
                uint32_t iteration = (f * 5 + index) % 6;
                tinynedo_vulkan_training_step(solver, &p, iteration, state.data(), uint32_t(state.size()));
                write(&iteration, 1);
                write(state.data() + sc.N * 16, scales * 3);
                for (int j = 0; j < 4; ++j) write(state.data() + j * sc.N * 4, n * 4);
                write(tinynedo_vulkan_get_pos_ptr(solver), n * 4);
            }
        }
        tinynedo_vulkan_destroy(solver);
        if (!out) break;
    }
    out.write("DONE", 4);
    out.close();
    if (!out) std::fprintf(stderr, "Failed writing replay file %s\n", path);
    return out.good();
}

static bool runImpact(const char* weights, const char* spv, int mode, ImpactCase shotCase,
                      int iterations, bool guarded, bool report, bool settling = false) {
    auto sc = tn_scene::buildPresetScene("playground", {shotCase.grid, false, shotCase.terrain});
    auto desc = sc.toMeshDesc();
    if (!guarded) desc.verts_per_body = desc.tets_per_body = 0;
    auto* solver = tinynedo_vulkan_create(&desc, weights, spv);
    if (!solver) return false;
    if (!trajectoryModeAvailable(solver, mode)) {
        tinynedo_vulkan_destroy(solver);
        return false;
    }
    auto p = makeStepParams(sc, mode);
    p.iterations = iterations;
    for (int f = 0; f < 30; ++f) tinynedo_vulkan_step(solver, &p, nullptr);

    for (int j = 1; j < shotCase.shots; ++j) {
        tn_scene::launchShot(solver, sc, (shotCase.shape + j) % 3, {-shotCase.offset, 1.28f, 1.61f},
                             {0, -1.95f, -4.8f}, 1.f);
        p.inactive_tail = sc.inactiveTail;
        for (int f = 0; f < 28; ++f) tinynedo_vulkan_step(solver, &p, nullptr);
    }
    tn_scene::launchShot(solver, sc, shotCase.shape, {shotCase.offset, 1.28f, 1.61f},
                         {0, -1.95f, -shotCase.speed}, shotCase.mass);
    p.inactive_tail = sc.inactiveTail;
    int samples = report || !guarded ? p.substeps : 1;
    p.substeps /= samples;
    p.dt /= samples;
    const auto& shot = sc.shots[shotCase.shots - 1];
    std::vector<tn_scene::Vec3> last((sc.N - p.inactive_tail) / shot.count);
    std::vector<float> candidate(report && guarded ? sc.N * 4 : 0);
    bool ok = true;
    int interventions = 0;
    float lateSpeed = 0, gridDrift = 0, endSpeed = 0, maxAccel = 0, previousSpeed = 0;
    float rebound = 0, anyLateSpeed = 0;
    int earlyCorrections = 0, lateCorrections = 0, extraCorrections = 0;
    float tailSpeed = 0, tailPeak = 0, tailDrift = 0, tailTravel = 0, tailDrop = 0;
    bool leftTerrain = false;
    for (int f = 1; f <= (settling ? 180 : 90) * samples; ++f) {
        tinynedo_vulkan_step(solver, &p, nullptr);
        const float* pos = tinynedo_vulkan_get_pos_ptr(solver);
        if (report && guarded) {
            tinynedo_vulkan_read_candidate(solver, candidate.data());
            float change2 = 0;
            for (uint32_t i = shot.first; i < shot.first + shot.count; ++i)
                for (int k = 0; k < 3; ++k) {
                    float d = candidate[i*4+k] - pos[i*4+k];
                    change2 += d * d;
                }
            ok &= std::isfinite(change2);
            if (change2 > shot.count * 1e-8f) { // RMS correction > 0.1 mm
                if (f <= 90 * samples) ++interventions;
                if (f <= 15 * samples) ++earlyCorrections;
                else if (f > 90 * samples) ++extraCorrections;
                else if (f > 40 * samples) ++lateCorrections;
            }
        }
        for (size_t body = 0; body < last.size(); ++body) {
            tn_scene::Vec3 center{};
            float mass = 0;
            for (uint32_t k = 0; k < shot.count; ++k) {
                const float* v = pos + 4 * (body * shot.count + k);
                center = center + tn_scene::Vec3{v[0], v[1], v[2]} * v[3];
                mass += v[3];
            }
            center = center * (1.0f / mass);
            ok &= std::isfinite(tn_scene::vlen(center));
            if (body < sc.shots.front().first / shot.count) {
                if (f == 1) last[body] = center;
                float& drift = f <= 90 * samples ? gridDrift : tailDrift;
                drift = std::max(drift, tn_scene::vlen(center - last[body]));
            } else {
                float speed = tn_scene::vlen(center - last[body]) / p.dt;
                float up = (center.y - last[body].y) / p.dt;
                last[body] = center;
                if (settling && shotCase.terrain && std::max(std::abs(center.x), std::abs(center.z)) >= 4.9f)
                    leftTerrain = true;
                if (f > 90 * samples) {
                    tailPeak = std::max(tailPeak, speed);
                    if (body + 1 == last.size()) {
                        tailTravel += speed * p.dt;
                        tailDrop -= up * p.dt;
                        if (f > 170 * samples) tailSpeed += speed / (10 * samples);
                    }
                    continue;
                }
                if (f > 40 * samples) anyLateSpeed = std::max(anyLateSpeed, speed);
                if (body + 1 != last.size()) continue;
                if (!report && f == 20 * samples) ok &= center.y < 0.4f && std::abs(center.z) < 0.3f;
                if (f > 15 * samples && f <= 40 * samples) rebound = std::max(rebound, up);
                if (f > 40 * samples) {
                    lateSpeed = std::max(lateSpeed, speed);
                    maxAccel = std::max(maxAccel, (speed - previousSpeed) / p.dt);
                }
                if (f > 80 * samples) endSpeed += speed / (10 * samples);
                previousSpeed = speed;
            }
        }
    }
    tinynedo_vulkan_destroy(solver);
    if (report) {
        std::printf("impact grid=%d terrain=%d shape=%d kg=%.2f offset=%.3f speed=%.2f shots=%d iterations=%d guarded=%d "
                    "late_mps=%.4f accel_mps2=%.3f drift_m=%.4f end_mps=%.4f rebound_mps=%.4f "
                    "any_late_mps=%.4f corrections=%d/%d",
                    shotCase.grid, shotCase.terrain, shotCase.shape, shotCase.mass, shotCase.offset, shotCase.speed,
                    shotCase.shots, iterations, guarded, lateSpeed, maxAccel, gridDrift, endSpeed, rebound,
                    anyLateSpeed, interventions, 90 * samples);
        if (settling)
            std::printf(" early_corr=%d late_corr=%d tail_corr=%d tail_end_mps=%.4f tail_peak_mps=%.4f "
                        "tail_drift_m=%.4f tail_travel_m=%.4f tail_drop_m=%.4f left_terrain=%d",
                        earlyCorrections, lateCorrections, extraCorrections, tailSpeed, tailPeak,
                        tailDrift, tailTravel, tailDrop, leftTerrain);
        std::putchar('\n');
        return ok;
    }
    ok &= lateSpeed < 4.0f && gridDrift < 0.24f;
    std::printf("[%s] Playground light impact (%dx%d, %s): late speed %.3f m/s, grid drift %.3f m\n",
                ok ? "PASS" : "FAIL", shotCase.grid, shotCase.grid, guarded ? "guarded" : "unguarded",
                lateSpeed, gridDrift);
    return ok;
}

static bool testFreeFlightScale(TinyNedoVulkanSolver* solver, tn_scene::BuiltScene sc, int mode,
                                TinyNedoVulkanScaleMode scale) {
    tinynedo_vulkan_reset(solver, sc.positions.data(), sc.pinned.data());
    tn_scene::launchShot(solver, sc, 0, {.055f, 1.28f, 1.61f}, {0, -1.95f, -5.1f}, .25f);
    auto p = makeStepParams(sc, mode);
    p.dt /= p.substeps;
    p.substeps = 1;
    for (int f = 1; f < 40; ++f) tinynedo_vulkan_step(solver, &p, nullptr);
    const auto& shot = sc.shots.front();
    std::vector<float> snapshot(16 * sc.N + 3 * (sc.N - sc.inactiveTail) / 64), candidate(sc.N * 4);
    tinynedo_vulkan_training_step(solver, &p, 0, snapshot.data(), uint32_t(snapshot.size()));
    tinynedo_vulkan_read_candidate(solver, candidate.data());
    const float* pos = tinynedo_vulkan_get_pos_ptr(solver);
    float g2 = 0, correction2 = 0;
    for (uint32_t i = shot.first; i < shot.first + shot.count; ++i) {
        for (int k = 0; k < 3; ++k) {
            float g = snapshot[4*i+k], d = candidate[4*i+k] - pos[4*i+k];
            g2 += g*g;
            correction2 += d*d;
        }
    }
    float stepX = std::exp(snapshot[16 * sc.N + 3 * (shot.first / 64)]);
    float correction = std::sqrt(correction2 / shot.count);
    std::printf("Free flight scale=%d mode=%d: RMS %.6g N, step X %.6g m, correction %.6g mm\n",
                scale, mode, std::sqrt(g2 / (3 * shot.count)), stepX, 1000 * correction);
    if (!std::isfinite(g2) || !std::isfinite(stepX) || !std::isfinite(correction)) return false;
    return scale != TINYNEDO_VK_SCALE_BODY_RMS_STOP || (std::abs(stepX - 1e-4f) < 1e-8f && correction < 1e-4f);
}

static bool testScaleIsolation(const char* weights, const char* spv, int mode) {
    auto sc = tn_scene::buildPresetScene("playground", {2, false, 0});
    auto desc = sc.toMeshDesc();
    bool ok = true;
    for (auto scale : {TINYNEDO_VK_SCALE_SCENE, TINYNEDO_VK_SCALE_BODY, TINYNEDO_VK_SCALE_BODY_RMS,
                       TINYNEDO_VK_SCALE_BODY_RMS_STOP}) {
        desc.scale_mode = scale;
        auto* solver = tinynedo_vulkan_create(&desc, weights, spv);
        if (!solver) return false;
        std::vector<float> grad(sc.N * 4), baseline(sc.N * 4), out(sc.N * 4);
        for (int mode = 0; mode < TINYNEDO_VK_MODE_COUNT; ++mode) {
            if (mode == TINYNEDO_VK_MODE_COOPMAT && !tinynedo_vulkan_has_coopmat(solver)) continue;
            if (mode == TINYNEDO_VK_MODE_COOPMAT2 && !tinynedo_vulkan_has_coopmat2(solver)) continue;
            // Hold the second solid fixed. Reversing all other gradients
            // preserves the scene RMS; amplifying them also changes the RMS.
            auto probe = [&](float other, std::vector<float>& result, float* scaleOut = nullptr) {
                for (uint32_t i = 0; i < sc.N; ++i)
                    for (uint32_t k = 0; k < 3; ++k)
                        grad[i*4+k] = (i / 64 == 1 ? 1.f : other) * std::sin(.17f * (i % 64) + k);
                tinynedo_vulkan_forward_only(solver, grad.data(), nullptr, nullptr, nullptr, mode,
                                             result.data(), scaleOut, nullptr);
            };
            probe(1, baseline);
            auto relativeChange = [&](float other) {
                probe(other, out);
                float diff = 0, norm = 0;
                for (uint32_t i = 64; i < 128; ++i)
                    for (uint32_t k = 0; k < 3; ++k) {
                        float x = baseline[i*4+k], d = out[i*4+k] - x;
                        diff += d*d;
                        norm += x*x;
                    }
                return std::sqrt(diff / norm);
            };
            float reversed = relativeChange(-1), amplified = relativeChange(32);
            ok &= std::isfinite(reversed) && std::isfinite(amplified);
            if (scale != TINYNEDO_VK_SCALE_SCENE) ok &= reversed < 1e-6f;
            if (scale >= TINYNEDO_VK_SCALE_BODY_RMS) ok &= amplified < 1e-6f;
            if (scale == TINYNEDO_VK_SCALE_BODY_RMS_STOP) {
                float held[3];
                probe(0.0001f, out, held);
                for (float ls : held) ok &= std::abs(ls - std::log(1e-4f)) < 1e-5f;
                for (uint32_t i = 0; i < 64; ++i) {
                    for (int k = 0; k < 3; ++k) {
                        ok &= out[4*i+k] == 0;
                        ok &= out[256+4*i+k] == baseline[256+4*i+k];
                    }
                }
                probe(1, out);
                ok &= out == baseline;
            }
            std::printf("Isolation scale=%d mode=%d reversed=%.6g amplified=%.6g\n", scale, mode, reversed, amplified);
        }
        if (scale != TINYNEDO_VK_SCALE_SCENE) {
            // Probe the committed scales with identical inputs before/after
            // replacing one solid. The forward-only call does not commit.
            std::vector<float> zero(sc.N * 4), stepped(sc.N * 4);
            auto probeHistory = [&](std::vector<float>& result) {
                tinynedo_vulkan_forward_only(solver, grad.data(), zero.data(), zero.data(), nullptr,
                                             TINYNEDO_VK_MODE_REPO_GLSL450, result.data(), nullptr, nullptr);
            };
            tinynedo_vulkan_reset(solver, sc.positions.data(), sc.pinned.data());
            probeHistory(baseline);
            auto p = makeStepParams(sc, TINYNEDO_VK_MODE_REPO_GLSL450);
            tinynedo_vulkan_step(solver, &p, nullptr);
            probeHistory(stepped);
            uint32_t t = sc.shots.front().tetCount;
            tinynedo_vulkan_reset_tet_body(solver, 64, 64, sc.positions.data() + 256, zero.data(),
                                          sc.restPos.data() + 256, t, t, sc.tetDmInv.data() + t*12, sc.tetMat.data() + t*4);
            probeHistory(out);
            bool advanced = false;
            for (uint32_t i = 0; i < 256; ++i) {
                advanced |= stepped[256+i] != baseline[256+i];
                ok &= out[i] == stepped[i] && out[256+i] == baseline[256+i];
            }
            ok &= advanced;
            p.dt /= p.substeps;
            p.substeps = 1;
            uint32_t capacity = 16 * sc.N + 3 * (sc.N - p.inactive_tail) / 64;
            std::vector<float> snapshot(capacity + 1, 123.f);
            tinynedo_vulkan_training_step(solver, &p, 0, snapshot.data(), capacity);
            const float* scales = snapshot.data() + 16 * sc.N;
            bool distinct = false;
            for (int k = 0; k < 3; ++k) {
                ok &= std::abs(scales[3+k] - std::log(1e-4f)) < 1e-5f;
                distinct |= scales[k] != scales[3+k];
            }
            ok &= distinct && snapshot.back() == 123.f;
        }
        if (scale >= TINYNEDO_VK_SCALE_BODY_RMS) ok &= testFreeFlightScale(solver, sc, mode, scale);
        tinynedo_vulkan_destroy(solver);
    }
    std::printf("[%s] Independent body controllers\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool testPlayground(const char* weights, const char* spv, int mode, bool storageOnly) {
    bool ok = true;
    for (int terrain = 0; terrain < (storageOnly ? 1 : 4); ++terrain) {
        tn_scene::Playground play{3, terrain != 0, terrain};
        auto sc = tn_scene::buildPresetScene("playground", play);
        auto desc = sc.toMeshDesc();
        auto* solver = tinynedo_vulkan_create(&desc, weights, spv);
        if (!solver) return false;
        const auto& ball = sc.shots[0];
        const auto& cube = sc.shots[1];
        if (play.groundOnly) {
            ok &= ball.first == 0;
            tn_scene::launchShot(solver, sc, 0, {-0.25f, 0.42f, 0.4f}, {0, -2, 0}, 0.5f);
            auto flight = makeStepParams(sc, mode);
            for (int f = 0; f < 3; ++f) tinynedo_vulkan_step(solver, &flight, nullptr);
            const float* xyz = tinynedo_vulkan_get_pos_ptr(solver);
            float height = 0.42f - 2 * 0.05f - 0.5f * flight.gravity * 0.05f * 0.05f;
            for (uint32_t i = 0; i < ball.count; ++i)
                ok &= std::abs(xyz[i*4+1] - sc.restPos[i*4+1] - height) < 0.01f;
            tn_scene::launchShot(solver, sc, 1, { 0.25f, 0.42f, -0.4f}, {0, -2, 0}, 1.5f);
        } else {
            ok &= sc.restPos[(ball.first - 1) * 4 + 3] == 8;
            auto step = makeStepParams(sc, mode);
            step.dt /= step.substeps;
            step.substeps = 1;
            uint32_t scales = desc.scale_mode == TINYNEDO_VK_SCALE_SCENE ? 1 : ball.first / ball.count;
            std::vector<float> state(sc.N * 16 + 3 * scales);
            tinynedo_vulkan_training_step(solver, &step, 0, state.data(), uint32_t(state.size()));
            for (uint32_t i = 4 * sc.N; i < 12 * sc.N; ++i) ok &= state[i] == 0;
            for (uint32_t k = 0; k < 3 * scales; ++k)
                ok &= std::abs(state[16 * sc.N + k] - std::log(1e-4f)) < 1e-5f;
            tinynedo_vulkan_training_step(solver, &step, 3, state.data(), uint32_t(state.size()));
            bool hasHistory = false;
            for (uint32_t i = 0; i < ball.first; ++i)
                hasHistory |= state[8 * sc.N + 4*i + 1] != 0;
            ok &= hasHistory;
            const float* captured = tinynedo_vulkan_get_pos_ptr(solver);
            std::vector<float> expected(captured, captured + ball.first * 4);
            tinynedo_vulkan_reset(solver, sc.positions.data(), sc.pinned.data());
            for (int i = 0; i < 2; ++i) tinynedo_vulkan_step(solver, &step, nullptr);
            const float* normal = tinynedo_vulkan_get_pos_ptr(solver);
            for (size_t i = 0; i < expected.size(); ++i) ok &= std::abs(normal[i] - expected[i]) < 1e-6f;
            tinynedo_vulkan_reset(solver, sc.positions.data(), sc.pinned.data());
        }
        if (!play.groundOnly) tn_scene::launchShot(solver, sc, 0, {0, 0.16f, 0.78f}, {0, 0, -5}, 2);
        auto p = makeStepParams(sc, mode);
        std::array<float, 2> gap{100, 100};
        for (int f = 0; f < 18; ++f) {
            tinynedo_vulkan_step(solver, &p, nullptr);
            if (!play.groundOnly || f < 3) continue;
            const float* xyz = tinynedo_vulkan_get_pos_ptr(solver);
            for (size_t k = 0; k < gap.size(); ++k) {
                const auto& shot = sc.shots[k];
                for (uint32_t i = shot.first; i < shot.first + shot.count; ++i)
                    gap[k] = std::min(gap[k], xyz[i*4+1] - play.profile(xyz[i*4+2]).first);
            }
        }
        const float* pos = tinynedo_vulkan_get_pos_ptr(solver);
        for (uint32_t i = 0; i < sc.N * 4; ++i) ok &= std::isfinite(pos[i]);
        if (play.groundOnly) {
            for (size_t k = 0; k < gap.size(); ++k) {
                const auto& shot = sc.shots[k];
                float mass = 0;
                for (uint32_t i = shot.first; i < shot.first + shot.count; ++i) mass += pos[i*4+3];
                ok &= gap[k] > -0.005f && gap[k] < 0.012f;
                ok &= std::abs(mass - (k == 0 ? 0.5f : 1.5f)) < 1e-4f;
                std::printf("Playground terrain %d: closest gap %.4f, mass %.3f\n", terrain, gap[k], mass);
            }
        } else {
            float displacement = 0;
            for (uint32_t i = 0; i < ball.first; ++i)
                displacement = std::max(displacement, sc.positions[i*4+2] - pos[i*4+2]);
            ok &= displacement > 0.04f && displacement < 1.0f;
            std::printf("Playground grid impact: displacement %.4f\n", displacement);
            float before = pos[0];
            auto bindings = sc.fineBindings;
            for (size_t i = 1; i <= sc.shots.size(); ++i)
                tn_scene::launchShot(solver, sc, 2, {0, 0.8f, float(i)}, {0, -1, 0}, 0.5f, bindings.data());
            pos = tinynedo_vulkan_get_pos_ptr(solver);
            ok &= before == pos[0] && sc.inactiveTail == 0 && pos[cube.first*4+1] > 0.7f;
            ok &= std::abs(pos[ball.first*4+2] - float(sc.shots.size())) < 0.07f;
            for (uint32_t i = ball.firstMid; i < ball.firstMid + ball.midCount; ++i)
                for (auto index : bindings[i].idx) ok &= index >= ball.first && index < ball.first + ball.count;
        }
        tinynedo_vulkan_destroy(solver);
    }
    std::printf("[%s] Jelly playground impacts and terrain\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool testSmoke(const char* preset, const char* weights, const char* spv, int mode) {
    auto sc = tn_scene::buildPresetScene(preset);
    auto desc = sc.toMeshDesc();
    auto* solver = tinynedo_vulkan_create(&desc, smokeWeightsPath(weights).c_str(), spv);
    if (!solver) return false;
    tn_smoke::init(solver, spv);
    auto& p = sc.smoke;
    std::vector<float> field(sc.N * 4), velocity(sc.N * 4), pressure(sc.N);
    auto cell = [&](float x, float y) {
        return ((p.nz / 2) * p.ny + uint32_t(y * p.ny)) * p.nx + uint32_t(x * p.nx);
    };
    auto advance = [&]() {
        p.time += 1.0f / 60;
        tn_smoke::stepAsync(solver, p, 4, mode);
        tn_smoke::readback(solver, field.data(), velocity.data(), pressure.data());
    };
    advance();
    uint32_t source = cell(0.52f, 0.11f), brush = cell(0.25f, 0.7f);
    bool ok = field[4 * source] > 0.1f && velocity[4 * source + 1] > 0 && field[4 * brush] == 0;
    p.brush[0] = 0.25f;
    p.brush[1] = 0.7f;
    p.brush[3] = 1;
    p.impulse[1] = 1;
    advance();
    ok &= field[4 * brush] > 0.5f;
    p.obstacle[0] = p.brush[0];
    p.obstacle[1] = p.brush[1];
    advance();
    ok &= field[4 * brush] == 0 && velocity[4 * brush + 1] == 0 && pressure[brush] == 0;
    float peak = 0;
    for (uint32_t i = 0; i < sc.N; ++i) {
        ok &= std::isfinite(pressure[i]) && std::isfinite(field[i*4]) && std::isfinite(field[i*4+1]);
        for (int k = 0; k < 3; ++k) ok &= std::isfinite(velocity[i*4+k]);
        if (p.nz == 1) ok &= velocity[i*4+2] == 0;
        peak = std::max(peak, std::abs(pressure[i]));
    }
    ok &= peak > 1e-4f && peak < 200;
    std::printf("[%s] %s: emitter, brush, moving obstacle, peak pressure %.4f\n", ok ? "PASS" : "FAIL", preset, peak);
    tinynedo_vulkan_destroy(solver);
    return ok;
}

int main(int argc, char** argv) {
    const char* weights = (argc > 1) ? argv[1] : TINYNEDO_DEFAULT_WEIGHTS;
    const char* spv     = (argc > 2) ? argv[2] : TINYNEDO_DEFAULT_SPV_DIR;
    char* end = nullptr;
    long requestedMode = TINYNEDO_VK_MODE_AUTO;
    if (argc > 3) requestedMode = std::strtol(argv[3], &end, 10);
    if (requestedMode < TINYNEDO_VK_MODE_AUTO || requestedMode >= TINYNEDO_VK_MODE_COUNT ||
        (end && (end == argv[3] || *end))) {
        std::fprintf(stderr, "Trajectory mode must be -1 (Auto), 0 (Repo GLSL), 1 (Scalar FP16), 2 (CoopMat), or 3 (CoopMat2).\n");
        return 1;
    }
    int mode = int(requestedMode);
    bool storageOnly = argc > 4 && std::strcmp(argv[4], "--storage-only") == 0;
    bool impactReport = argc > 4 && std::strcmp(argv[4], "--impact-report") == 0;
    bool holdout = argc > 4 && std::strcmp(argv[4], "--impact-holdout") == 0;
    bool localHoldout = argc > 4 && std::strcmp(argv[4], "--local-holdout") == 0;
    bool unguarded = argc > 4 && std::strcmp(argv[4], "--settling-unguarded") == 0;
    bool settling = unguarded || (argc > 4 && std::strcmp(argv[4], "--settling-report") == 0);
    bool localCapture = argc > 4 && std::strcmp(argv[4], "--capture-local") == 0;
    bool nedo = argc == 6 && std::strcmp(argv[4], "--nedo-scenes") == 0;
    if (argc == 6 && (localCapture || std::strcmp(argv[4], "--capture-impacts") == 0))
        return captureImpacts(weights, spv, mode, argv[5], localCapture) ? 0 : 1;
    if (!nedo && (argc > 5 || (argc > 4 && !storageOnly && !impactReport && !holdout && !localHoldout && !settling))) {
        std::fprintf(stderr, "Usage: test_parity_vulkan [weights [shaders [mode [--storage-only|--impact-report|--impact-holdout|--local-holdout|--settling-report|--settling-unguarded|--capture-impacts file|--capture-local file|--nedo-scenes directory]]]]\n");
        return 1;
    }

    bool allOk = true;
    const ImpactCase light{7, 0, 0, 0.25f, 0};
    const ImpactCase grid9{9, 0, 0, .25f, -.035f, 4.9f};
    if (impactReport || holdout || localHoldout || settling || nedo) {
        const std::vector<ImpactCase> cases = {light, {7, 0, 0, 1, 0}, {5, 1, 1, 3, -0.08f},
                                    {5, 2, 2, 0.5f, 0.07f}, {9, 3, 0, 0.75f, 0.13f},
                                    {8, 0, 1, 0.35f, -0.11f}, {3, 3, 2, 2.25f, 0.04f}};
        const std::vector<ImpactCase> unseen = {
            {10, 0, 0, .25f, .055f, 5.1f}, {5, 0, 1, .45f, -.12f, 4.4f, 3},
            {8, 1, 2, .65f, .02f, 5.2f}, {9, 2, 0, 1.25f, -.19f, 4.65f, 2},
            {6, 3, 1, 2.7f, .06f, 5.f}, {11, 3, 0, .3f, -.09f, 4.4f},
            {4, 0, 2, 2.1f, .11f, 5.3f, 3}, {8, 3, 0, .55f, .18f, 4.85f, 2}
        };
        const std::vector<ImpactCase> localCases = {
            grid9, {5, 0, 2, .42f, .09f, 5.25f, 2},
            {8, 1, 0, .32f, .13f, 4.25f, 3}, {5, 1, 1, 1.6f, -.1f, 5.35f},
            {10, 2, 0, 1.15f, -.16f, 4.75f, 2}, {8, 2, 2, .58f, .05f, 4.55f},
            {9, 3, 1, 2.4f, -.07f, 5.15f, 3}, {11, 3, 0, .28f, .115f, 4.7f}
        };
        if (nedo) {
            std::filesystem::path dir(argv[5]);
            return exportNedoCase(weights, spv, mode, dir / "light.bin", light) &&
                   exportNedoCase(weights, spv, mode, dir / "heavy.bin", cases[1]) &&
                   exportNedoCase(weights, spv, mode, dir / "grid9.bin", grid9) &&
                   exportNedoCase(weights, spv, mode, dir / "grid10.bin", unseen.front()) ? 0 : 1;
        }
        if (settling) {
            for (const auto* suite : {&unseen, &localCases})
                for (auto c : *suite)
                    allOk &= runImpact(weights, spv, mode, c, 6, !unguarded, true, true);
            return allOk ? 0 : 1;
        }
        for (auto c : localHoldout ? localCases : holdout ? unseen : cases)
            for (int iters : {6, 4})
                for (bool guarded : {false, true})
                    allOk &= runImpact(weights, spv, mode, c, iters, guarded, true);
        return allOk ? 0 : 1;
    }
    allOk &= testScaleIsolation(weights, spv, mode);
    allOk &= testPlayground(weights, spv, mode, storageOnly);
    if (!storageOnly) {
        allOk &= runImpact(weights, spv, mode, light, 6, true, false);
        // The integration guard can hide scene-wide runaway after separation.
        const char* scale = std::getenv("TINYNEDO_VK_PLAYGROUND_SCALE");
        if (!scale || !std::strcmp(scale, "body-rms"))
            allOk &= runImpact(weights, spv, mode, grid9, 6, false, false);
    }
    allOk &= testStretchedBroadphase(weights, spv);
    allOk &= testBroadphaseStorage(weights, spv);
    if (storageOnly) {
        allOk &= testMatrixTileTails(weights, spv, true);
        std::printf("\n=== STORAGE SUITE: %s ===\n", allOk ? "ALL PASSED" : "FAILED");
        return allOk ? 0 : 1;
    }
    allOk &= testRestPoseZeroForce("sphere3",    weights, spv, 1e-4f);
    allOk &= testRestPoseZeroForce("jelly",      weights, spv, 1e-3f);
    allOk &= testRestPoseZeroForce("trampoline", weights, spv, 1e-3f);
    auto sc = tn_scene::buildPresetScene("trampoline");
    auto desc = sc.toMeshDesc();
    allOk &= testForwardModes(desc, weights, spv, "3-Level v3 Forward");
    allOk &= testMatrixTileTails(weights, spv, false);
    allOk &= testTrajectory("sphere3",     weights, spv, 120, mode);
    allOk &= testTrajectory("jelly",       weights, spv, 180, mode);
    allOk &= testTrajectory("trampoline",  weights, spv, 120, mode);
    allOk &= testTrajectory("abd_box",     weights, spv, 120, mode);
    allOk &= testTrajectory("hammock2way", weights, spv, 90, mode);
    allOk &= testTrajectory("torusknot",   weights, spv, 90, mode);
    allOk &= testTrajectory("tear",        weights, spv, 90, mode);
    allOk &= testTrajectory("rl_fold",     weights, spv, 110, mode);
    allOk &= testTrajectory("cape_walk",   weights, spv, 45, mode);
    allOk &= testTrajectory("hair_rods",   weights, spv, 90, mode);
    allOk &= testSmoke("smoke2d", weights, spv, mode);
    allOk &= testSmoke("smoke3d", weights, spv, mode);

    std::printf("\n=== PARITY SUITE: %s ===\n", allOk ? "ALL PASSED" : "FAILED");
    return allOk ? 0 : 1;
}
