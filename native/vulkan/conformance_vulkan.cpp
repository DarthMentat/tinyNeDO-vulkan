// Vulkan conformance runner.
//
// Consumes the backend-neutral scene packs written by conformance/pack_scenes.mjs
// and emits result files in the same record format as every other backend:
//
//   conformance_vulkan <pack_dir> <out_root> [weights.f16.bin] [spv_dir] [--tag name]
//
// Output: <out_root>/vulkan-<mode>[-<tag>]/<scene>.tnpk, one directory per
// compute path the device supports (glsl450, scalar_f16, coopmat, coopmat2).
// Runs on any Vulkan 1.3 driver, including Mesa lavapipe on GPU-less CI.

#include "tinynedo_vulkan.h"
#include "tinynedo_app_paths.h"
#include "../../conformance/lib/tnpk.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const char* modeDirName(int mode) {
    switch (mode) {
        case TINYNEDO_VK_MODE_REPO_GLSL450: return "glsl450";
        case TINYNEDO_VK_MODE_SCALAR_F16:   return "scalar_f16";
        case TINYNEDO_VK_MODE_COOPMAT:      return "coopmat";
        case TINYNEDO_VK_MODE_COOPMAT2:     return "coopmat2";
        default:                            return "unknown";
    }
}

static TinyNedoVulkanMeshDesc meshFromPack(const tnpk::File& pk) {
    TinyNedoVulkanMeshDesc d{};
    d.num_verts = pk.count("m.positions") / 4u;
    d.num_faces = pk.count("m.faces") / 4u;
    d.num_hinges = pk.count("m.hinges") / 4u;
    d.num_clusters = pk.count("m.cluster_inv_size");
    d.positions = pk.f32("m.positions");
    d.pinned = pk.f32("m.pinned");
    d.faces = pk.u32("m.faces");
    d.face_dm_inv = pk.f32("m.face_dm_inv");
    d.face_area = pk.f32("m.face_area");
    d.hinges = pk.u32("m.hinges");
    d.hinge_weight = pk.f32("m.hinge_weight");
    d.csr_row_ptr = pk.u32("m.csr_row_ptr");
    d.csr_neighbors = pk.u32("m.csr_neighbors");
    d.csr_nnz = pk.count("m.csr_neighbors");
    d.cluster_id = pk.u32("m.cluster_id");
    d.cluster_inv_size = pk.f32("m.cluster_inv_size");
    d.coarse_row_ptr = pk.u32("m.coarse_row_ptr");
    d.coarse_neighbors = pk.u32("m.coarse_neighbors");
    d.coarse_nnz = pk.count("m.coarse_neighbors");
    d.num_tets = pk.count("m.tets") / 4u;
    d.tets = pk.u32("m.tets");
    d.tet_dm_inv = pk.f32("m.tet_dm_inv");
    d.tet_mat = pk.f32("m.tet_mat");
    d.num_supers = pk.count("m.super_inv_size");
    d.super_id = pk.u32("m.super_id");
    d.super_inv_size = pk.f32("m.super_inv_size");
    d.super_row_ptr = pk.u32("m.super_row_ptr");
    d.super_neighbors = pk.u32("m.super_neighbors");
    d.super_nnz = pk.count("m.super_neighbors");
    d.num_edges = pk.count("m.edges") / 2u;
    d.edges = pk.u32("m.edges");
    d.rest_pos = pk.f32("m.rest_pos");
    d.rest_excl_r2 = pk.scalarF("m.rest_excl_r2");
    return d;
}

// Every parameter is set explicitly; this must stay in lockstep with stepOpts() in run_webgpu.mjs.
static TinyNedoVulkanStepParams paramsFromPack(const tnpk::File& pk, int mode) {
    TinyNedoVulkanStepParams p{};
    p.substeps = pk.scalarU("p.substeps");
    p.iterations = pk.scalarU("p.iterations");
    p.dt = pk.scalarF("p.dt");
    p.gravity = pk.scalarF("p.gravity");
    p.damping = pk.scalarF("p.damping");
    p.mu = pk.scalarF("p.mu");
    p.ka = pk.scalarF("p.ka");
    p.warp_scale = pk.scalarF("p.warp_scale");
    p.weft_scale = pk.scalarF("p.weft_scale");
    std::memcpy(p.wind, pk.vecF("p.wind", 3), 12);
    p.wind_drag = pk.scalarF("p.wind_drag");
    p.wind_lift = pk.scalarF("p.wind_lift");
    p.floor_y = pk.scalarF("p.floor_y");
    p.contact_r = pk.scalarF("p.contact_r");
    p.contact_k = pk.scalarF("p.contact_k");
    p.sdf_k = pk.scalarF("p.sdf_k");
    p.friction = pk.scalarF("p.friction");
    p.friction_eps = 0.01f;
    p.query_radius = pk.scalarF("p.query_radius");
    std::memcpy(p.sphere_pos, pk.vecF("p.sphere", 4), 16);
    std::memcpy(p.sphere_vel, pk.vecF("p.sphere_vel", 3), 12);
    p.sphere_is_spin = 0;
    p.box_pos[0] = 0.0f; p.box_pos[1] = -10.0f; p.box_pos[2] = 0.0f; p.box_pos[3] = 0.0f;
    p.box_half[0] = p.box_half[1] = p.box_half[2] = 0.1f;
    p.box_rot0[0] = 1.0f; p.box_rot1[1] = 1.0f; p.box_rot2[2] = 1.0f;
    p.pull_vertex = 0xFFFFFFFFu;
    p.pull_radius = 0.12f;
    p.ee_enabled = pk.scalarU("p.ee_enabled") ? 1 : 0;
    p.use_pin_targets = pk.has("t.pin_vel") ? 1 : 0;
    p.mode = mode;
    return p;
}

// a + v * t in double precision, rounded to f32 once: the same arithmetic as
// capsulesAtFrame() / pinTargetsAtFrame() in conformance/scenes.mjs. The volatile
// keeps the compiler from fusing the multiply and add, which JavaScript never does.
static float scripted(float a, float v, double t) {
    volatile double prod = double(v) * t;
    return float(double(a) + prod);
}

// Scripted colliders and pin targets for one frame (1-based).
static void applyScript(TinyNedoVulkanSolver* s, const tnpk::File& pk, uint32_t frame, uint32_t N) {
    const double dt = double(pk.scalarF("p.dt"));
    if (pk.has("p.capsules")) {
        const uint32_t n = pk.count("p.capsules") / 12u;
        const float* c0 = pk.f32("p.capsules");
        const double t = double(frame - 1u) * dt;
        std::vector<TinyNedoVulkanCapsule> caps(n);
        for (uint32_t c = 0; c < n; ++c) {
            const float* row = c0 + c * 12u;
            for (int k = 0; k < 3; ++k) {
                caps[c].p0[k] = scripted(row[k], row[8 + k], t);
                caps[c].p1[k] = scripted(row[4 + k], row[8 + k], t);
                caps[c].vel[k] = row[8 + k];
            }
            caps[c].r = row[3];
            caps[c]._pad = 0.0f;
            caps[c]._pad2 = 0.0f;
        }
        tinynedo_vulkan_set_capsules(s, caps.data(), n);
    }
    if (pk.has("t.pin_vel")) {
        const float* vel = pk.vecF("t.pin_vel", 3);
        const float* rest = pk.f32("m.rest_pos");
        const float* pinned = pk.f32("m.pinned");
        const double t = double(frame) * dt;
        std::vector<float> targets(size_t(N) * 4u, 0.0f);
        for (uint32_t i = 0; i < N; ++i) {
            if (pinned[i] <= 0.5f) continue;
            for (int k = 0; k < 3; ++k) targets[i * 4u + k] = scripted(rest[i * 4u + k], vel[k], t);
            targets[i * 4u + 3u] = 1.0f;
        }
        tinynedo_vulkan_set_pin_targets(s, targets.data(), N);
    }
}

static bool runScene(const fs::path& packPath, const fs::path& outRoot, const std::string& tag,
                     const char* weights, const char* spv, int mode, bool announce) {
    const tnpk::File pk = tnpk::File::read(packPath.string());
    const std::string id = packPath.stem().string();
    TinyNedoVulkanMeshDesc desc = meshFromPack(pk);
    const uint32_t N = desc.num_verts;
    if (N == 0 || pk.count("k.grad_in") != N * 4u || pk.count("k2.grad_in") != N * 4u ||
        pk.count("k.pos_perturbed") != N * 4u || pk.count("p.capsules") % 12u != 0u) {
        std::fprintf(stderr, "[FAIL] %s: malformed scene pack\n", id.c_str());
        return false;
    }

    TinyNedoVulkanSolver* s = tinynedo_vulkan_create(&desc, weights, spv);
    if (!s) { std::fprintf(stderr, "[FAIL] %s: solver creation failed\n", id.c_str()); return false; }
    if (announce) std::printf("Vulkan device: %s / %s\n", tinynedo_vulkan_device_name(s), tinynedo_vulkan_driver_info(s));
    if ((mode == TINYNEDO_VK_MODE_COOPMAT && !tinynedo_vulkan_has_coopmat(s)) ||
        (mode == TINYNEDO_VK_MODE_COOPMAT2 && !tinynedo_vulkan_has_coopmat2(s))) {
        tinynedo_vulkan_destroy(s);
        return true; // unavailable on this device: reported once by the caller
    }
    auto t0 = std::chrono::steady_clock::now();
    TinyNedoVulkanStepParams p = paramsFromPack(pk, mode);

    // Kernel test 1: one neural V-cycle forward pass from fixed inputs, two input sets.
    std::vector<float> update(N * 4u, 0.0f), update2(N * 4u, 0.0f);
    float lsOut[3] = {0, 0, 0}, lsOut2[3] = {0, 0, 0};
    tinynedo_vulkan_forward_only(s, pk.f32("k.grad_in"), pk.f32("k.last_grad"), pk.f32("k.last_update"),
                                 pk.vecF("k.log_scale_in", 3), mode, update.data(), lsOut, nullptr);
    tinynedo_vulkan_forward_only(s, pk.f32("k2.grad_in"), pk.f32("k2.last_grad"), pk.f32("k2.last_update"),
                                 pk.vecF("k2.log_scale_in", 3), mode, update2.data(), lsOut2, nullptr);

    // Kernel test 2: physics gradient at a perturbed state (candidate = inertial = positions).
    std::vector<float> grad(N * 4u, 0.0f);
    tinynedo_vulkan_reset(s, pk.f32("k.pos_perturbed"), desc.pinned);
    applyScript(s, pk, 1u, N);
    tinynedo_vulkan_eval_grad_only(s, &p, grad.data());

    // Trajectory test: full solver steps from the rest state.
    tinynedo_vulkan_reset(s, desc.positions, desc.pinned);
    const uint32_t frames = pk.scalarU("t.frames");
    const uint32_t numCk = pk.count("t.checkpoints");
    const uint32_t* ck = pk.u32("t.checkpoints");
    std::vector<float> traj(size_t(numCk) * N * 3u, 0.0f);
    uint32_t c = 0;
    for (uint32_t frame = 1; frame <= frames; ++frame) {
        applyScript(s, pk, frame, N);
        tinynedo_vulkan_step(s, &p, nullptr);
        if (c < numCk && ck[c] == frame) {
            const float* pos = tinynedo_vulkan_get_pos_ptr(s);
            for (uint32_t i = 0; i < N; ++i) {
                traj[(size_t(c) * N + i) * 3u + 0u] = pos[i * 4u + 0u];
                traj[(size_t(c) * N + i) * 3u + 1u] = pos[i * 4u + 1u];
                traj[(size_t(c) * N + i) * 3u + 2u] = pos[i * 4u + 2u];
            }
            ++c;
        }
    }

    const std::string dirName = std::string("vulkan-") + modeDirName(mode) + (tag.empty() ? "" : "-" + tag);
    const fs::path outDir = outRoot / dirName;
    fs::create_directories(outDir);
    const uint64_t fnv = pk.fnv();
    const uint32_t fnvWords[2] = {uint32_t(fnv & 0xFFFFFFFFull), uint32_t(fnv >> 32)};

    tnpk::File out;
    out.putText("meta.backend", "vulkan");
    out.putText("meta.variant", modeDirName(mode));
    // The driver version goes into the device string: fingerprints are keyed by it, and the
    // device name alone does not change when only the driver is updated.
    std::string device = tinynedo_vulkan_device_name(s);
    if (*tinynedo_vulkan_driver_info(s)) device += std::string(" / ") + tinynedo_vulkan_driver_info(s);
    out.putText("meta.device", device);
    out.putText("meta.weights", "f16"); // the native backend loads the FP16 weight file
    out.putU32("meta.pack_fnv1a64", fnvWords, 2);
    out.putF32("fwd.update", update.data(), update.size());
    out.putF32("fwd.log_scale", lsOut, 3);
    out.putF32("fwd2.update", update2.data(), update2.size());
    out.putF32("fwd2.log_scale", lsOut2, 3);
    out.putF32("grad.grad", grad.data(), grad.size());
    out.putU32("traj.checkpoints", ck, numCk);
    out.putF32("traj.pos", traj.data(), traj.size());
    out.write((outDir / (id + ".tnpk")).string());

    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[ok] %-20s %-15s %.1f s\n", dirName.c_str(), id.c_str(), secs);
    tinynedo_vulkan_destroy(s);
    return true;
}

int main(int argc, char** argv) {
    std::vector<std::string> pos;
    std::string tag;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tag" && i + 1 < argc) tag = argv[++i];
        else pos.push_back(a);
    }
    if (pos.size() < 2) {
        std::fprintf(stderr, "usage: conformance_vulkan <pack_dir> <out_root> [weights.f16.bin] [spv_dir] [--tag name]\n");
        return 2;
    }
    const fs::path packDir = pos[0], outRoot = pos[1];
    const std::string weights = pos.size() > 2 ? pos[2] : TINYNEDO_DEFAULT_WEIGHTS;
    const std::string spv = pos.size() > 3 ? pos[3] : TINYNEDO_DEFAULT_SPV_DIR;

    std::vector<fs::path> packs;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(packDir, ec)) {
        if (e.path().extension() == ".tnpk") packs.push_back(e.path());
    }
    if (ec || packs.empty()) {
        std::fprintf(stderr, "no scene packs in %s (run `node conformance/pack_scenes.mjs` first)\n", packDir.string().c_str());
        return 2;
    }
    std::sort(packs.begin(), packs.end());

    bool ok = true;
    bool announce = true;
    try {
        for (int mode = 0; mode < TINYNEDO_VK_MODE_COUNT; ++mode) {
            for (const auto& pk : packs) {
                ok = runScene(pk, outRoot, tag, weights.c_str(), spv.c_str(), mode, announce) && ok;
                announce = false;
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        return 1;
    }
    return ok ? 0 : 1;
}
