// Metal conformance runner.
//
// Consumes the backend-neutral scene packs written by conformance/pack_scenes.mjs
// and emits result files in the same record format as every other backend:
//
//   conformance_metal <pack_dir> <out_root> [weights.f16.bin] [shader.metal] [--tag name]
//
// Output: <out_root>/metal-<variant>[-<tag>]/<scene>.tnpk for the two network
// paths, `scalar` and `mma` (simdgroup_matrix).
//
// The Metal backend has no self-contact (no broadphase, no VT/EE contact, no
// Planar-DAT truncation), so for scenes whose result depends on it
// (`t.self_contact` = 1) the kernel tests still run but the trajectory is skipped
// and the result file says why in a `traj.skipped` record.

#include "tinynedo_metal.h"
#include "../../conformance/lib/tnpk.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static TinyNedoMetalMeshDesc meshFromPack(const tnpk::File& pk) {
    TinyNedoMetalMeshDesc d{};
    d.num_verts = pk.count("m.positions") / 4u;
    d.num_faces = pk.count("m.faces") / 4u;
    d.num_hinges = pk.count("m.hinges") / 4u;
    d.num_edges = pk.count("m.edges") / 2u;
    d.num_tets = pk.count("m.tets") / 4u;
    d.num_clusters = pk.count("m.cluster_inv_size");
    d.rest_excl_r2 = pk.scalarF("m.rest_excl_r2");
    d.positions = pk.f32("m.positions");
    d.rest_pos = pk.f32("m.rest_pos");
    d.pinned = pk.f32("m.pinned");
    d.faces = pk.u32("m.faces");
    d.face_dm_inv = pk.f32("m.face_dm_inv");
    d.face_area = pk.f32("m.face_area");
    d.hinges = pk.u32("m.hinges");
    d.hinge_weight = pk.f32("m.hinge_weight");
    d.edges = pk.u32("m.edges");
    d.tets = pk.u32("m.tets");
    d.tet_dm_inv = pk.f32("m.tet_dm_inv");
    d.tet_mat = pk.f32("m.tet_mat");
    d.csr_row_ptr = pk.u32("m.csr_row_ptr");
    d.csr_neighbors = pk.u32("m.csr_neighbors");
    d.csr_nnz = pk.count("m.csr_neighbors");
    d.cluster_id = pk.u32("m.cluster_id");
    d.cluster_inv_size = pk.f32("m.cluster_inv_size");
    d.coarse_row_ptr = pk.u32("m.coarse_row_ptr");
    d.coarse_neighbors = pk.u32("m.coarse_neighbors");
    d.coarse_nnz = pk.count("m.coarse_neighbors");
    d.num_supers = pk.count("m.super_inv_size");
    d.super_id = pk.u32("m.super_id");
    d.super_inv_size = pk.f32("m.super_inv_size");
    d.super_row_ptr = pk.u32("m.super_row_ptr");
    d.super_neighbors = pk.u32("m.super_neighbors");
    d.super_nnz = pk.count("m.super_neighbors");
    return d;
}

// Every parameter is set explicitly; this must stay in lockstep with stepOpts() in run_webgpu.mjs.
static TinyNedoMetalStepParams paramsFromPack(const tnpk::File& pk, int useMma) {
    TinyNedoMetalStepParams p{};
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
    p.query_radius = pk.scalarF("p.query_radius");
    std::memcpy(p.sphere_pos, pk.vecF("p.sphere", 4), 16);
    std::memcpy(p.sphere_vel, pk.vecF("p.sphere_vel", 3), 12);
    p.use_mma = useMma;
    p.enable_ee = pk.scalarU("p.ee_enabled") ? 1 : 0;
    p.enable_dat = 1;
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
static void applyScript(TinyNedoMetalSolver* s, const tnpk::File& pk, uint32_t frame, uint32_t N) {
    const double dt = double(pk.scalarF("p.dt"));
    if (pk.has("p.capsules")) {
        const uint32_t n = pk.count("p.capsules") / 12u;
        const float* c0 = pk.f32("p.capsules");
        const double t = double(frame - 1u) * dt;
        std::vector<TinyNedoMetalCapsule> caps(n);
        for (uint32_t c = 0; c < n; ++c) {
            const float* row = c0 + c * 12u;
            caps[c].ax = scripted(row[0], row[8], t); caps[c].ay = scripted(row[1], row[9], t); caps[c].az = scripted(row[2], row[10], t);
            caps[c].bx = scripted(row[4], row[8], t); caps[c].by = scripted(row[5], row[9], t); caps[c].bz = scripted(row[6], row[10], t);
            caps[c].radius = row[3];
            caps[c].vx = row[8]; caps[c].vy = row[9]; caps[c].vz = row[10];
            caps[c]._pad0 = 0.0f; caps[c]._pad1 = 0.0f;
        }
        tinynedo_metal_set_capsules(s, caps.data(), n);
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
        tinynedo_metal_set_pin_targets(s, targets.data());
    }
}

static bool runScene(const fs::path& packPath, const fs::path& outRoot, const std::string& tag,
                     const char* weights, const char* shader, int useMma, bool announce) {
    const tnpk::File pk = tnpk::File::read(packPath.string());
    const std::string id = packPath.stem().string();
    const char* variant = useMma ? "mma" : "scalar";
    TinyNedoMetalMeshDesc desc = meshFromPack(pk);
    const uint32_t N = desc.num_verts;
    if (N == 0 || pk.count("k.grad_in") != N * 4u || pk.count("k2.grad_in") != N * 4u ||
        pk.count("k.pos_perturbed") != N * 4u || pk.count("p.capsules") % 12u != 0u) {
        std::fprintf(stderr, "[FAIL] %s: malformed scene pack\n", id.c_str());
        return false;
    }
    auto t0 = std::chrono::steady_clock::now();
    TinyNedoMetalStepParams p = paramsFromPack(pk, useMma);

    // Kernel tests on their own solver: forward_only and eval_grad_only overwrite solver state.
    TinyNedoMetalSolver* k = tinynedo_metal_create(&desc, weights, shader);
    if (!k) { std::fprintf(stderr, "[FAIL] %s: solver creation failed\n", id.c_str()); return false; }
    const std::string device = tinynedo_metal_device_name(k);
    if (announce) std::printf("Metal device: %s\n", device.c_str());

    std::vector<float> update(N * 4u, 0.0f), update2(N * 4u, 0.0f), grad(N * 4u, 0.0f);
    float lsOut[3] = {0, 0, 0}, lsOut2[3] = {0, 0, 0};
    tinynedo_metal_forward_only(k, pk.f32("k.grad_in"), pk.f32("k.last_grad"), pk.f32("k.last_update"),
                                pk.vecF("k.log_scale_in", 3), useMma, update.data(), lsOut);
    tinynedo_metal_forward_only(k, pk.f32("k2.grad_in"), pk.f32("k2.last_grad"), pk.f32("k2.last_update"),
                                pk.vecF("k2.log_scale_in", 3), useMma, update2.data(), lsOut2);
    applyScript(k, pk, 1u, N);
    tinynedo_metal_eval_grad_only(k, &p, pk.f32("k.pos_perturbed"), grad.data());
    tinynedo_metal_destroy(k);

    // Trajectory test: full solver steps from the rest state, unless the scene needs self-contact.
    const uint32_t frames = pk.scalarU("t.frames");
    const uint32_t numCk = pk.count("t.checkpoints");
    const uint32_t* ck = pk.u32("t.checkpoints");
    const bool needsSelfContact = pk.has("t.self_contact") && pk.scalarU("t.self_contact") != 0;
    std::vector<float> traj;
    if (!needsSelfContact) {
        TinyNedoMetalSolver* s = tinynedo_metal_create(&desc, weights, shader);
        if (!s) { std::fprintf(stderr, "[FAIL] %s: solver creation failed\n", id.c_str()); return false; }
        traj.assign(size_t(numCk) * N * 3u, 0.0f);
        uint32_t c = 0;
        for (uint32_t frame = 1; frame <= frames; ++frame) {
            applyScript(s, pk, frame, N);
            tinynedo_metal_step(s, &p);
            if (c < numCk && ck[c] == frame) {
                const float* pos = tinynedo_metal_positions_ptr(s);
                for (uint32_t i = 0; i < N; ++i) {
                    traj[(size_t(c) * N + i) * 3u + 0u] = pos[i * 4u + 0u];
                    traj[(size_t(c) * N + i) * 3u + 1u] = pos[i * 4u + 1u];
                    traj[(size_t(c) * N + i) * 3u + 2u] = pos[i * 4u + 2u];
                }
                ++c;
            }
        }
        tinynedo_metal_destroy(s);
    }

    const std::string dirName = std::string("metal-") + variant + (tag.empty() ? "" : "-" + tag);
    const fs::path outDir = outRoot / dirName;
    fs::create_directories(outDir);
    const uint64_t fnv = pk.fnv();
    const uint32_t fnvWords[2] = {uint32_t(fnv & 0xFFFFFFFFull), uint32_t(fnv >> 32)};

    tnpk::File out;
    out.putText("meta.backend", "metal");
    out.putText("meta.variant", variant);
    out.putText("meta.device", device);
    out.putText("meta.weights", "f16"); // the native backend loads the FP16 weight file
    out.putU32("meta.pack_fnv1a64", fnvWords, 2);
    out.putF32("fwd.update", update.data(), update.size());
    out.putF32("fwd.log_scale", lsOut, 3);
    out.putF32("fwd2.update", update2.data(), update2.size());
    out.putF32("fwd2.log_scale", lsOut2, 3);
    out.putF32("grad.grad", grad.data(), grad.size());
    out.putU32("traj.checkpoints", ck, numCk);
    if (needsSelfContact) out.putText("traj.skipped", "scene depends on self-contact; backend has none");
    else out.putF32("traj.pos", traj.data(), traj.size());
    out.write((outDir / (id + ".tnpk")).string());

    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[ok] %-20s %-15s %.1f s%s\n", dirName.c_str(), id.c_str(), secs,
                needsSelfContact ? "  (kernels only: scene depends on self-contact)" : "");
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
        std::fprintf(stderr, "usage: conformance_metal <pack_dir> <out_root> [weights.f16.bin] [shader.metal] [--tag name]\n");
        return 2;
    }
    const fs::path packDir = pos[0], outRoot = pos[1];
    const std::string weights = pos.size() > 2 ? pos[2] : "../../weights/tiny_nedo_v3_w32.f16.bin";
    const std::string shader = pos.size() > 3 ? pos[3] : "shaders/tiny_nedo_v2.metal";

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
        for (int useMma = 0; useMma < 2; ++useMma) {
            for (const auto& pk : packs) {
                ok = runScene(pk, outRoot, tag, weights.c_str(), shader.c_str(), useMma, announce) && ok;
                announce = false;
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        return 1;
    }
    return ok ? 0 : 1;
}
