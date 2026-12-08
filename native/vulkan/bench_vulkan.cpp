#include "tinynedo_vulkan.h"
#include "tinynedo_app_paths.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <vector>

struct GridCloth {
    std::vector<float> pos, pinned, face_dm, face_area, hinge_w, cluster_inv;
    std::vector<uint32_t> faces, hinges, csr_row, csr_nbr, cluster_id, coarse_row, coarse_nbr;
    TinyNedoVulkanMeshDesc desc{};
};

static GridCloth buildGrid(uint32_t nx, uint32_t ny, float w = 1.0f, float h = 1.0f) {
    GridCloth g;
    uint32_t N = nx * ny;
    float dx = w / float(nx - 1), dy = h / float(ny - 1);
    float area = 0.5f * dx * dy;
    float density = 0.28f;
    float kb = 1.2e-4f;

    g.pos.resize(N * 4, 0.0f);
    g.pinned.resize(N, 0.0f);

    for (uint32_t j = 0; j < ny; ++j) {
        for (uint32_t i = 0; i < nx; ++i) {
            uint32_t idx = j * nx + i;
            float x = (float(i) / float(nx - 1) - 0.5f) * w;
            float y = 1.2f - (float(j) / float(ny - 1)) * h;
            g.pos[idx * 4 + 0] = x; g.pos[idx * 4 + 1] = y; g.pos[idx * 4 + 2] = 0.0f;
            g.pos[idx * 4 + 3] = density * dx * dy;
            g.pinned[idx] = (j == 0 && (i == 0 || i == nx - 1)) ? 1.0f : 0.0f;
        }
    }

    std::vector<std::set<uint32_t>> adj(N);
    for (uint32_t j = 0; j < ny - 1; ++j) {
        for (uint32_t i = 0; i < nx - 1; ++i) {
            uint32_t a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
            auto addTri = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
                g.faces.insert(g.faces.end(), {i0, i1, i2, 0u});
                g.face_area.push_back(area);
                float ax = g.pos[i1 * 4] - g.pos[i0 * 4], ay = g.pos[i1 * 4 + 1] - g.pos[i0 * 4 + 1];
                float bx = g.pos[i2 * 4] - g.pos[i0 * 4], by = g.pos[i2 * 4 + 1] - g.pos[i0 * 4 + 1];
                float l1 = std::hypot(ax, ay);
                float u1x = ax / l1, u1y = ay / l1;
                float proj = bx * u1x + by * u1y;
                float hh = std::hypot(bx - proj * u1x, by - proj * u1y);
                g.face_dm.insert(g.face_dm.end(), {1.0f / l1, 0.0f, -proj / (l1 * hh), 1.0f / hh});
                adj[i0].insert({i1, i2}); adj[i1].insert({i0, i2}); adj[i2].insert({i0, i1});
            };
            addTri(a, c, b);
            addTri(b, c, d);
            g.hinges.insert(g.hinges.end(), {a, d, c, b});
            g.hinge_w.push_back(kb * 3.0f * (dx * dx + dy * dy) / (2.0f * area));
            if (i + 1 < nx - 1) {
                g.hinges.insert(g.hinges.end(), {c, b + 1 + nx, b, d});
                g.hinge_w.push_back(kb * 3.0f * (dy * dy) / (2.0f * area));
            }
            if (j + 1 < ny - 1) {
                g.hinges.insert(g.hinges.end(), {b, c + nx, c, d});
                g.hinge_w.push_back(kb * 3.0f * (dx * dx) / (2.0f * area));
            }
        }
    }

    g.csr_row.resize(N + 1);
    for (uint32_t i = 0; i < N; ++i) {
        adj[i].insert(i);
        g.csr_row[i] = uint32_t(g.csr_nbr.size());
        for (uint32_t nb : adj[i]) g.csr_nbr.push_back(nb);
    }
    g.csr_row[N] = uint32_t(g.csr_nbr.size());

    uint32_t cnx = (nx + 3) / 4, cny = (ny + 3) / 4;
    uint32_t C = cnx * cny;
    g.cluster_id.resize(N);
    std::vector<uint32_t> csz(C, 0);
    for (uint32_t j = 0; j < ny; ++j) {
        for (uint32_t i = 0; i < nx; ++i) {
            uint32_t cid = (j / 4) * cnx + (i / 4);
            g.cluster_id[j * nx + i] = cid;
            csz[cid]++;
        }
    }
    g.cluster_inv.resize(C);
    for (uint32_t c = 0; c < C; ++c) g.cluster_inv[c] = 1.0f / float(std::max(csz[c], 1u));

    std::vector<std::set<uint32_t>> cadj(C);
    for (uint32_t u = 0; u < N; ++u) {
        uint32_t cu = g.cluster_id[u];
        cadj[cu].insert(cu);
        for (uint32_t e = g.csr_row[u]; e < g.csr_row[u + 1]; ++e) {
            uint32_t cv = g.cluster_id[g.csr_nbr[e]];
            cadj[cu].insert(cv); cadj[cv].insert(cu);
        }
    }
    g.coarse_row.resize(C + 1);
    for (uint32_t c = 0; c < C; ++c) {
        g.coarse_row[c] = uint32_t(g.coarse_nbr.size());
        for (uint32_t nb : cadj[c]) g.coarse_nbr.push_back(nb);
    }
    g.coarse_row[C] = uint32_t(g.coarse_nbr.size());

    g.desc.num_verts = N;
    g.desc.num_faces = uint32_t(g.face_area.size());
    g.desc.num_hinges = uint32_t(g.hinge_w.size());
    g.desc.num_clusters = C;
    g.desc.positions = g.pos.data();
    g.desc.pinned = g.pinned.data();
    g.desc.faces = g.faces.data();
    g.desc.face_dm_inv = g.face_dm.data();
    g.desc.face_area = g.face_area.data();
    g.desc.hinges = g.hinges.data();
    g.desc.hinge_weight = g.hinge_w.data();
    g.desc.csr_row_ptr = g.csr_row.data();
    g.desc.csr_neighbors = g.csr_nbr.data();
    g.desc.csr_nnz = uint32_t(g.csr_nbr.size());
    g.desc.cluster_id = g.cluster_id.data();
    g.desc.cluster_inv_size = g.cluster_inv.data();
    g.desc.coarse_row_ptr = g.coarse_row.data();
    g.desc.coarse_neighbors = g.coarse_nbr.data();
    g.desc.coarse_nnz = uint32_t(g.coarse_nbr.size());
    return g;
}

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    const char* weights = (argc > 1) ? argv[1] : TINYNEDO_DEFAULT_WEIGHTS;
    const char* spvDir  = (argc > 2) ? argv[2] : TINYNEDO_DEFAULT_SPV_DIR;
    const char* outJson = (argc > 3) ? argv[3] : "vulkan_benchmark.json";

    // 1. Numerical parity check: Repo GLSL450 vs Scalar FP16 SRAM vs CoopMat 8x16x16 XMX
    GridCloth testGrid = buildGrid(33, 33);
    auto* ps = tinynedo_vulkan_create(&testGrid.desc, weights, spvDir);
    if (!ps) return 1;
    std::printf("Vulkan Device: %s (CoopMat=%s)\n",
        tinynedo_vulkan_device_name(ps),
        tinynedo_vulkan_has_coopmat(ps) ? "YES" : "NO");

    uint32_t N0 = testGrid.desc.num_verts;
    std::vector<float> grad(N0 * 4), lg(N0 * 4), lu(N0 * 4);
    std::vector<float> outRepo(N0 * 4), outScalar(N0 * 4), outCoopMat(N0 * 4);
    for (uint32_t i = 0; i < N0; ++i) {
        grad[i * 4 + 0] = std::sin(float(i) * 0.13f) * 0.8f;
        grad[i * 4 + 1] = std::cos(float(i) * 0.29f) * 1.1f;
        grad[i * 4 + 2] = std::sin(float(i) * 0.47f) * 0.5f;
        grad[i * 4 + 3] = testGrid.pinned[i];
        lg[i * 4 + 0] = std::cos(float(i) * 0.17f) * 0.6f;
        lg[i * 4 + 1] = std::sin(float(i) * 0.31f) * 0.4f;
        lg[i * 4 + 2] = std::cos(float(i) * 0.53f) * 0.7f;
        lu[i * 4 + 0] = std::sin(float(i) * 0.11f) * 1.0e-3f;
        lu[i * 4 + 1] = std::cos(float(i) * 0.23f) * 1.0e-3f;
        lu[i * 4 + 2] = std::sin(float(i) * 0.37f) * 1.0e-3f;
    }
    float lsIn[3] = {-7.5f, -7.5f, -7.5f};
    float lsRepo[3] = {}, lsScalar[3] = {}, lsCoopMat[3] = {};

    tinynedo_vulkan_forward_only(ps, grad.data(), lg.data(), lu.data(), lsIn, TINYNEDO_VK_MODE_REPO_GLSL450, outRepo.data(), lsRepo, nullptr);
    tinynedo_vulkan_forward_only(ps, grad.data(), lg.data(), lu.data(), lsIn, TINYNEDO_VK_MODE_SCALAR_F16, outScalar.data(), lsScalar, nullptr);
    tinynedo_vulkan_forward_only(ps, grad.data(), lg.data(), lu.data(), lsIn, TINYNEDO_VK_MODE_COOPMAT_XMX, outCoopMat.data(), lsCoopMat, nullptr);

    float diffRepoScalar = 0.0f, diffCoopScalar = 0.0f;
    for (uint32_t i = 0; i < N0 * 4; ++i) {
        diffRepoScalar = std::max(diffRepoScalar, std::fabs(outRepo[i] - outScalar[i]));
        diffCoopScalar = std::max(diffCoopScalar, std::fabs(outCoopMat[i] - outScalar[i]));
    }
    float lsDiff = std::max({
        std::fabs(lsScalar[0] - lsCoopMat[0]),
        std::fabs(lsScalar[1] - lsCoopMat[1]),
        std::fabs(lsScalar[2] - lsCoopMat[2])
    });
    std::printf("Parity (Repo GLSL450 vs Scalar FP16): max_upd_diff=%.3e\n", diffRepoScalar);
    std::printf("Parity (CoopMat 8x16x16 vs Scalar FP16): max_upd_diff=%.3e, max_logscale_diff=%.3e\n\n", diffCoopScalar, lsDiff);
    tinynedo_vulkan_destroy(ps);

    // 2. Scaling benchmark (short bounded runs to stay cool on Lunar Lake NUC)
    const uint32_t sizes[] = {33, 48, 64, 128, 181, 256};
    std::ofstream jf(outJson);
    jf << "{\n  \"backend\": \"Vulkan Compute (VK_KHR_cooperative_matrix)\",\n  \"device\": \"";

    bool first = true;
    for (uint32_t side : sizes) {
        GridCloth g = buildGrid(side, side);
        auto* s = tinynedo_vulkan_create(&g.desc, weights, spvDir);
        if (!s) continue;
        if (first) {
            jf << tinynedo_vulkan_device_name(s) << "\",\n"
               << "  \"parity_repo_vs_scalar_max_diff\": " << diffRepoScalar << ",\n"
               << "  \"parity_coopmat_vs_scalar_max_diff\": " << diffCoopScalar << ",\n"
               << "  \"parity_logscale_max_diff\": " << lsDiff << ",\n"
               << "  \"results\": [\n";
        }

        TinyNedoVulkanStepParams sp{};
        sp.substeps = 2;
        sp.iterations = 8;
        sp.dt = 1.0f / 60.0f;
        sp.gravity = 9.81f;
        sp.damping = 0.3f;
        sp.mu = 30.0f;
        sp.ka = 30.0f;
        sp.warp_scale = 1.5f;
        sp.weft_scale = 1.0f;
        sp.wind[0] = 2.0f; sp.wind[1] = 0.0f; sp.wind[2] = -3.0f;
        sp.wind_drag = 0.2f; sp.wind_lift = 0.1f;
        sp.floor_y = 0.0f;
        sp.contact_r = 0.012f; sp.contact_k = 1.8e4f; sp.sdf_k = 5.0e4f;
        sp.friction = 0.35f; sp.query_radius = 0.036f;
        sp.sphere_pos[0] = 0.0f; sp.sphere_pos[1] = 0.5f; sp.sphere_pos[2] = -0.15f; sp.sphere_pos[3] = 0.18f;

        TinyNedoVulkanCapsule cap{{0.0f, 0.3f, -0.2f}, 0.12f, {0.0f, 0.9f, -0.2f}, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f};
        tinynedo_vulkan_set_capsules(s, &cap, 1);

        int nStepRuns = (side >= 181) ? 7 : 11;
        int nFwdRuns  = (side >= 181) ? 9 : 15;

        auto benchStep = [&](int mode) {
            sp.mode = mode;
            for (int w = 0; w < 2; ++w) tinynedo_vulkan_step(s, &sp, nullptr);
            std::vector<double> t;
            for (int r = 0; r < nStepRuns; ++r) t.push_back(tinynedo_vulkan_step(s, &sp, nullptr));
            return median(t);
        };

        std::vector<float> gr(g.desc.num_verts * 4, 0.25f);
        auto benchFwd = [&](int mode) {
            for (int w = 0; w < 3; ++w)
                tinynedo_vulkan_forward_only(s, gr.data(), gr.data(), gr.data(), lsIn, mode, nullptr, nullptr, nullptr);
            std::vector<double> t;
            for (int r = 0; r < nFwdRuns; ++r)
                t.push_back(tinynedo_vulkan_forward_only(s, nullptr, nullptr, nullptr, nullptr, mode, nullptr, nullptr, nullptr));
            return median(t);
        };

        double stepRepo   = benchStep(TINYNEDO_VK_MODE_REPO_GLSL450);
        double stepScalar = benchStep(TINYNEDO_VK_MODE_SCALAR_F16);
        double stepCoop   = benchStep(TINYNEDO_VK_MODE_COOPMAT_XMX);

        double fwdRepo    = benchFwd(TINYNEDO_VK_MODE_REPO_GLSL450);
        double fwdScalar  = benchFwd(TINYNEDO_VK_MODE_SCALAR_F16);
        double fwdCoop    = benchFwd(TINYNEDO_VK_MODE_COOPMAT_XMX);

        std::printf(
            "N=%6u (%3ux%3u) | Full 16-iter step: RepoGLSL=%6.2fms | ScalarF16=%6.2fms | CoopMat=%6.2fms (%5.1f FPS, %.2fx vs Scalar, %.2fx vs Repo) | 1-iter NN: %.3f -> %.3f -> %.3f ms (%.2fx vs Scalar, %.2fx vs Repo)\n",
            g.desc.num_verts, side, side,
            stepRepo, stepScalar, stepCoop, 1000.0 / stepCoop,
            stepScalar / stepCoop, stepRepo / stepCoop,
            fwdRepo, fwdScalar, fwdCoop,
            fwdScalar / fwdCoop, fwdRepo / fwdCoop);

        if (!first) jf << ",\n";
        first = false;
        jf << "    {\"grid\": \"" << side << "x" << side << "\", \"verts\": " << g.desc.num_verts
           << ", \"faces\": " << g.desc.num_faces
           << ", \"step_repo_glsl_ms\": " << stepRepo
           << ", \"step_scalar_f16_ms\": " << stepScalar
           << ", \"step_coopmat_ms\": " << stepCoop
           << ", \"fps_coopmat\": " << (1000.0 / stepCoop)
           << ", \"fwd1_repo_glsl_ms\": " << fwdRepo
           << ", \"fwd1_scalar_f16_ms\": " << fwdScalar
           << ", \"fwd1_coopmat_ms\": " << fwdCoop
           << ", \"coopmat_speedup_step_vs_scalar\": " << (stepScalar / stepCoop)
           << ", \"coopmat_speedup_step_vs_repo\": " << (stepRepo / stepCoop)
           << ", \"coopmat_speedup_fwd_vs_scalar\": " << (fwdScalar / fwdCoop)
           << ", \"coopmat_speedup_fwd_vs_repo\": " << (fwdRepo / fwdCoop)
           << "}";

        tinynedo_vulkan_destroy(s);
    }
    jf << "\n  ]\n}\n";
    jf.close();
    std::printf("\nSaved Vulkan benchmark JSON -> %s\n", outJson);
    return 0;
}
