#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TinyNedoMetalSolver TinyNedoMetalSolver;

typedef struct TinyNedoMetalCapsule {
    float ax, ay, az, radius;
    float bx, by, bz, _pad0;
    float vx, vy, vz, _pad1;
} TinyNedoMetalCapsule;

typedef struct TinyNedoMetalMeshDesc {
    uint32_t num_verts;
    uint32_t num_faces;
    uint32_t num_hinges;
    uint32_t num_edges;
    uint32_t num_tets;
    uint32_t num_clusters;
    float rest_excl_r2;

    const float* positions;         // [num_verts * 4] (x, y, z, mass)
    const float* rest_pos;          // [num_verts * 4] (rx, ry, rz, layer_id)
    const float* pinned;            // [num_verts] (0 or 1)
    const uint32_t* faces;          // [num_faces * 4] (i0, i1, i2, 0)
    const float* face_dm_inv;       // [num_faces * 4]
    const float* face_area;         // [num_faces]
    const uint32_t* hinges;         // [num_hinges * 4]
    const float* hinge_weight;      // [num_hinges]
    const uint32_t* edges;          // [num_edges * 2]
    const uint32_t* tets;           // [num_tets * 4] (optional)
    const float* tet_dm_inv;        // [num_tets * 12] (optional)
    const float* tet_mat;           // [num_tets * 4] (optional)
    const uint32_t* csr_row_ptr;    // [num_verts + 1]
    const uint32_t* csr_neighbors;  // [nnz]
    uint32_t csr_nnz;
    const uint32_t* cluster_id;     // [num_verts]
    const float* cluster_inv_size;  // [num_clusters]
    const uint32_t* coarse_row_ptr; // [num_clusters + 1]
    const uint32_t* coarse_neighbors;
    uint32_t coarse_nnz;
    // Optional Tiny-NeDO v3 Level-2 super-cluster hierarchy (zero-init for v2)
    uint32_t num_supers;
    const uint32_t* super_id;       // [num_clusters]
    const float* super_inv_size;    // [num_supers]
    const uint32_t* super_row_ptr;  // [num_supers + 1]
    const uint32_t* super_neighbors;
    uint32_t super_nnz;
} TinyNedoMetalMeshDesc;

typedef struct TinyNedoMetalStepParams {
    uint32_t substeps;
    uint32_t iterations;
    float dt;
    float gravity;
    float damping;
    float mu;
    float ka;
    float warp_scale;
    float weft_scale;
    float wind[3];
    float wind_drag;
    float wind_lift;
    float floor_y;
    float contact_r;
    float contact_k;
    float sdf_k;
    float friction;
    float query_radius;
    float sphere_pos[4];            // xyz, radius
    float sphere_vel[3];
    int use_mma;                    // 1 = Apple Silicon simdgroup_matrix FP16->FP32 MMA, 0 = scalar SRAM
    int enable_ee;
    int enable_dat;
} TinyNedoMetalStepParams;

// Create native Metal solver loading 22.5 KB f16 weights (`tiny_nedo_v2_w32.f16.bin`) and MSL shader source.
TinyNedoMetalSolver* tinynedo_metal_create(
    const TinyNedoMetalMeshDesc* mesh,
    const char* weights_f16_path,
    const char* msl_shader_path
);

void tinynedo_metal_destroy(TinyNedoMetalSolver* solver);
const char* tinynedo_metal_device_name(const TinyNedoMetalSolver* solver);

void tinynedo_metal_set_capsules(
    TinyNedoMetalSolver* solver,
    const TinyNedoMetalCapsule* capsules,
    uint32_t count
);

void tinynedo_metal_set_pin_targets(
    TinyNedoMetalSolver* solver,
    const float* pin_targets_xyzw
);

// Run full physics + Tiny-NeDO v2 V-cycle + Planar-DAT step on Metal GPU; returns GPU wall time in ms.
double tinynedo_metal_step(TinyNedoMetalSolver* solver, const TinyNedoMetalStepParams* params);

// Run ONLY the Tiny-NeDO v2 neural forward pass (for exact numerical parity & pure MLP benchmarking).
double tinynedo_metal_forward_only(
    TinyNedoMetalSolver* solver,
    const float* grad_xyzw,
    const float* last_grad_xyzw,
    const float* last_update_xyzw,
    const float log_scale_xyz[3],
    int use_mma,
    float* out_update_xyzw,
    float out_next_log_scale_xyz[3]
);

// Diagnostic: the physics gradient (inertia + gravity + colliders + cloth + tets, no network) with
// positions = candidate = inertial = `positions_xyzw`. Overwrites the solver's positions; use a
// separate solver instance for stepping. Mirrors tinynedo_vulkan_eval_grad_only.
void tinynedo_metal_eval_grad_only(
    TinyNedoMetalSolver* solver,
    const TinyNedoMetalStepParams* params,
    const float* positions_xyzw,   // [num_verts * 4] (x, y, z, mass)
    float* out_grad_xyzw           // [num_verts * 4]
);

// Read back current vertex positions [num_verts * 4] (zero-copy shared storage on Apple Silicon UMA).
const float* tinynedo_metal_positions_ptr(const TinyNedoMetalSolver* solver);

#ifdef __cplusplus
}
#endif
