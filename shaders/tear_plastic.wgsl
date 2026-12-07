// ============================================================================
// Tiny-NeDO v3 — Live Cloth Tearing & Elastoplastic Yield (WGSL)
// ============================================================================
// Runs once per substep after `finish_step`:
//   1. Plastic Yield: when fiber stretch lambda > yield_thresh, permanently
//      relaxes rest `face_dm_area` so creases, stretch marks, and dents remain.
//   2. Live Tearing: when lambda > tear_thresh, zeroes `face_area[fi]` and
//      adjacent bending hinges (`hinge_weight[h]`), propagating a clean rip!
// ============================================================================

struct TearParams {
    num_faces: u32,
    num_hinges: u32,
    enable_tear: u32,
    enable_plastic: u32,
    yield_thresh: f32,
    yield_rate: f32,
    tear_thresh: f32,
    min_dm_scale: f32,
};

@group(0) @binding(0) var<uniform> tp: TearParams;
@group(0) @binding(1) var<storage, read> pos_curr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> faces: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> face_dm_area: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> face_area: array<f32>;
@group(0) @binding(5) var<storage, read> hinges: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> hinge_weight: array<f32>;

@compute @workgroup_size(64)
fn cloth_plastic_and_tear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fi = gid.x;
    if (fi >= tp.num_faces) { return; }
    let area = face_area[fi];
    if (area <= 0.0) { return; }

    let f = faces[fi];
    let x0 = pos_curr[f.x].xyz;
    let a = pos_curr[f.y].xyz - x0;
    let b = pos_curr[f.z].xyz - x0;
    let dm = face_dm_area[fi];
    let f0 = a * dm.x + b * dm.y;
    let f1 = a * dm.z + b * dm.w;
    let l0 = length(f0);
    let l1 = length(f1);
    let max_stretch = max(l0, l1);

    // 1. Live tearing: sever triangle once stretch exceeds fracture limit!
    if (tp.enable_tear != 0u && max_stretch > tp.tear_thresh) {
        face_area[fi] = 0.0;
        faces[fi].w = 1u;
        return;
    }

    // 2. Elastoplastic yield: smoothly relax rest Dm^-1 when over yield threshold
    if (tp.enable_plastic != 0u && max_stretch > tp.yield_thresh) {
        let excess = max_stretch - tp.yield_thresh;
        let relax = 1.0 / (1.0 + tp.yield_rate * excess);
        let dm_next = dm * relax;
        // Clamp against collapsing Dm^-1 completely
        if (length(dm_next.xy) > tp.min_dm_scale && length(dm_next.zw) > tp.min_dm_scale) {
            face_dm_area[fi] = dm_next;
        }
    }
}

// Sever bending hinges whose shared edge stretched beyond tear limit
@compute @workgroup_size(64)
fn cloth_tear_hinges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hi = gid.x;
    if (tp.enable_tear == 0u || hi >= tp.num_hinges) { return; }
    if (hinge_weight[hi] <= 0.0) { return; }
    let h = hinges[hi];
    let e_len = length(pos_curr[h.w].xyz - pos_curr[h.z].xyz);
    let opp_len = length(pos_curr[h.y].xyz - pos_curr[h.x].xyz);
    // If opposite vertices pulled apart significantly, release bending hinge
    if (opp_len > e_len * 2.8) {
        hinge_weight[hi] = 0.0;
    }
}
