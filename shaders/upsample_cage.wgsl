// ============================================================================
// Coarse-to-Fine GPU Visual Upsampler (< 0.3 ms, Zero CPU Readback)
//
// Drives either:
//   (A) A 30K-60K triangle smooth render mesh via fixed Loop/Catmull-Clark stencil weights, OR
//   (B) 50K-200K 3D Gaussian Splats skinned barycentrically to a 2K-4K vertex Tiny-NeDO cage.
// Runs directly inside the same GPUCommandEncoder immediately after `finish_step`.
// ============================================================================

struct UpsampleParams {
    num_fine_verts: u32,
    num_splats: u32,
    _pad0: u32,
    _pad1: u32,
};

struct CageBinding {
    idx: vec4<u32>,    // up to 4 coarse cage vertex indices (triangle/tet/quad stencil)
    w: vec4<f32>,      // barycentric or subdivision weights (sum = 1)
    offset: vec4<f32>, // xyz = local-frame normal/tangent rest offset, w = unused
};

@group(0) @binding(0) var<uniform> up: UpsampleParams;
@group(0) @binding(1) var<storage, read> coarse_pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bindings: array<CageBinding>;
@group(0) @binding(3) var<storage, read_write> fine_pos: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> fine_normal: array<vec4<f32>>;

// (A) Smooth high-res render mesh vertex skinning from 2K-5K coarse physics cage
@compute @workgroup_size(64)
fn upsample_render_mesh(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= up.num_fine_verts) { return; }

    let b = bindings[i];
    let p0 = coarse_pos[b.idx.x].xyz;
    let p1 = coarse_pos[b.idx.y].xyz;
    let p2 = coarse_pos[b.idx.z].xyz;
    let p3 = coarse_pos[b.idx.w].xyz;

    // Local orthonormal surface frame on supporting coarse triangle (p0, p1, p2)
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let t1 = normalize(e1 + vec3<f32>(1.0e-8, 0.0, 0.0));
    let n = normalize(cross(e1, e2) + vec3<f32>(0.0, 1.0e-8, 0.0));
    let t2 = cross(n, t1);

    let base_p = b.w.x * p0 + b.w.y * p1 + b.w.z * p2 + b.w.w * p3;
    let displaced = base_p + b.offset.x * t1 + b.offset.y * t2 + b.offset.z * n;

    fine_pos[i] = vec4<f32>(displaced, 1.0);
    fine_normal[i] = vec4<f32>(n, 0.0);
}
