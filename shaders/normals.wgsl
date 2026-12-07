// ============================================================================
// GPU Smooth Vertex Normals Compute Pass (Zero CPU Copies)
// ============================================================================

struct NormParams {
    num_verts: u32,
    num_faces: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> np: NormParams;
@group(0) @binding(1) var<storage, read> n_pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> n_faces: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> n_acc: array<atomic<i32>>; // 4 i32/vert fixed-point
@group(0) @binding(4) var<storage, read_write> n_out: array<vec4<f32>>;   // unit smooth normals

const NORM_SCALE: f32 = 32768.0;

@compute @workgroup_size(64)
fn clear_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= np.num_verts) { return; }
    let b = i * 4u;
    atomicStore(&n_acc[b + 0u], 0);
    atomicStore(&n_acc[b + 1u], 0);
    atomicStore(&n_acc[b + 2u], 0);
}

@compute @workgroup_size(64)
fn accum_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fi = gid.x;
    if (fi >= np.num_faces) { return; }
    let f = n_faces[fi];
    if (f.w != 0u) { return; }
    let a = n_pos[f.x].xyz;
    let b = n_pos[f.y].xyz;
    let c = n_pos[f.z].xyz;
    let cr = cross(b - a, c - a);
    let len = length(cr);
    if (len < 1.0e-10) { return; }
    let fnrm = cr / len;
    let ix = i32(round(fnrm.x * NORM_SCALE));
    let iy = i32(round(fnrm.y * NORM_SCALE));
    let iz = i32(round(fnrm.z * NORM_SCALE));
    let bx = f.x * 4u;
    atomicAdd(&n_acc[bx + 0u], ix); atomicAdd(&n_acc[bx + 1u], iy); atomicAdd(&n_acc[bx + 2u], iz);
    let by = f.y * 4u;
    atomicAdd(&n_acc[by + 0u], ix); atomicAdd(&n_acc[by + 1u], iy); atomicAdd(&n_acc[by + 2u], iz);
    let bz = f.z * 4u;
    atomicAdd(&n_acc[bz + 0u], ix); atomicAdd(&n_acc[bz + 1u], iy); atomicAdd(&n_acc[bz + 2u], iz);
}

@compute @workgroup_size(64)
fn finalize_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= np.num_verts) { return; }
    let b = i * 4u;
    let raw = vec3<f32>(
        f32(atomicLoad(&n_acc[b + 0u])),
        f32(atomicLoad(&n_acc[b + 1u])),
        f32(atomicLoad(&n_acc[b + 2u]))
    );
    let len = length(raw);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), raw / len, len > 1.0e-4);
    n_out[i] = vec4<f32>(n, 0.0);
}
