// ============================================================================
// WebGPU Studio Renderer for Tiny-NeDO v3 Interactive Sandbox
// Renders: Studio Grid Floor + Dynamic Shadows + Metallic Sphere +
//          GPU-Coupled / ABD Rigid Box + Sculpted 3D SDF Mesh +
//          Tear-Aware Cloth / Volumetric Soft-Body PBR Surface
// ============================================================================

struct RigidBody {
    pos_invm: vec4<f32>,
    vel_rad: vec4<f32>,
    quat: vec4<f32>,
    omega_invi: vec4<f32>,
    half_kind: vec4<f32>,
};

struct CamUniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sphere_pos: vec4<f32>,  // xyz = center, w = radius
    sphere_rot: vec4<f32>,  // x = yaw radians, y = wire_alpha, z = time, w = cull_torn (>0.5)
    pull_info: vec4<f32>,   // xyz = pull target, w = active (>0)
    box_pos: vec4<f32>,     // xyz = center, w = active (>0.5)
    box_half: vec4<f32>,    // xyz = half extents, w = gpu_rigid_box (>0.5 => read r_bodies[0])
    box_rot0: vec4<f32>,    // xyz = local X axis
    box_rot1: vec4<f32>,    // xyz = local Y axis
    box_rot2: vec4<f32>,    // xyz = local Z axis
};

@group(0) @binding(0) var<uniform> cam: CamUniforms;
@group(0) @binding(1) var<storage, read> r_pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> r_norm: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> r_meta: array<vec4<f32>>; // rgb = albedo, a >= 0.75 => glossy soft-body
@group(0) @binding(4) var<storage, read> r_face_area: array<f32>;
@group(0) @binding(5) var<storage, read> r_bodies: array<RigidBody>;

fn quat_rot_r(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

struct ClothOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_norm: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) bary: vec3<f32>,
    @location(4) mat_type: f32,
};

@vertex
fn vs_cloth(
    @builtin(vertex_index) vid: u32,
    @location(0) vert_id: u32,
) -> ClothOut {
    var out: ClothOut;
    if (cam.sphere_rot.w > 0.5 && r_face_area[vid / 3u] <= 0.0) {
        out.clip = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out;
    }
    let p = r_pos[vert_id].xyz;
    let n = r_norm[vert_id].xyz;
    let m = r_meta[vert_id];
    out.clip = cam.view_proj * vec4<f32>(p, 1.0);
    out.world_pos = p;
    out.world_norm = n;
    out.color = m.rgb;
    out.mat_type = m.a;
    let corner = vid % 3u;
    out.bary = select(
        select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), corner == 1u),
        vec3<f32>(1.0, 0.0, 0.0),
        corner == 0u
    );
    return out;
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_cloth(in: ClothOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.world_norm);
    var albedo = in.color;
    let is_jelly = in.mat_type > 0.75;
    if (!ff && !is_jelly) {
        n = -n;
        albedo = albedo * 0.78 + vec3<f32>(0.04, 0.05, 0.07);
    }

    let v = normalize(cam.cam_pos.xyz - in.world_pos);
    let l1 = normalize(vec3<f32>(0.55, 0.88, 0.42));
    let l2 = normalize(vec3<f32>(-0.70, 0.45, -0.55));
    let l3 = normalize(vec3<f32>(0.0, 0.25, -0.95));

    let ndl1 = max(dot(n, l1), 0.0);
    let ndl2 = max(dot(n, l2), 0.0);
    let ndl3 = max(dot(n, l3), 0.0);

    let wrap1 = max((dot(n, l1) + 0.35) / 1.35, 0.0);
    let h1 = normalize(l1 + v);
    let ndh = max(dot(n, h1), 0.0);
    let spec_pow = select(18.0, 56.0, is_jelly);
    let spec_amp = select(0.14, 0.58, is_jelly);
    let spec = pow(ndh, spec_pow) * spec_amp;
    let fresnel = pow(1.0 - max(dot(n, v), 0.0), select(3.2, 2.6, is_jelly));
    let sheen = fresnel * (select(0.28, 0.55, is_jelly) + 0.35 * ndl1);

    let floor_ao = smoothstep(-0.02, 0.22, in.world_pos.y) * 0.28 + 0.72;
    let hemi = mix(vec3<f32>(0.24, 0.26, 0.30), vec3<f32>(0.42, 0.46, 0.54), n.y * 0.5 + 0.5);

    var col = albedo * (hemi * 0.55 + vec3<f32>(1.05, 0.99, 0.92) * wrap1 * 0.85
                      + vec3<f32>(0.55, 0.70, 0.92) * ndl2 * 0.32
                      + vec3<f32>(0.90, 0.82, 0.72) * ndl3 * 0.18) * floor_ao;
    let rim_tint = select(vec3<f32>(1.0, 0.98, 0.95), mix(albedo, vec3<f32>(1.0), 0.55), is_jelly);
    col += rim_tint * (spec + sheen * 0.42);

    if (cam.sphere_rot.y > 0.01) {
        let edge = min(in.bary.x, min(in.bary.y, in.bary.z));
        let wire = 1.0 - smoothstep(0.015, 0.045, edge);
        col = mix(col, vec3<f32>(0.08, 0.10, 0.14), wire * cam.sphere_rot.y);
    }

    let mapped = pow(tonemap_aces(col), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(mapped, 1.0);
}

// 2. Studio Floor & Soft Contact Shadows (Sphere + ABD Rigid Box)
struct FloorOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_xz: vec2<f32>,
};

@vertex
fn vs_floor(@builtin(vertex_index) vid: u32) -> FloorOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-4.5, -4.5), vec2<f32>(4.5, -4.5), vec2<f32>(4.5, 4.5),
        vec2<f32>(-4.5, -4.5), vec2<f32>(4.5, 4.5), vec2<f32>(-4.5, 4.5)
    );
    let xz = corners[vid];
    var out: FloorOut;
    out.clip = cam.view_proj * vec4<f32>(xz.x, -0.002, xz.y, 1.0);
    out.world_xz = xz;
    return out;
}

@fragment
fn fs_floor(in: FloorOut) -> @location(0) vec4<f32> {
    let r = length(in.world_xz);
    let fade = 1.0 - smoothstep(1.2, 4.2, r);

    let g_minor = abs(fract(in.world_xz * 10.0 - 0.5) - 0.5) / max(fwidth(in.world_xz * 10.0), vec2<f32>(0.001));
    let l_minor = 1.0 - min(min(g_minor.x, g_minor.y), 1.0);
    let g_major = abs(fract(in.world_xz * 2.0 - 0.5) - 0.5) / max(fwidth(in.world_xz * 2.0), vec2<f32>(0.001));
    let l_major = 1.0 - min(min(g_major.x, g_major.y), 1.0);

    var base = vec3<f32>(0.115, 0.125, 0.145);
    base = mix(base, vec3<f32>(0.155, 0.170, 0.198), l_minor * 0.45 * fade);
    base = mix(base, vec3<f32>(0.215, 0.238, 0.278), l_major * 0.65 * fade);

    if (cam.sphere_pos.w > 0.0) {
        let d_sp = length(in.world_xz - cam.sphere_pos.xz);
        let sh = smoothstep(cam.sphere_pos.w * 0.35, cam.sphere_pos.w * 1.65, d_sp);
        base *= mix(0.42, 1.0, sh);
    }
    if (cam.box_pos.w > 0.5) {
        var b_xz = cam.box_pos.xz;
        var b_rad = length(cam.box_half.xz);
        if (cam.box_half.w > 0.5) {
            let rb = r_bodies[0];
            b_xz = rb.pos_invm.xz;
            b_rad = length(rb.half_kind.xz);
        }
        let d_bx = length(in.world_xz - b_xz);
        let sh = smoothstep(b_rad * 0.45, b_rad * 1.85, d_bx);
        base *= mix(0.46, 1.0, sh);
    }

    let bg = vec3<f32>(0.075, 0.082, 0.098);
    let col = mix(bg, base, fade);
    return vec4<f32>(col, 1.0);
}

// 3. Glossy Rotating/Draggable Collider Sphere Shader
struct SphereOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) local_n: vec3<f32>,
    @location(1) world_pos: vec3<f32>,
};

@vertex
fn vs_sphere(@location(0) unit_pos: vec3<f32>) -> SphereOut {
    let yaw = cam.sphere_rot.x;
    let c = cos(yaw); let s = sin(yaw);
    let rot_p = vec3<f32>(c * unit_pos.x + s * unit_pos.z, unit_pos.y, -s * unit_pos.x + c * unit_pos.z);
    let wp = cam.sphere_pos.xyz + rot_p * (cam.sphere_pos.w * 0.985);
    var out: SphereOut;
    out.clip = cam.view_proj * vec4<f32>(wp, 1.0);
    out.local_n = unit_pos;
    out.world_pos = wp;
    return out;
}

@fragment
fn fs_sphere(in: SphereOut) -> @location(0) vec4<f32> {
    if (cam.sphere_pos.w <= 0.0) { discard; }
    let yaw = cam.sphere_rot.x;
    let c = cos(yaw); let s = sin(yaw);
    let ln = normalize(in.local_n);
    let n = normalize(vec3<f32>(c * ln.x + s * ln.z, ln.y, -s * ln.x + c * ln.z));

    let phi = atan2(ln.z, ln.x);
    let stripe = smoothstep(0.92, 0.98, abs(cos(phi * 4.0)));
    let eq = smoothstep(0.06, 0.02, abs(ln.y));
    let albedo = mix(vec3<f32>(0.24, 0.27, 0.33), vec3<f32>(0.44, 0.56, 0.72), max(stripe * 0.55, eq * 0.8));

    let v = normalize(cam.cam_pos.xyz - in.world_pos);
    let l1 = normalize(vec3<f32>(0.55, 0.88, 0.42));
    let l2 = normalize(vec3<f32>(-0.70, 0.45, -0.55));
    let h1 = normalize(l1 + v);
    let ndl1 = max(dot(n, l1), 0.0);
    let ndl2 = max(dot(n, l2), 0.0);
    let spec = pow(max(dot(n, h1), 0.0), 64.0) * 0.65;
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.25;

    let col = albedo * (0.28 + 0.85 * ndl1 + 0.30 * ndl2) + vec3<f32>(1.0, 0.98, 0.96) * spec + vec3<f32>(0.45, 0.60, 0.85) * rim;
    return vec4<f32>(pow(tonemap_aces(col), vec3<f32>(1.0 / 2.2)), 1.0);
}

// 4. Machined Oriented Rigid ABD Box Shader (36 unit cube vertices: pos + normal)
struct BoxOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) local_p: vec3<f32>,
};

@vertex
fn vs_box(@location(0) local_pos: vec3<f32>, @location(1) local_n: vec3<f32>) -> BoxOut {
    var wp: vec3<f32>;
    var wn: vec3<f32>;
    if (cam.box_half.w > 0.5) {
        let rb = r_bodies[0];
        let sp = local_pos * (rb.half_kind.xyz * 0.985);
        wp = rb.pos_invm.xyz + quat_rot_r(rb.quat, sp);
        wn = normalize(quat_rot_r(rb.quat, local_n));
    } else {
        let sp = local_pos * (cam.box_half.xyz * 0.985);
        wp = cam.box_pos.xyz + sp.x * cam.box_rot0.xyz + sp.y * cam.box_rot1.xyz + sp.z * cam.box_rot2.xyz;
        wn = normalize(local_n.x * cam.box_rot0.xyz + local_n.y * cam.box_rot1.xyz + local_n.z * cam.box_rot2.xyz);
    }
    var out: BoxOut;
    out.clip = cam.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.world_n = wn;
    out.local_p = local_pos;
    return out;
}

@fragment
fn fs_box(in: BoxOut) -> @location(0) vec4<f32> {
    if (cam.box_pos.w <= 0.5) { discard; }
    let n = normalize(in.world_n);
    // Crisp brushed titanium body + bright chamfer accent lines near cube edges
    let ap = abs(in.local_p);
    let edge_d = max(min(1.0 - ap.x, 1.0 - ap.y), max(min(1.0 - ap.y, 1.0 - ap.z), min(1.0 - ap.z, 1.0 - ap.x)));
    let edge_hi = 1.0 - smoothstep(0.03, 0.08, edge_d);
    let accent = select(vec3<f32>(0.58, 0.72, 0.90), vec3<f32>(0.96, 0.68, 0.34), cam.box_half.w > 0.5);
    let base_col = select(vec3<f32>(0.22, 0.25, 0.30), vec3<f32>(0.26, 0.23, 0.21), cam.box_half.w > 0.5);
    let albedo = mix(base_col, accent, edge_hi * 0.78);

    let v = normalize(cam.cam_pos.xyz - in.world_pos);
    let l1 = normalize(vec3<f32>(0.55, 0.88, 0.42));
    let l2 = normalize(vec3<f32>(-0.70, 0.45, -0.55));
    let h1 = normalize(l1 + v);
    let ndl1 = max(dot(n, l1), 0.0);
    let ndl2 = max(dot(n, l2), 0.0);
    let spec = pow(max(dot(n, h1), 0.0), 48.0) * 0.55;
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.22;

    let col = albedo * (0.28 + 0.82 * ndl1 + 0.28 * ndl2) + vec3<f32>(1.0, 0.98, 0.95) * spec + vec3<f32>(0.5, 0.65, 0.9) * rim;
    return vec4<f32>(pow(tonemap_aces(col), vec3<f32>(1.0 / 2.2)), 1.0);
}

// 5. Sculpted 3D Texture Voxel SDF Mesh Shader (Brushed Bronze / Studio Ceramic)
struct SdfMeshOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
};

@vertex
fn vs_sdf_mesh(@location(0) pos: vec3<f32>, @location(1) norm: vec3<f32>) -> SdfMeshOut {
    var out: SdfMeshOut;
    out.clip = cam.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos;
    out.world_n = norm;
    return out;
}

@fragment
fn fs_sdf_mesh(in: SdfMeshOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_n);
    let v = normalize(cam.cam_pos.xyz - in.world_pos);
    let l1 = normalize(vec3<f32>(0.55, 0.88, 0.42));
    let l2 = normalize(vec3<f32>(-0.70, 0.45, -0.55));
    let h1 = normalize(l1 + v);
    let ndl1 = max(dot(n, l1), 0.0);
    let ndl2 = max(dot(n, l2), 0.0);
    let spec = pow(max(dot(n, h1), 0.0), 56.0) * 0.72;
    let rim = pow(1.0 - max(dot(n, v), 0.0), 2.8) * 0.30;
    let albedo = vec3<f32>(0.48, 0.37, 0.28);
    let col = albedo * (0.28 + 0.85 * ndl1 + 0.32 * ndl2)
            + vec3<f32>(1.0, 0.92, 0.80) * spec
            + vec3<f32>(0.65, 0.78, 0.95) * rim;
    return vec4<f32>(pow(tonemap_aces(col), vec3<f32>(1.0 / 2.2)), 1.0);
}
