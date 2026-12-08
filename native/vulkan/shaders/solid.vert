#version 450

struct RigidBody {
    vec4 pos_invm;
    vec4 vel_rad;
    vec4 quat;
    vec4 omega_invi;
    vec4 half_kind;
};

layout(set = 0, binding = 0) uniform SolidCamera {
    mat4 viewProj;
    vec4 camPos;
} cam;

layout(set = 0, binding = 1, std430) readonly buffer RigidBodyBuf {
    RigidBody bodies[];
};

layout(push_constant) uniform SolidPC {
    mat4 model;     // world transform (identity for floor / torus-knot)
    vec4 colorMat;  // rgb = color, w = metallic
    vec4 flags;     // x > 0 => solid collider, y > 0.5 => GPU rigid body, z = body index
} pc;

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNorm;

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vNormal;

vec3 quat_rot_s(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

void main() {
    if (pc.flags.y > 0.5) {
        RigidBody b = bodies[uint(pc.flags.z)];
        vec3 lp = (b.half_kind.w >= 1.5) ? (inPos * b.half_kind.xyz) : (inPos * b.vel_rad.w);
        vec3 wp = quat_rot_s(b.quat, lp) + b.pos_invm.xyz;
        vWorldPos = wp;
        vNormal = normalize(quat_rot_s(b.quat, inNorm));
        gl_Position = cam.viewProj * vec4(wp, 1.0);
        return;
    }
    vec4 wp = pc.model * vec4(inPos, 1.0);
    vWorldPos = wp.xyz;
    // Correct normal transform even for non-uniformly scaled unit boxes
    mat3 nmat = transpose(inverse(mat3(pc.model)));
    vNormal = normalize(nmat * inNorm);
    gl_Position = cam.viewProj * wp;
}
