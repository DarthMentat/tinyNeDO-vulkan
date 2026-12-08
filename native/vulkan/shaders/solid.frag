#version 450

layout(set = 0, binding = 0) uniform SolidCamera {
    mat4 viewProj;
    vec4 camPos;
} cam;

layout(push_constant) uniform SolidPC {
    mat4 model;
    vec4 colorMat;
    vec4 flags;
} pc;

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;

layout(location = 0) out vec4 outColor;

void main() {
    vec3 N = normalize(vNormal);
    vec3 V = normalize(cam.camPos.xyz - vWorldPos);
    vec3 L1 = normalize(vec3(1.8, 2.8, 2.2));
    vec3 L2 = normalize(vec3(-2.0, 1.4, -1.2));

    vec3 albedo = pc.colorMat.rgb;
    if (pc.flags.x <= 0.0) {
        // Checkerboard floor + distance fade
        vec2 g = floor(vWorldPos.xz * 4.0);
        float chk = mod(g.x + g.y, 2.0);
        albedo = mix(vec3(0.14, 0.16, 0.20), vec3(0.19, 0.21, 0.26), chk);
        float r2 = dot(vWorldPos.xz, vWorldPos.xz);
        float fade = exp(-r2 * 0.06);
        albedo = mix(vec3(0.06, 0.07, 0.09), albedo, fade);
    }

    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);
    vec3 H1 = normalize(L1 + V);
    float shin = mix(24.0, 96.0, pc.colorMat.w);
    float spec = pow(max(dot(N, H1), 0.0), shin) * mix(0.15, 0.75, pc.colorMat.w);

    vec3 hemi = mix(vec3(0.08, 0.09, 0.12), vec3(0.22, 0.25, 0.30), N.y * 0.5 + 0.5);
    vec3 col = albedo * (hemi + ndl1 * vec3(1.0, 0.98, 0.94) + ndl2 * vec3(0.3, 0.38, 0.52))
             + vec3(0.95, 0.97, 1.0) * spec;

    col = col / (col + vec3(1.0));
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}
