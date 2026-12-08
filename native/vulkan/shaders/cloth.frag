#version 450

layout(push_constant) uniform RenderPC {
    mat4 viewProj;
    vec4 camPos;
    vec4 spherePos;
    uint fabricType; // 0: Silk, 1: Linen, 2: Denim
    uint wireframe;
    uint _pad0;
    uint _pad1;
} pc;

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec3 vColor;
layout(location = 3) in float vMatType;

layout(location = 0) out vec4 outColor;

void main() {
    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;

    vec3 V = normalize(pc.camPos.xyz - vWorldPos);
    vec3 L1 = normalize(vec3(1.8, 2.8, 2.2));
    vec3 L2 = normalize(vec3(-2.0, 1.4, -1.2));

    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);
    vec3 H1 = normalize(L1 + V);
    vec3 H2 = normalize(L2 + V);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);

    vec3 col;
    if (vMatType > 0.75) {
        // Glossy translucent-feel volumetric Jelly PBR
        vec3 base = vColor;
        float spec1 = pow(max(dot(N, H1), 0.0), 96.0) * 0.95;
        float spec2 = pow(max(dot(N, H2), 0.0), 48.0) * 0.35;
        float sss = pow(max(dot(-L1, V), 0.0), 2.5) * 0.25 + (1.0 - ndl1) * 0.14;
        vec3 hemi = mix(vec3(0.14, 0.16, 0.20), vec3(0.32, 0.36, 0.42), N.y * 0.5 + 0.5);
        col = base * (hemi + ndl1 * vec3(1.08, 1.02, 0.96) + ndl2 * vec3(0.35, 0.42, 0.55) + sss)
            + vec3(1.0, 0.98, 0.96) * (spec1 + spec2)
            + mix(base, vec3(1.0), 0.55) * fresnel * 0.55;
    } else if (vMatType < 0.35) {
        // Hair / elastic rod ribbon glossy anisotropic sheen
        vec3 base = vColor;
        float spec1 = pow(max(dot(N, H1), 0.0), 48.0) * 0.65;
        float spec2 = pow(max(dot(N, H2), 0.0), 24.0) * 0.28;
        float fresH = pow(1.0 - max(dot(N, V), 0.0), 2.5);
        vec3 hemi = mix(vec3(0.12, 0.11, 0.14), vec3(0.28, 0.29, 0.34), N.y * 0.5 + 0.5);
        col = base * (hemi + ndl1 * vec3(1.08, 1.02, 0.94) + ndl2 * vec3(0.32, 0.38, 0.48))
            + mix(base, vec3(1.0, 0.95, 0.85), 0.55) * (spec1 + spec2)
            + mix(base, vec3(1.0), 0.55) * fresH * 0.36;
    } else {
        // Cloth PBR (0=Silk, 1=Linen, 2=Denim)
        vec3 baseFront = vColor;
        float weaveFreq = (pc.fabricType == 0u) ? 95.0 : (pc.fabricType == 1u ? 55.0 : 75.0);
        float weaveAmp  = (pc.fabricType == 0u) ? 0.04 : (pc.fabricType == 1u ? 0.09 : 0.11);
        float weave = (1.0 - weaveAmp) + weaveAmp * sin(vWorldPos.x * weaveFreq) * sin(vWorldPos.z * weaveFreq);
        if (pc.fabricType == 2u) {
            weave = 0.88 + 0.12 * sin((vWorldPos.x + vWorldPos.z) * 110.0);
            baseFront = mix(baseFront, vec3(0.16, 0.26, 0.44), 0.55);
        } else if (pc.fabricType == 1u) {
            baseFront = mix(baseFront, vec3(0.86, 0.82, 0.74), 0.30);
        }
        vec3 albedo = (gl_FrontFacing ? baseFront : baseFront * 0.72) * weave;

        float specPow  = (pc.fabricType == 0u) ? 36.0 : (pc.fabricType == 1u ? 10.0 : 14.0);
        float specGain = (pc.fabricType == 0u) ? 0.38 : (pc.fabricType == 1u ? 0.08 : 0.12);
        float spec1 = pow(max(dot(N, H1), 0.0), specPow) * specGain;
        float rimGain  = (pc.fabricType == 0u) ? 0.42 : (pc.fabricType == 1u ? 0.16 : 0.20);

        float ao = 1.0;
        if (pc.spherePos.w > 0.0) {
            float d = length(vWorldPos - pc.spherePos.xyz) - pc.spherePos.w;
            ao = mix(0.62, 1.0, smoothstep(0.0, 0.18, d));
        }

        vec3 hemi = mix(vec3(0.10, 0.11, 0.15), vec3(0.24, 0.27, 0.34), N.y * 0.5 + 0.5);
        col = albedo * (hemi + ndl1 * vec3(1.05, 1.0, 0.94) + ndl2 * vec3(0.32, 0.40, 0.55)) * ao
            + vec3(1.0, 0.94, 0.88) * spec1
            + mix(albedo, vec3(1.0), 0.4) * fresnel * rimGain;
    }

    if (pc.wireframe != 0u) {
        col = mix(col, vec3(0.95, 0.97, 1.0), 0.35);
    }

    col = col / (col + vec3(1.0));
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}
