#version 450

layout(push_constant) uniform RenderPC {
    mat4 viewProj;
    vec4 camPos;
    vec4 spherePos;
    uint fabricType; // 0: Silk, 1: Linen, 2: Denim
    uint wireframe;
    uint cullTorn;   // 1 => skip triangles with face_area[fi] <= 0.0
    uint _pad1;
} pc;

layout(set = 0, binding = 0, std430) readonly buffer PosCurrBuf  { vec4 pos_curr[];  };
layout(set = 0, binding = 1, std430) readonly buffer NormBuf     { vec4 normals[];   };
layout(set = 0, binding = 2, std430) readonly buffer VertMetaBuf { vec4 vert_meta[]; };
layout(set = 0, binding = 3, std430) readonly buffer TriIdxBuf   { uint tri_idx[];   };
layout(set = 0, binding = 4, std430) readonly buffer FaceAreaBuf { float face_area[]; };

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec3 vColor;
layout(location = 3) out float vMatType;

void main() {
    uint vid = uint(gl_VertexIndex);
    if (pc.cullTorn != 0u && face_area[vid / 3u] <= 0.0) {
        vWorldPos = vec3(0.0);
        vNormal = vec3(0.0, 1.0, 0.0);
        vColor = vec3(0.0);
        vMatType = 0.5;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    uint idx = tri_idx[vid];
    vec3 p = pos_curr[idx].xyz;
    vec4 n = normals[idx];
    vec4 m = vert_meta[idx];
    vWorldPos = p;
    vNormal = n.xyz;
    vColor = m.rgb;
    vMatType = m.a;
    gl_Position = pc.viewProj * vec4(p, 1.0);
}
