#version 450
layout(location=0) in vec2 ndc;
layout(location=0) out vec4 color;
layout(binding=0, std430) readonly buffer Field { vec4 field[]; };
layout(binding=1, std430) readonly buffer Velocity { vec4 velocity[]; };
layout(push_constant) uniform Camera {
    vec3 eye; float aspect;
    vec3 right; float tanHalf;
    vec3 up; float time;
    vec3 forward; float wire;
    vec4 obstacle;
    uvec3 size;
} p;

vec2 fetchCell(uint i, bool vel) {
    return vel ? velocity[i].xy : field[i].xy;
}

vec2 slice(uint i, vec2 t, bool vel) {
    uint j = i + p.size.x;
    return mix(mix(fetchCell(i, vel), fetchCell(i+1, vel), t.x),
               mix(fetchCell(j, vel), fetchCell(j+1, vel), t.x), t.y);
}

vec2 sampleGrid(vec3 uvw, bool vel) {
    vec3 size = vec3(p.size);
    vec3 q = clamp(uvw * size - 0.5, vec3(0), max(vec3(0), size - 1.001));
    uvec3 c = uvec3(q);
    uint i = (c.z * p.size.y + c.y) * p.size.x + c.x;
    vec3 t = fract(q);
    vec2 a = slice(i, t.xy, vel);
    if (p.size.z == 1) return a;
    return mix(a, slice(i + p.size.x * p.size.y, t.xy, vel), t.z);
}

float gridLine(vec2 uv, float width) {
    vec2 d = abs(fract(uv - 0.5) - 0.5) / width;
    return 1.0 - min(min(d.x, d.y), 1.0);
}

vec3 displayColor(vec3 x) {
    vec3 mapped = (x * (2.51*x + 0.03)) / (x * (2.43*x + 0.59) + 0.14);
    return pow(clamp(mapped, 0.0, 1.0), vec3(1.0/2.2));
}

vec3 chamber() {
    vec2 uv = ndc * vec2(p.aspect, 1) / 1.76 + 0.5;
    vec3 bg = mix(vec3(0.032,0.038,0.052), vec3(0.016,0.019,0.026), length(ndc)*0.55);
    vec2 edge = abs(uv - 0.5) - 0.5;
    if (max(edge.x, edge.y) > 0.004) return displayColor(bg);
    if (max(edge.x, edge.y) > 0.0) return vec3(0.24,0.30,0.40);
    vec3 light = normalize(vec3(0.45,0.75,0.55));
    vec2 d = uv - p.obstacle.xy;
    float r = p.obstacle.w;
    if (length(d) < r) {
        d /= r;
        vec3 n = vec3(d, sqrt(max(1.0-dot(d,d), 0.0)));
        float spec = pow(max(dot(n, normalize(light + vec3(0,0,1))), 0.0), 36.0);
        return displayColor(vec3(0.11,0.14,0.19) * (0.45 + 0.85*max(dot(n,light), 0.0))
                          + vec3(0.55,0.72,0.95) * (0.28*pow(1.0-n.z,2.5) + 0.45*spec));
    }
    vec3 q = vec3(uv,0);
    vec2 f = sampleGrid(q, false);
    vec3 e = vec3(1.0 / float(p.size.x), 0, 0);
    float dx = sampleGrid(q + e, false).x - sampleGrid(q - e, false).x;
    float dy = sampleGrid(q + e.yxz, false).x - sampleGrid(q - e.yxz, false).x;
    vec3 n = normalize(vec3(-2.8*dx, -2.8*dy, 0.42));
    float nl = clamp(dot(n,light)*0.5 + 0.5, 0.0, 1.0);
    vec3 plume = mix(vec3(0.08,0.13,0.22), vec3(0.76,0.87,0.98), pow(nl,1.15))
               + vec3(0.06,0.10,0.16) * min(length(sampleGrid(q,true))*0.25, 0.4);
    vec3 ember = vec3(1.45,0.48,0.12) * pow(clamp(f.y*0.85, 0.0, 1.4), 1.65)
               + vec3(1.80,1.25,0.65) * pow(clamp(f.y*0.65, 0.0, 1.2), 3.2);
    float alpha = 1.0 - exp(-f.x*2.1);
    vec3 col = mix(bg*1.15, plume, alpha) + ember * (0.55 + 0.45*alpha);
    if (p.wire > 0.5) col += vec3(0.08,0.14,0.22) * gridLine(uv*16.0, 0.025) * 0.35;
    if (length(d) < r + 0.005) col = mix(col, vec3(0.42,0.58,0.82), 0.7);
    return displayColor(col);
}

vec3 volume() {
    vec3 rd = normalize(p.forward + (p.right*ndc.x*p.aspect + p.up*ndc.y) * p.tanHalf);
    vec3 surface = mix(vec3(0.022,0.027,0.038), vec3(0.055,0.072,0.105), rd.y*0.5 + 0.5);
    float stop = 1e6;
    if (rd.y < -0.0005 && p.eye.y > 0.0) {
        stop = -p.eye.y / rd.y;
        vec2 pos = (p.eye + rd*stop).xz;
        float r2 = dot(pos,pos);
        vec3 floorColor = vec3(0.042,0.050,0.066) + vec3(0.06,0.085,0.12) * gridLine(pos*4.0,0.035)*0.5;
        surface = mix(surface, floorColor + exp(-r2*6.5)*vec3(0.24,0.11,0.04), exp(-r2*0.28));
    }
    vec3 ro = p.eye + vec3(0.5,0,0.5);
    vec3 light = normalize(vec3(0.62,0.84,0.44));
    vec3 oc = ro - p.obstacle.xyz;
    float b = dot(oc,rd);
    float h = b*b - dot(oc,oc) + p.obstacle.w*p.obstacle.w;
    if (h >= 0) {
        float t = -b - sqrt(h);
        if (t > 0.001 && t < stop) {
            stop = t;
            vec3 n = normalize(oc + rd*t);
            float spec = pow(max(dot(n,normalize(light-rd)), 0.0),40.0);
            float fres = pow(clamp(1.0 + dot(n,rd),0.0,1.0),3.0);
            surface = vec3(0.11,0.14,0.19) * (0.35 + 0.85*max(dot(n,light),0.0))
                    + vec3(0.52,0.68,0.92) * (0.28*fres + 0.42*spec)
                    + vec3(0.36,0.16,0.06) * max(-n.y,0.0);
        }
    }
    vec3 inv = 1.0 / mix(rd, vec3(1e-6), lessThan(abs(rd),vec3(1e-6)));
    vec3 lo = min(-ro*inv, (1.0-ro)*inv), hi = max(-ro*inv, (1.0-ro)*inv);
    float entry = max(max(lo.x,lo.y),lo.z), exitT = min(min(hi.x,hi.y),hi.z);
    float start = max(entry, 0.0), end = min(stop, exitT);
    if (end <= start) return displayColor(surface);

    // Match the WebGPU 44-sample march and three directional shadow samples.
    float ds = (end-start)/44.0;
    float jitter = fract(sin(dot(gl_FragCoord.xy + vec2(17.3,7.1)*p.time, vec2(127.1,311.7)))*43758.5453123);
    float phase = 0.65 + 0.5*pow(clamp(dot(rd,light)*0.5+0.5,0.0,1.0),2.5);
    vec3 accum = vec3(0);
    float trans = 1.0;
    for (int i = 0; i < 44 && trans >= 0.02; ++i) {
        vec3 q = ro + rd * (start + (float(i)+jitter)*ds);
        vec2 f = max(sampleGrid(q,false) - vec2(0.04,0.18), vec2(0));
        if (f.x <= 0.015 && f.y <= 0.04) continue;
        float tau = 0;
        for (int j = 1; j <= 3; ++j) {
            vec3 s = q + light * (float(j)*0.095);
            if (any(lessThan(s,vec3(0))) || any(greaterThan(s,vec3(1)))) break;
            tau += max(sampleGrid(s,false).x - 0.04,0.0) * 0.095;
        }
        float alpha = 1.0-exp(-f.x*5.4*ds);
        vec3 scatter = (vec3(1.35,1.24,1.12)*phase*exp(-tau*5.4*1.9)
                      + vec3(0.10,0.16,0.28)*(0.35+0.65*q.y)) * vec3(0.84,0.90,0.98);
        vec3 emission = vec3(2.8,0.72,0.12)*pow(min(f.y*0.85,1.5),2.1)
                      + vec3(3.0,1.95,0.85)*pow(min(f.y*0.60,1.2),3.6);
        accum += trans * (scatter*alpha + emission*ds*2.1);
        trans *= 1.0-alpha;
    }
    vec3 col = accum + trans*surface;
    for (int k = 0; k < 2; ++k) {
        float t = k == 0 ? entry : exitT;
        if (t <= 0.0 || t >= stop) continue;
        vec3 q = ro + rd*t, d = min(q,1.0-q);
        float edge = d.x+d.y+d.z - min(d.x,min(d.y,d.z)) - max(d.x,max(d.y,d.z));
        if (edge < 0.008) col = mix(col, vec3(0.42,0.58,0.84), (p.wire > 0.5 ? 0.48 : 0.14)*(1.0-edge/0.008));
    }
    return displayColor(col);
}

void main() {
    color = vec4(p.size.z == 1 ? chamber() : volume(), 1);
}
