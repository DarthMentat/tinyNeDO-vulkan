// ============================================================================
// Tiny-NeDO v3 — Single-Source Slang Level-2 Super-Cluster V-Cycle Extension
// ============================================================================
// Compiles cleanly with zero warnings to SPIR-V (Vulkan/Godot 4), HLSL
// (Unity/UE5), MSL (Apple Metal), WGSL (WebGPU), and CUDA!
// ============================================================================

static const uint W = 32u;
static const float POOL_SCALE = 4096.0;
static const uint OFF_WS1_W = 11272u;
static const uint OFF_WS2_W = 12328u;

struct SuperParams {
    uint num_clusters;
    uint num_supers;
    uint _p0;
    uint _p1;
};

[[vk::binding(0, 0)]] ConstantBuffer<SuperParams> sp;
[[vk::binding(1, 0)]] StructuredBuffer<uint> weights_u32;
[[vk::binding(2, 0)]] StructuredBuffer<uint> super_id;
[[vk::binding(3, 0)]] StructuredBuffer<float> super_inv_size;
[[vk::binding(4, 0)]] StructuredBuffer<uint> super_row_ptr;
[[vk::binding(5, 0)]] StructuredBuffer<uint> super_neighbors;

[[vk::binding(0, 1)]] RWStructuredBuffer<float> coarse_h;
[[vk::binding(1, 1)]] RWStructuredBuffer<Atomic<int>> super_acc;
[[vk::binding(2, 1)]] RWStructuredBuffer<float> super_h;
[[vk::binding(3, 1)]] RWStructuredBuffer<float> super_out;

float read_f16(uint idx) {
    uint packed = weights_u32[idx >> 1u];
    uint bits = ((idx & 1u) == 0u) ? (packed & 0xffffu) : (packed >> 16u);
    return f16tof32(bits);
}

float silu(float x) {
    return x / (1.0 + exp(-clamp(x, -20.0, 20.0)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void super_clear(uint3 gid : SV_DispatchThreadID) {
    uint i = gid.x;
    if (i < sp.num_supers * W) {
        super_acc[i].store(0);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void super_restrict(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    if (c >= sp.num_clusters) return;
    uint cb = c * W;
    uint sb = super_id[c] * W;
    for (uint o = 0u; o < W; ++o) {
        super_acc[sb + o].add(int(round(coarse_h[cb + o] * POOL_SCALE)));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void super_hop1(uint3 gid : SV_DispatchThreadID) {
    uint s = gid.x;
    if (s >= sp.num_supers) return;
    uint st = super_row_ptr[s];
    uint en = super_row_ptr[s + 1u];
    float inv_d = 1.0 / float(max(en - st, 1u));
    float sm[32];
    for (uint o = 0u; o < W; ++o) sm[o] = 0.0;
    for (uint e = st; e < en; ++e) {
        uint nb = super_neighbors[e];
        float sc = super_inv_size[nb] / POOL_SCALE;
        uint nbb = nb * W;
        for (uint o = 0u; o < W; ++o) {
            sm[o] += float(super_acc[nbb + o].load()) * sc;
        }
    }
    for (uint o = 0u; o < W; ++o) sm[o] *= inv_d;

    uint ob = s * W;
    for (uint o = 0u; o < W; ++o) {
        float acc = read_f16(OFF_WS1_W + 1024u + o);
        for (uint k = 0u; k < W; ++k) {
            acc += sm[k] * read_f16(OFF_WS1_W + k * W + o);
        }
        super_h[ob + o] = silu(acc);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void super_hop2(uint3 gid : SV_DispatchThreadID) {
    uint s = gid.x;
    if (s >= sp.num_supers) return;
    uint st = super_row_ptr[s];
    uint en = super_row_ptr[s + 1u];
    float inv_d = 1.0 / float(max(en - st, 1u));
    float sm[32];
    for (uint o = 0u; o < W; ++o) sm[o] = 0.0;
    for (uint e = st; e < en; ++e) {
        uint nbb = super_neighbors[e] * W;
        for (uint o = 0u; o < W; ++o) sm[o] += super_h[nbb + o];
    }
    for (uint o = 0u; o < W; ++o) sm[o] *= inv_d;

    uint ob = s * W;
    for (uint o = 0u; o < W; ++o) {
        float acc = read_f16(OFF_WS2_W + 1024u + o);
        for (uint k = 0u; k < W; ++k) {
            acc += sm[k] * read_f16(OFF_WS2_W + k * W + o);
        }
        super_out[ob + o] = acc;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void super_prolong(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    if (c >= sp.num_clusters) return;
    uint cb = c * W;
    uint sb = super_id[c] * W;
    for (uint o = 0u; o < W; ++o) {
        coarse_h[cb + o] += super_out[sb + o];
    }
}
