#pragma once

#include "tinynedo_vulkan.h"
#include <vulkan/vulkan.h>

namespace tn_smoke {

struct Params {
    uint32_t nx, ny, nz, op = 0;
    float time = 0, wind = 0, _pad[2] = {};
    float obstacle[4] = {0.5f, 0.48f, 0.5f, 0.082f};
    float brush[4] = {0.5f, 0.5f, 0.5f, 0};
    float impulse[4] = {0, 0, 0, 0.052f};

    explicit Params(bool volume = false)
        : nx(volume ? 32 : 128), ny(nx), nz(volume ? 32 : 1) {
        if (volume) {
            obstacle[3] = 0.125f;
            impulse[3] = 0.11f;
        }
    }
};
static_assert(sizeof(Params) == 80);

struct Buffers {
    VkBuffer field, velocity;
};

// Attach once to a solver built from the smoke grid and joint v3 weights.
Buffers init(TinyNedoVulkanSolver* solver, const char* spvDir);
void stepAsync(TinyNedoVulkanSolver* solver, Params params, int iterations, int mode);
void readback(TinyNedoVulkanSolver* solver, float* field, float* velocity, float* pressure);

} // namespace tn_smoke
