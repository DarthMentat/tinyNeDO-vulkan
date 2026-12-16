#pragma once
#include <filesystem>
#include <string>

#ifndef TINYNEDO_DEFAULT_WEIGHTS
#define TINYNEDO_DEFAULT_WEIGHTS "../../weights/tiny_nedo_v3_w32.f16.bin"
#endif

#ifndef TINYNEDO_DEFAULT_SPV_DIR
#define TINYNEDO_DEFAULT_SPV_DIR "build"
#endif

inline std::string smokeWeightsPath(const std::string& weights) {
    return (std::filesystem::path(weights).parent_path() / "tiny_nedo_v3_smoke_joint_w32.f16.bin").string();
}
