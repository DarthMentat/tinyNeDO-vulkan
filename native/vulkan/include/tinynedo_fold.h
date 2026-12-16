#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <locale>
#include <string>
#include <vector>

namespace tn_scene {

// The v1 export uses output-major weights. Like demo.js, accumulate in double
// and round the observations and each layer's outputs to Float32.
class FoldPolicy {
    struct Layer {
        int inputs, outputs;
        std::vector<double> weights, biases;
    };
    Layer layers[3] = {{18, 64}, {64, 64}, {64, 6}};
    double scale = 0;
    std::array<double, 6> grip{};
    int frame = 0;

    bool read(std::istream& in) {
        auto token = [&](const char* text) {
            for (; *text; ++text) {
                char c;
                if (!(in >> c) || c != *text) return false;
            }
            return true;
        };
        auto row = [&](std::vector<double>& values, int n) {
            if (!token("[")) return false;
            for (int i = 0; i < n; ++i) {
                double v;
                if ((i && !token(",")) || !(in >> v) || !std::isfinite(v)) return false;
                values.push_back(v);
            }
            return token("]");
        };
        if (!token(R"({"format":"tinynedo-ppo-cloth-fold-v1","obs_dim":18,"act_dim":6,"action_scale":)") ||
            !(in >> scale) || !std::isfinite(scale) || scale <= 0 ||
            !token(R"(,"activation":"tanh","layers":[)")) return false;
        for (auto& layer : layers) {
            int n, m;
            if ((&layer != layers && !token(",")) ||
                !token(R"({"in":)") || !(in >> n) || n != layer.inputs ||
                !token(R"(,"out":)") || !(in >> m) || m != layer.outputs ||
                !token(R"(,"w":[)")) return false;
            layer.weights.clear();
            layer.biases.clear();
            for (int i = 0; i < m; ++i)
                if ((i && !token(",")) || !row(layer.weights, n)) return false;
            if (!token(R"(],"b":)") || !row(layer.biases, m) || !token("}")) return false;
        }
        return token("]");
    }

public:
    bool load(const std::string& weights) {
        auto path = std::filesystem::path(weights).parent_path() / "ppo_fold_policy.json";
        std::ifstream in(path);
        in.imbue(std::locale::classic());
        if (!in || !read(in)) {
            std::fprintf(stderr, "Missing or invalid Tiny-NeDO v1 fold policy: %s\n", path.string().c_str());
            return false;
        }
        reset();
        return true;
    }

    void reset() {
        frame = 0;
        grip = {-0.30, 0.03, -0.30, 0.30, 0.03, -0.30};
    }
    bool finished() const { return frame >= (48 + 42) * 2; }
    const double* gripper(int i) const { return grip.data() + i * 3; }

    void setTargets(std::vector<float>& pins, uint32_t v0, uint32_t v1) const {
        std::fill(pins.begin(), pins.end(), 0.0f);
        for (int g = 0; g < 2; ++g) {
            float* target = pins.data() + (g ? v1 : v0) * 4;
            for (int k = 0; k < 3; ++k) target[k] = float(gripper(g)[k]);
            target[3] = 1;
        }
    }

    void advance() {
        int step = frame++;
        if (step >= 96 || step % 2) return;
        double phase = step / 96.0;
        std::array<float, 64> x{}, y{};
        double error = 0;
        for (int g = 0; g < 2; ++g) {
            double target[] = {g ? 0.30 : -0.30, 0.045, 0.30};
            double sum = 0;
            for (int k = 0; k < 3; ++k) {
                double pos = grip[g*3+k], d = target[k] - pos;
                x[g*6+k] = float(pos);
                x[g*6+3+k] = float(d);
                sum += d*d;
            }
            error += 0.5 * std::sqrt(sum);
        }
        x[13] = float(0.03 + 0.04*std::sin(3.141592653589793*phase));
        x[15] = 0.05f;
        x[16] = float(phase);
        x[17] = float(error);
        for (const auto& layer : layers) {
            for (int o = 0; o < layer.outputs; ++o) {
                double sum = layer.biases[o];
                for (int k = 0; k < layer.inputs; ++k) sum += layer.weights[o*layer.inputs+k] * x[k];
                y[o] = float(std::tanh(sum) * (layer.outputs == 6 ? scale : 1.0));
            }
            x.swap(y);
        }
        for (int i = 0; i < 6; ++i) {
            bool lift = i % 3 == 1;
            grip[i] = std::clamp(grip[i] + (lift ? 0.85 : 0.72)*x[i],
                                 lift ? 0.045 : -0.55, lift ? 0.45 : 0.55);
        }
    }
};

} // namespace tn_scene
