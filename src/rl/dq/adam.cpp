#include <vector>
#include <cmath>

#include "adam.hpp"

// With finite-math-only, sqrt of a denormal variance gives inf, then NaN
#if __FINITE_MATH_ONLY__
#error "Adam needs -fno-finite-math-only after -ffast-math"
#endif

constexpr float kBeta1   = 0.9f;
constexpr float kBeta2   = 0.999f;
constexpr float kEpsilon = 1e-8f;

Adam::Adam(std::vector<Var> params) {
    for (auto& p : params) 
        slots_.push_back({
            p,
            std::vector<float>(p.Value().size(), 0.0f),
            std::vector<float>(p.Value().size(), 0.0f),
        });
}

void Adam::ZeroGrad() {
    for (auto& s: slots_)
        s.param.Grad().assign(s.param.Value().size(), 0.0f);
}

void Adam::Step(float alpha) {
    steps_++;
    
    const float meanCorrection = 1.0f - std::pow(kBeta1, steps_);
    const float varCorrection  = 1.0f - std::pow(kBeta2, steps_);

    for (auto& s : slots_) {
        const auto& g = s.param.Grad();
        for (std::size_t i = 0; i < g.size(); i++) {
            s.mean[i] = kBeta1 * s.mean[i] + (1 - kBeta1) * g[i];
            s.var[i]  = kBeta2 * s.var[i]  + (1 - kBeta2) * g[i] * g[i];

            const float meanHat = s.mean[i] / meanCorrection;
            const float varHat  = s.var[i]  / varCorrection;
            s.param.Value()[i] -= alpha * meanHat / (std::sqrt(varHat) + kEpsilon);
        }
    }
}
