#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "game/core.hpp"
#include "rl/reward.hpp"
#include "shared/rng.hpp"
#include "mlp.hpp"
#include "memory.hpp"
#include "adam.hpp"

class DQAgent 
{
public:
    // ========================== TRAINING =====================
    static constexpr int         kMaxEpisodes = 250000;
    static constexpr int         kReportEvery = 1000;
    static constexpr const char* kWeightsPath = "weights/dq.bin";

    // ========================== LEARNING RATE ================
    static constexpr float kAlphaStart    = 0.0003f;
    static constexpr float kAlphaMin      = 0.00003f;
    static constexpr int   kAlphaEpisodes = 225000;

    static float Alpha(int episode)
    {
        const float progress = std::min(1.0f, static_cast<float>(episode) / kAlphaEpisodes);
        return kAlphaStart - (kAlphaStart - kAlphaMin) * progress;
    }

    // ========================== EXPLORATION ==================
    static constexpr float kEpsilonStart    = 1.0f;
    static constexpr float kEpsilonMin      = 0.001f;
    static constexpr int   kEpsilonEpisodes = 40000;

    static float Epsilon(int episode)
    {
        const float progress = static_cast<float>(episode) / kEpsilonEpisodes;
        return std::max(kEpsilonMin, kEpsilonStart * std::pow(kEpsilonMin / kEpsilonStart, progress));
    }

    DQAgent();

    std::size_t GreedyAction(const Lander& state);
    std::size_t RandomAction();
    std::size_t ChooseAction(const Lander& state, float epsilon);

    void Update(const Lander& state, std::size_t action, RewardFn reward, const Lander& next, float learningRate);

    bool Save(const char* path = kWeightsPath) const;
    bool Load(const char* path = kWeightsPath);

private:
    void Train(float alpha);
    
    Rng rng_{kStreamAgent};

    Mlp  net_;
    Mlp  target_;
    Adam adam_;

    ReplayMemory memory_;
    std::size_t  steps_ = 0;
};
