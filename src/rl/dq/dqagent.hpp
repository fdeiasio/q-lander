#pragma once

#include <cstddef>

#include "game/core.hpp"
#include "rl/reward.hpp"
#include "shared/rng.hpp"
#include "dqparams.hpp"
#include "mlp.hpp"
#include "replaybuffer.hpp"

class DQAgent 
{
public:
    static constexpr int         kMaxEpisodes = dq::kMaxEpisodes;
    static constexpr int         kReportEvery = dq::kReportEvery;
    static constexpr const char* kWeightsPath = dq::kWeightsPath;
    
    static float Alpha(int episode)   { return dq::Alpha(episode); }
    static float Epsilon(int episode) { return dq::Epsilon(episode); }

    DQAgent();
    DQAgent(const DQAgent&)            = delete;
    DQAgent& operator=(const DQAgent&) = delete;

    std::size_t GreedyAction(const Lander& state);
    std::size_t ChooseAction(const Lander& state, float epsilon);

    void Update(const Lander& state, std::size_t action, RewardFn reward, const Lander& next, float learningRate);

    bool Save(const char* path = kWeightsPath) const;
    bool Load(const char* path = kWeightsPath);

private:
    Rng          rng_{kStreamAgent};

    Rng          initRng_;
    Mlp          net_;
    Mlp          target_;

    Rng          sampleRng_;
    ReplayBuffer buffer_;
    ReplayBuffer wins_;
    ReplayBuffer crashes_;
    
    std::size_t  steps_ = 0;
};
