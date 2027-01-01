#pragma once

#include <cstddef>

#include "game/core.hpp"
#include "rl/reward.hpp"
#include "rl/schedule.hpp"
#include "shared/rng.hpp"
#include "mlp.hpp"
#include "memory.hpp"
#include "adam.hpp"

class DQAgent 
{
public:
    // ========================== TRAINING =====================
    static constexpr int         kMaxEpisodes = 60000;
    static constexpr int         kReportEvery = 1000;
    static constexpr const char* kWeightsPath = "weights/dq.bin";

    // ========================== SCHEDULES ====================
    static constexpr Schedule kAlpha   { 0.0005f, 0.00005f, kMaxEpisodes };
    static constexpr Schedule kEpsilon { 1.0f,    0.001f,   40000        };

    DQAgent();

    std::size_t GreedyAction(const Lander& state) const;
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
