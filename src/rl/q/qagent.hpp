#pragma once

#include <cstddef>
#include <vector>

#include "game/core.hpp"
#include "rl/actions.hpp"
#include "rl/reward.hpp"
#include "rl/schedule.hpp"
#include "shared/rng.hpp"
#include "tilecoder.hpp"

class QAgent
{
public:
    // ========================== TRAINING =====================
    static constexpr int         kMaxEpisodes = 1000000;
    static constexpr int         kReportEvery = 10000;
    static constexpr const char* kWeightsPath = "weights/q.bin";

    static constexpr Schedule kAlpha   { 0.5f, 0.001f, kMaxEpisodes };
    static constexpr Schedule kEpsilon { 1.0f, 0.001f, 200000       };

    QAgent() : weights_(kNumActions * TileCoder::kNumTiles, 0.0f) {}

    std::size_t GreedyAction(const Lander& state) const;
    std::size_t RandomAction();
    std::size_t ChooseAction(const Lander& state, float epsilon);

    void Update(const Lander& state, std::size_t action, RewardFn reward, const Lander& next, float alpha);

    bool Save(const char* path = kWeightsPath) const;
    bool Load(const char* path = kWeightsPath);

private:
    const TileCoder::Tiles& TilesOf(const Lander& state) const;
    std::vector<float> QValues(const TileCoder::Tiles& tiles) const;
    float              QValue(const TileCoder::Tiles& tiles, std::size_t action) const;

    std::vector<float> weights_;
    Rng                rng_{kStreamAgent};

    // next state of one step is the state of the following one, so this saves two of three encodes
    mutable Lander           cachedLander_;
    mutable TileCoder::Tiles cachedTiles_{};
};
