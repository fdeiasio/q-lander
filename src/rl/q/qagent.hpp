#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "game/core.hpp"
#include "rl/actions.hpp"
#include "rl/reward.hpp"
#include "shared/rng.hpp"
#include "tilecoder.hpp"

class QAgent
{
public:
    // ========================== TRAINING =====================
    static constexpr int         kMaxEpisodes = 1000000;
    static constexpr int         kReportEvery = 10000;
    static constexpr const char* kWeightsPath = "weights/q.bin";

    // ========================== LEARNING RATE ================
    static constexpr float kAlphaStart    = 0.5f;
    static constexpr float kAlphaMin      = 0.001f;
    static constexpr int   kAlphaEpisodes = kMaxEpisodes;

    static float Alpha(int episode)
    {
        const float progress = std::min(1.0f, static_cast<float>(episode) / kAlphaEpisodes);
        return kAlphaStart - (kAlphaStart - kAlphaMin) * progress;
    }

    // ========================== EXPLORATION ==================
    static constexpr float kEpsilonStart    = 1.0f;
    static constexpr float kEpsilonMin      = 0.001f;
    static constexpr int   kEpsilonEpisodes = 200000;

    static float Epsilon(int episode)
    {
        const float progress = static_cast<float>(episode) / kEpsilonEpisodes;
        return std::max(kEpsilonMin, kEpsilonStart * std::pow(kEpsilonMin / kEpsilonStart, progress));
    }

    QAgent() : weights_(kNumActions * TileCoder::kNumTiles, 0.0f) {}

    std::size_t GreedyAction(const Lander& state);
    std::size_t RandomAction();
    std::size_t ChooseAction(const Lander& state, float epsilon);

    void Update(const Lander& state, std::size_t action, RewardFn reward, const Lander& next, float alpha);

    bool Save(const char* path = kWeightsPath) const;
    bool Load(const char* path = kWeightsPath);

private:
    const TileCoder::Tiles& TilesOf(const Lander& state);
    std::vector<float> QValues(const TileCoder::Tiles& tiles) const;
    float              QValue(const TileCoder::Tiles& tiles, std::size_t action) const;

    std::vector<float> weights_;
    Rng                rng_{kStreamAgent};

    // next state of one step is the state of the following one, so this saves two of three encodes
    Lander             cachedLander_;
    TileCoder::Tiles   cachedTiles_{};
};
