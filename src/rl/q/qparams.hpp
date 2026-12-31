#pragma once

#include <algorithm>
#include <cmath>

namespace q {

// ========================== LEARNING =====================
inline constexpr float kAlphaStart    = 0.5f;
inline constexpr float kAlphaMin      = 0.001f;
inline constexpr int   kAlphaEpisodes = 1000000;

inline float Alpha(int episode)
{
    const float progress = std::min(1.0f, static_cast<float>(episode) / kAlphaEpisodes);
    return kAlphaStart - (kAlphaStart - kAlphaMin) * progress;
}

// ========================== EXPLORATION ==================
inline constexpr float kEpsilonStart    = 1.0f;
inline constexpr float kEpsilonMin      = 0.001f;
inline constexpr int   kEpsilonEpisodes = 600000;

inline float Epsilon(int episode)
{
    const float progress = static_cast<float>(episode) / kEpsilonEpisodes;
    return std::max(kEpsilonMin, kEpsilonStart * std::pow(kEpsilonMin / kEpsilonStart, progress));
}

// ========================== TRAINING =====================
inline constexpr int         kMaxEpisodes = 1000000;
inline constexpr int         kReportEvery = 10000;
inline constexpr const char* kWeightsPath = "weights/q.bin";

}  // namespace q
