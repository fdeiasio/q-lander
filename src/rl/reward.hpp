#pragma once

#include "game/core.hpp"

inline constexpr float kGamma = 0.97f;

float Reward(const Lander& prev, const Lander& next);

using RewardFn = decltype(&Reward);
