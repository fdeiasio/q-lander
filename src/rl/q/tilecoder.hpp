#pragma once

#include <array>
#include <cstddef>

#include "rl/features.hpp"
#include "shared/math.hpp"

class TileCoder
{
public:
    static constexpr std::size_t kTilings         = 16;
    static constexpr std::size_t kTilesPerDim     = 8;
    static constexpr std::size_t kShiftMul[kDims] = {1, 3, 5, 7, 9};
    static constexpr std::size_t kTilesPerTiling  = Pow(kTilesPerDim + 1, kDims);
    static constexpr std::size_t kNumTiles        = kTilings * kTilesPerTiling;

    using Tiles = std::array<std::size_t, kTilings>;

    static Tiles Encode(const Features& f);
};
