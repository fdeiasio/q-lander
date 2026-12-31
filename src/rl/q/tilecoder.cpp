#include <algorithm>

#include "tilecoder.hpp"

constexpr auto kShifts = [] {
    std::array<std::array<float, kDims>, TileCoder::kTilings> s{};
    for (std::size_t t = 0; t < TileCoder::kTilings; t++) {
        for (std::size_t d = 0; d < kDims; d++) {
            s[t][d] = static_cast<float>((t * TileCoder::kShiftMul[d]) % TileCoder::kTilings) / TileCoder::kTilings;
        }
    }
    return s;
}();

TileCoder::Tiles TileCoder::Encode(const Features& f)
{
    Tiles tiles{};
    for (std::size_t t = 0; t < kTilings; t++) {
        std::size_t index = 0;
        for (std::size_t d = 0; d < kDims; d++) {
            const float position = f[d] * static_cast<float>(kTilesPerDim) + kShifts[t][d];
            const auto  cell     = std::min(static_cast<std::size_t>(position), kTilesPerDim);
            index = index * (kTilesPerDim + 1) + cell;
        }
        tiles[t] = t * kTilesPerTiling + index;
    }
    return tiles;
}
