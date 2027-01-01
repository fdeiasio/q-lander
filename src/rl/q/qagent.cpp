#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "qagent.hpp"
#include "shared/math.hpp"

const TileCoder::Tiles& QAgent::TilesOf(const Lander& state) const
{
    if (std::memcmp(&state, &cachedLander_, sizeof state) != 0) {
        cachedLander_ = state;
        cachedTiles_  = TileCoder::Encode(Normalize(state));
    }
    return cachedTiles_;
}

float QAgent::QValue(const TileCoder::Tiles& tiles, std::size_t action) const
{
    const float* w = &weights_[action * TileCoder::kNumTiles];
    float value = 0.0f;
    for (std::size_t tile : tiles) { value += w[tile]; }
    return value;
}

std::vector<float> QAgent::QValues(const TileCoder::Tiles& tiles) const
{
    std::vector<float> q(kNumActions, 0.0f);
    for (std::size_t a = 0; a < kNumActions; a++) { q[a] = QValue(tiles, a); }
    return q;
}

std::size_t QAgent::GreedyAction(const Lander& state) const
{
    const auto q = QValues(TilesOf(state));
    return Argmax(q.data(), q.size());
}

std::size_t QAgent::RandomAction()
{
    return rng_.UniformInt(0, kNumActions);
}

std::size_t QAgent::ChooseAction(const Lander& state, float epsilon)
{
    if (rng_.Uniform(0, 1) < epsilon) 
        return RandomAction();
    else 
        return GreedyAction(state);
}

void QAgent::Update(const Lander& state, std::size_t action, RewardFn reward, const Lander& next, float alpha)
{
    const float k = static_cast<float>(TileCoder::kTilings);
    const TileCoder::Tiles tiles = TilesOf(state);  // copy: TilesOf(next) overwrites the cache

    float target = reward(state, next);
    
    // A finished episode has no Q(s_t+1, a)
    if (!next.IsFinished()) {  
        const auto q = QValues(TilesOf(next));
        target += kGamma * *std::max_element(q.begin(), q.end());
    }

    const float step = alpha / k * (target - QValue(tiles, action));
    float* w = &weights_[action * TileCoder::kNumTiles];
    for (std::size_t tile : tiles) { w[tile] += step; }
}

bool QAgent::Save(const char* path) const
{
    const std::filesystem::path destination = path;
    std::filesystem::path scratch = destination;
    scratch += ".scratch";

    struct ScratchCleanup {
        const std::filesystem::path& path;
        ~ScratchCleanup() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } cleanup{scratch};

    std::filesystem::create_directories(destination.parent_path());

    FILE* f = std::fopen(scratch.c_str(), "wb");
    if (!f) { return false; }

    const std::size_t written = std::fwrite(weights_.data(), sizeof(float), weights_.size(), f);
    const bool closed = std::fclose(f) == 0;
    if (written != weights_.size() || !closed) { return false; }

    std::filesystem::rename(scratch, destination);
    return true;
}

bool QAgent::Load(const char* path)
{
    FILE* f = std::fopen(path, "rb");
    if (!f) { return false; }

    const std::size_t read = std::fread(weights_.data(), sizeof(float), weights_.size(), f);
    std::fclose(f);
    return read == weights_.size();
}
