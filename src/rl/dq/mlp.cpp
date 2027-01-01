#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

#include "mlp.hpp"
#include "shared/rng.hpp"

Mlp::Mlp(const std::vector<std::size_t>& layerSizes)
{
    assert(layerSizes.size() >= 2);

    Rng rng(kStreamInit);
    
    std::size_t i = 0;
    for (; i + 2 < layerSizes.size(); i++)
        layers_.emplace_back(layerSizes[i], layerSizes[i + 1], rng);

    // output layer doesn't have relu
    layers_.emplace_back(layerSizes[i], layerSizes[i + 1], rng, false);
}

Var Mlp::Forward(const Var& input) const
{
    Var activation = input;
    for (const Layer& layer : layers_) 
        activation = layer.Forward(activation);
    return activation;
}

std::vector<Var> Mlp::Parameters() const {
    std::vector<Var> result;
    for (auto& l : layers_)
        for (auto& p : l.Parameters())
            result.push_back(p);
    
    return result;
}

void Mlp::CopyFrom(const Mlp& other) {
    const std::vector<Var> to   = Parameters();
    const std::vector<Var> from = other.Parameters();

    assert(to.size() == from.size());

    for (std::size_t i = 0; i < to.size(); i++) {
        std::vector<float>& a       = to[i].Value();
        const std::vector<float>& b = from[i].Value();

        assert(a.size() == b.size());

        a = b;
    }
}

bool Mlp::Save(const char* path) const
{
    std::FILE* file = std::fopen(path, "wb");
    if (!file) { return false; }

    bool ok = true;
    for (const auto& p : Parameters()) {
        const std::vector<float>& v = p.Value();
        const uint64_t s = v.size();
        ok = ok && std::fwrite(&s, sizeof(s), 1, file) == 1
                && std::fwrite(v.data(), sizeof(float), s, file) == s;
    }

    std::fclose(file);
    return ok;
}

bool Mlp::Load(const char* path)
{
    std::FILE* file = std::fopen(path, "rb");
    if (!file) { return false; }

    bool ok = true;
    for (const auto& p : Parameters()) {
        std::vector<float>& v = p.Value();
        uint64_t s;
        ok = ok && std::fread(&s, sizeof(s), 1, file) == 1
                && s == v.size()
                && std::fread(v.data(), sizeof(float), s, file) == s;
    }

    std::fclose(file);
    return ok;
}
