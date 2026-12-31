#pragma once

#include <cstddef>
#include <vector>

#include "layer.hpp"
#include "autograd.hpp"

class Mlp
{
public:
    Mlp(const std::vector<std::size_t>& layerSizes);

    Var Forward(const Var& input) const;
    std::vector<Var> Parameters() const;

    void CopyFrom(const Mlp& other);

    bool Save(const char* path) const;
    bool Load(const char* path);

private:
    std::vector<Layer>       layers_;
};
