#pragma once

#include <cstddef>
#include <vector>

#include "shared/rng.hpp"
#include "autograd.hpp"

class Layer 
{
public:
    Layer(std::size_t inputSize, std::size_t outputSize, Rng& rng, bool relu = true);

    Var Forward(const Var& input) const;
    std::vector<Var> Parameters() const;

private:
    Var  weights_;
    Var  biases_;
    bool relu_;
};
