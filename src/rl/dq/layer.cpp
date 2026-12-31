#include <cmath>

#include "layer.hpp"

Layer::Layer(std::size_t inputSize, std::size_t outputSize, Rng& rng, bool relu)
    : weights_(std::vector<float>(inputSize * outputSize))
    , biases_(std::vector<float>(outputSize, 0.0f))
    , relu_(relu)
{
    const float initStddev = std::sqrt(1.0f / static_cast<float>(inputSize));
    for (float& weight : weights_.Value()) { weight = rng.Normal(0, initStddev); }
}

Var Layer::Forward(const Var& input) const
{
    Var out = Add(MatMul(weights_, input), biases_);
    return relu_ ? Relu(out) : out;
}

std::vector<Var> Layer::Parameters() const
{
    return { weights_, biases_ };
}
