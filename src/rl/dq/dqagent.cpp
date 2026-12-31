#include <algorithm>
#include <array>
#include <filesystem>

#include "dqagent.hpp"
#include "rl/actions.hpp"
#include "shared/math.hpp"

// ========================== NETWORK ======================
constexpr std::size_t kHiddenSize = 64;
constexpr std::array<std::size_t, 4> kLayerSizes = { kDims, kHiddenSize, kHiddenSize, kNumActions };

// ========================== LEARNING =====================
constexpr float       kHuberClip        = 1.0f;
constexpr std::size_t kBatchSize        = 32;
constexpr std::size_t kWarmupSize       = 5000;
constexpr std::size_t kTrainEvery       = 4;
constexpr std::size_t kTargetSyncEvery  = 4000;

DQAgent::DQAgent()
    : initRng_(kStreamInit)
    , net_(kLayerSizes, initRng_)
    , target_(net_)
{}

std::size_t DQAgent::GreedyAction(const Lander& state)
{
    const Features f = NormalizeSigned(state);
    return Argmax(net_.Forward({f.begin(), f.end()}));
}

std::size_t DQAgent::ChooseAction(const Lander& state, float epsilon)
{
    if (rng_.Uniform(0, 1) < epsilon) { return rng_.UniformInt(0, kNumActions); }
    else { return GreedyAction(state); }
}

void DQAgent::TrainBatch(float learningRate)
{
    net_.ZeroGrad();

    for (std::size_t i = 0; i < kBatchSize; i++) {
        const Transition& t = memory_.Sample();

        float target = t.reward;
        if (!t.done) {
            const std::vector<float> nextState(t.nextState.begin(), t.nextState.end());
            const std::size_t bestNext = Argmax(net_.Forward(nextState));
            target += kGamma * target_.Forward(nextState)[bestNext];
        }

        const float q     = net_.Forward({t.state.begin(), t.state.end()})[t.action];
        const float error = std::clamp(q - target, -kHuberClip, kHuberClip);

        std::vector<float> outputGrad(kNumActions, 0.0f);
        outputGrad[t.action] = error;
        net_.Backward(outputGrad);
    }

    net_.AdamStep(learningRate, kBatchSize);
}

void DQAgent::Update(const Lander& state, std::size_t action, RewardFn reward, const Lander& next, float learningRate)
{
    const Transition transition
    {
        NormalizeSigned(state),
        action,
        reward(state, next),
        NormalizeSigned(next),
        next.IsFinished(),
    };

    memory_.Push(transition, next.status);

    if (memory_.Size() < kWarmupSize) { return; }

    steps_++;
    if (steps_ % kTrainEvery == 0) { TrainBatch(learningRate); }
    if (steps_ % kTargetSyncEvery == 0) { target_ = net_; }
}

bool DQAgent::Save(const char* path) const
{
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    return net_.Save(path);
}

bool DQAgent::Load(const char* path)
{
    return net_.Load(path);
}
