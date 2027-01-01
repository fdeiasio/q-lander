#include <algorithm>
#include <vector>
#include <filesystem>
#include <array>

#include "adam.hpp"
#include "dqagent.hpp"
#include "autograd.hpp"
#include "rl/features.hpp"
#include "rl/actions.hpp"
#include "shared/math.hpp"

static Var ToVar(const Features& f)
{
    return Var(std::vector<float>(f.begin(), f.end()));
}

// ========================== NETWORK ======================
constexpr std::size_t kHiddenSize = 64;
const std::vector<std::size_t> kLayerSizes = { kDims, kHiddenSize, kHiddenSize, kNumActions };

DQAgent::DQAgent()
    : net_(kLayerSizes)
    , target_(kLayerSizes)
    , adam_(net_.Parameters())
{}

std::size_t DQAgent::GreedyAction(const Lander& state) const
{
    NoGrad guard;
    
    const Features f = NormalizeSigned(state);
    const Var q = net_.Forward(ToVar(f));
    return Argmax(q.Value().data(), kNumActions);
}

std::size_t DQAgent::RandomAction()
{
    return rng_.UniformInt(0, kNumActions);
}

std::size_t DQAgent::ChooseAction(const Lander& state, float epsilon)
{
    if (rng_.Uniform(0, 1) < epsilon) 
        return RandomAction();
    else 
        return GreedyAction(state);
}

// ========================== LEARNING =====================
constexpr std::size_t kBatchSize        = 32;
constexpr std::size_t kWarmupSize       = 5000;
constexpr std::size_t kTrainEvery       = 4;
constexpr std::size_t kTargetSyncEvery  = 4000;

void DQAgent::Train(float alpha)
{
    std::vector<float>       states(kBatchSize * kDims);
    std::vector<std::size_t> actions(kBatchSize);
    std::vector<float>       targets(kBatchSize);
    std::vector<float>       nextStates(kBatchSize * kDims);
    std::array<bool, kBatchSize> isTerminal;

    // create batch
    for (std::size_t i = 0; i < kBatchSize; i++) {
        const Transition& t = memory_.Sample();

        std::copy(t.state.begin(), t.state.end(), &states[i * kDims]);
        actions[i] = t.action;
        targets[i] = t.reward;
        std::copy(t.nextState.begin(), t.nextState.end(), &nextStates[i * kDims]);
        isTerminal[i] = t.done;
    }
    
    // calculate targets
    {
        NoGrad guard;

        const Var next(std::move(nextStates));
        const Var online = net_.Forward(next);
        const Var target = target_.Forward(next);

        for (std::size_t i = 0; i < kBatchSize; i++) {
            if (isTerminal[i]) continue;
            
            const std::size_t bestNext = Argmax(&online.Value()[i * kNumActions], kNumActions);
            targets[i] += kGamma * target.Value()[i * kNumActions + bestNext];
        }
    }

    // compute backprop
    adam_.ZeroGrad();
    
    const Var state = Var(std::move(states));
    const Var q     = Gather(net_.Forward(state), actions);
    const Var loss  = HuberLoss(q, targets);

    // Backward sums the elementwise losses. Flat rescaling (sum versus mean)
    // is not an issue here because Adam is resistant to flat gradient rescaling.
    loss.Backward();

    adam_.Step(alpha);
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
    if (steps_ % kTrainEvery == 0)      { Train(learningRate);    }
    if (steps_ % kTargetSyncEvery == 0) { target_.CopyFrom(net_); }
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
