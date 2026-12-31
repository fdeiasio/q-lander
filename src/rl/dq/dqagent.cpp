#include <algorithm>
#include <vector>
#include <filesystem>

#include "adam.hpp"
#include "dqagent.hpp"
#include "autograd.hpp"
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

std::size_t DQAgent::GreedyAction(const Lander& state)
{
    NoGrad guard;
    
    const Features f = NormalizeSigned(state);
    return Argmax(net_.Forward(ToVar(f)).Value());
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
    adam_.ZeroGrad();

    for (std::size_t i = 0; i < kBatchSize; i++) {
        const Transition& t = memory_.Sample();

        // calculate target
        float target = t.reward;
        if (!t.done) {
            NoGrad guard;
            
            const Var nextState = ToVar(t.nextState);
            const std::size_t bestNext = Argmax(net_.Forward(nextState).Value());
            target += kGamma * target_.Forward(nextState).Value()[bestNext];
        }

        const Var state = ToVar(t.state);
        const Var q     = Gather(net_.Forward(state), t.action);
        const Var loss  = HuberLoss(q, target);

        loss.Backward();
    }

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
    if (steps_ % kTrainEvery == 0) { Train(learningRate); }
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
