#include <algorithm>
#include <filesystem>

#include "dqagent.hpp"
#include "shared/math.hpp"

static const Transition& SampleTransition(Rng& rng, ReplayBuffer& buffer, ReplayBuffer& wins, ReplayBuffer& crashes)
{
    const float roll = rng.Uniform(0, 1);

    if (roll < dq::kWinFraction && wins.Size() >= dq::kTerminalMinSize)    { return wins.Sample(); }
    if (roll < dq::kCrashFraction && crashes.Size() >= dq::kTerminalMinSize) { return crashes.Sample(); }

    return buffer.Sample();
}

static void TrainBatch(Mlp& net, Mlp& targetNet, Rng& rng, ReplayBuffer& buffer, ReplayBuffer& wins, ReplayBuffer& crashes, float learningRate)
{
    net.ZeroGrad();

    for (std::size_t i = 0; i < dq::kBatchSize; i++) {
        const Transition& t = SampleTransition(rng, buffer, wins, crashes);

        float target = t.reward;
        if (!t.done) {
            const std::vector<float> nextState(t.nextState.begin(), t.nextState.end());
            const std::size_t bestNext = Argmax(net.Forward(nextState));
            target += kGamma * targetNet.Forward(nextState)[bestNext];
        }

        const float q     = net.Forward({t.state.begin(), t.state.end()})[t.action];
        const float error = std::clamp(q - target, -dq::kHuberClip, dq::kHuberClip);

        std::vector<float> outputGrad(kNumActions, 0.0f);
        outputGrad[t.action] = error;
        net.Backward(outputGrad);
    }

    net.AdamStep(learningRate, dq::kBatchSize);
}

DQAgent::DQAgent()
    : initRng_(kStreamInit)
    , net_(dq::kLayerSizes, initRng_)
    , target_(net_)
    , sampleRng_(kStreamReplay)
    , buffer_(dq::kReplayCapacity, sampleRng_)
    , wins_(dq::kTerminalCapacity, sampleRng_)
    , crashes_(dq::kTerminalCapacity, sampleRng_)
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

    buffer_.Push(transition);
    if (next.status == Status::Won) { wins_.Push(transition); }
    if (next.status == Status::Lost) { crashes_.Push(transition); }

    if (buffer_.Size() < dq::kWarmupSize) { return; }

    steps_++;
    if (steps_ % dq::kTrainEvery == 0) { TrainBatch(net_, target_, sampleRng_, buffer_, wins_, crashes_, learningRate); }
    if (steps_ % dq::kTargetSyncEvery == 0) { target_ = net_; }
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
