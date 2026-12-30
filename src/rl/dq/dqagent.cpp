#include <algorithm>
#include <filesystem>

#include "dqagent.hpp"
#include "shared/math.hpp"

namespace {

const Transition& SampleTransition(Rng& rng, ReplayBuffer& buffer, ReplayBuffer& wins, ReplayBuffer& crashes)
{
    const float roll = rng.Uniform(0, 1);

    if (roll < dq::kWinFraction && wins.Size() >= dq::kTerminalMinSize)    { return wins.Sample(); }
    if (roll < dq::kCrashFraction && crashes.Size() >= dq::kTerminalMinSize) { return crashes.Sample(); }

    return buffer.Sample();
}

void TrainBatch(Mlp& net, Mlp& targetNet, Rng& rng, ReplayBuffer& buffer, ReplayBuffer& wins, ReplayBuffer& crashes, float learningRate)
{
    net.ZeroGrad();

    for (std::size_t i = 0; i < dq::kBatchSize; i++) {
        const Transition& t = SampleTransition(rng, buffer, wins, crashes);

        float target = t.reward;
        if (!t.done) {
            const std::size_t bestNext = math::Argmax(net.Forward(t.nextState));
            target += dq::kGammaSkip * targetNet.Forward(t.nextState)[bestNext];
        }

        const float q     = net.Forward(t.state)[t.action];
        const float error = std::clamp(q - target, -dq::kHuberClip, dq::kHuberClip);

        std::vector<float> outputGrad(kNumActions, 0.0f);
        outputGrad[t.action] = error;
        net.Backward(outputGrad);
    }

    net.AdamStep(learningRate, dq::kBatchSize);
}

}  // namespace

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
    return math::Argmax(net_.Forward(NormalizeSigned(state)));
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
        reward(state, next, dq::kGammaSkip),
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
