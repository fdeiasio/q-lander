#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "evaluate.hpp"
#include "rl/dq/dqagent.hpp"
#include "rl/q/qagent.hpp"

constexpr int kValidationEpisodes = 2000;

struct Stats
{
    long   decisions = 0;
    double seconds   = 0;
    int    wins      = 0;
};

template <class AgentT>
void TrainEpisode(AgentT& agent, Lander lander, int episode, Stats& stats)
{
    const auto  begin   = std::chrono::steady_clock::now();
    const float epsilon = AgentT::kEpsilon.Exponential(episode);
    const float alpha   = AgentT::kAlpha.Linear(episode);

    while (!lander.IsFinished()) {
        const Lander      start  = lander;
        const std::size_t action = agent.ChooseAction(lander, epsilon);

        lander.Update(kActions[action], kFrameSkip);
        agent.Update(start, action, Reward, lander, alpha);
        stats.decisions++;
    }

    stats.wins    += (lander.status == Status::Won);
    stats.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}

template <class AgentT>
void PrintRow(int episode, const Stats& stats, float validation)
{
    const float epsilon = AgentT::kEpsilon.Exponential(episode);
    const float success = static_cast<float>(stats.wins) / AgentT::kReportEvery;

    std::printf("%d,%ld,%.2f,%.4f,%.4f,%.4f\n", episode, stats.decisions, stats.seconds, epsilon, success, validation);
    std::fflush(stdout);  // so that a redirected file grows during training
}

template <class AgentT>
int Train()
{
    AgentT agent;
    Rng    starts{kStreamTrain};
    Stats  stats;
    float  best = -1;

    std::printf("episode,decisions,seconds,epsilon,train_success,validation_success\n");

    for (int episode = 1; episode <= AgentT::kMaxEpisodes; episode++) {
        TrainEpisode(agent, RandomLander(starts), episode, stats);
        if (episode % AgentT::kReportEvery != 0) { continue; }

        const float validation = SuccessRate(agent, kStreamValidation, kValidationEpisodes);
        if (validation >= best) {
            try {
                if (agent.Save()) {
                    best = validation;
                } else {
                    std::fprintf(stderr, "cannot save %s\n", AgentT::kWeightsPath);
                }
            } catch (const std::filesystem::filesystem_error& error) {
                std::fprintf(stderr, "cannot save %s: %s\n", AgentT::kWeightsPath, error.what());
            }
        }

        PrintRow<AgentT>(episode, stats, validation);
        stats.wins = 0;
    }

    return 0;
}

int main(int argc, char** argv)
{
    const char* name = argc > 1 ? argv[1] : "q";
    if (std::strcmp(name, "q")  == 0) { return Train<QAgent>(); }
    if (std::strcmp(name, "dq") == 0) { return Train<DQAgent>(); }
    std::fprintf(stderr, "unknown agent '%s' (use q or dq)\n", name);
    return 1;
}
