#include <cstdio>
#include <cstring>

#include "rl/dq/dqagent.hpp"
#include "rl/evaluate.hpp"
#include "rl/q/qagent.hpp"

constexpr int kTestEpisodes = 20000;

template <class AgentT>
int Eval()
{
    AgentT agent;
    if (!agent.Load()) {
        std::fprintf(stderr, "cannot load %s\n", AgentT::kWeightsPath);
        return 1;
    }

    const float rate = 100.0f * SuccessRate(agent, kStreamTest, kTestEpisodes);
    std::printf("test success %.2f%% on %d episodes\n", rate, kTestEpisodes);

    return 0;
}

int main(int argc, char** argv)
{
    const char* name = argc > 1 ? argv[1] : "q";
    if (std::strcmp(name, "q")  == 0) { return Eval<QAgent>(); }
    if (std::strcmp(name, "dq") == 0) { return Eval<DQAgent>(); }
    std::fprintf(stderr, "unknown agent '%s' (use q or dq)\n", name);
    return 1;
}
