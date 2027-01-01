#include <cstdio>
#include <cstring>

#include "raylib.h"
#include "render/rendering.hpp"
#include "rl/dq/dqagent.hpp"
#include "rl/q/qagent.hpp"

template <class AgentT>
int Watch()
{
    AgentT agent;
    if (!agent.Load()) {
        std::fprintf(stderr, "cannot load %s (run make train first)\n", AgentT::kWeightsPath);
        return 1;
    }

    const Renderer gameWindow;

    Rng landerRng{kStreamTest};
    Lander lander = RandomLander(landerRng);

    GameInput input;
    int frame = 0;
    while (!gameWindow.ShouldClose()) {
        if (frame++ % kFrameSkip == 0) { input = kActions[agent.GreedyAction(lander)]; }

        if (lander.IsFinished() && IsKeyPressed(KEY_SPACE)) [[unlikely]] {
            lander = RandomLander(landerRng);
            input = {};
        }

        lander.Update(input);
        gameWindow.Draw(lander);
    }
    return 0;
}

int main(int argc, char** argv)
{
    const char* name = argc > 1 ? argv[1] : "q";
    if (std::strcmp(name, "q")  == 0) { return Watch<QAgent>(); }
    if (std::strcmp(name, "dq") == 0) { return Watch<DQAgent>(); }
    std::fprintf(stderr, "unknown agent '%s' (use q or dq)\n", name);
    return 1;
}
