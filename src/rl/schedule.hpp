#pragma once

#include <algorithm>
#include <cmath>

// Goes from start to end over the first episodes, then stays at end
struct Schedule
{
    float start;
    float end;
    int   episodes;

    float Linear(int episode) const { return start + (end - start) * Progress(episode); }
    float Exponential(int episode) const { return start * std::pow(end / start, Progress(episode)); }

private:
    float Progress(int episode) const { return std::min(1.0f, static_cast<float>(episode) / episodes); }
};
