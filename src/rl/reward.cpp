#include <cmath>

#include "reward.hpp"
#include "game/config.hpp"

constexpr float kRewardWin   =  10;
constexpr float kRewardCrash = -10;
constexpr float kRewardStep  = -0.18f;
constexpr float kShapeDist   =  1;
constexpr float kShapeVel    =  0.5f;
constexpr float kShapeAngle  =  0.2f;

static float Potential(const Lander& l)
{
    // For optimality, potential has to be 0 in all terminal states
    if (l.IsFinished()) { return 0.0f; }

    const float dx   = l.x - kPadCenter;
    const float d    = std::hypot(dx, l.y - kGroundHeight) / kWorldWidth;
    const float v    = std::hypot(l.vx, l.vy) / kMaxSpeed;
    const float a    = std::fabs(l.theta) / kMaxAngle;
    return -(kShapeDist * d + kShapeVel * v + kShapeAngle * a);
}

float Reward(const Lander& prev, const Lander& next)
{
    float r = kRewardStep + kGamma * Potential(next) - Potential(prev);
    
    if      (next.status == Status::Won)  { r += kRewardWin; }
    else if (next.status == Status::Lost) { r += kRewardCrash; }
    
    return r;
}
