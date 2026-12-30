#include <cmath>

#include "reward.hpp"
#include "actions.hpp"
#include "game/config.hpp"

namespace {

constexpr float kRewardWin   =  10;
constexpr float kRewardCrash = -10;
constexpr float kRewardStep  = -0.03f;  // at -0.01 dq could get stuck hovering until the fuel ran out
constexpr float kShapeDist   =  1;
constexpr float kShapeVel    =  0.5f;
constexpr float kShapeAngle  =  0.2f;

// Zero only at the ideal landing: at the pad center, still and upright
float Potential(const Lander& l)
{
    const float dx   = l.x - kPadCenter;
    const float d    = std::hypot(dx, l.y - kGroundHeight) / kWorldWidth;
    const float v    = std::hypot(l.vx, l.vy) / kMaxSpeed;
    const float a    = std::fabs(l.theta) / kMaxAngle;
    return -(kShapeDist * d + kShapeVel * v + kShapeAngle * a);
}

}  // namespace

float Reward(const Lander& prev, const Lander& next, float gammaSkip)
{
    float r = kRewardStep * kFrameSkip + gammaSkip * Potential(next) - Potential(prev);
    if (next.status == Status::Won) { r += kRewardWin; }
    else if (next.status == Status::Lost) { r += kRewardCrash; }
    return r;
}
