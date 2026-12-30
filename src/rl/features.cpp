#include <cmath>

#include "features.hpp"
#include "shared/math.hpp"

Features Normalize(const Lander& l)
{
    const float h = kGroundHeight - l.y;

    const float landRange  = 1000;
    const float landTime   = (-l.vy + std::sqrt(l.vy * l.vy + 2 * kGravity * h)) / kGravity;
    const float landOffset = l.x + l.vx * landTime - kPadCenter;

    return {
        Warp(landOffset, -landRange,  landRange,     SignedSqrt),
        Warp(h,                   0,  kGroundHeight, Sqrt),
        Warp(l.vx,       -kMaxSpeed,  kMaxSpeed,     SignedSqrt),
        Warp(l.vy,       -kMaxSpeed,  kMaxSpeed,     SignedSqrt),
        Warp(l.theta,    -kMaxAngle,  kMaxAngle,     SignedSqrt),
    };
}

Features NormalizeSigned(const Lander& l)
{
    Features features = Normalize(l);
    for (float& value : features) { value = 2.0f * value - 1.0f; }
    return features;
}
