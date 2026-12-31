#pragma once

#include <cstddef>
#include <vector>

#include "game/core.hpp"
#include "rl/features.hpp"
#include "shared/rng.hpp"

struct Transition
{
    Features    state;
    std::size_t action;
    float       reward;
    Features    nextState;
    bool        done;
};

class ReplayBuffer
{
public:
    ReplayBuffer(std::size_t capacity, Rng& rng) : capacity_(capacity), rng_(rng) { data_.reserve(capacity); }

    void Push(const Transition& transition)
    {
        if (data_.size() < capacity_) { data_.push_back(transition); }
        else { data_[next_] = transition; }
        next_ = (next_ + 1) % capacity_;
    }

    std::size_t Size() const { return data_.size(); }

    const Transition& Sample() { return data_[rng_.UniformInt(0, data_.size())]; }

private:
    std::size_t             capacity_;
    Rng&                    rng_;
    std::size_t             next_ = 0;
    std::vector<Transition> data_;
};

class ReplayMemory
{
public:
    void Push(const Transition& transition, Status status)
    {
        buffer_.Push(transition);
        if (status == Status::Won)  { wins_.Push(transition); }
        if (status == Status::Lost) { crashes_.Push(transition); }
    }

    std::size_t Size() const { return buffer_.Size(); }

    const Transition& Sample()
    {
        const float roll = rng_.Uniform(0, 1);

        if (roll < kWinFraction   && wins_.Size()    >= kTerminalMinSize) { return wins_.Sample(); }
        if (roll < kCrashFraction && crashes_.Size() >= kTerminalMinSize) { return crashes_.Sample(); }

        return buffer_.Sample();
    }

private:
    static constexpr std::size_t kReplayCapacity   = 300000;
    static constexpr std::size_t kTerminalCapacity = 20000;
    static constexpr std::size_t kTerminalMinSize  = 50;
    static constexpr float       kWinFraction      = 0.125f;
    static constexpr float       kCrashFraction    = kWinFraction + 0.125f;

    Rng          rng_{kStreamReplay};
    ReplayBuffer buffer_{kReplayCapacity, rng_};
    ReplayBuffer wins_{kTerminalCapacity, rng_};
    ReplayBuffer crashes_{kTerminalCapacity, rng_};
};
