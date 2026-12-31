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

template<class T>
class RingBuffer
{
public:
    RingBuffer(std::size_t capacity) : capacity_(capacity) { data_.reserve(capacity); }

    void Push(const T& item)
    {
        if (data_.size() < capacity_) { data_.push_back(item); }
        else { data_[next_] = item; }
        next_ = (next_ + 1) % capacity_;
    }

    const T& Peek(const std::size_t i) const { return data_[i]; }
    const T& Sample(Rng& rng) const { return Peek(rng.UniformInt(0, Size())); }
    std::size_t Size() const { return data_.size(); }

private:
    const std::size_t    capacity_;
    std::size_t          next_ = 0;
    std::vector<T>       data_;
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

        if (roll < kWinFraction   && wins_.Size()    >= kTerminalMinSize)
            return wins_.Sample(rng_); 
        if (roll < kCrashFraction && crashes_.Size() >= kTerminalMinSize) 
            return crashes_.Sample(rng_);
        else 
            return buffer_.Sample(rng_);
    }

private:
    static constexpr std::size_t kReplayCapacity   = 300000;
    static constexpr std::size_t kTerminalCapacity = 20000;
    static constexpr std::size_t kTerminalMinSize  = 50;
    static constexpr float       kWinFraction      = 0.125f;
    static constexpr float       kCrashFraction    = kWinFraction + 0.125f;

    Rng rng_{kStreamReplay};
    
    RingBuffer<Transition> buffer_{kReplayCapacity};
    RingBuffer<Transition> wins_{kTerminalCapacity};
    RingBuffer<Transition> crashes_{kTerminalCapacity};
};
