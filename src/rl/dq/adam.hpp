#pragma once

#include "autograd.hpp"

class Adam {
    public:
        explicit Adam(std::vector<Var> params);

        void ZeroGrad();
        void Step(float learningRate);

    private:
        struct Slot {
            Var                param;
            std::vector<float> mean;
            std::vector<float> var;
        };

        std::vector<Slot> slots_;
        int steps_ = 0;
};