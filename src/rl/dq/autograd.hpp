#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>
#include <utility>

class NoGrad {
public:
    NoGrad();
    ~NoGrad();
private:
    bool previous_;
};

struct Node {
    std::vector<float> value;
    std::vector<float> grad;
    std::vector<std::shared_ptr<Node>> parents;
    std::function<void()> backward;
    bool visited = false;
};

struct Var {
    std::shared_ptr<Node> node = std::make_shared<Node>();

    explicit Var(std::vector<float> value) { node->value = std::move(value); }

    std::vector<float>& Value() const { return node->value; }
    std::vector<float>& Grad()  const { return node->grad;  }

    void Backward() const;
};

Var Add(Var a, Var b);
Var MatMul(Var W, Var x);
Var Linear(Var W, Var x, Var b);
Var Gather(Var a, std::vector<std::size_t> index);
Var Relu(Var a);
Var HuberLoss(Var q, std::vector<float> targets);
