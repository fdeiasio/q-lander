#pragma once

#include <functional>
#include <memory>
#include <vector>

class NoGrad {
public:
    NoGrad();
    ~NoGrad();
private:
    bool previous_;
};

struct Node {
    float value;
    float grad = 0.0f;
    std::vector<std::shared_ptr<Node>> parents;
    std::function<void()> backward;
    bool visited = false;
};

struct Var {
    std::shared_ptr<Node> node = std::make_shared<Node>();

    explicit Var(float value) { node->value = value; }

    float& Value() const { return node->value; }
    float& Grad()  const { return node->grad;  }

    void Backward() const;
};

Var Add(Var a, Var b);
Var Mul(Var a, Var b);
