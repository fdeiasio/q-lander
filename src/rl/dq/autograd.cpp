#include "autograd.hpp"
#include <cstddef>
#include <vector>

static bool gradEnabled = true;
NoGrad::NoGrad() : previous_(gradEnabled) { gradEnabled = false; }
NoGrad::~NoGrad() { gradEnabled = previous_; }

static void Visit(Node* node, std::vector<Node*>& topo) {
    if (node->visited || !node->backward) { return; }

    node->visited = true;
    
    for (auto& p : node->parents) { Visit(p.get(), topo); }
    topo.push_back(node);
}

void Var::Backward() const {
    std::vector<Node*> topo;
    Visit(node.get(), topo);
    
    node->grad = 1.0f;
    for (std::size_t i = topo.size(); i-- > 0; ) {
        topo[i]->backward(); 
        topo[i]->visited = false;
    }
}

Var Add(Var a, Var b) {
    Var out(a.Value() + b.Value());
    if (gradEnabled) {
        out.node->parents = { a.node, b.node };
        out.node->backward = [a, b, o = out.node.get()] {
            a.Grad() += o->grad;
            b.Grad() += o->grad;
        };
    }
    return out;
}

Var Mul(Var a, Var b) {
    Var out(a.Value() * b.Value());
    if (gradEnabled) {
        out.node->parents = { a.node, b.node };
        out.node->backward = [a, b, o = out.node.get()] {
            a.Grad() += o->grad * b.Value();
            b.Grad() += o->grad * a.Value();
        };
    }
    return out;
}

#include "iostream"

int main() {
    Var x(3.0f);
    Var y(4.0f);
    Var z(5.0f);

    Var w = Add(Mul(x, y), z);

    std::cout << w.Value() << "\n";

    w.Backward();

    std::cout << x.Grad() << "\n";
    std::cout << y.Grad() << "\n";
    std::cout << z.Grad() << "\n";
    std::cout << w.Grad() << "\n";
}

