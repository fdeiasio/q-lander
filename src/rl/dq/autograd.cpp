#include "autograd.hpp"
#include <algorithm>
#include <cassert>
#include <vector>
#include <cmath>

static bool gradEnabled = true;
NoGrad::NoGrad() : previous_(gradEnabled) { gradEnabled = false; }
NoGrad::~NoGrad() { gradEnabled = previous_; }

static void Visit(Node* node, std::vector<Node*>& topo) {
    // allocate grad only when absolutely needed
    if (node->grad.empty()) { node->grad.assign(node->value.size(), 0.0f); }

    // skip visited nodes
    if (node->visited || !node->backward) { return; }
    node->visited = true;

    // sort the graph topologically
    for (auto& p : node->parents) { Visit(p.get(), topo); }
    topo.push_back(node);
}

void Var::Backward() const {
    std::vector<Node*> topo;
    Visit(node.get(), topo);
    
    node->grad.assign(node->grad.size(), 1.0f);
    for (std::size_t i = topo.size(); i-- > 0; ) {
        topo[i]->backward(); 
        topo[i]->visited = false;
    }
}

Var Add(Var a, Var b) {
    assert(a.Value().size() == b.Value().size());

    std::vector<float> result(a.Value().size(), 0.0f);
    for (std::size_t i = 0; i < result.size(); i++)
        result[i] = a.Value()[i] + b.Value()[i];
    
    Var out(std::move(result));
    if (gradEnabled) {
        out.node->parents = { a.node, b.node };
        out.node->backward = [a, b, o = out.node.get()] {
            for (std::size_t i = 0; i < o->grad.size(); i++) {
                a.Grad()[i] += o->grad[i];
                b.Grad()[i] += o->grad[i];
            }
        };
    }
    
    return out;
}

Var MatMul(Var W, Var x) {
    const size_t cols = x.Value().size();
    const size_t rows = W.Value().size() / cols;

    assert(rows * cols == W.Value().size());

    std::vector<float> result(rows, 0.0f);
    for (std::size_t r = 0; r < rows; r++) {
        float sum = 0;
        for (std::size_t c = 0; c < cols; c++)
            sum += W.Value()[r * cols + c] * x.Value()[c];
        result[r] = sum;
    }
    
    Var out(std::move(result));
    if (gradEnabled) {
        out.node->parents = { W.node, x.node };
        out.node->backward = [W, x, rows, cols, o = out.node.get()] {
            for (std::size_t r = 0; r < rows; r++) {
                const float g = o->grad[r];
                if (g == 0.0f) continue;
                
                for (std::size_t c = 0; c < cols; c++) {
                    W.Grad()[r * cols + c] += g * x.Value()[c];
                    x.Grad()[c] += g * W.Value()[r * cols + c];
                }
            }
        };
    }
    
    return out;
}

Var Linear(Var W, Var x, Var b) {
    const std::size_t rows = b.Value().size();
    const std::size_t cols = x.Value().size();
    assert(rows * cols == W.Value().size());

    const float* w  = W.Value().data();
    const float* in = x.Value().data();

    std::vector<float> result = b.Value();    // start from the biases

    std::size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const float* w0 = &w[r * cols];
        const float* w1 = w0 + cols;
        const float* w2 = w1 + cols;
        const float* w3 = w2 + cols;

        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (std::size_t c = 0; c < cols; c++) {
            s0 += w0[c] * in[c];
            s1 += w1[c] * in[c];
            s2 += w2[c] * in[c];
            s3 += w3[c] * in[c];
        }
        result[r]     += s0;
        result[r + 1] += s1;
        result[r + 2] += s2;
        result[r + 3] += s3;
    }

    // rows left over
    for (; r < rows; r++) {
        float sum = 0;
        for (std::size_t c = 0; c < cols; c++)  
            sum += w[r * cols + c] * in[c];
        result[r] += sum;
    }

    Var out(std::move(result));
    if (gradEnabled) {
        out.node->parents = { W.node, x.node, b.node };
        out.node->backward = [W, x, b, rows, cols, o = out.node.get()] {
            for (std::size_t r = 0; r < rows; r++) {
                const float g = o->grad[r];
                if (g == 0.0f) { continue; }

                b.Grad()[r] += g;
                for (std::size_t c = 0; c < cols; c++) {
                    W.Grad()[r * cols + c] += g * x.Value()[c];
                    x.Grad()[c]            += g * W.Value()[r * cols + c];
                }
            }
        };
    }

    return out;
}

Var Gather(Var a, size_t i) {
    assert(i < a.Value().size());
    
    Var out({a.Value()[i]});
    if (gradEnabled) {
        out.node->parents = { a.node };
        out.node->backward = [a, i, o = out.node.get()] {
            a.Grad()[i] += o->grad[0];
        };
    }

    return out;
}

Var Relu(Var a) {    
    std::vector<float> result(a.Value().size());
    for (std::size_t i = 0; i < result.size(); i++) 
        result[i] = std::max(a.Value()[i], 0.0f);

    Var out(std::move(result));
    if (gradEnabled) {
        out.node->parents = { a.node };
        out.node->backward = [a, o = out.node.get()] {
            for (std::size_t i = 0; i < o->grad.size(); i++) 
                a.Grad()[i] += a.Value()[i] > 0.0f ? o->grad[i] : 0;
        };
    }

    return out;
}   

Var HuberLoss(Var q, float target) {
    assert(q.Value().size() == 1);

    const float error = q.Value()[0] - target;
    const float size  = std::fabs(error);
    const float loss  = size <= 1.0f ? 0.5f * error * error : size - 0.5f;

    Var out({ loss });
    if (gradEnabled) {
        out.node->parents = { q.node };
        out.node->backward = [q, error, o = out.node.get()] {
            q.Grad()[0] += o->grad[0] * std::clamp(error, -1.0f, 1.0f);
        };
    }

    return out;
}
