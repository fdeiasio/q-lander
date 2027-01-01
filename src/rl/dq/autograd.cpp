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
    const size_t cols = x.Value().size();       assert(cols != 0);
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

static void LinearForward(const float* W, const float* x, const float* b,
    float* y, std::size_t rows, std::size_t cols) 
{   
    std::copy(b, b+rows, y);
    
    std::size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const float* w0 = &W[r * cols];
        const float* w1 = w0 + cols;
        const float* w2 = w1 + cols;
        const float* w3 = w2 + cols;

        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (std::size_t c = 0; c < cols; c++) {
            s0 += w0[c] * x[c];
            s1 += w1[c] * x[c];
            s2 += w2[c] * x[c];
            s3 += w3[c] * x[c];
        }
        
        y[r + 0] += s0;
        y[r + 1] += s1;
        y[r + 2] += s2;
        y[r + 3] += s3;
    }

    // rows left over
    for (; r < rows; r++) {
        float sum = 0;
        for (std::size_t c = 0; c < cols; c++)  
            sum += W[r * cols + c] * x[c];
        y[r] += sum;
    }
}

static void LinearBackward(const float* W, const float* x, const float* dy,
    float* dW, float* dx, float* db, std::size_t rows, std::size_t cols)
{
    for (std::size_t r = 0; r < rows; r++) {
        const float g = dy[r];
        if (g == 0.0f) { continue; }

        db[r] += g;
        for (std::size_t c = 0; c < cols; c++) {
            dW[r * cols + c] += g * x[c];
            dx[c]            += g * W[r * cols + c];
        }
    }
}

Var Linear(Var W, Var x, Var b) {
    const std::size_t rows    = b.Value().size();        assert(rows != 0);
    const std::size_t cols    = W.Value().size() / rows; assert(cols != 0);
    const std::size_t batches = x.Value().size() / cols;
    assert(rows * cols    == W.Value().size());
    assert(cols * batches == x.Value().size());

    std::vector<float> result(batches * rows); 

    for (std::size_t n = 0; n < batches; n++)
        LinearForward(
            W.Value().data(), &x.Value()[n * cols], b.Value().data(), 
            &result[n * rows], rows, cols);

    Var out(std::move(result));
    if (gradEnabled) {
        out.node->parents = { W.node, x.node, b.node };
        out.node->backward = [W, x, b, rows, cols, batches, o = out.node.get()] {
            for (std::size_t n = 0; n < batches; n++)
                LinearBackward(
                    W.Value().data(), &x.Value()[n * cols], &o->grad[n * rows],    
                    W.Grad().data(),  &x.Grad()[n * cols],  b.Grad().data(),      
                    rows, cols);
        };
    }

    return out;
}

Var Gather(Var a, std::vector<std::size_t> index) {
    const std::size_t size = index.size(); assert(size != 0);
    const std::size_t cols = a.Value().size() / index.size();

    for (auto& i : index) 
        assert(i < cols);

    std::vector<float> result(index.size());
    for (std::size_t i = 0; i < index.size(); i++) {
        result[i] = a.Value()[cols * i + index[i]];
    }
    
    Var out(std::move(result));
    if (gradEnabled) {
        out.node->parents = { a.node };
        out.node->backward = [a, index, cols, o = out.node.get()] {
            for (std::size_t i = 0; i < index.size(); i++)
                a.Grad()[cols * i + index[i]] += o->grad[i];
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

Var HuberLoss(Var q, std::vector<float> targets) {
    assert(q.Value().size() == targets.size());

    std::vector<float> loss(targets.size());
    std::vector<float> error(targets.size());
    
    for (std::size_t i = 0; i < error.size(); i++) {
        error[i] = q.Value()[i] - targets[i];
        const float size  = std::fabs(error[i]);
        loss[i]  = size <= 1.0f ? 0.5f * error[i] * error[i] : size - 0.5f;
    }

    Var out(std::move(loss));
    if (gradEnabled) {
        out.node->parents = { q.node };
        out.node->backward = [q, error, o = out.node.get()] {
            for (std::size_t i = 0; i < error.size(); i++)
                q.Grad()[i] += o->grad[i] * std::clamp(error[i], -1.0f, 1.0f);
        };
    }

    return out;
}
