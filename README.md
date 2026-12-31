# Reinforcement Learning on Lunar Lander

A Double DQN agent in C++17 with a from-scratch autograd engine and no machine learning libraries, next to a tabular Q-learning agent for comparison. Both learn to land in a small game drawn with raylib. The work has been inspired by [this](https://arxiv.org/pdf/1509.06461) paper by Google DeepMind.

## Results

| Agent | Test success | Parameters | Training |
|---|---|---|---|
| Double DQN | 99.17–100% (9 seeds) | 4,934 | 60k episodes, about 55 seconds |
| Q-learning with tile coding | 99.8–99.9% | 5.7 million | 1M episodes, about 20 seconds |

Success is measured on 20,000 starts never used in training. Times are for one core of a Ryzen 7 7735HS.

## Try it

Needs 64-bit Linux on an Intel or AMD PC, with `g++` and `make`. raylib is included.

    make               # build everything
    make game          # play it yourself: arrows rotate, space thrusts
    make train [q|dq]  # train an agent (default: q)
    make watch [q|dq]  # watch a trained agent play
    make eval  [q|dq]  # score a trained agent

Trained weights are not in the repository, so train an agent before watching or scoring it. Either one takes about a minute or less, and the best network is saved in `weights/`.

## The autograd engine

About 230 lines in [`autograd.cpp`](src/rl/dq/autograd.cpp). The graph is built while the operations run, as in PyTorch:

```cpp
Var w({ 0.5f, -1.0f, 2.0f, 0.3f });                 // 2 x 2 weights
Var b({ 0.0f, 0.1f });
Var x({ 1.0f, 2.0f });

Var q    = Relu(Linear(w, x, b));
Var loss = HuberLoss(Gather(q, { 1 }), { 1.0f });   // only the second output, target 1
loss.Backward();                                    // fills w.Grad(), b.Grad(), x.Grad()

{
    NoGrad guard;                                   // no graph is recorded in this scope
    Var prediction = Linear(w, x, b);
}
```

## Report

The details are in the [report](report/main.pdf): the environment, both algorithms, training and results. It is still being written: the Double DQN chapter, with autograd and performance, comes next.

Made for the Fundamentals of Neural Networks course (Prof. Buttazzo) at Sant'Anna School of Advanced Studies.

## License

The code is under the [MIT license](LICENSE). raylib has its own zlib license. The images and font in `assets/` and `report/assets/` are not covered by the MIT license.
