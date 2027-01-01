= Double Deep Q-Learning

== Overview

Standard Q-Learning has two main problems: first of all, it cannot work with
continuous states and needs discretizing; moreover a lot of weights aren't
ever used (in our case, 61% of them are never updated). Deep Q-Learning
@mnih2013atari solves both by replacing the table with a neural network
$Q_theta (s, a)$, which takes the state as input and returns a value for each
action.

The network used here is fully connected, with 5 inputs, two hidden layers of
64 ReLU neurons and 6 linear outputs. It has 4,934 parameters, about 1,100
times fewer than the weights used by Tile Coding. The inputs are the same
features used for Q-Learning, rescaled to $[-1, 1]$.

== Learning

The network is trained to bring $Q_theta (s_t, a_t)$ closer to a target $y_t$.
Since consecutive states are similar and the target depends on the network
itself, training is unstable. Two techniques are used to reduce this problem:
- Replay memory @mnih2013atari: the last 300,000 transitions
  $(s_t, a_t, R_(t+1), s_(t+1))$ are stored, and the network is trained on
  random batches of 32;
- Target network @mnih2015human: the target is computed by a copy of the
  network, $Q_(theta^-)$, updated only once every 4,000 decisions.

Taking the maximum of $Q_(theta^-)$ as the target would overestimate the
values, because the maximum also selects the positive errors. Double Deep
Q-Learning @hasselt2016double chooses the action with one network and evaluates
it with the other:

#align(center)[$
  y_t = R_(t+1) + gamma * Q_(theta^-) (s_(t+1),
    op("argmax", limits: #true)_(a in A) Q_theta (s_(t+1), a))
$]

If $s_(t+1)$ is final, then $y_t = R_(t+1)$.

The loss is the Huber function @huber1964robust of the error
$delta = Q_theta (s_t, a_t) - y_t$:

#align(center)[$
  L(delta) = cases(
    1/2 delta^2       & "if" abs(delta) <= 1,
    abs(delta) - 1/2  & "otherwise",
  )
$]

Its derivative is always in $[-1, 1]$, so a single large error cannot change
the weights too much.

The weights are updated with Adam @kingma2015adam, which keeps a running mean
$m$ and a running variance $v$ of the gradient $g$ of each weight:

#align(center)[$
  m <- beta_1 m + (1 - beta_1) g, quad
  v <- beta_2 v + (1 - beta_2) g^2, quad
  theta <- theta - alpha * hat(m) / (sqrt(hat(v)) + epsilon_0)
$]

where $hat(m)$ and $hat(v)$ are corrected for their initial value of 0, and
$epsilon_0$ avoids divisions by 0.

At first, the weights became NaN after about 71,000 updates. When the gradient
of a weight is always 0, $v$ is multiplied by $beta_2 = 0.999$ at each update,
until it becomes too small to be represented normally (less than
$1.2 dot 10^(-38)$). With the `-ffast-math` option, the compiler replaces the
square root with an approximation that returns infinity for these numbers.
Adding `-fno-finite-math-only` (which is also required by llama.cpp
@llamacpp2024finite) solved the problem.

== Automatic Differentiation

The gradients are computed by a small engine written from scratch, based on
reverse-mode automatic differentiation @baydin2018autodiff. Each operation
(linear layer, ReLU, choice of the action, loss) creates a node that contains:
- its value;
- the gradient of the loss with respect to that value;
- the nodes it takes as input;
- a function that passes the gradient to those nodes.

The nodes form a graph, which is built while the network is being evaluated.
The graph is then visited from the loss to the weights, applying the chain rule
to each node $x$:

#align(center)[$
  (partial L) / (partial x) = sum_(z in "out"(x))
    (partial L) / (partial z) * (partial z) / (partial x)
$]

where $"out"(x)$ is the set of nodes that use $x$ as input. The graph is not
built when choosing an action or computing a target, since no gradient is
needed.

Each batch is evaluated with a single graph instead of 32, which reduced the
training time by about 30%.

== Training and Results

The agent has been trained for 60,000 episodes, which took about 50 seconds. It
takes one decision every 6 frames. The parameters are the following:

\

#figure(
  table(
    columns: 2,
    align: (left, left),
    stroke: none,
    table.hline(stroke: 0.5pt),
    [*Parameter*], [*Value*],
    table.hline(stroke: 0.5pt),
    [Discount factor $gamma$], [0.97],
    [Learning rate $alpha$], [from 0.0005 to 0.00005, linear],
    [Exploration $epsilon$], [from 1 to 0.001, exponential, in 40,000 episodes],
    [Start of training], [after 5,000 decisions],
    [Weights update], [every 4 decisions],
    table.hline(stroke: 0.5pt),
  ),
  caption: [Training parameters of Double Deep Q-Learning.],
)

\

#figure(
  include "../figures/ddql-curve.typ",
  caption: [Double Deep Q-Learning failure rate during training, with a linear (left) and a logarithmic (right) vertical axis.],
)

\

The success rate goes above 95% for the first time after 8,000
episodes, 10 times earlier than Q-Learning, but it is less stable: in the last
10,000 episodes it is 98.4% on average. Repeating the training with 9 different
seeds and keeping the best network of each run, the success rate is 99.8% on
average and 99.2% in the worst case.

\