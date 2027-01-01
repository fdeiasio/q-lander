= Double Deep Q-Learning

== Overview

Standard tabular Q-Learning requires discrete states. Tile Coding supports
continuous states through linear function approximation, but its memory
requirements grow with the number of dimensions and the tiling resolution.
Deep Q-Learning @mnih2013atari instead replaces the table with a neural network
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
  $(s_t, a_t, R_(t+1), s_(t+1), d_t)$ are stored, where $d_t$ records whether
  the next environment state is terminal, and the network is trained on random
  batches of 32;
- Target network @mnih2015human: the target is computed by a copy of the
  network, $Q_(theta^-)$, synchronized every 4,000 post-warmup decisions.

Taking the maximum of $Q_(theta^-)$ as the target would overestimate the
values, because the maximum also selects the positive errors. Double Deep
Q-Learning @hasselt2016double chooses the action with one network and evaluates
it with the other:

#align(center)[$
  y_t = R_(t+1) + gamma * Q_(theta^-) (s_(t+1),
    op("argmax", limits: #true)_(a in A) Q_theta (s_(t+1), a))
$]

If $d_t$ is true, then $y_t = R_(t+1)$.

The loss is the Huber function @huber1964robust of the error
$delta = Q_theta (s_t, a_t) - y_t$:

#align(center)[$
  L(delta) = cases(
    1/2 delta^2       & "if" abs(delta) <= 1,
    abs(delta) - 1/2  & "otherwise",
  )
$]

Its derivative is always in $[-1, 1]$, so a single large error cannot change
the weights too much. The implementation sums the 32 elementwise losses; Adam
is resistant to this flat rescaling.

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
  include "../figures/ddql-parameters.typ",
  caption: [Training parameters of Double Deep Q-Learning.],
)

\

#figure(
  include "../figures/ddql-curve.typ",
  caption: [Double Deep Q-Learning failure rate during training, with a linear
    (left) and a logarithmic (right) vertical axis.],
)

\

Validation success first exceeds 95% at 8,000 episodes, compared with 80,000 for
Q-Learning, but is less stable: the last ten validation checkpoints average
94.22%. Across ten seeds, the selected checkpoints average 99.73% test success,
with 98.43% in the worst case.

\