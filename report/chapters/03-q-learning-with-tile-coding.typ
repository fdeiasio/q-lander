= Q-Learning with Tile Coding

== Overview

Q-Learning is a reinforcement learning algorithm introduced in 1989 by
Christopher Watkins. @watkins1989learning It trains an agent to assign a value
to each action $a in A$ it can perform based on its current state $s in S$. The
name derives from the use of a function $ Q : S times A -> RR$ which holds the
expected cumulative discounted future reward for each action in each state. The
cumulative discounted reward is defined as the exponentially decaying sum of
the expected future rewards from that state onwards.

The learning algorithm is a simple weighted average of the old value and the
new information:

#align(center)[$
  Q (s_t, a_t) <-
    (1 - alpha) * Q(s_t, a_t)
    + alpha * (R_(t+1) + gamma * max_(a in A) Q(s_(t+1), a))
$]

where $alpha$ is the learning rate and $gamma$ is the discount factor.

During training, actions are chosen with an $epsilon$-greedy policy: random
actions are chosen with probability $epsilon$, otherwise we perform the one
that maximizes $Q(s_t, a)$. During inference the latter is always chosen.

== Tile Coding

Both the action space and state space in standard Q-Learning have to be
discrete. This is a problem in many applications (such as our case) where one
of the two is continuous. Various solutions could be implemented to solve this,
among them we have Self-Organizing Maps @kohonen1982som. However, in this case,
the proposed algorithm is Tile Coding @sutton2018rl[Section 9.5.4].

Tile Coding works in the following way: we first discretize the state space by
dividing each feature into $n$ parts, creating a grid; then, we overlap $k$ of
these grids on top of one another and we shift them by a tiny offset (different
for each dimension). This way, each state $s$ is identified by a series of
tiles that together identify its position more precisely than a single grid.

\

#figure(
  image("../assets/tile-coding.png", width: 100%),
  caption: [Tile Coding with four tilings on a two-dimensional state space,
    here with the same offset in each dimension. Taken from
    @sutton2018rl[Figure 9.9]],
)

\

The advantage of this approach is that we get the resolution of having $k * n$
tiles per dimension, but having only $(n + 1)^dim * k$ weights for each action
instead of $(n*k)^dim$, one per tile (in our case that is \~945,000 instead of
34 billion). The reason is that we can compute the action-value function as the
sum of all the weights for each tile that is active above our state:

#align(center)[$
  Q (s, a) = sum_(i=1)^k w_(s, a, i)
$]

where $w_(s, a, i)$ is the weight, for action $a$, of the tile of the $i$-th
grid that contains $s$.

The update rule for each one of these weights is the following:

#align(center)[$
  w_(s_t, a_t, i) <- w_(s_t, a_t, i)
    + alpha / k * (R_(t+1) + gamma * max_(a in A) Q(s_(t+1), a) - Q(s_t, a_t))
$]

for each $i = 1, ..., k$. The learning rate is divided by $k$ because the
correction is shared equally between the $k$ active tiles.

== Training and Results

The agent has been trained for 1 million episodes, which took about 15 seconds.
During training $epsilon$ decayed exponentially from 1 to 0.001 in the first 
200,000 episodes, then remained constant; a linear decay from 0.5 to 0.001 over
the whole run has been chosen instead for the learning rate.

The curves below describe an example of the training results.

\

#figure(
  include "../figures/q-learning-curve.typ",
  caption: [Q-Learning failure rate during training, with a linear (left) and a logarithmic (right) vertical axis.],
)

\

The blue line represents the failure rate during training, while the orange one is for 
the validation results, which have been acquired by testing the agent every 
10,000 episodes with unseen starting positions.

For the first 60,000 episodes the agent almost always fails, because it is 
still exploring and its Q-values are inaccurate. It improves suddenly around 
100,000 episodes and the failure rate stays below 1% for the rest of the run. 
On the last episodes, the success rate is around 99.90%.

\