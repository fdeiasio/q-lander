= Environment

== Game

The training environment has been made from scratch in C++. It features a
simple version of the game (that can be played standalone) complete with
sprites and physics. The game has been developed using raylib @raylib, a simple
C library for video game programming.

The game is won by landing on the pad while being upright and without too much
velocity. The game is lost by touching down outside the pad, touching down too
quickly or at an excessive angle, or leaving the screen. Running out of fuel
disables the engine, but does not end the episode.

\

#figure(
  image("../assets/screen.png", width: 80%),
  caption: "Screenshot of the game after a successful landing",
)

\

== Actions

The controls are really simple both for a real player and an agent. The
following controls are available:
- Thrust: to push the lander higher or slow down its fall;
- Rotate: left and right, to adjust the angle in order to orientate the
  thrusting force;
- Do nothing: let gravity accelerate the lander downwards.

The actions can be mixed and matched, so the action space $A$ contains 6
possible values (in theory $8 = 2^3$, however rotate left and right cancel
each other out, so they're the same as doing nothing).

== State

The state space $S in RR^5$ is completely characterized by the following 5
variables:
- $x$ : horizontal position, 0 is set to be on the landing pad center;
- $y$ : vertical position, 0 on the ground;
- $v_x$: horizontal velocity;
- $v_y$: vertical velocity;
- $theta$ : angle offset from upright.

The velocities and the angle are capped to a maximum value, while $x$ and $y$
are bounded by the screen, since leaving it ends the game. The remaining fuel
is not part of the state.

Before being given to the agent, the state is transformed in two ways. First,
$x$ is replaced by the predicted landing offset (the distance from the pad at
which the lander would touch the ground if it stopped thrusting), and $y$ by
the height above the ground. Then, all the variables are warped with a square
root, which gives a greater resolution to the states near the ideal landing,
where more control is needed.

The starting state has $x in [200, 1720]$ and $y in [100, 400]$, with zero
velocities, zero angle and 800 units of fuel. For a more detailed look into the
RNG see @rng.

== Reward

As for the reward feedback, the approach that has been taken is potential-based
@ng1999shaping. We define a function $Phi(s) : S -> RR$ that represents a
potential field whose maximum (usually zero) is represented by the ideal
winning position (in this case the lander perfectly upright, with 0 velocity
and positioned at the center of the landing pad). Then we define the potential
in the following way:

#align(center)[$
  Phi(s) = 
    - lambda_1 * sqrt(x^2 + y^2) 
    - lambda_2 * sqrt(v_x^2 + v_y^2)
    - lambda_3 * abs(theta)
$]

where $lambda_1$, $lambda_2$ and $lambda_3$ are positive weights. Terminal
states have zero potential.

Two corrections are then applied to the total reward function:
- A small penalty $c$ is applied on every decision to encourage shorter
  episodes;
- A term to reward victory (+10) and penalize every loss (-10).

The full reward function has the following form:

#align(center)[$
  R(s, s') = cases(
    gamma * Phi(s') - Phi(s) - c      & "in normal conditions",
    gamma * Phi(s') - Phi(s) - c + 10 & "if the lander wins",
    gamma * Phi(s') - Phi(s) - c - 10 & "if the lander loses",
    
  )
$]

\