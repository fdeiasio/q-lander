= Introduction

Lunar Lander games are a genre of video games inspired by the landing of the
Apollo Lunar Module. Generally speaking, the objective of these types of games
is to land a spacecraft controlled by the player on a safe surface. The first
iterations started appearing shortly after the Apollo missions, mainly as
turn-based games written in BASIC with a terminal-only interface. The first
graphical version was released in 1979 by Atari. @edwards2009lunar

\

#figure(
  image("../assets/atari.png", width: 80%),
  caption: "Screenshot of the 1979 version of the game",
)

\

Due to their simplicity, these types of games have been used in the literature
of reinforcement learning to benchmark and validate new algorithms. For
example, Google DeepMind in 2013 introduced the first deep reinforcement
learning algorithm and tested it on seven Atari games. @mnih2013atari In this
project, two different reinforcement learning algorithms, Q-Learning and Double
Deep Q-Learning, will be used to train an agent to play a version of the Lunar
Lander game.

\