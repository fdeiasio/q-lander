# Reinforcement Learning on Lunar Lander

Tabular Q-Learning and Double Deep Q-Learning agents for a Lunar Lander game, in C++17 with raylib.

## Build

    make

Needs `g++` and the X11/GL dev libraries (raylib is vendored in `raylib/`).

## Run

    make game          # play manually
    make train [q|dq]  # train an agent (default: q)
    make eval  [q|dq]  # evaluate a trained agent
    make watch [q|dq]  # watch an agent play

Trained weights go in `weights/`. Details are in `docs/`, the report is in `report/`.
