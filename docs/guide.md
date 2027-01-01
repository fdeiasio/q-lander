# Guide

How the code is organised and how to work with it. The theory (environment, tile coding, Double DQN) is in the [report](../report/main.pdf).

- [experiments.md](experiments.md): what was tried, and why each setting has its value
- [performance.md](performance.md): build flags, speedups, the NaN bug

## Commands

| Command | What it does |
|---|---|
| `make` | builds everything in `bin/` |
| `make game` | play: arrows rotate, space thrusts and restarts |
| `make train [q\|dq]` | trains an agent, saves the best network in `weights/` |
| `make eval [q\|dq]` | success rate of the saved network on 20,000 test starts |
| `make watch [q\|dq]` | shows the saved network playing, space restarts |
| `make perf [q\|dq]` | trains under `perf record` |
| `make clean` | deletes `bin/`, `build/` and `perf/` |

The default agent is `q`. `make` does not notice changes to the `Makefile` itself: run `make clean` after changing a flag.

## Code

| Folder | Content |
|---|---|
| `app/` | one `main` per program, plus `evaluate.hpp` (success rate) |
| `src/shared/` | math helpers, random numbers |
| `src/game/` | physics and rules; every constant is in `config.hpp` |
| `src/render/` | window and drawing (raylib) |
| `src/rl/` | shared by both agents: actions, features, reward, schedules |
| `src/rl/q/` | tile coder, Q-learning agent |
| `src/rl/dq/` | autograd, Adam, network, replay memory, Double DQN agent |

Dependencies go one way: `shared` ← `game` ← `rl`, `render` ← `app`. The game knows nothing about learning or drawing.

Both agents have the same interface, so the programs in `app/` are templates:

```cpp
agent.ChooseAction(lander, epsilon);               // training
agent.GreedyAction(lander);                        // validation, eval, watch
agent.Update(state, action, Reward, next, alpha);  // one learning step
agent.Save(); agent.Load();
```

Each agent also defines its training length and schedules (`kMaxEpisodes`, `kReportEvery`, `kAlpha`, `kEpsilon`).

## Environment details

- **Start:** x in [200, 1720], y in [100, 400], still, upright, 800 units of fuel.
- **Win:** touch the pad (x between 1140 and 1285) with speed below 100 and tilt below 15°.
- **Loss:** any other touchdown, or leaving the screen. Without fuel the engine stops, so the lander falls.
- **Decisions:** one every 6 frames (`kFrameSkip`), about 65 per landing. `kGamma` and the step cost are per decision, so they must be retuned if `kFrameSkip` changes.
- **Features:** scaled to [0, 1] for q and [-1, 1] for dq, with a square root that gives more detail near the ideal landing.

| Feature | Range |
|---|---|
| landing offset from the pad centre, with the engine off | ±1000 |
| height | 0 to 918 |
| horizontal and vertical speed | ±400 |
| tilt | ±45° |

- **Reward**, for each decision:

```
r = γ·Φ(next) − Φ(prev) − 0.18      +10 if won, −10 if lost
Φ = −(distance / 1920 + 0.5·speed / 400 + 0.2·|tilt| / 45)
```

## Training

Every `kReportEvery` episodes, `app/train.cpp`:

1. tests the agent without exploration on 2,000 validation starts, always the same ones;
2. saves the network if the result is at least as good as the best so far;
3. prints a CSV row.

| Column | Meaning |
|---|---|
| `episode`, `decisions` | totals so far |
| `seconds` | training time, without validation |
| `epsilon` | exploration rate |
| `train_success` | wins since the last row, with exploration |
| `validation_success` | wins on the validation starts |

The saved network is the best one, not the last one. This matters for dq, whose score changes a lot between rows.

Training, validation and test use separate random streams, so `make eval` uses starts that never influenced training. The same seed gives the same run only with the same compiler, flags and CPU, because `-ffast-math` changes the rounding. The seed is `kMasterSeed` in `rng.hpp`.

## Weights files

- `q.bin` (22 MB): the raw table.
- `dq.bin` (20 KB): each group of parameters, preceded by its size. `Load` refuses a file whose sizes don't match.
