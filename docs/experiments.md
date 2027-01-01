# Experiments

What was tried while tuning the two agents, and why each setting has its current value.

**How to read the numbers**
- Success is measured without exploration, on starts not used for training.
- The code changed between experiments, so compare numbers only inside the same table.
- Discounts and step costs are per decision (6 frames). Older runs used values per frame, converted here.

## Current results

9 seeds each, 20,000 test starts:

| Agent | Average | Worst |
|---|---|---|
| q | 99.91% | 99.84% |
| dq | 99.8% | 99.17% |

## Main lessons

1. **One seed proves nothing.** A broken setup can learn on one seed and a good one can fail on another. Use at least 9, better 16.
2. **Hovering was dq's real problem.** Every failed run ended with the agent hovering until the fuel ran out.
3. **The discount matters most.** Too low and dq hovers; too high and q collapses. 0.97 is the best value for both.
4. **Save the best network, not the last one.** dq never becomes fully stable.

## The hover trap (dq)

**Symptom.** The lander hovers until the tank is empty, then falls. Episodes last about 250 decisions instead of 70.

**Cause.** With γ = 0.94, the +10 for landing is worth about 1% when it is 70 decisions away. Early on almost every touchdown is a crash, so hovering looks better than going down. An agent that hovers never sees the landings that would correct it. It also cannot see its fuel, so it cannot predict the fall.

**Fix 1: a higher discount** (60k episodes)

| γ | Seeds that learn |
|---|---|
| 0.94 | 3 of 6 |
| 0.97 | 5 of 5 |
| 0.988 | 13 of 13 |
| 0.994 | 4 of 7 |
| 0.988 for learning, 0.94 for shaping | 4 of 8 |

The last row is why learning and shaping share the same `kGamma`.

**Fix 2: a higher step cost.** After later changes to the code, 3 of 16 seeds collapsed again. The last three rows each add one change to the new potential:

| Version | Seeds that hold | Hover collapses |
|---|---|---|
| step cost 0.06 | 13 of 16 | 3 |
| potential 0 for every winning landing (new potential) | 14 of 16 | 2 |
| new potential, fuel as an input | 15 of 16 | 0 |
| **new potential, step cost 0.18** | **16 of 16** | **0** |
| new potential, fuel cost for each thrust | 16 of 16 | 0 |

The step cost was chosen, although it cost q about 0.3 points at the time. Fuel as an input makes q's table 9 times larger, 4 times slower and slightly worse. The fuel cost lowered q to 98.98%.

The potential was later changed back to the simpler one now in `reward.cpp`, which is 0 only for the ideal landing. The next table was made after that.

**One discount for both agents**

| γ | dq: seeds that hold | dq: average (worst) | q: average (worst) |
|---|---|---|---|
| 0.96 | 6 of 8 | 87.4% (0.1%) | 99.74% (99.69%) |
| **0.97** | **16 of 16** | **99.92%** (99.63%) | **99.91%** (99.81%) |
| 0.975 | 7 of 8 | 99.91% (99.58%) | 99.79% (99.41%) |
| 0.988 | 16 of 16 | 99.94% (99.67%) | 0.8% (0.5%) |

## Other dq settings

Each part was removed in turn. The first test was made before the hover fix, when the complete version also failed on one of the 2 seeds; the second after raising γ to 0.988.

| Removed | Before the fix | After the fix | Decision |
|---|---|---|---|
| win and crash memories | never learns | 0 of 4 learn | essential |
| Huber loss | never learns | | essential |
| target network | never learns | | essential |
| learning rate decay | unstable | 4 of 5 | keep |
| large replay memory (10k instead of 300k) | no change | 3 of 5 | keep |
| Double DQN | no change | 3 of 4 | keep |
| warmup | no change | 14 of 16 | keep |

| Setting | Result |
|---|---|
| ε decay over 5k to 20k episodes | hovers on every seed tried |
| 40k episodes, ε decay over 30k | 9 of 9 seeds learn, 99.67–100% |
| **60k episodes, ε decay over 40k (current)** | 9 of 9 seeds learn, 99.17–100% |
| training every 8 decisions, target updated every 5,000 | 8 of 9 seeds learn |
| soft target updates, batch of 64, 1M replay memory, lower final learning rate (together) | no more stable |

The 40k version is shorter and did at least as well.

## q settings

These come from an earlier version of q, which used 8 tilings, α = 0.1 and a discount of 0.94. Average of 4 seeds unless noted.

| Change | Average | Worst | |
|---|---|---|---|
| none | 99.09% | 98.02% | |
| 4 tilings (1 seed) | 97.58% | | worse |
| 16 tilings | 99.44% | 99.07% | better |
| 16 tilings, α = 0.2 | 99.78% | 99.47% | better together |
| 32 tilings, α = 0.2 | 99.79% | 99.58% | same average, twice the memory |

Starting from 16 tilings and α = 0.2:

| Change | Average | |
|---|---|---|
| 6 tiles per dimension | 97.39% | too coarse |
| 10 tiles per dimension | 99.74% | no gain over 8 |
| a decision every 5, 7 or 8 frames | 99.71%, 99.56%, 99.29% | 6 is fine |
| win and crash rewards of ±20 | 99.06% | worse |
| 2M episodes | 98.60% | worse |
| a sixth feature (speed or impact speed) | 99.68%, 99.65% | no gain |

The best version of that study replaced height with the impact speed and used 32 tilings: 99.92% on average. The current one reaches the same result with half the tilings.

Set later:
- **α from 0.5 to 0.001:** works well with γ = 0.97, but there is no record of a comparison with 0.2.
- **ε decay over 200k episodes:** reaches 99% after about 105k episodes, against 152k with a decay over 600k. Shorter decays learn more slowly.
