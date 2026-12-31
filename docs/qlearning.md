# q: tile-coding Q-learning

Code: `src/rl/q/`. Parameters: `qagent.hpp`, and `tilecoder.hpp` for the tile coding. The shared environment (features, reward, frame skip) is described in [guide.md](guide.md).

## How it works

**Tile coding** (`tilecoder.cpp`). The five features in [0, 1] are covered by `kTilings = 16` grids of `kTilesPerDim = 8` cells per dimension (9 with the offset edge). Each grid is shifted by a different fraction of a cell; the shift of tiling `t` in dimension `d` is `(t · kShiftMul[d]) mod kTilings / kTilings`, with odd multipliers `{1, 3, 5, 7, 9}` so the tilings don't line up. A state activates exactly one tile per tiling, so 16 active tiles out of 16 × 9⁵ ≈ 945k.

**Q-values** (`qagent.cpp`). One weight per (action, tile). `Q(s, a)` is the sum of the 16 active weights for action `a`. The weights file is 6 × 945k floats ≈ 22 MB.

**Update** (one per decision):

```
δ = r + γ · max_a' Q(s', a') − Q(s, a)             (no max term if the episode ended)
w[a][tile] += α / kTilings · δ                     for each active tile of s
```

**Action choice.** Epsilon-greedy. Ties between equal Q-values are broken at random with the agent's own stream; at the start every weight is 0, so this matters.

**Tile cache.** The `next` state of one step is the `state` of the following one, so `TilesOf` keeps a one-entry cache (compared with `memcmp`). Each state is encoded once instead of three times. In `Update` the tiles of `state` are copied before `TilesOf(next)` overwrites the cache.

## Parameters

| Parameter | Value | Note |
|---|---|---|
| `kTilings` | 16 | more tilings help most (see report.md) |
| `kTilesPerDim` | 8 | 6 is too coarse, 10 is no better |
| `kGamma` | 0.97 per decision, shared with dq (`reward.hpp`) | best of 0.94 to 0.988; 0.98 drops to 76–98% and 0.988 collapses (about 1%) |
| α | 0.5 → 0.001, linear over 1M episodes | |
| ε | 1.0 → 0.001, exponential over 200k episodes | reaches 99% validation after about 105k episodes, against 152k with 600k; below 200k it learns more slowly |
| `kMaxEpisodes` | 1,000,000 | |
| `kReportEvery` | 10,000 | |

## Results

Seed 42, 20,000 test starts. Step costs here are per frame; the code uses −0.18 per decision (−0.03 · 6):

| Version | Test success |
|---|---|
| step cost −0.01, old potential | 99.82% |
| new potential (0 on every winning landing) | 99.83% (seeds 1, 2: 99.96%, 99.93%) |
| new potential + step cost −0.03 | 99.70% (seeds 1, 2: 99.53%, 99.49%) |
| **current**: same, with γ 0.97 per decision instead of 0.941 | **99.92%** (11 other seeds: 99.81–99.99%) |
| fuel as a 6th feature (not adopted) | 99.54–99.71%, 204 MB of weights, about 4× slower |
| fuel cost per thrust frame (not adopted) | 98.98% |

The step cost of −0.03 is there for dq; with the old γ, q paid about 0.3 points for it on these three seeds.

Training takes about 25 s for 1M episodes (it took about 48 s before the speed work in [performance.md](performance.md)).
