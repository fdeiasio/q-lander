# Performance

Training takes about 15 seconds for q (1M episodes) and 50 for dq (60k episodes), on one core of a Ryzen 7 7735HS plugged in. In low-power mode it takes about 40% longer.

## Build flags

| Flag | Why |
|---|---|
| `-O3 -march=native` | vectorised loops (AVX2, FMA); the programs only run on similar CPUs |
| `-ffast-math` | lets the compiler reorder float sums, needed to vectorise them |
| `-fno-finite-math-only` | turns off the part of `-ffast-math` that breaks Adam, see below |
| `-g -fno-omit-frame-pointer` | readable profiles |

Compared with `-O2`, dq became about 2.9 times faster and q 1.3 times.

`-ffast-math` changes the rounding, so each set of flags gives a different training run. To check that an optimisation changes nothing, compare the printed rows before and after, with the same flags. Some optimisations also change the order of the sums: then only the success rate over several seeds can be compared.

## Speedups

| Change | Effect |
|---|---|
| **q** | 48 s → about 16 s in total |
| SplitMix64 instead of `mt19937` | about 18% of the time removed |
| last state's tiles kept in a cache | each state encoded once instead of 3 times |
| tiles in a `std::array` instead of a vector | almost no memory allocation |
| **dq** | |
| ReLU backward without a branch | 34.8 → 31.8 µs per decision |
| `Linear` instead of `Add(MatMul)`, 4 rows at a time | 31.9 → 24.9 µs per decision |
| one graph for the whole batch instead of 32 | about 30% less time, same results |

Autograd itself made dq 47% slower than the hand-written gradients (18.3 → 27.0 µs per decision), because each operation allocates a node. The last two changes more than made up for it. Rows were timed on different days, so compare only the two numbers inside a row.

## Not done

- **q weights layout:** the 6 values of a tile are 3.7 MB apart in memory. Storing them together would probably help a little, but it changes the file format.
- **Gradient of the input:** the first layer computes it, but nothing uses it.

## Profiling

```sh
make perf dq                                  # Ctrl-C after a minute is enough
perf annotate -i perf/dq/perf.data Linear     # cost of each instruction
perf stat ./bin/train q                       # instructions per cycle, cache misses
```

Before batching, `Linear` took 58% of dq's time and building the graph about 23%. There is no profile after batching yet.

## The NaN bug

**Symptom.** With `-ffast-math`, dq's weights became NaN after about 71,000 updates. Training then looked very fast, because every episode ended at once.

**Cause.**
1. A weight whose gradient is always 0 (for example, behind a ReLU that never activates) has its Adam variance multiplied by 0.999 at each update.
2. After about 71,000 updates the variance falls below 1.18e-38 and becomes a *denormal* number. The first NaN appeared at update 71,321, with a variance of 1.1751e-38.
3. `-ffast-math` lets the compiler replace `sqrt(x)` with `x * rsqrt(x)`, plus a check for `x == 0`.
4. The CPU's `rsqrt` treats a denormal as 0 and returns infinity, but the check does not catch it, because `x` is not exactly 0.
5. The infinity becomes NaN in the next operations, and spreads to the whole network.

**Fix.** `-fno-finite-math-only` stops the compiler from using that approximation here. It was not measurably slower. `adam.cpp` does not compile without it, and [llama.cpp has the same check](https://github.com/ggml-org/llama.cpp/pull/7726), for a different bug.

The Adam loop alone, tested with different builds:

| Build | Normal variance | 0 | Denormal |
|---|---|---|---|
| `-O2` | ok | ok | ok |
| `-O3 -march=native -ffast-math` | ok | ok | **NaN** |
| same, with `-fno-finite-math-only` | ok | ok | ok |
| same as the second, with `-ffast-math` also when linking | ok | ok | ok |
| same as the second, with `-mrecip=none` | ok | ok | **NaN** |

Linking with `-ffast-math` hides the bug, because it makes the CPU treat every denormal as 0.
