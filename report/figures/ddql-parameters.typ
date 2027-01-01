#table(
  columns: 2,
  align: (left, left),
  stroke: none,
  table.hline(stroke: 0.5pt),
  [*Parameter*], [*Value*],
  table.hline(stroke: 0.5pt),
  [Discount factor $gamma$], [0.97],
  [Learning rate $alpha$], [from 0.0005 to 0.00005, linear],
  [Exploration $epsilon$], [from 1 to 0.001, exponential, in 40,000 episodes],
  [Replay warm-up], [5,000 decisions],
  [Weights update], [every 4 post-warmup decisions],
  table.hline(stroke: 0.5pt),
)
