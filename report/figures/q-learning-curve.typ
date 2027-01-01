#import "@preview/lilaq:0.6.0" as lq

#let rows = csv("../data/q.csv", row-type: dictionary)
#let episodes = rows.map(r => int(r.episode))
#let percent(column) = rows.map(r => 100 * float(r.at(column)))
// On logarithmic axes only, replace exact zero with half the one-failure rate.
#let failures(column, zero) = percent(column).map(p => {
  let value = 100 - p
  if value == 0 { zero } else { value }
})

#let line(values, label, ..style) = lq.plot(
  episodes, values, label: label, mark: none, ..style,
)

#let curves(validation-zero, training-zero, ..style) = lq.diagram(
  width: 6cm,
  height: 5cm,
  xscale: "log",
  xlim: (10000, 1000000),
  xaxis: (
    ticks: ((10000, [10k]), (100000, [100k]), (1000000, [1M])),
    subticks: none,
    mirror: false,
  ),
  xlabel: [Training episodes],
  ..style,

  line(failures("validation_success", validation-zero), [Validation], stroke: 1.5pt + rgb("#257de0")),
  line(failures("train_success", training-zero), [Training], stroke: 1.5pt + rgb("#f47230")),
  line(percent("epsilon"), [$epsilon$ (%)], stroke: (paint: luma(110), thickness: 1.2pt, dash: "dashed")),
)

#set text(size: 9pt)
#show: lq.set-grid(stroke: 0.5pt + luma(225))

#grid(
  columns: 2,
  column-gutter: 0.6cm,
  curves(
    0, 0,
    ylim: (0, 102),
    yaxis: (ticks: range(0, 101, step: 20), subticks: none, mirror: false),
    ylabel: [Failure rate (%)],
    legend: none,
  ),
  curves(
    0.025, 0.005,
    yscale: "log",
    ylim: (0.004, 120),
    yaxis: (ticks: ((0.1, [0.1]), (1, [1]), (10, [10]), (100, [100])), subticks: none, mirror: false),
    ylabel: [Failure rate (%), log scale],
    legend: (position: left + bottom),
  ),
)
