#import "@preview/lilaq:0.6.0" as lq

#let rows = csv("../data/q.csv", row-type: dictionary)
#let episodes = rows.map(r => int(r.episode))
#let percent(column) = rows.map(r => 100 * float(r.at(column)))
// 0 has no logarithm: draw it at 0.05%, i.e. 1 failure in 2000 validation episodes
#let failures(column) = percent(column).map(p => calc.max(0.05, 100 - p))

#let line(values, label, ..style) = lq.plot(
  episodes, values, label: label, mark: none, ..style,
)

#let curves(..style) = lq.diagram(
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

  line(failures("validation_success"), [Validation], stroke: 1.5pt + rgb("#257de0")),
  line(failures("train_success"), [Training], stroke: 1.5pt + rgb("#f47230")),
  line(percent("epsilon"), [$epsilon$ (%)], stroke: (paint: luma(110), thickness: 1.2pt, dash: "dashed")),
)

#set text(size: 9pt)
#show: lq.set-grid(stroke: 0.5pt + luma(225))

#grid(
  columns: 2,
  column-gutter: 0.6cm,
  curves(
    ylim: (0, 102),
    yaxis: (ticks: range(0, 101, step: 20), subticks: none, mirror: false),
    ylabel: [Failure rate (%)],
    legend: none,
  ),
  curves(
    yscale: "log",
    ylim: (0.04, 120),
    yaxis: (ticks: ((0.1, [0.1]), (1, [1]), (10, [10]), (100, [100])), subticks: none, mirror: false),
    ylabel: [Failure rate (%), log scale],
    legend: (position: left + bottom),
  ),
)
