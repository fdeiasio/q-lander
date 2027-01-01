#set document(title: "Reinforcement Learning on Lunar Lander")
#set page(paper: "a4", margin: 2.8cm)
#set text(font: "New Computer Modern", size: 11pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#show heading: set block(above: 1.6em, below: 1em)
#show title: set text(size: 21pt)

#align(center)[
  #v(1fr)
  #image("assets/logo.svg", width: 6.5cm)
  #v(1cm)
  #text(size: 24pt, smallcaps[Scuola Superiore Sant'Anna])

  #set text(size: 15pt)
  #smallcaps[Fundamentals of Neural Networks]

  #v(1.5cm)
  #line(length: 100%, stroke: 0.5pt)
  #v(0.5cm)
  #title()
  #v(0.5cm)
  #line(length: 100%, stroke: 0.5pt)
  #v(1.5cm)

  Francesco De Iasio

  #v(1.5cm)
  #smallcaps[Academic Year 2025/2026]
  #v(1fr)
]

#set page(numbering: "1")
#counter(page).update(1)

#heading(numbering: none, outlined: false)[Abstract]

The aim of this project is to train a reinforcement learning agent to play a
variant of the Lunar Lander game. To do this, two different algorithms have
been used: Q-Learning with tile coding and Double Deep Q-Learning. After
discussing the implementation details of each, the focus will shift to the
performance difference between the two.

\

#line(length: 100%, stroke: black.transparentize(80%))

#outline()
#pagebreak()

#include "chapters/01-introduction.typ"
#include "chapters/02-environment.typ"
#include "chapters/03-q-learning-with-tile-coding.typ"
#include "chapters/04-double-deep-q-learning.typ"
#include "chapters/05-conclusion.typ"

#pagebreak()
#counter(heading).update(0)
#[
  #set heading(numbering: "A.1", supplement: [Appendix])
  #include "chapters/appendix-rng.typ"
]

#pagebreak()
#bibliography("references.bib")
