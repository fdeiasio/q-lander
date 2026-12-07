#set page(paper: "a4", margin: 2.5cm, numbering: "1")
#set text(font: "New Computer Modern", size: 11pt)
#set par(justify: true, spacing: 1em)
#set heading(numbering: "1.")

#align(center + horizon)[
  #text(size: 20pt, weight: "bold")[Reinforcement Learning on Lunar Lander] \

  #v(2em)
  Francesco De Iasio

  #v(2em)
  #block(width: 92%)[
    *Abstract.* The aim of this project is to train a reinforcement learning agent to play a variant of the Lunar Lander game. In order to do this, two different algorithms have been used: standard tabular Q-Learning and Double Deep Q-Learning. After discussing the implementation details of each, the focus will shift on the performance difference between the two.
  ]

  #v(5em)
  #block(width: 92%)[
    #image("screen.png")
  ]
]

#pagebreak()

#outline(title: "Contents")

#pagebreak()

= Introduction



= Environment

= Q-learning with tile coding

= Double Deep Q-learning

= Results

= Conclusion
