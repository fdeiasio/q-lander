= Conclusion

Both algorithms solve the game. To compare them, the training has been repeated
with 9 different seeds, and the agent with the best validation result of each
run has been tested on 20,000 new episodes:

#figure(
  table(
    columns: 3,
    align: (left, right, right),
    stroke: none,
    table.hline(stroke: 0.5pt),
    [], [*Q-Learning*], [*Double Deep Q-Learning*],
    table.hline(stroke: 0.5pt),
    [Average success rate], [99.9%], [99.8%],
    [Worst success rate], [99.8%], [99.2%],
    [Weights], [5,668,704], [4,934],
    [Training decisions], [62 million], [4 million],
    [Training time], [15 s], [50 s],
    table.hline(stroke: 0.5pt),
  ),
  caption: [Comparison between the two algorithms.],
)

Q-Learning is simpler, more stable and faster to train, because each update
only changes the weights of the active tiles. Double Deep Q-Learning learns from
15 times fewer decisions and needs 1,100 times fewer weights, but each update is
more expensive and the results depend more on the seed.

For this game Q-Learning is the better choice, since the state has only 5
dimensions. The number of its weights, however, grows exponentially with the
dimensions, so with a larger state only the neural network would be practical.
