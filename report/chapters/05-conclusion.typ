= Conclusion

Both algorithms solve the game. To compare them, the training has been repeated
with ten seeds (42--51), and the agent with the best validation result of each
run has been tested on 20,000 new episodes:

#figure(
  include "../figures/comparison.typ",
  caption: [Comparison between the two algorithms.],
)

Q-Learning is simpler, more stable and faster to train, because each update
only changes the weights of the active tiles. Double Deep Q-Learning learns from
15 times fewer decisions and needs 1,100 times fewer weights, but each update is
more expensive and the results depend more on the seed.

For this game Q-Learning is the better choice, since the state has only 5
dimensions. The number of its weights, however, grows exponentially with the
dimensions, so with a larger state only the neural network would be practical.
