= Random Number Generation <rng>

Random numbers are generated with SplitMix64 @steele2014splitmix. Its state is a
single 64-bit integer, which is increased by a constant at each call; the output
is obtained by mixing its bits with shifts, XORs and multiplications. It is fast
and passes the common statistical tests, but it is not suitable for
cryptography.

The 64-bit output $r$ is converted in three ways:
- Uniform real number in $[0, 1)$: the 24 highest bits of $r$ (the precision of
  a `float`) divided by $2^24$;
- Uniform integer in $[0, n)$: $r mod n$, whose bias is negligible because $n$
  is much smaller than $2^64$;
- Normal distribution: two uniform numbers $u_1 in (0, 1]$ and $u_2 in [0, 1)$
  are combined with the Box-Muller transform @box1958normal:

#align(center)[$
  z = mu + sigma * sqrt(-2 ln u_1) * cos(2 pi u_2)
$]

These conversions are written from scratch because the ones in the C++ standard
library can give different results with different compilers.

Each use of random numbers (starting states for training, validation and test,
exploration, initial weights, replay memory) has its own generator, whose
initial state is given by a common seed and the index of the use. This way,
changing one part of the program does not change the random numbers of the
others, and the agents are always validated on the same starting states.
