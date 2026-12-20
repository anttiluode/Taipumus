# Second experiment: when to trust a habit. Predictions written before the first run (20 December 2026)

The first experiment tuned one controller per world. Here one controller must live in all of them. A life is 800 trials. At hidden moments
(about every 250 trials) the world changes to a new *home* (two new favourites), *uniform* or *rotate*. Nothing announces it.
Operations, noise and switch rate are unchanged. Tuning still sees only noisy success.

Controllers, all with the use trace except the latch:

- **latch**: no trace.
- **fixed**: one constant trust in the trace, the best compromise tuning can find.
- **adaptive**: trust changes during life. When the system moves to another operation, it notes how habitual that choice was, predicts whether it
  will work, and moves its trust by the prediction error over the first three outcomes.
- **scrambled**: same rule and parameters, but the note describes a different operation.
- **loosen**: trust is constant, but a run of failures makes the trace itself fade faster.
- **told**: a separate constant trust for each world, and it is told which world it is in. A ceiling, not a competitor.

1. Adaptive beats fixed in changing lives by at least 0.5 points of right choices, 95% interval above zero.
2. Scrambled does not beat fixed.
3. Adaptive closes at least half the distance from fixed to told.
4. In unchanged 400-trial lives, its trust ends up ordered home > uniform > rotate, positive in home, negative in rotate.
5. After 400 trials of home, moving to *rotate*: adaptive beats fixed over trials 100 to 400 after the move.
6. Openness has a price: in a pure home life, adaptive does worse than the controller tuned only for home in experiment 1.
7. Failed practice, retested with new settings: 50 imposed trials of an operation that never works, then two other operations, then everything
   fails. Fixed tries the failed habit first more often than the latch does, by at least 10 points. Adaptive does so less often than fixed.

Would count against the idea: 1 fails, or scrambled gains as much as adaptive. If loosen does as well as adaptive, trust is not needed and
forgetting is enough.
