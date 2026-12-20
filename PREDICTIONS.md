# Predictions, written before the first run (20 December 2026)

Six operations compete. One is right at a time; it switches without warning (4% per trial). The controller sees only what it chose
and a success bit that is wrong 18% of the time. Controllers are tuned only to raise that observed success, never shown the right operation.

Worlds: **home** (each life has two favourite operations that keep coming back), **uniform** (any other operation next),
**rotate** (next is one of the three operations used longest ago).

Controllers: **latch** (active state only), **use trace** (an operation becomes readier by being used, whether or not it worked),
**success trace** (only when it worked), **scrambled trace** (same parameters, but use of one operation readies a different one).
The sign and half-life of the trace are learned, so a world can teach "practised means ready" or "practised means stale".

1. In *home*, the use trace beats the latch by at least 1 percentage point of right choices, 95% interval above zero.
2. In *uniform*, it does not (difference under 0.5 points). If it does, the benefit is not about returning to old operations.
3. The learned trace weight is positive in *home* and negative in *rotate*.
4. The scrambled trace does not beat the latch in *home*.
5. The use trace gets at least half the benefit of the success trace. Layer 6b facilitation is described as activity-dependent, not reward-dependent.
6. Savings: after a full disengagement, a practised operation returns with fewer wrong trials than an unpractised one, more so with more
   practice, less so after a longer gap.
7. Two copies with identical weights and different lives try different operations on identical evidence, and swapping only the trace swaps the choice.

Would count against the whole idea: 1 fails, or 2 and 4 show the same gain as 1.
