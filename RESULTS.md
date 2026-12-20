# Results, 20 December 2026

Run `runs/20261220-163147`. Five independently tuned controllers per arm and world, each tested on 1,000 new lives of 400 trials; the first 100
trials of each life are not scored. Brackets are 95% intervals over controllers and lives. Controllers were tuned on observed noisy success only.

## Right choices

| World | Latch | Use trace | Success trace | Scrambled trace | Bayes, no structure | Bayes, knows the structure |
|---|---:|---:|---:|---:|---:|---:|
| home | 71.6% | **76.9%** | 77.2% | 71.7% | 71.9% | 80.5% |
| uniform | 71.0% | 70.6% | 70.9% | 70.7% | 71.4% | - |
| rotate | 70.9% | 71.5% | 71.6% | 70.7% | 71.5% | - |

The latch is already within 0.7 points of a Bayesian filter that knows the switch rate and noise but not the favourites. So in *home* the trace is not
fixing a badly tuned latch; it supplies information a structure-blind controller cannot have.

## The seven predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | Use trace beats latch in *home* by 1 point or more | **Held**: +5.37 [4.95, 5.73] |
| 2 | Not in *uniform* | **Held**: -0.38 [-0.61, -0.14], slightly worse |
| 3 | Weight positive in *home*, negative in *rotate* | **Held**: +2.05 to +3.59 and -1.39 to -1.86, all 5 controllers each |
| 4 | Scrambled trace does not help in *home* | **Held**: +0.09 [-0.15, 0.32] |
| 5 | Use trace gets at least half the success trace's gain | **Held**: 5.37 of 5.63 points |
| 6 | Savings grow with practice, shrink with gap | **Partly**: see below |
| 7 | Swapping the trace swaps the choice | **Held**: see below |

A controller with the wrong upbringing does worse than having no trace: trained in *home* and moved to *rotate*, 4.2 points below the latch there;
trained in *rotate* and moved to *home*, 6.7 below.

## Savings: the planned measure flattered the trace

Prediction 6 compared a practised operation with a new one. That gap has two parts: the old one gets easier **and the new one gets harder**.
Wrong trials in the 30 after a switch (the latch makes about 10 in every case):

| Practice, then 50 trials of other things | Returning to the practised one | Meeting a new one |
|---:|---:|---:|
| 10 trials | 9.5 | 11.5 |
| 50 | 5.5 | 12.5 |
| 100 | 3.9 | 13.5 |
| 200 | 2.8 | 14.9 |

| Gap after 100 trials of practice | Returning | Meeting a new one |
|---:|---:|---:|
| 25 | 3.1 | 12.1 |
| 100 | 5.5 | 15.2 |
| 200 | 9.8 | 17.4 |
| 400 | **15.1** | 19.0 |

After a gap of 400 the practised operation is *harder* to regain than for the latch, because the operations used meanwhile have become habits.
The planned measure still showed "savings" of 3.9 there. In ordinary *home* lives the same trade appears: 6.2 wrong trials in the 15 after a
switch to a favourite (latch 8.2), 9.8 after a switch to anything else (latch 8.7).

## Individuality

Same weights. Individual 1 lived with operations A and B, individual 2 with C and D. Then both did E, and everything began to fail in the same way.
Which did individual 1 try first?

| | A or B | C or D |
|---|---:|---:|
| Own history | 90.1% | 6.7% |
| **Trace swapped** with individual 2 | 1.1% | 98.4% |
| Active state swapped instead | 98.2% | 1.2% |
| Latch, own history | 41.0% | 40.2% |

The preference is carried by the trace, not by the weights or the current activity.

## Exploratory: practice that does not work

Not predicted in advance. The system was made to use one operation that always failed (apart from noise). Later, how often was it the first
alternative tried? Chance is about 20%.

| Imposed failing practice | Latch | Use trace | Success trace |
|---|---:|---:|---:|
| 25 trials | 19.0% | **86.9%** | 41.5% |
| 100 trials | 17.7% | **92.0%** | 81.7% |

So prediction 5 holds only while the system chooses for itself, because then use and success go together. Under imposed practice, a purely
activity-dependent trace forms a habit out of failure. The success trace resists only for a while: 18% of failures are reported as successes, and those add up.

## Limits

- Designed here: the trace, the additive competition, the six parameters, and worlds built so that a trace should help, not help, or hurt.
- A leaky count of past use is a simple learned prior. Nothing in this test requires a neural or layer 6b interpretation.
- The right operation always works before the noise. Real operations in a language model do not.
- Structure-aware Bayes still leads by 3.6 points in *home*.

Checks: a full rerun gave identical numbers. An independent plain-Python version made the same choice on all 4,800 trials compared. Worlds switch at 3.97 to 4.00% per trial.
