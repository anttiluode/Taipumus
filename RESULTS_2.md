# Second experiment: when to trust a habit (20 December 2026)

Run `runs/20261220-164148_trust`, with [predictions committed first](PREDICTIONS_2.md). Five tuned controllers per arm, 1,000 new lives each,
first 100 trials not scored. Brackets are 95% intervals.

**The main prediction failed.** Learning to trust its habits during life helped reliably, but by 0.23 points where at least 0.5 was required.
The written rule was that this counts against the idea, and it does: in these worlds it is a small refinement, not an important ingredient.

| Controller, in lives whose world keeps changing | Right choices | Minus fixed trust |
|---|---:|---:|
| Latch, no trace | 71.2% | -0.46 [-0.62, -0.27] |
| Fixed trust | 71.7% | - |
| **Adaptive trust** | 71.9% | **+0.23 [0.12, 0.35]** |
| Scrambled trust learning | 71.7% | -0.04 [-0.10, 0.02] |
| Faster forgetting after failures | 71.7% | +0.02 [-0.04, 0.08] |
| Told which world it is in | 72.4% | +0.74 [0.58, 0.92] |

| | Prediction | Outcome |
|---|---|---|
| 1 | Adaptive beats fixed by 0.5 or more | **Failed**: +0.23. Above zero, but under half the bar |
| 2 | Scrambled does not beat fixed | **Held** |
| 3 | Closes at least half the distance to told | **Failed**: 31% |
| 4 | Trust ordered home > uniform > rotate, negative in rotate | **Partly**: 0.96 > 0.18 > 0.07, but not negative |
| 5 | Better than fixed at trials 100 to 400 after home turns to rotate | **Held**: +0.53 [0.29, 0.75] |
| 6 | Worse than a home specialist in home | **Held**: -0.79 [-1.05, -0.48] |
| 7 | Fixed falls for the failed habit; adaptive less so | **Held**: 19.5% latch, 60.3% fixed, 31.6% adaptive |

In the first 100 trials after home turns to rotate, adaptive is *worse* than fixed (-0.54 [-0.82, -0.22]): it arrives with the high trust home
taught it. Trust falls from 1.00 to 0.31 within about 100 trials and then to 0.04.

## Why is the gain small? (exploratory, added afterwards)

1. **There was little to win.** Even being told the world is worth only 0.74 points over a good fixed compromise. My 0.5 bar asked for two thirds of that.
2. **Evidence is thin.** Trust learns only when the system moves to another operation, from three outcomes that are each wrong 18% of the time.
3. **Time helps only partly.** In a world that stays put, trials 1200 to 1600: home +0.46 [-0.02, 1.08], uniform 0.00, rotate +0.70 [0.46, 0.96] over
   fixed. In rotate that is still less than half of what being told gives. So it is not only slow: the rule learns to stop trusting habits but never learns
   to actively avoid them.

A control for the starting point: the same controller with learning switched off ("frozen"). Adaptive beats it in changing lives by 0.25 [0.16, 0.35].
In the failed-habit test frozen falls for it 54.7% of the time and adaptive 31.8% in this repeat, so that effect comes mainly from learning and not from a
lower starting trust.

## What this does and does not say

- A system can notice, from noisy success alone, that its habits have stopped being good advice. It also recovers from a habit formed by failure.
- One number for trust covers every habit at once. Doubting one bad habit means doubting the good ones too.
- The rule, the traces and the worlds are designed; tuning sets their strengths. No language model is involved.

Checks: an independent plain-Python version made the same choice on all 10,800 trials compared (`check_trust.py`). A full rerun gave identical numbers.
