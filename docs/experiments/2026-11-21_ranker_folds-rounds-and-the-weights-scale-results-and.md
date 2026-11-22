---
date: 2026-11-21
line: ranker
arm: folds-rounds-and-the-weights-scale-results-and
status: legacy
result: family folds read +.003 vs formula folds (no effect); mean-1 weights (lambda 1 vs ~1500) lift board +.051 [+.037,+.066] over fam@600 but obscurity-weighted +.019, e180 C2 -.037; tier 2 runs at mean 1
topics: ranker-gbdt, training-recipe, popularity
moved_from: ABLATIONS.md line 28590 at b2b89c7b
---
### 2026-11-21 · ranker: folds, rounds and the weights' scale · results (phase A) and amendment

Scope: bench v3 dev, strict HELD_EXCLUDE, OOF, all rows, + 2q unless stated, np as issued. Read file:
`data/tmp/ranker_20261121/read_A.json`; curves from `lab.py curve`. Intervals are 95%, families resampled within cell.

**Parity (prediction 1, held).** `inc` reproduces the guarded S2o-nbL OOF to max |Δ| 2.4e-7, which is float32
storage rounding on scores up to 5.5. Board mix + 2q .7746 for both.

**Folds (prediction 2, wrong).** Family folds don't read lower. `fam` − `inc` at 600 rounds is +.003 on the board
mix, and the two round curves match within ±.004 at every rung (`inc-long` 2,000: .7985; `fam` 2,000: .7964). At
this granularity, congeners across formula folds neither inflate dev nor move the round choice. Family folds stay
the protocol, because they are the conservative one.

**Rounds, sum1 (prediction 3, partly wrong).** The board mix is still rising at 2,000 rounds: `fam`@2,000 −
`fam`@600 = +.019 [+.007, +.031]. Almost all of it is C3 (np C3 +.064, pub C3 +.051). pub C2 is flat (−.003). e180 C2
peaks at 200 (.9006) and gives back −.008 [−.017, +.002] from 600 to 2,000.

**The weights' scale (prediction 4: peak by round 400, ±.010 of `fam`'s; wrong on size).** `fam-m1` (weights at
mean 1) peaks at 1,000-1,500 rounds. Its peak is far above `fam`'s on the registered read:

| fam@600 + 2q = ref | board | board, obscurity-weighted | np C2 | pub C2 | np C3 | pub C3 | e180 C2 |
|---|---|---|---|---|---|---|---|
| fam@2000 | +.019 [+.007, +.031] | +.007 [−.009, +.020] | +.019 | −.003 | +.064 | +.051 | −.008 [−.017, +.002] |
| fam-m1@300 | +.042 [+.028, +.056] | +.018 [+.002, +.034] | +.041 | +.016 | +.154 | +.092 | −.025 [−.038, −.013] |
| fam-m1@1000 | +.051 [+.037, +.066] | +.019 [+.003, +.037] | +.060 | +.029 | +.166 | +.102 | −.037 [−.052, −.024] |

Diagnosis. Scaling every weight by c is exactly lambda_l2 / c, because leaf = −G/(H + λ). So the incumbent is
LambdaRank at λ ≈ 1,500 in per-query units, set by the accident that the weights sum to 1. `fam-m1` is λ = 1. The
extra fit buys np/pub, most of all where the truth is popular. Under the obscurity weights (OBSCURITY 1, the read at
which the popularity prior alone predicts the board's prior-only probe, .1195: kaggle ABLATIONS "C2 obscurity
calibration") the gain shrinks from +.051 to +.019. On e180, the one population without a catalogue or NP shortcut,
it costs −.025 to −.037. So the gain is real on dev and partly a prior shortcut. The obscurity-weighted and e180 reads
are the ones to trust for the board. Board14 (e180-like .14) obscurity-weighted: `fam-m1`@300 +.013 [−.001, +.027],
`fam`@2000 +.005 [−.008, +.017].

**Amendment (before any tier-2 read).** By the registered rule, `mean1` won, so tier 2 runs at mean 1, 1,500 rounds
(arms renamed `m1-*`). Every arm is now read on four mixes: board, board14 (.86 np/pub + .14 e180 C2/C3) and their
obscurity-weighted forms. The weighted forms decide what ships, with e180 C2 as a guard. Three arms are added,
because λ is the real axis:
- `m1-l2_10` and `m1-l2_100`: mean-1 weights at λ 10 and 100 (between λ 1 and the incumbent's ~1,500).
- `m1-e180`: λ 1 with e180 in the training pools. Prediction: e180 C2 recovers to at least `fam`@600 (.893) and the
  np/pub gains hold within ±.01. If so, the e180 loss is coverage, not shortcut reliance.
- Predictions for λ: board14w peaks at λ 10-100, +.005 to +.015 over both ends. e180 C2 is monotone in λ.
Tier-2 predictions stand as registered, read relative to `fam-m1` instead of `fam`.

