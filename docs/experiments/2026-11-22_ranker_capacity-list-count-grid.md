---
date: 2026-11-22
line: ranker
arm: capacity-list-count-grid
status: completed
result: not over-parameterised; at 100% +2q no lower capacity beats e-m1's (L8 -.020 [-.041,-.001], L4 -.015, tuned L31 +.004, linear -.073), so the panel plan stands
scratch: data/tmp/ranker_20261121/diag/grid/
---

## 2026-11-22: capacity x list-count grid (ranker)

**Question.** Lead 55897a00: is the stage-2 combiner over-parameterised for ~900 lists? If lower capacity at 100% matches or beats e-m1's, more lists matter less than a smaller learner; otherwise the panel plan stands.

**Method.** The harness is `diag/list_curve.py`'s:
- e-m1's family folds; np + e180 lists with a listed truth (876 lists, 438k rows); all features.
- Nested 25/50/100% subsets of each fold's training queries; unweighted LambdaRank with truncation 500 (list_curve's).
- Arms:
  - ref: 31 leaves, min_data 20, 300 rounds.
  - L31, L8 and L4: 31/8/4 leaves at min_data 20/50/100, with rounds picked per outer fold by 2 inner family folds (raw MRR).
  - lin: a listwise softmax with standardised features plus missing indicators, L2 picked the same way.
- Each arm is paired against ref at the same size on dev np at the board class mix, with a family bootstrap.
- Code is `diag/grid/grid.py`. The 100% third used the lead's make-fast changes (concurrent 1-thread fits, incremental ladder scoring, one shared binned set). Each fraction is read under one binning, and ref-1 was rerun under the shared bins.

**Predictions** (`diag/grid/PREDICTIONS.md`, written before any fit) against outcomes:

| prediction | outcome (np, board mix, +2q, paired vs ref) | |
|---|---|---|
| L8 within ±.01 at 100% | -.0199 [-.0409, -.0014] | miss: worse |
| L8 +.01 to +.03 at 25% | -.0076 [-.0265, +.0121] | miss |
| L4 -.00 to -.02 at 100% | -.0148 [-.0329, +.0035] | hit |
| L31 tuned within ±.01 | +.0035 [-.0024, +.0091] | hit |
| lin -.04 to -.08 at 100% | -.0725 [-.1045, -.0451] | hit |
| lower capacity gains as lists shrink | L8 -.008 / +.007 / -.020; L4 -.005 / +.007 / -.015 at 25/50/100% | weak, mostly noise |
| P(lower capacity beats ref by > .01 at 100%) ≈ .25 | none does on +2q | consistent |

MRR +2q at 100%:
- ref: np .876, np/C3 .750, e180/C2 .909.
- L31: np .883, np/C3 .768.
- L8: np .860.
- L4: np .864.
- lin: np .805.

**Reading.**
- On raw scores, L4 (+.016) and L31 (+.0135) look better, with np/C3 up to +.05. But the 2q decision layer erases all of it. The board read is +2q.
- The combiner is not over-parameterised at this list count. The panel plan (more np-like lists at e-m1's capacity) stands.
- Two diagnostics on the arms that fell short:
  - Inner selection on 2 folds of about 560 lists is noisy. L8's picks span 150 to 800 across folds at 100%, so the tuned arms carry selection noise as well as capacity.
  - The linear model's L2 pick sits at the ladder's top (.01) in every fold. Its deficit is therefore measured at the edge of its search; more shrinkage might narrow it, but it cannot close a gap of .07.
- PoE per-class weights were not fit: the class isn't observed at serving, so they need a class posterior first.

**Cost.** The first two thirds ran with 8 threads per fit (1,635 s). The last third took 36,600 s of wall on a host at load average around 80, under idle CPU weight. A benchmark of the same fits afterwards measured:
- a subset fit at 1.5x the speed of a rebuilt set;
- 4 concurrent fits at 1.25x the time of one.
At those speeds L31-1 is a few minutes of work, so the wall came from host starvation, not the code.

### 2026-11-22 · follow-up queued (casmi-ce): where 2q absorbs the raw gain
L4 and tuned L31 lead the reference by about +.015 on raw scores (np, board mix), and the 2q decision layer erases all of it. So the ceiling sits in 2q, not in capacity. Queued behind the np-panel build, with nothing run yet:
- Read each 2q term's contribution per arm at 100%, from the stored `<spec>.npy` scores through 2q's decomposition.
- If the raw gain is real and 2q re-ranks it away, the next lever is 2q's own fit, not the combiner's capacity.
