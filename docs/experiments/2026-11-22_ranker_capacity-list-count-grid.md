---
date: 2026-11-22
line: ranker
arm: capacity-list-count-grid
status: completed
result: not over-parameterised; at 100% +2q no lower capacity beats e-m1's (L8 -.020 [-.041,-.001], L4 -.015, tuned L31 +.004, linear -.073), so the panel plan stands; the raw +.016 of L4 was stale (+.0057 on disk) and is redundant with q within the formula (2q follow-up)
topics: ranker-gbdt, training-recipe, decision-layer-2q, likelihood-q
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

### 2026-11-22 · 2q follow-up read: the raw lead is within-formula order that q already supplies; 2q is not a ceiling
Scratch: `diag/twoq/` (`PREDICTIONS.md` written first, `twoq.py`, `twoq.json`, `per_query.parquet`).

**Method.** 2q re-orders each (query, formula) group by z(s) + w z(q) and leaves each group its places in the
query's order. `hybrid(X, Y, w)` takes the places from arm X and the within-group order from Y.
- `hybrid(ref, ref, 2)` equals the release's `fuse_q` exactly.
- `hybrid(X, X, 0)` equals the raw score on every row.
- Read on the grid's stored 100% OOF scores, np at the board mix, with a 95% family bootstrap.
- w is chosen on one half of np families and read on the other, both ways round.

**Premise correction.** On the files on disk, L4's raw lead over ref is +.0057 [-.017, +.029], not this record's
+.016. L31's is +.0113 [+.0001, +.024].
- `L31-1.npy`, `L8-1.npy` and `L4-1.npy` were written at 10:48-11:13, after `grid.json` (10:46). The grid's own
  read path, rerun on them, gives the same +.0057.
- So the +.016 was read from L4 scores that have since been overwritten (against the old-bins ref, L4 gives +.008
  and L31 gives +.0135).
- The +2q reads barely move: L4 -.0140 against -.0148 recorded, L31 +.0034 against +.0035.

**2x2 against ref** (np board mix):

| arm | w | total | places | within |
|---|---|---|---|---|
| L4 | 0 | +.0057 | -.0001 | +.0058 |
| L4 | 2 | -.0140 [-.031, +.002] | -.0005 | -.0136 |
| L31 | 0 | +.0113 | +.0013 | +.0100 |
| L31 | 2 | +.0034 [-.0025, +.0105] | .0000 | +.0035 |
| L8 | 2 | -.0130 | -.0004 | -.0128 |

Every raw difference is within-formula order. The formula places, the only thing 2q keeps from s, are equal to
within .0013. Interactions are under .0003.

**w sweep** (np board mix at w = 0 / 1 / 2 / 3 / 4):
- ref: .866 / .910 / .9145 / .9147 / .907.
- L4: .872 / .903 / .901 / .893 / .875.
- L31: .878 / .916 / .918 / .915 / .908.

Held-out:
- ref picks w = 2 and 3: -.0008 [-.0032, +.0010] against w = 2.
- L31 picks 2 and 2: +.0042 [-.0020, +.0115] against ref at its held-out w.
- L4: -.0143.
- L8: -.0164 [-.032, -.003].
- e180/C2 at the picks: within .002 of w = 2, except two picks at w = 3 (ref -.007, L8 -.011).

**Predictions** (PREDICTIONS.md): all four hit.
- P1, the gain is mostly within-group: hit, about 100%.
- P2, places about 0 and within negative for L4 at w = 2: hit, -.0136.
- P3, ref's w is not a ceiling: hit, -.0008.
- P4, no arm beats ref at its held-out w by more than +.005: hit, best L31 +.0042, CI includes 0.

**Reading.**
- Lower capacity learns a better raw same-formula order (np/C3 +.03 within), and c2's q already carries that
  information. At the served w = 2, q dominates within the group, and an arm whose z(s) is coarser (4 or 8 leaves)
  mixes with q worse. That is the whole -.014.
- 2q's weight is at its optimum for ref (flat over 1.5 to 3), and refitting it recovers nothing held-out.
- The ceiling is not in 2q's fit. Any further gain from the within-formula order has to beat q itself: a better
  likelihood, or q's evidence entering the combiner as features instead of a fixed fusion.
- Closed under the lead's rule: no held-out gain of +.005 or more. Cost: 46 s of CPU.
