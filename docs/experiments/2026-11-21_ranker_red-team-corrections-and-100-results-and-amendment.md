---
date: 2026-11-21
line: ranker
arm: red-team-corrections-and-100-results-and-amendment
status: legacy
result: red team: no leakage, headline reproduced (board +.051); 'partly a prior shortcut' withdrawn; lambda 100 moves along same board/e180 frontier (board14w +.0127 vs +.0136 for fam-m1); custom objective bugs fixed
topics: ranker-gbdt, training-recipe, eval-protocol
moved_from: ABLATIONS.md line 28635 at b2b89c7b
---
### 2026-11-21 · ranker: red-team corrections and λ 100 · results and amendment

An independent review of `lab.py`, `objectives.py` and the phase-A claims found no leakage. It reproduced the
headline numbers (board +.051, obscurity-weighted +.019). It also found the following, all fixed or reworded before
any tier-2 read.

**"Partly a prior shortcut" is withdrawn.** The data don't show it. The weighted read does shrink the gain:
weighted − unweighted −.032 [−.046, −.018], and relatively, from 6.6% to 2.5%. But that shrinkage is not about
popularity:
- Over half of it is C3, where `query_weights` reweights by library-coverage bin only. In np/C3 the gain sits in
  coverage bins 2-4 (+.18 to +.19); the 5 bin-0 queries carry ~40% of the cell's weight.
- In pub/C2 the least popular truths gain about 0, but they don't lose.
- e180 C2 truths are almost all popularity bin 0 (513/536) and lose −.038, while bin-0 pub/C2 truths lose nothing.
- Under `fam-m1`, 0.7% of the rows that outscore an e180 truth are COCONUT/LOTUS members (11.8% under `fam`), so it
  isn't an NP-membership shortcut either.

The supported reading is narrower: more fit (lower λ or more rounds) helps np/pub where library coverage is high and
transfers worse to e180. Kish ESS of `w_obs` per cell is low (np/C2 21/113, np/C3 26/97, pub/C2 99/779), so the
weighted cells are noisy. They stay the deciding read because they are calibrated to the board, not because they are
precise.

**The λ equivalence was incomplete.** Scaling the weights by c is λ/c and also min_sum_hessian_in_leaf/c. So the
incumbent is (λ ≈ 1,500, min_sum_hessian ≈ 1.5), and at sum-1 the Hessian floor binds (leaf Hessian medians
.002-.009, the floor 1e-3). The mean-1 arms change both.

**Custom objective fixed before any custom arm ran.**
- The per-query norm used Σλ where LightGBM 4.x uses 2Σλ (`sum_lambdas -= 2 * p_lambda`).
- In per-row mode, extra true drawings were paired as rivals of the last one. LightGBM skips same-label pairs and
  scales by the inverse ideal DCG; 270/1,313 trained queries have more than one true row.
- In key mode, a key is now true if any of its drawings is, which is how the scorer reads it (6 non-true rows share
  the truth's metric key).
- The test compared −g/h, in which the per-query norm cancels. It now compares per-leaf −Σg/(Σh + λ) with
  LightGBM's leaf values on lists that have 3 true rows. Both old bugs fail it (rel. error .27 and .32).

**Other fixes.**
- Tempering (`a.5`, `a0`) and the cap now act on the importance factor w / w(obscurity 0) only. Before, they also
  flattened the np/pub pool balance: under full weights np/C2 : pub/C2 is .024 : .421, at `a0` .224 : .221.
- The bootstrap resamples families once per draw across cells (216 families span cells). The intervals barely move
  (board fam-m1@1000: [+.037, +.065] vs [+.037, +.066]).
- `m1-l2_10` aborted with heap corruption inside concurrent `LGBM_BoosterCreate` (core: SerialTreeLearner::Init →
  Dataset::GetMultiBinFromSparseFeatures). Boosters are now created serially and only the boosting rounds run in
  threads. Numba runs THREADS − FOLDS + 1 threads, not the default 24.
- Provenance: the phase-A fits ran on uncommitted lab code (fit.json records ranker_sha 58dac48). Everything from
  here runs on committed code.
- Not fixed, noted: peak rounds are chosen on the same OOF they are read on (a small winner's curse). `m1-e180` also
  shifts the shared cell shares, so np/pub weights move too.

**λ 100 (against `fam`@600 + 2q; the λ predictions were wrong).** λ moves along the same trade-off as rounds; it
doesn't leave it. Matched on board level, e180 C2 is the same:

| arm | board | e180 C2 |
|---|---|---|
| `fam-m1`@100 | .804 | .876 |
| `m1-l2_100`@300 | .801 | .879 |
| `fam`@2000 | .796 | .886 |
| `m1-l2_100`@150 | .791 | .885 |

The board14w peak is the same at both λ:

| arm | board14w + 2q, against `fam`@600 |
|---|---|
| `fam-m1`@200 | +.0136 [+.0006, +.0272] |
| `m1-l2_100`@600 | +.0127 [+.0009, +.0242] |

One difference: without the +2q fusion, `m1-l2_100`@600 keeps +.012 [+.002, +.023] on board14w where `fam-m1` keeps
about 0. λ 100 has learnt more of what the fusion adds.

Prediction "board14w peaks at λ 10-100, +.005 to +.015 over both ends": wrong, the peak is flat in λ. "e180 C2
monotone in λ" holds at matched rounds. Not run, with reason: `m1-l2_10` (the rerun) and a min_sum_hessian-matched λ
100. Both only move along a frontier that λ 1 and λ 100 already trace. The question left is whether anything moves
*off* the board/e180 frontier: `m1-e180` (does e180 coverage close it?), the key-level objectives and the clearing
arms.

