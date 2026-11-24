---
date: 2026-11-21
line: ranker
arm: how-the-stage-2-ranker-is-trained-and-selected-design
status: legacy
result: design plus pre-registration; finding before any fit: query weights sum to ~1 so leaf values are shrunk (lambda_l2 effectively ~1500) and RR still rises at 600 rounds; mean-1 read in ...folds-rounds-and-the-weights-scale-results-and.md
topics: ranker-gbdt, training-recipe, eval-protocol
moved_from: ABLATIONS.md line 28533 at b2b89c7b
---
### 2026-11-21 · ranker: how the stage-2 ranker is trained and selected · design and pre-registration

Scope for every read below unless stated: bench v3 dev, W1's stage-2 shortlist (1,371,319 rows, 2,749 queries),
strict HELD_EXCLUDE (omni-full's `trainable` + `held_rows`), out of fold, all rows (known-only reported beside where
it matters), np as issued (best drawing: omni-full a91e5d5 settles that the scorer credits any spelling). Trained
pools np + pub (1,313 queries with a retrieved truth); e180 is scored, never trained on: the one held population.
Reads are raw and + 2q (served), per pool × class, the board mix (C1 .22 / C2 .55 / C3 .19 renormalised, np and pub
equal within class, as the audit) and e180 C2. Intervals: paired 95%, families resampled within cell (2,000 draws).
Code: `scripts/ranker/lab.py` (feature cache, arms, reads), `scripts/ranker/objectives.py` (key-level objectives);
it imports omni-full's `readout.py` and `casmi.rank` at a recorded SHA (0a93fb5) so the incumbent's features and
rows are bit-identical. Store: `data/tmp/ranker_20261121/`.

**Families.** Bench v3 dev has no family ID (bench owns panel clusters only). Families = connected components of dev
truths joined by the same truth formula or Morgan r2/2048 Tanimoto ≥ .70 (series guard v2's threshold): 2,150
families from 2,402 formulas, largest 81. Family folds assign families greedily to balance trained queries
(263/262/263/262/263; formula folds 253/251/258/240/311).

**A finding before any fit: the weights' scale sets the regularisation.** `query_weights` sums to ~1 over the
training queries (.88 over the 1,313 with a truth; mean 6.7e-4), and LightGBM multiplies lambdarank gradients and
Hessians by the weight. In the guarded S2o-nbL boosters the leaf Hessian sum has median .002-.009 and max .14-.58
across trees 0-599, against lambda_l2 = 1. So every leaf value is shrunk ~100x toward a plain gradient step,
min_sum_hessian_in_leaf (1e-3) blocks leaves of a few low-weight queries, and LightGBM's lambdarank pair scaling
1/(.01 + |score gap|) runs at score gaps ~1e-4 (median |leaf value| 1e-4 to 3e-4). The model is far from the
regime its hyperparameters were written for; that would explain why RR still rises at 600 rounds (audit item 2). The
arm `wscale=mean1` rescales the same weights to mean 1 per trained query; nothing else changes.

**Arms** (all store OOF at rounds 50 … 2,000, so rounds are read, not refit):
- `inc` the incumbent recipe, formula folds, 600 rounds: parity with omni-full's guarded S2o-nbL OOF.
- `inc-long` the same to 2,000 rounds; `fam` the same on family folds.
- `fam-m1` family folds, weights at mean 1.
- Weights (audit item 1): `fam-a0` (w^0, unweighted within class), `fam-a.5`, `fam-cap4` (cap at 4x the class mean).
- Capacity: `fam-l15`, `fam-l63`, `fam-m200` (min_data_in_leaf 200).
- Objective (item 4): `fam-kndcg-rows` (my LambdaRank, every row its own key: must match LightGBM's), `fam-kndcg`
  (active rows = each key's best drawing; the truth key's other drawings get no gradient), `fam-kmrr` (|ΔRR@25| in
  place of |ΔNDCG|), `fam-soft` (softmax over active rows).
- Copies (item 5): `fam-nocopy` (non_np_share 0).
- Rule: the weights, capacity, objective and copy arms run at the scale (`sum1` or `mean1`) that wins `fam` vs
  `fam-m1` at each arm's best round on the board mix (+ 2q); within ±.003, the incumbent's `sum1`. Rounds are chosen
  per arm as the smallest ladder round within .002 of its family-fold board-mix maximum.
- Item 3 (forward readout served as a five-head mean, trained on one held-out head) is being measured separately
  (subagent; GPU price first), item 5's realistic clearing waits on `fam-nocopy`.

**Predictions** (board mix + 2q unless stated):
1. `inc` reproduces S2o-nbL's OOF to max |Δ| < 1e-6.
2. `fam` − `inc` at 600 rounds: .000 to −.015 (fewer congeners across the split), largest on pub C2/C3.
3. Rounds, sum1: the board mix keeps rising past 600 to a peak at 1,000-1,500, +.003 to +.010 over 600, on both
   fold schemes; e180 C2 flat or falling (.000 to −.008 from 200 to 2,000).
4. `fam-m1` peaks by round 400; its peak is within ±.010 of `fam`'s peak (lean +.003).
5. Weights: `fam-a.5` − `fam` +.000 to +.010; `fam-a0` −.005 to +.010 with pub C2 up and np C3 down; `fam-cap4`
   ≈ `fam-a.5`.
6. Capacity arms within ±.005 of `fam` at their best rounds; l63 peaks earlier.
7. `fam-kndcg-rows` within ±.003 of `fam` on every cell (implementation check). `fam-kndcg` − `fam`: np C2 +.000 to
   +.010, other cells ±.003. `fam-kmrr` − `fam-kndcg` +.000 to +.005. `fam-soft` − `fam` −.010 to +.005.
8. `fam-nocopy` − `fam`: np/pub C2 +.000 to +.008; e180 C2 ±.005; read also on non-member truths.
Price: ~1,100 CPU-s per 600-round fit (omni-full's measure), so ~3,000 CPU-s per 2,000-round arm, 15 arms ~45k
CPU-s, one fit at a time on 5 threads (≤ 8), 4-5 GB peak, agents.slice at CPUWeight idle. No GPU.

