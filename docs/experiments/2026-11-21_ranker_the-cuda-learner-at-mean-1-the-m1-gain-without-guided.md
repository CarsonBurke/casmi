---
date: 2026-11-21
line: ranker
arm: the-cuda-learner-at-mean-1-the-m1-gain-without-guided
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 30737 at b2b89c7b
---
### 2026-11-21 · ranker: the CUDA learner at mean 1, the m1 gain without guided features, popularity bins, pub/C1 losers · reads

Scope: bench v3 dev shortlist, e180 in training (family folds balanced per pool), + 2q best-of, 95% family
bootstrap. Reads: `data/tmp/ranker_20261121/read_{gm1_vs_em1,gunw,guide_x_scale}.json`, `diag/{pop_bins,c1_losers}.py`.

**Two LightGBM bugs (both fixed on ranker, merged to main 2c4023d2).**
- Stock 4.7.0's CUDA lambdarank ignores the dataset's weights. `data/wheels/lightgbm-4.7.0-cuda-rankw/` is patched:
  each row's gradient and Hessian are multiplied by its weight, as the CPU objective does.
- `interaction_constraints` given as feature names are read as feature 0 (LightGBM 4.7 passes them to C++, where atoi
  reads each name as 0). The first `e-m1-addprior` and `e-m1-addroutes` fits split on log_pc_literature alone; they are
  void and archived in `diag/constraints_bug/`. `lab.constraints` now passes indices, and a test trains a constrained
  booster. `casmi.rank.factorized_constraints` and omni-full's readout already used indices; no other line is affected.

**Prediction 1 of the CUDA entry (g-inc within 1.5 seed SDs of e-inc) failed, and the failure is specific to sum-1
weights.** On the patched build g-inc beat e-inc on non-members (np·non +.056 [+.027, +.089], pub·non +.012). At mean-1
weights the two learners tie. `g-m1` against `e-m1` at @800:

| population | g-m1 − e-m1 |
|---|---|
| np·member | +.001 [−.008, +.010] |
| np·non | −.010 [−.045, +.025] |
| pub·member | −.006 [−.014, +.002] |
| pub·non | +.005 [−.007, +.015] |
| e180·non | +.000 [−.003, +.003] |
| pub/C1 | −.029 [−.054, −.004] |

- Every cell ties except pub/C1, the cell that is already unstable across m1's own rungs. The CUDA seeds (g-inc-s1..3,
  g-m1-s1..3) give the seed SD that decides whether −.029 is noise.
  - Later the same day: the seed arms were dropped, and one rerun of g-m1 itself (same binned sets, params and
    weights) moved pub/C1 by +.011, np/C1 by −.025 and boardw by +.009. Every single-run g-* delta under about .01
    boardw, or about .03 on a C1 cell, is unreadable (entry "the one-fold-at-a-time CUDA fit, and CUDA's run-to-run
    noise"). `lab.py read` prints this term beside every delta of a read with a CUDA fit.
- Under sum-1 weights each leaf's Hessian sum is about 1/1,300 of a mean-1 leaf's, far below lambda_l2 = 1. Leaf values
  then hang on lambda_l2 and min_sum_hessian_in_leaf, and the CUDA learner appears to treat that regime differently.
  This is a hypothesis: the source wasn't diffed this cycle. It doesn't matter for the lab: sum 1 is the incumbent's
  scale and m1 replaces it.
- `g-unw` (patched learner, every weight 1) reproduces the stock weight-ignoring run per population: np·non +.234
  against e-inc (stock run about +.22), pub·non +.121. Per row it differs (OOF correlation .92, top-1 agreement .82
  across queries), which is CUDA's run-to-run chaos over 600 rounds. Unweighted ≈ m1: the incumbent's loss is its
  scale (effective lambda_l2 ≈ 1,500), not its weighting.
- Consequence: mean-1 arms run on CUDA (1 GPU-min against 15–30 CPU-min), read against g-inc / g-m1 on the same
  learner. Prediction 2 (the CUDA seed SD) is pending on the seed fits.

**About half of m1's C3 gain needs the guided-route features; its gains on catalogued truths don't.** Held-out-e180
setup, against fam@600:

| cell | fam-noguide@600 | fam-m1@1500 | m1-noguide@1500 |
|---|---|---|---|
| np·member | −.004 | +.044 [+.016, +.074] | +.052 [+.025, +.081] |
| np/C3 (np·non) | −.074 | +.179 [+.122, +.238] | +.067 [+.004, +.126] |
| pub·member | +.005 | +.024 | +.021 |
| pub/C2 | +.005 | +.030 | +.025 |
| pub/C3 | −.018 | +.103 [+.077, +.131] | +.051 [+.030, +.072] |
| pub/C1 | +.004 | −.011 | −.005 |
| boardw | −.008 | +.019 [+.001, +.038] | +.018 [+.001, +.035] |

- Without the guided features, m1 is as good or better on every catalogued cell. The guided × scale interaction is
  where the C3 gain is largest: the routes are worth −.074 at sum 1 and −.112 at mean 1 on np C3.
- That interaction is exactly what the lead flagged. Dev's guided candidates are seeded by a stage-1 ranker with query
  folds (congeners across folds), so route counts partly encode dev's stage-1 accuracy. Part of m1's C3 gain may not
  transfer. The clean test needs dev's guided generation re-seeded from a family-fold stage 1, which is upstream work
  (not ranker's). `e-m1-noguide` (CPU) and `g-m1-noguide` (CUDA) are queued as the transfer-safe candidate in the gate's
  setup.
- **The leak test, read the same day: the congener path doesn't explain the guided value** (`diag/guide_leak_family.py`).
  A query whose family has no other dev member (singleton) had no congener in the seeding ranker's training. Guided
  gain (fam-m1@1500 minus m1-noguide@1500) on C3: np singleton +.117 [+.059, +.184] (n=46) against multi-member +.109
  [+.031, +.181] (n=51); pub singleton +.048 [+.031, +.066] (n=383) against +.060 [+.015, +.097] (n=202). Same at
  sum 1 (fam@600 minus fam-noguide@600): np +.087 against +.061, pub +.016 against +.023.
  - If the value were the leak, it would sit in multi-member families. It doesn't. Hidden queries are novel, as
    singletons are, so the guided features' C3 value most likely transfers.
  - What this doesn't test: a leak through stage-1 training data outside dev, and seed quality that differs between
    dev's stage 1 and the served one for other reasons.
  - So `e-m1` with the guided features stays the main candidate; `e-m1-noguide` is its control.

**Popularity (lead direction a): the gains are not in popular truths.** e-m1@800 against e-inc@600 by the truth's
popularity bin (`popularity_bin` of prior_score; bin 0 = prior < 1.5):
- pub C2: bin 0 +.022 [−.013, +.057] (n=140), bin 1 +.046, bin 2 +.041, bin 3 +.029.
- C3 truths are all bin 0: np +.225 [+.167, +.281], pub +.158 [+.129, +.184].
- The one obscure-truth loss is pub/C1 bin 0: −.167 [−.340, −.021], n=12 (4 worse, 0 better). g-unw has the same
  shape (−.196).

**pub/C1's −.0154 (lead's ask: which C1 queries lose).**
- 26 queries worse, 17 better: losses sum to −7.7 RR, gains to +5.6.
- Every losing truth is a library member (C1) with high prior (prior_pct .96). The rivals that now beat it are mostly
  not in the library (.19), lower in prior (.69), generated (.88) and guided (.81), and they score higher on the
  analogue channel: anb_t1 .48 against the truth's .35, anb_max .52 against .45.
- The weaker-regularised fit trusts analogue similarity and generation provenance more, and the truth's own library
  standing less. That is the librival failure mode (new-lines.md: "a rival's library reference") seen from the
  ranker's side: a congener rival resembles the truth's library neighbours.
- Candidate fixes, as arms: C1 at the board's class share (.22 against class_mix .16); the membership-gated analogue
  view (`m1-anagate`); librival's likelihood-ratio channel once it exists.

