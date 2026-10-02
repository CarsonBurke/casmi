# Ablations

What was tried, what it was measured against, and what was decided. Numbers are the offline headline
(`casmi.eval.report`) unless marked LB. Read the validation protocol first: it says which
differences mean anything.

## Validation protocol

### The headline

Class-mix-weighted MRR@25 (C1 / C2 / C3 = 0.16 / 0.45 / 0.39) over the `np` (test instrument, 250
structures) and `pub` (natural products on other instruments, 1,500) pools at equal weight. Queries
are pool-balanced within each class. C2 queries are reweighted toward the literature profile of
structures without public spectra (`C2_OBSCURITY = 1`, calibrated on the LB below). The ranker is
scored out-of-fold (5 query folds).

### Noise: what difference is real

`casmi.studies.validation` resamples queries within each (pool, class) cell, the same resample for
every system, so differences between systems are paired.

* Stage-1 ranker: 0.509, 90 % interval 0.487–0.531 (±0.022).
* Paired differences between related systems are much tighter than that. Adopt a change when the
  paired 90 % interval of its difference excludes 0, or `p_better` ≥ 0.95, or the gain is large and
  mechanistically expected and no class gets worse.
* The `np` cells are small (C1 40, C2 113, C3 97). Per-cell `np` numbers are directional only.
  The `pub` cells (136 / 779 / 585) carry most of the power.

### Fixed: the C2 reweighting rested on 4 queries

The `np` pool has **no** C2 truth with fewer than 3 PubChem papers. Those literature bins hold 70 % of
the target (no-public-spectra) profile. The original per-pool importance weights gave that mass to
the `np` cell's 2 least-studied queries: effective sample size 3.9 of 113, and a lopsided bootstrap
interval (0.458–0.576 around 0.491).

The literature-bin shares are now pooled across pools. `pub` (and `e180` in ranker training) sample
the obscure bins and represent them. This assumes that performance on an obscure structure does not
depend on the pool. In the bins both pools sample, `np` beats `pub` (C2 MRR 0.86 vs 0.68 at 10–99
papers, 0.90 vs 0.84 at 100+), so borrowing from `pub` is, if anything, conservative.

Effect on the stage-1 ranker:

| | before | after |
|---|---|---|
| headline | 0.491 | 0.509 |
| interval | 0.458–0.576 | 0.487–0.531 |
| `np` C2 n_eff | 3.9 | 12.9 |
| prior-only prediction | 0.148 | 0.131 |

### Calibration against the leaderboard

LB sd is about 0.04 per submission (about 130 public molecules), so one LB point is a coarse check.

| submission | offline prediction | LB |
|---|---|---|
| PubChem popularity prior only | 0.131 (obscurity 1); 0.234 at 0.5; 0.337 at 0 | 0.119 |

The probe rules out low obscurity: the eval-as-sampled C2 (obscurity 0) would predict 0.34. The probe
prediction is being recomputed on the mirror-free eval library (job 10956). Every pipeline submission
adds a calibration row here. A gap beyond about 2 sd (0.08) means an unmodelled shift, and the
first suspects are below.

### Shifts the eval cannot measure, and their sensitivity

1. **C2 obscurity.** Handled by the reweighting above.
   * Ranker sensitivity is small: 0.588 / 0.549 / 0.509 at obscurity 0 / 0.5 / 1.
   * The prior-only sensitivity is large: 0.337 / 0.234 / 0.131.
2. **C3 novelty.** Eval C3 truths are known structures removed from the databases, so close
   relatives remain. The nearest COCONUT/LOTUS relative has median Tanimoto 0.81 for `np`.
   Hidden-test C3 molecules may be more novel. Here is the headline if every C3 truth were below a
   similarity ceiling (`casmi.studies.validation`):

   | C3 nearest relative below | (all) | 0.9 | 0.8 | 0.7 | 0.6 |
   |---|---|---|---|---|---|
   | headline | 0.509 | 0.493 | 0.478 | 0.436 | 0.396 |

   C3 recall falls from 0.86 (≥ 0.9) to 0.31 (0.5–0.6) on `pub`, and MRR from 0.38 to 0.07. That
   makes generation from distant seeds the largest lever on robustness, and the most likely source of
   an LB shortfall.
3. **Instrument.** Only `np` (and `e180`) are timsTOF. `pub` results transfer to the test
   instrument only as far as `np` agrees; per-cell gaps between the pools are tracked.
4. **C1 realism.** Mirror spectra are removed from the eval library (`eval_library`; same
   measurement deposited in several libraries, entropy similarity ≥ 0.95). Mirrors are still present
   in inverse-model training (see the audit).

### Leakage audit

<!-- filled from the audit -->

## Completed ablations

### Forward model: noise gate as a proper mixture (a fix, not a choice)

The first forward run (job 10911) collapsed:

* During warm-up the gradient norm grew from about 2 to 55, then spiked to 506 at step 1.2k.
* From step 1.3k the noise component explained every peak. Item log-probabilities went to −inf, so
  every gradient through the log-sum-exp was exactly 0.
* val_ll was stuck at −5.98, with explained 0.00.

The fix (807113c) made the collapse structurally impossible:

* The noise weight is a bounded mixture weight (about 0.25 % to 99.75 %).
* LayerNorm at the end of the condition encoder and inside the item head.
* Bounded, zero-init FiLM.

The rerun (job 10925) trained smoothly: val_ll −2.57 / −2.32 / −2.18 at 1k / 2k / 3k. It later died
at step ~11k on an unrelated Inductor bug, fixed by compiling with specialised floats.

### Forward model: modded-nanogpt recipe (adopted)

Muon (lr 0.02, momentum 0.95, Nesterov) on hidden matrices, AdamW elsewhere; EMA 0.999 evaluated
next to the raw weights; QK RMS-norm; zero-init output projections; ReLU². All four changes are
bundled.

Held-out spectrum log-likelihood per peak (higher is better), at matched steps of the same 57.6k-step
schedule:

| step | base | base EMA | recipe | recipe EMA |
|---|---|---|---|---|
| 1k | −2.60 | −2.61 | −2.28 | −2.25 |
| 3k | −2.19 | −2.18 | −2.07 | −2.10 |
| 5k | −2.06 | −2.09 | −1.96 | −1.93 |

The gap (about 0.1 nats at 5k) was stable and far beyond eval noise. The base run was stopped and
the recipe became the default. The recipe run continues: −1.80 / −1.78 (EMA) at 18k.

### C2 obscurity calibration

The prior-only probe (LB 0.119) set `C2_OBSCURITY = 1` (see Calibration).

## Queued

| ablation | comparison | job |
|---|---|---|
| spectral analogs in the stage-1 ranker | `ranked_stage1` vs `ranked_stage1_noana`, paired | 10946, 10957 |

## Planned, in order

Each item reports the paired headline difference, the per-class change, and the C3-novelty curve.

1. **C3 generation from analogs, with positional-isomer and 2-step edits.** This targets the C3
   novelty curve. Decide on `pub` C3 recall and MRR in the 0.5–0.8 bands, not only the headline.
2. **Stage-2 forward rerank** of the stage-1 top K with the recipe forward model.
3. **Inverse retrain:** NP-weighted sampling, per-pool validation, augmentation, Muon, and C1
   mirrors removed from the training splits.
4. **Ranker matched to the test:** class-aware features and the test-time evidence distribution.
