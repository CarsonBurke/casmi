---
date: 2026-11-21
line: ranker
arm: the-set-ranker-design-pre-registration
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 30829 at b2b89c7b
---
### 2026-11-21 · ranker: the set ranker (listwise set transformer, the line's main build) · design, pre-registration

Lead (lead-notes, "the stage-2 learner itself is in question"): build a neural listwise ranker as a lab learner, under
the same rows, folds, strata, guards and contract as the GBDT arms. Code: `scripts/ranker/setrank.py`, `lab.Arm.learner
= "set"`, tests `tests/test_setrank.py`.

Design:
- **Inputs.** The GBDT arms' feature matrices (184 features: the 25 scores × 6 contexts, priors, provenance), training
  rows, cleared copies (share .22), weights (rescaled to mean 1) and family folds. Each list is padded to 500 (the
  shortlist cap). Scoring reads the full list; training reads the held-filtered list, as the GBDT arms do.
- **Encoding.** Each feature's empirical CDF over the fold's training rows (1,024 points, label-free), then a
  piecewise-linear encoding into 32 bins and a per-feature linear map to 8 dims. A missing value gets a learned vector
  per feature. The encoding is invariant to monotone transforms of a feature, as the trees' binning is.
- **Model.** A row MLP (1,472 → 128), then two pre-norm transformer blocks across the query's candidates. Attention
  carries learned per-head biases for same-formula and same-metric-key pairs, then a scoring head. About 0.6M
  parameters.
- **Loss.** The listwise softmax cross-entropy over metric keys, each key at its best drawing: the scorer's own reading
  of the list, as `objectives.key_softmax`. Weighted by query.
- **Training.** AdamW (wd .05, lr 1e-3, warmup 5%, cosine), 40 epochs, 16 lists per step, dropout .1, bf16 autocast,
  one static shape compiled once. OOF scores are kept at epochs 5–40; the registered read is the last epoch (no rung
  is chosen).
- **Control.** `n-row` is the same with `layers` 0: each row scored alone by the same encoder, loss and schedule.
  n-m1 minus n-row is what list context adds. n-row minus e-m1 is the learner and loss difference without context.

Cost: predicted 620 s wall (`lab.py plan`), about 1.5 s per epoch per fold.
- Analytic minimum: about 7 TFLOP per epoch per fold (forward and backward, 1.35M rows) plus about 140 GB of
  piecewise-encoding traffic, so about .2 s per epoch per fold and about 40 s for the fit.
- The gap is step overhead (about 170 steps per epoch), measured in the first fit's per-epoch log.

Registered predictions (+ 2q best-of, before any set-ranker read):
1. n-m1 against e-m1@800 (the best GBDT recipe): np·member and pub·member within ±.02, np·non and pub·non within ±.04.
   P(n-m1 dominates e-m1 on np and pub within one seed SD) ≈ .25. Reason: 1,900 training lists is little data for a
   neural learner, against good hand-made context features.
2. n-m1 minus n-row: ≥ +.01 on np·non and pub·non (C3, where generated rivals compete within formula groups), about 0
   on members.
3. pub/C1: n-m1 at or above e-m1. The loss reads keys at their best drawing, and C1 is where the GBDT's unweighted
   drawings are most common.
4. e180·non within ±.01 of e-m1 (guard: e180 C2 ≥ −.010 against e-inc).
If n-m1 loses by more than these bands, check before believing it: whether the encoder or attention trains at all
(n-row against e-m1), the loss scale, and whether the model fits training lists. Underfitting and overfitting have
different fixes.

