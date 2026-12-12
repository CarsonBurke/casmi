---
date: 2026-12-11
line: board
arm: paired-forecast
status: completed
result: "Shared RR covariance .05256 RMSE vs legacy .05286 over 22 held releases. Local regret .01410 vs .00987, only 21/40 correct. Nested calibration choice worsens RMSE to .06426."
topics: board-probes, eval-protocol, dev-panels, catalogue-prior, prior-shift
code: src/casmi/eval/forecast.py
scratch: data/tmp/paired_forecast_20261211/report.json
---

## 2026-12-11: paired-forecast (board)

### 2026-12-11 · Protocol before fitting

The [family replay](2026-12-11_board_blind-replay.md) got .05286 RMSE over all 22 public releases. [Paired deltas](2026-12-11_board_paired-deltas.md) found low-literature and shared-issue proxies unhelpful. [Acquisition](2026-12-11_board_acquisition-shift.md) and [held library](2026-12-11_board_domain-replay.md) comparisons found shared failures even after moving across domains. The [monotone floor](2026-12-11_board_transport-envelope.md) leaves open whether shared owner failures or differential source sensitivity are informative. [Earlier covariance work](2026-11-28_ideate-chem_board-panel-transfer.md) used covariance for estimation on historical W1 and cautioned that issued conditions were comparable within only one chain. Search found no conditional response kernel tested on the full 22. The public scores and dominant failures were already known. This protocol tests [a transfer mechanism](../ideas/paired-response-forecast.md) retrospectively. It cannot certify an independent release decision.

Use every release and condition in casmi.eval.transfer, in its declared order. Verify the same 845 exact unique owners, six table cells and pinned score tapes as casmi.eval.deltas. Retain 607 catalogue owners and 238 masked, zero for any missing credit. Input is per-query RR at 25, including expected ties on modern tapes and the older frame conventions where reissuance is unavailable. Use the independently fixed W1 popularity-only and NP-first probe RR columns as query difficulty markers. No public probe outcomes or target weights enter any fit. No contemporary scores, sealed access, hidden outcomes or new molecular inference.

**Primary model.** Give the historical exact aggregate a slope .66 with prior SD .25. Integrate a flat intercept by generalized least squares. In score units add independent release noise SD .020 and a shared lineage offset SD .025. These fixed assumptions reflect earlier public and family-fit discrepancies. Include two covariance terms.

1. For each release center its RR within each side of the .85/.15 mixture. Use their weighted cross products divided by 133, the approximate public count in [the protocol](../validation.md), as a common finite-population sampling effect. This asks whether shared failures on the panel predict correlated residuals elsewhere, without choosing individual owner weights by public scores.
2. On C2 project each release's RR onto the centered span of W1 prior RR, NP-first prior RR, NP and literature indicators, maximum library similarity, log archive candidate count and log mass. Use the Gram matrix of these projections divided by their dimension, priced at the .66 slope times the exact C2 weight. This represents an isotropic one-standard-deviation shift across those observables collectively. Treat null prior RR or unmeasured similarity as zero. These are development truth descriptors, unavailable to serving. The projection can carry information beyond a cell's mean through who wins. It does not measure a prior intervention.

Compare against free affine legacy, exact and C2, zero movement, .25 times each offline contrast, the same Gaussian trend only, sampling only and projection only. Include one sensitivity using the measured all-candidate prior removal for four modern releases. Only when v13 is in calibration, subtract from the primary mean the excess C2 dependence above v13's own full minus DB-only physical C2, at the same .66 slope and C2 share. No other releases receive an adjustment. Report unsupported folds and unadjusted results. This comparison was motivated by the known modern reversals and its reference has a different slate. Never substitute a response for an unavailable knockout.

**Holdout.** Leave each of five broad release lineages out, then every pair of lineages jointly for cross-lineage contrasts. Never difference two independently calibrated forecasts. Also withhold the latest eight together. No training-side estimate or model selection may use a held public label. Report errors on the 22 held levels, per lineage, latest four and latest eight. Evaluate all 40 within-lineage, 28 frontier and 231 overall contrasts. Separate local comparisons at absolute observed difference ≤.010, absolute offline exact difference ≤.010 and material observed difference ≥.010. Show every contrast against v13. Count calls, signs, mean absolute delta error, RMSE and average regret with abstention charged half the observed gap. Retain the primary sign unconditionally and separately require the magnitude to exceed one conditional SD, matching call counts with largest absolute legacy and exact differences. Show nominal two-sided 95% conditional interval coverage and width. Priors, population mismatch and public rounding may invalidate these intervals.

**Stress and tuning.** Repeat the primary and legacy calibrations dropping each extra training lineage in turn. Report ranges of errors, sign stability and losses. Quantify the effect of selecting the best calibration from seven options (four Gaussian models and three affine fits). Compare looking at all outer scores with a nested selector. In each outer training set hold each remaining lineage out in turn and minimize the average by lineage of level MAE plus within-lineage delta MAE plus local decision regret. No intervention enters selection. Break ties in registered order, primary, trend, sampling, projection, legacy, exact, C2. Also challenge local regret by 4,096 within-lineage random permutations of public labels preserving family means, reconditioning the fixed primary and affine controls each time. This is a dependence-aware null sensitivity. Family exchangeability is questionable across releases and contrasts share both questions and endpoints. No corrected prospective significance follows. Preserve the full menu and outcomes.

Predict primary RMSE .035–.055, lower absolute error on modern under observed knockout correction and unresolved or worse than legacy local regret. A forecast would merit a prospective test if it beats legacy on absolute RMSE, within-lineage MAE vs .25 legacy, local and frontier regret without lower local sign accuracy at observed gaps ≤.01. Known public failures informed all these design choices. No promotion authority.

Budget 0 GPU-s. The floor is one pinned archive pass and a rank reconstruction as in 36174 (~2 CPU-s, .52 GiB RSS), under 200 small linear solves and shared reductions over at most 4,096 × 40 local comparisons. Predict 2–7 CPU-s, .6–1.0 GiB RSS. CPU job 2 CPUs, 3 GiB cap, 25s limit including imports and shared I/O variance. Tiny synthetic tests <5 CPU-s beyond imports, <1 GiB RSS. Keep the aggregate, all release and contrast forecasts and source digests under data/tmp/paired_forecast_20261211.

### 2026-12-11 · Metadata and implementation convention

Schema check before the fit found one null count and one null RR in each probe column of the original 2,750-row W1 frame. Define log count as log(max(1, available count)), zero for an empty candidate list. The correction for prior dependence is a signed difference in C2 drops. The legacy benchmark uses the original table precision for an exact comparison. A second training-lineage deletion has no effect where the lineage in question was already held out.

### 2026-12-11 · Response covariance results

Job 36298, 1.04 CPU-s, .479 GiB RSS and 0 GPU. The [report](../../data/tmp/paired_forecast_20261211/report.json) reproduces the 22 legacy predictions to 1e−12, SHA-256 6fa2001f051ffb1c30263cf5bdd72a0a4d4f9edb54acaaa1163acfa63a8c2c4b. Job 36297 passed eleven synthetic fixtures, including replacement of all public scores in each of three lineages for every single- and double-holdout decision that involved that lineage. Use `python -m casmi.eval.forecast` under cpujob. No neural inference.

| Method | 22 RMSE | Modern RMSE | 40 local correct | Local MAE | Local regret | 28 frontier regret |
|---|---:|---:|---:|---:|---:|---:|
| Affine legacy level and quarter contrast | .05286 | .04325 | 25 | .02628 | .00987 | .01011 |
| Affine C2 level and quarter contrast | .04907 | .05753 | 26 | .02562 | .00985 | .01839 |
| Gaussian trend | .05538 | .04162 | 23 | .02808 | .01238 | .01604 |
| Sampling | .05164 | .03957 | 24 | .02950 | .01325 | .01604 |
| Projection | .05714 | .04195 | 23 | .02880 | .01155 | .01604 |
| Both, primary | .05256 | .03939 | 21 | .02914 | .01410 | .01604 |
| Nested choice | .06426 | .05753 | 20 | .03773 | .01530 | .01011 |
| Prior correction sensitivity | .05991 | .05311 | 24 | .02759 | .00835 | .01018 |

The primary missed its utility criteria. Across all 231 contrasts it got 194 right, regret .00549 versus 203 and .00398 on legacy. Withholding all eight latest releases together reduces primary level RMSE to .04054 vs .07166, but it loses nine of 28 comparisons vs six. It places v15.9 ahead of v13 by .01599 when withholding the writer family, vs −.034 observed. It places every other release behind v13. In 13 local gaps ≤.01 publicly the primary and legacy each get eight right, regret .00215 vs .00192. In 11 local gaps ≤.01 on the exact offline measure the primary gets five right vs seven at regret .01900 vs .00964. The primary gives zero one-SD calls in either small subset, four of 40 overall with two mistakes, matching both simple coverage controls. Conditional 95% intervals cover 20 levels and 37 local contrasts, average widths .167 and .142.

Dropping one more lineage flips three local signs and leaves primary RMSE in [.05137,.05557] and regret [.01210,.01410]. Affine legacy regret remains .00987. Across 4,096 within-family label shuffles, 53.2% give primary regret at least as good as observed, 17.1% for legacy. Randomizing breaks any genuine within-lineage order but preserves large historical shifts. Selecting the best of seven calibrations *after* seeing all outer results gives C2 with composite loss .08126. Independent inner folds choose four different methods for the five outer families, composite loss .10508. This sensitivity combines calibration selection bias and instability. It cannot count prior experiments that already informed the menu.

These releases share historical training and repeated public measurements. In particular, a stable but incorrect order across extra deletions is possible on the modern releases. The signed prior correction overshot on v28 (.344 vs .431) while reducing the local modern regret to .00517. This suggests separating the level mapping from the value of a small difference between closely related arms. It does not support a common causal correction.
