---
date: 2026-12-11
line: discovery
arm: prediction-check
status: planned
result: unknown
topics: eval-protocol, board-probes
code: scripts/discovery/prediction_check.py
---

## 2026-12-11 · Account for the prediction errors

Forecasting a technical intervention and predicting public transfer are different experiments. [The old ideation log](../ideas/2026-11-28_ideation_system.md) tracked correlated event Brier scores. [Whole-release prediction](2026-12-11_board_paired-forecast.md) had .05256 held-family RMSE even with covariance. Here score every one of the six prespecified [uniform traversal](2026-12-11_discovery_uniform.md) points and threshold events. Compare absolute error to keeping the [37753](2026-12-11_discovery_density-grade.md) original results unchanged. For each event report the square of forecast probability minus the event indicator. Average over all six, compare with a coin (.25), and show the actual outcomes. No retrospective substitution of the strongest ablation. Separately review [reciprocal](2026-12-11_discovery_reciprocal.md) and [origin attribution](2026-12-11_discovery_origin-density.md) forecasts, preserving their own units. Predict Brier .18 on the six, mean absolute point error .07. Six highly correlated questions from an adaptive development exercise cannot establish calibration for later trials.

Use the final aggregate grades and original signed 37753 only. No regrade. <1 CPU-s, .1 GiB RSS for three JSON documents, floor .05 CPU-s, .02 GiB. Synthetic one-file test floor .5 CPU-s, .15 GiB including pytest, forecast 1–4 CPU-s (.0012 CPU-h) and .4 GiB, cpujob cap 2G 1 CPU 23s. Zero GPU.
