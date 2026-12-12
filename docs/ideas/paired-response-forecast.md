---
idea: paired-response-forecast
title: Predict public transfer from shared per-query errors
status: open
since: 2026-12-11
pitch: Forecast movement of a new release by conditioning on which prior releases missed the same owners and which mechanisms explain those errors.
---

# Predict public transfer from shared per-query errors

## Claim

Two systems with equal aggregate rank can expose completely different risks. Treat a fixed panel as paired measurements of each system's response to public sampling, catalogue popularity, candidate competition and spectrum difficulty. Model the resulting covariance between releases. Condition a new release's forecast and its uncertainty on the measured residuals of older systems with matching errors. A genuine gain should survive plausible changes in population and the systematic effects shared by an architecture. Hold complete development lineages out of both calibration and tuning when testing the forecast.

## Attempts

### 2026-12-11: Public residual covariance

The [historical replay](../experiments/2026-12-11_board_paired-forecast.md) matched overall legacy absolute error but worsened within-family decisions. Conditioning on sampling covariance gave .05164 RMSE over 22. Adding the C2 popularity and source projection raised that to .05256. Primary local regret was .01410 vs .00987 under legacy, with 21/40 signs right. The projection used common factors of W1 rank credit. These cannot identify a model's own response to removing prior features. Only four systems supplied that intervention, where the current correction overshot. More observations of independent ranking and serving controls are needed.

Failure locus: inputs
