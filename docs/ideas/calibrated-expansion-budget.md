---
idea: calibrated-expansion-budget
title: Spend search budget on expected changes in reciprocal rank
status: open
since: 2026-12-11
pitch: Predict the distribution of new evidence, the mass it can recover and the ranks it may displace, then optimize the set of search actions under an explicit compute limit.
---

# Spend search budget on expected changes in reciprocal rank

## Claim

Train a predictor for what a proposed search will reveal. Its observations may change the odds of the already known molecules and the chance of finding a previously unlisted one. Before expansion, each known candidate's probability is its average across these possible observations. Track the joint event of which observations arrive and which molecule is correct. For every possible ranking, count the cost of moving correct known structures down and the value of returning the newly discovered structures at their actual positions. With calibrated action forecasts, choose which searches to run jointly under the hardware budget. Use the resulting policy to learn which observations and alternative generators justify their cost in a complete measurement-to-answer model.

## Attempts

### 2026-12-11: Forecast uncertainty and optimize a fixed menu

[37716 and 37717](../experiments/2026-12-11_v35_route-value.md) verified the exact allocation against 324 synthetic action combinations and 21 budget requests. The invented scale comparison gained .015914 over risk-first routing. A high outside probability can accompany almost zero recoverable probability, and the ranker can worsen a current answer. This implements the decision for supplied conditional forecasts. Estimating their joint law for the actual proposal and ranking policy remains open.

Failure locus: inputs
