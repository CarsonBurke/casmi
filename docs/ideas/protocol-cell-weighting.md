---
idea: protocol-cell-weighting
title: Protocol-cell weighting of a bag's views
status: open
since: 2026-11-23
pitch: weight a bag's views by protocol cell, so the informative acquisitions dominate its likelihood
topics: spectrum-density
---

# Protocol-cell weighting of a bag's views

## Claim

Each query's bag mixes protocol cells (adduct x collision-energy schedule), and the served score sums per-view log
likelihoods with equal weight, whatever the cell's reliability. Hidden bags are small (median 3 spectra), and [M-H]-
and formate views are common on NP, so they may be dominated by cells where the forward model is weak. Weighting
each view by its cell's reliability makes the informative acquisitions dominate. At full strength, the views are not
frozen and the weighting is learned with the readers, end to end, so a cell's weight is what that view is worth
given the others.

See also `scan-informativeness` (a weight per scan rather than per cell).

## Attempts

### 2026-11-23: D2, per-cell weights over frozen f0 per-view likelihoods

[Record](../experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md). A conditional logit over
per-cell sums of the cached f0 step-4737 per-view log likelihoods; 20 cells, and 52.5% of eval queries mix cells.
F_w - F_sum: np -.0002 [-.009, +.009], e180 -.0003, pub -.0022; board mix -.0004. Jointly with weight2, np -.0093
[-.018, -.002]. Single-view truth RR does differ by cell (pub: [M+Na]+ .12 and unknown-CE [M-H]- .17, against
[M-H]- 20,40,60 .34; np: [M+H]+ 40 eV .05 against 10 eV .23), and the fitted weights differ 1.9x. But a frozen
model's views of a bag rank candidates near-identically, so reweighting them changes the rank only where it doesn't
matter. The views carry correlated evidence because one frozen model read them. That says nothing about a bag model
whose views are trained to carry complementary evidence.

Failure locus: inputs
