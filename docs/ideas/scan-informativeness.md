---
idea: scan-informativeness
title: Weight each scan by how informative it is
status: open
since: 2026-11-27
pitch: model per-scan informativeness wherever a query's scans are pooled, so empty and noise scans stop counting as evidence
topics: spectrum-density, forward-model
---

# Weight each scan by how informative it is

## Claim

Bags pool every scan with equal weight, including empty or low-signal scans dominated by m/z ~220 ringing and
electronic noise. A learned weight per scan from its signal statistics, wherever scans are pooled, lets the
informative acquisitions decide.

## Attempts

### 2026-11-27: scan-quality weighting of frozen Forward-v4 bag likelihoods (lead)

Flat on H1-K128 (.2643 -> .2653 / .2633 / .2585), +.0037 on NP500-K128. On a dead scan no candidate matches, so its
term is a constant across candidates and cancels in the ranking. That explains a null for weighting a frozen
likelihood at scoring time; it says nothing about weighting inside a trained bag model, where a scan's weight
changes what the model learns from it. See also `protocol-cell-weighting`, the same null for per-cell weights
on frozen per-view likelihoods.

Failure locus: unexplained
