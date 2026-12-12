---
idea: ion-occurrence
title: Predict whether an ion recurs separately from its intensity when present
status: open
since: 2026-12-11
pitch: Learn the probability that an ion is recorded and the distribution of its intensity given detection as separate measurement outcomes.
topics: architecture, forward-model, instrument-shift
---

# Predict whether an ion recurs separately from its intensity when present

## Claim

A recurrent weak diagnostic ion may be more informative when missing than a rarely observed intense ion. Predict a scan’s set of occupied mass intervals, its conditional intensities and acquisition-specific censoring from a shared latent emission process. Use the same observation law to assess present and absent evidence. Train on held-out measured acquisitions and retain positive, censored and unobserved outcomes separately where the records permit. Learn the relevance of a candidate’s predicted ion before seeing its measured outcome. This extends [absent-peak evidence](absent-peak-evidence.md) and supplies a forward check on the [graph posterior](graph-event-posterior.md).

## Attempts
