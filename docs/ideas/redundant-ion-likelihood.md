---
idea: redundant-ion-likelihood
title: Discount product-ion evidence by shared rival explanations
status: open
since: 2026-12-12
pitch: Infer posterior evidence from the joint pattern of ion explanations, correcting for repeated support of the same structural distinction.
topics: architecture, neural-ranker, forward-model
---

# Discount product-ion evidence by shared rival explanations

## Claim

A family of peaks can all distinguish the same pair of molecular substructures. Uncertainty about a single reaction mechanism then induces a correlated error across their evidence. Infer the observation covariance directly from how plausible rival structures explain the peaks. Learn factors for common reaction and assignment uncertainties. Use a precision-weighted likelihood so that more readings of one reaction have diminishing returns while confirmations on independent structural axes accumulate. The current candidate posterior supplies a compact low-rank basis for these factors. Every candidate and every ion participates, with an exact reduction to a small linear solve in the number of alternative structures.

## Attempts
