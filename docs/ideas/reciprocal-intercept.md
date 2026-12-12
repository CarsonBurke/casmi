---
idea: reciprocal-intercept
title: Suppress the shared structure preference on reciprocal spectra at fixed assignment
status: open
since: 2026-12-11
pitch: Remove the part of a pairwise structure preference that makes both reciprocal spectra choose the same molecule while preserving the acquisition contrast.
topics: training-recipe, forward-model, shortcut-leakage
---

# Suppress the shared structure preference on reciprocal spectra at fixed assignment

## Claim

Two different molecules measured under the same conditions should have distinguishable spectra whenever the available evidence allows it. Hold the two drawings fixed and change the acquisition. Decompose the two predicted log odds into a shared structure preference and a response to the change in spectrum. Learn the acquisition response from matched assignment supervision. Penalize the excess probability of choosing the same structure twice at fixed response strength. The second signal needs only the knowledge that the two measurements came from different candidates. The physical reader can then use differentiating fragments to reverse the answer and leave study frequency and catalogue preference to a separate prior.

## Attempts

### 2026-12-11: Log probability of distinct winners at fixed response

[Exchange balance](../experiments/2026-12-11_v33_exchange-balance.md) projects the two directional binary losses onto their shared candidate preference. A controlled logit update recovered a one-sided reversal. Of 403 distinct binary training pairs, only 37 retain identical graph mappings for both answers on both original lists.

Failure locus: comparison. The logit intervention and synthetic backwards pass do not establish transfer through a parameter update. No trained comparison was run.

### 2026-12-11: Candidate preference in the V5 decoder

[37807](../experiments/2026-12-11_discovery_reciprocal-grade.md) assigned 21/22 eligible pairs correctly using the uniform native traversal. Only 13 ranked both directions correctly. Standardizing traversal rescued seven dual decisions with zero harms relative to original native. Subtracting the matched formula-only log probability from uniform native preserved every assignment, rescued four dual decisions and lost two. Uniform native AUC against local same-formula proposals fell from .74311 to .69036 under that subtraction. Swapping the measured bundle changed it from .74311 to .58467 without subtraction and from .69036 to .49424 with subtraction.

Failure locus: comparison and scope of the correction. Joint assignment establishes spectrum-dependent preference on a selected 22 pairs across 17 family components. Subtracting the entire spelling prior can remove useful preference against actual nominated rivals. Whether a learned penalty specific to confusable rivals preserves that evidence remains open.
