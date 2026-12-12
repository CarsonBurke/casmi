---
idea: amplitude-assignment
title: Assign the observed set of amplitudes to ion identities
status: open
since: 2026-12-12
pitch: Learn the conditional odds of assigning within-scan amplitudes to ions from candidate-specific reaction paths, without learning how often molecules occur in training.
---

# Assign the observed set of amplitudes to ion identities

## Claim

Given the observed masses in one acquisition and the unordered set of intensities, predict which molecular structure makes the measured assignment most probable. Each possible charge-bearing cut has a latent yield conditioned on energy, competing sites and the rest of the molecule. An unknown scan-wide gain cancels from ratios and an unknown monotone response cancels from order. Condition on the other observed masses and the available assignments to infer that response. Train on measured structures alone by predicting the observed permutation and its likelihood against alternative assignments. An arbitrary chemical intercept cannot improve the prediction. At inference the same assignments let indistinguishable ion inventories compete on their relative strengths, including among rarer ions. The error of assigning one amplitude can request a change of site or an entire alternate structure.

## Attempts

### 2026-12-12: Conditional two-ion permutation

[Atom amplitude](../experiments/2026-12-12_discovery_atom-amplitude.md) estimates assignment probability from a uniform draw of two distinct measured ions per scan, including faint ions. It learns from true graphs and no candidate menu.

Failure locus: pending.

### 2026-12-12: Wider chemistry and acquisition coverage

[Atom response](../experiments/2026-12-12_discovery_atom-response.md) learns same-scan ordering on the full deployment-only supplement irrespective of how retrieval ranked the answer.

Failure locus: pending.
