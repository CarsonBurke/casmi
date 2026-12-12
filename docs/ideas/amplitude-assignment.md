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

### 2026-12-12: Train the direction of evidence against credible alternatives

[Atom wager](../experiments/2026-12-12_discovery_atom-wager.md) learns posterior odds under the constraint that the molecular score correction is exactly odd under pairwise abundance exchange.

Failure locus: pending.

### 2026-12-12: [Atom amplitude](../experiments/2026-12-12_discovery_atom-amplitude.md)

41774/76/78 validation pair accuracy .69365 NLL .52125. History +.00373 [+.00085,+.00759] W1 +.00032 prospective −.00099

Failure locus: objective. The binary task can use preferences shared by all candidates. The joint wager tests if direct molecular competition can discriminate within this constraint.

### 2026-12-12: [Atom response](../experiments/2026-12-12_discovery_atom-response.md)

41779/82/84 expanded 136,622 train pair .71939. Exposed W1 −.00259 [−.00676,+.00049] history −.00093 prospective −.00027

Failure locus: comparison. Extra data and steps move the point estimates down against all three anchors. No held transfer conclusion from the training score.

### 2026-12-12: [Atom wager](../experiments/2026-12-12_discovery_atom-wager.md)

41793/94/95 validation .60694→.71113 on 4,411. W1 −.00437 [−.00888,−.00075] prospective −.00264 NP500 −.00257

Failure locus: objective. Unnormalized odds give high reward to candidates with extreme confidence on predictable directions. The corresponding likelihood credits saturation less. Neither produced a stable gain over incumbent.
