---
date: 2026-12-11
line: discovery
arm: stem-scale
status: running
result: unknown
topics: inverse, architecture, checkpoints-ema, eval-protocol
code: scripts/discovery/stem_scale.py
---

## 2026-12-11 · Do the normalizations make common features vote?

[38072](2026-12-11_discovery_isomer-mechanism.md) removed shared bits from the *explicit* branch. [38151](2026-12-11_discovery_isomer-weights.md) measured .7869 of close-pair intercept projection on the *learned* first structure map with both normalizations. Its conditioning on the final denominators leaves a choice between unequal scales on the same features and different features. The archives search for normalization bias found the latter study. Separate these mechanisms on the same 441 pairs, with the same 175 matched subset. No new weights, owner selection, policy fit, revised slate or external estimate.

For each fingerprint channel let u be its linear projection and a the product of that candidate's inverse standard deviations and the inverse terminal length. The difference a₁u₁ − a₂u₂ equals mean(a) × (u₁ − u₂) + (a₁ − a₂) × mean(u). Apply this exactly after propagating the centering operators and gains. Include every offset through the pre-residual stem, terminal bias and explicit norm separately. Keep realized nonlinear contributions fixed. Report projected shares (can be negative or above one), not independent variance fractions. The symmetric scale intervention holds the common multiplier fixed at its pair mean on each term. This is pair specific and need not admit any consistent total ordering.

**Predictions.** Learned scale plus stem offset terms project on <25% of the common preference. I expect bypassing them in a pair comparison to change both-correct by less than .03 and assignment by less than .02. Expect atom-pair and torsion channels together to account for >.2 of the total exchange projection. Use 330 connected components for uncertainty. For a worked example take the median absolute common margin among the 83 matched cases with a positive exchange and a repeated winner. Break ties by roster order. Use the two already stored TRAIN strings and signed projections only. This conditions deliberately on failure.

**Cost.** Unit tests via cpujob 1 CPU 3 GiB 26s, 2–6 CPU-s, .75 GiB process RSS vs 1.5 CPU-s/.4 GiB imports. One CPU job with 2 CPUs, 4 GiB and 36s over the authenticated receiver view. Anticipate 4–12 CPU-s (.0034 CPU-h) and 1.9 GiB peak RSS vs 3 CPU-s and 1.1 GiB for loading and authenticating. Project each of the 823 endpoints once. Reuse 38151 activations algebra, receipts and 38146 roster. Print aggregates and chosen example in the job log, write results here. Zero new data products or GPU.
