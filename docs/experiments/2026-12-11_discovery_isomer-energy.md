---
date: 2026-12-11
line: discovery
arm: isomer-energy
status: running
result: unknown
topics: inverse, training-recipe, neural-ranker, retrieval-recall
code: src/casmi/inverse/isomer.py
---

## 2026-12-11 · Go back to measured spectra and whole structures

[38018](2026-12-11_discovery_rank-interaction-oracle.md) gives .835579 on 839 even with privileged choice over 14 readers. [38022](2026-12-11_discovery_rank-interaction-grade.md) lost ten member firsts on the same 29 observations. [38015 and 38028](2026-12-11_discovery_refit-model-catalogue.md) show .50233 when choosing among real catalogue competitors, with a nearest-rival win rate of .57703 on 1,032 close examples. [Earlier sampled training proposal](2026-11-20_recall_arms.md) sampled a mass window. [Training support](2026-12-11_discovery_refit-model.md) had 70,902 unique owners on 18,957 formulas. Test whether those training lists hid the essential competition.

[Isomer energy](../ideas/isomer-energy.md), first attempt. Catalogued candidates only, true composition provided, all outcomes on the existing TRAIN complement. No historical release head. No caller may train on the 18,038 receiver outcomes or select checkpoints by them. The new catalogue control differs from the authenticated joint recipe by adding sampled catalogue alternatives to the same-formula conditional loss. Preserve the global symmetric retrieval loss and molecular fingerprint auxiliary task. Correct sampled mass by eligible catalogue size over valid draw count. The partition estimate is unbiased for simple uniform sampling, its logarithm is biased, and the retained in-batch positives remain a subsample. No supervised training example is allowed as a false negative from the external draw. The receiver catalogue read compares every available candidate.

Contrast changes how candidate evidence is represented. It ranks with separate learned reliability for four structural fingerprints and eight residual structural channels. Each comparison of the explicit structure bits cancels every shared bit exactly before numerical rounding, including when fingerprint sizes differ. The structure embedding can capture conjunctions. Sum energies as one transitive model and train on all alternatives in the list. This represents a choice among a supplied formula's identities. It does not infer a formula, generate novel graphs, or solve open-set posterior normalization.

**Forecast before outcomes.** Joint baseline .50233. I predict catalogue .5310, contrast .5380, nearest ≥.80 pair accuracy .589 catalogue and .610 contrast, close-only RR difference +.009 for contrast versus joint. A gain on the overall catalogue read with no improvement against nearest rivals would point to broader selection gains. Use the matched lower-cost control to attribute observed changes. No leaderboard conversion. External judge and fit declare their own resources, exact bindings and paired inference.

**Cost.** CPUjob 1 CPU 2G 31s, synthetic functional and gradient checks only. Estimate 1–6 CPU-s, .47 GiB RSS, minimum .8 CPU-s / .3 GiB for torch. No standalone GPU work here. Producer profiles train-only inputs under mlq and gpuscope. Initial allowance 195 GPU-s for two fits and a profile, judge 100 GPU-s, recorded separately.
