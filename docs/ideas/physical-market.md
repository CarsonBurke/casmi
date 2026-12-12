---
idea: physical-market
title: Learn molecular likelihood and formula odds on the actual competitors selected from a raw acquisition
status: open
since: 2026-12-12
pitch: Train one chemical response to allocate evidence both among molecular structures and among competing composition and carrier hypotheses, with a real possibility that no proposed structure is correct.
---

# Learn molecular likelihood and formula odds on the actual competitors selected from a raw acquisition

## Claim

A spectrum can suggest the right formula without identifying the best isomer. A structure can explain more peaks than its competitors because its formula and size permit more explanations. The model should explicitly estimate both uncertainties. Train on the measured competitors identified by its own search after excluding the training owner and its relatives from every supervised search dependency. Preserve the legal uncertainty over the parent and its carrier under which each proposal was made. Keep every failed retrieval as a measured observation. The optimal model assigns probability to every chemical answer and to all the alternatives that search has yet to find. Its uncertainty about the unsearched tail decides when to search again. Separate its confidence in which molecule fits within a formula from its confidence that this formula is right.

## Attempts

### 2026-12-12: Complete ranked competitions and shared activity

[Cross-formula](../experiments/2026-12-12_discovery_cross-formula.md) learns on the exact raw competition including all generated composition alternatives that reach 128 slots. Test conditional-only, complete, complete without database flags, observed misses, and marginalization over total activity only at the formula level.

Failure locus: pending

### 2026-12-12: Competing formulas constrain the absolute level

[39845–39874](../experiments/2026-12-12_discovery_cross-formula.md) controlled for training nominations. Removing the wrong-formula mask added .02151 [.00416,.03887] historical raw and .00661 [−.00108,.01430] on 1,438. Historical formula NLL .828→.293. Same-formula supplied joint cross−repeat −.000211. This identifies a missing training contrast. The remaining same-formula limitation requires evidence beyond absolute calibration.

Failure locus: none
