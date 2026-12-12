---
idea: marginal-ion-yield
title: Infer the unknown fraction of detectable fragments jointly with the structure
status: open
since: 2026-12-12
pitch: Integrate the latent observation conditions of every scan before comparing structures, so the lack of a fragment matters exactly as much as the instrument could have detected it.
topics: architecture, inverse, forward-model
---

# Infer the unknown fraction of detectable fragments jointly with the structure

## Claim

The number of physically allowed ways to make a product and the fraction of observed ions those ways explain are different quantities. A structure with a hundred alternatives may direct nearly all signal into a few channels. Infer latent fragmentation yield and the reliability of each measured peak jointly with the physical origin of that signal. Integrate the possibilities across all competing structures and steps. Use repeated measurements of the same mass, neutral loss and complementary products across changes of energy and carrier to infer these shared latent variables. Train the model to price detection and missing evidence on actual opportunities even on a new scaffold.

## Attempts

### 2026-12-12: Overdispersed matched fraction

[Yield reader](../experiments/2026-12-12_discovery_yield-reader.md) learns the measured response to multiple paths, latent yield, and repeated marks across one bundle of scans.

Failure locus: pending

### 2026-12-12: Conditional gains and formula losses

[39313–14 and 39338–39](../experiments/2026-12-12_discovery_yield-reader.md) improved supplied order and upstream NLL. Historical 550+ structure NLL fell by .161 but wrong-formula NLL rose by .578. The heavy loss remained. Under the fitted objective there are no alternative compositions at training time. This implementation cannot directly supervise cross-formula evidence.

Failure locus: negatives
