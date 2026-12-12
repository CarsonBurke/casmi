---
idea: internal-loss-likelihood
title: Use one oriented bond to predict both charged fragments and neutral steps between observed products
status: open
since: 2026-12-12
pitch: Recognize a substituent by the transitions it creates across multiple ion pairs even when no observed ion gives its mass directly, and require those transitions to cohere with the rest of the molecular explanation.
---

# Use one oriented bond to predict both charged fragments and neutral steps between observed products

## Claim

If a bond can shed a distinctive substituent from many larger fragments, the spacing of those fragments should be predictable from the bond even when none of the absolute masses has a short explanation. Recover the orientation and hydrogen exchange of that loss. Predict which direct ions and which secondary fragments can share that cleavage. Charge only the actually observable opportunities, so spectra without pairs incur no cost. Estimate the probability of spurious spacings from the actual alternative pairs and account for multiple routes with the same mass. At full resolution this should model a latent tree of charged descendants and the unresolved neutral losses jointly.

## Attempts

### 2026-12-12: Two paths for internal evidence

[Internal loss](../experiments/2026-12-12_discovery_internal-loss.md) compares conditioning the primary and two-edge mechanism on the loss direction with a dedicated probability for a witnessed internal transition. Use the same chemical state at the endpoint throughout.

Failure locus: pending

### 2026-12-12: Internal likelihood at 39724

[39802–03](../experiments/2026-12-12_discovery_internal-loss.md) raw +.00724 and historical −.00682, both simultaneous intervals include zero. Strong effects of removing or reversing observations at fixed weights. On 14,524 supplied rival pairs tied on assignment coverage, 82% also have identical sets of internal features ignoring direction. Exact endpoint and ion-pair identities remain unresolved.

Failure locus: inputs
