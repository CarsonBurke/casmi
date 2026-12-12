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

### 2026-12-12: Matched internal ambiguity on cross-formula rows

[39946–40018](../experiments/2026-12-12_discovery_path-ladder-virtual.md) recover oriented neutral measurements on 85,554,696 cross-formula cuts. A separate rate discount counts only primary transitions with exactly the same bond order and elemental inventories within a drawing. The projections and first-order log counts agree with direct gathers on all required order types.

Failure locus: inputs. Matching formula and order identifies duplicate theoretical opportunities, while different theoretical opportunities can still give the same measured mass after H transfer. No discrimination result follows from the projection itself.

### 2026-12-12: Mixed FIT and deployment-only transition substrate

[40262, 40317 and 40339](../experiments/2026-12-12_discovery_path-context-deploy.md) attached 82,677,166 anonymous B4 same-scan assignments using 8,097,824 nonempty oriented vectors and one zero. Direct ungrouped signatures reproduced every byte on 246,789 screened cuts.

Failure locus: inputs. Exactly shared zeros preserve the original measured channel. The matching rule still observes only the retained 96 slots in each acquisition. No deployment effectiveness result was measured.
