---
idea: atom-unprior
title: Separate a spectral likelihood from the learned offer prior
status: open
since: 2026-12-12
pitch: Train spectral evidence on matched alternatives independently of the offer distribution and compose with any calibrated prior.
---

# Separate a spectral likelihood from the learned offer prior

## Claim

An inverse reader should recover how the measured peaks discriminate a structure from exact-mass alternatives irrespective of the structure source. Estimate conditional log likelihood ratios from matched spectrum–candidate exchanges in which molecule frequency cancels, including isomers and edited molecules. Then the calibrated prior from a new offer mechanism can be applied exactly once. A transfer to a different catalogue or writer need not cost the ion evidence the reader learned.

## Attempts

### 2026-12-12: Subtract the direct graph price from cumulative reader scores

[41577](../experiments/2026-12-12_discovery_atom-unprior.md) found Council residual
matched win rates .671/.672/.666 on W1/H1/NP500 after subtracting the graph price.
The .25 update lost .0033/.0088/.0110 RR to v13. Removing the entire global term and
protecting formula and origin slots produced +.0009/+.0011/−.0004.

Failure locus: comparison. The explicit graph term is only one route for a structure prior.
Both competition and global compatibility mix graph and spectrum. Next isolate spectral
identification by training and measuring same-formula spectrum swaps with balanced offers.

### 2026-12-12: Paired physical exposure intervention

[Atom placebo](../experiments/2026-12-12_discovery_atom-placebo.md) holds all encoded spectrum, graph and prior inputs and varies whether an ion can support a physical assignment.

Failure locus: pending.

### 2026-12-12: Train the physical coupling

[Atom coupling](../experiments/2026-12-12_discovery_atom-coupling.md) learns the evidence difference between correct peak-to-structure assignments and counterfactual rotations of the same observations. The chemical graph and measurements are identical in each contrast.

Failure locus: pending.

### 2026-12-12: Physical assignment controls

[41625](../experiments/2026-12-12_discovery_atom-placebo.md) physical contribution −.00219 W1, −.00810 NP500 vs +.00667 prospective. Against a mean of two rotations +.00200/−.00302/+.00125.

Failure locus: comparison. Preserving measured assignment availability while altering the associated ion embeddings changes the apparent contribution. Independent correction for opportunity does not establish calibration of spectral likelihood.

### 2026-12-12: Weak-ion contribution

[Atom weak](../experiments/2026-12-12_discovery_atom-weak.md) separates the physical contribution of lower abundance peaks to Triad from their presence in the encoded scan.

Failure locus: pending.
