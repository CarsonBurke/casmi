---
idea: neighbor-adaptation
title: Learn local corrections from spectral neighbors and their hardest wrong answers
status: open
since: 2026-12-12
pitch: Convert supervised mistakes on nearby measured spectra into a local posterior update along the exact chemical distinctions their readers overlooked.
---

# Learn local corrections from spectral neighbors and their hardest wrong answers

## Claim

Two spectra that agree physically can reveal which mistakes a molecular reader repeats. Retrieve measured neighbors under full copying safeguards. Run the reader on the real competitions it faced for each neighbor, including generated structures that mimic the spectrum. Learn the correction which would have made the true molecular environments beat those alternatives. Transfer it only to compatible contexts and measured assignments in the new competition. Common chemistry that all the donor alternatives already possess should carry no residual evidence. The desired correction is a local change to the whole conditional distribution. Its strength should reflect effective independent local support, concentration of errors, uncertainty, acquisition mismatch and direction of transfer. A sufficiently expressive model can relearn an assignment law for each observed fragmentation family, use it to rank new members and send the same local constraints to the writer when the best structure is missing.

## Attempts

### 2026-12-12: Spectral kernel and out-of-fold menu gradients

[First transfer](../experiments/2026-12-12_discovery_neighbor-adaptation.md) applies one regularized local update to held and exposed receiver competitions using response contrasts in rooted graph environments.

Failure locus: pending

[41818](../experiments/2026-12-12_discovery_neighbor-adaptation.md) direct held truth vote .63418, gradient .51532, unattenuated contrast .59133. Direct W1 .30262 vs .25792, generated-only competitors .43720 vs .36595. Prospective .25 generated contrast +.00330 simultaneous [.000073,.00652].

Failure locus: inputs and objective. Weighting OOF mistakes discounts useful easy analogs. The hardest donor choices can involve entirely different chemistry. Match the actual altered environments in both competitions.

### 2026-12-12: Match both sides of the chemistry change

[Shared edits](../experiments/2026-12-12_discovery_neighbor-edits.md) asks whether actual cross-fitted K2 errors transfer between similarly altered competitors, including generated rivals.

Failure locus: pending

[41835](../experiments/2026-12-12_discovery_neighbor-edits.md) matched K2 error transfer .2783 vs .3545 raw vote on 93 W1 retained with an analogous mistake. 166 prospective .3288 vs .5141. Any candidate pair can be the repeated error.

Failure locus: alignment and evidence. The matched edit often involves the wrong pair and suppresses useful absolute support. Calibrate full graded similarity and assess the direction of transfer to distant families.

### 2026-12-12: Conditional odds by similarity and competition

[Direct calibration](../experiments/2026-12-12_discovery_neighbor-calibration.md) separates the information in retrieving a set of neighbors from their actual assigned match quality. Fit both a weak and a strong fixed reader correction and assess the direction of transfer by structural distance.

Failure locus: pending

[41865](../experiments/2026-12-12_discovery_neighbor-calibration.md) direct blind analog RR .6791 held, .5072 prospective and .2830 W1. K2 conditional lift +.00406 prospective, −.00062 W1. Distant W1 signs at chance and H1 negative even after reversing donor assignments.

Failure locus: chemistry and choice distribution transfer. Donor-bag familiarity can reverse between slates. Averaging over 14 competitors hides top-rival mistakes. Paired margins against generated choices warrant a reader trained on genuine generated competitions.
