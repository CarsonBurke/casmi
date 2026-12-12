---
idea: held-placement
title: Learn the exact placement of an edit on a measured donor
status: open
since: 2026-12-12
pitch: Resolve an exact structural edit from its donor and measured spectrum using competition among all legal products.
---

# Learn the exact placement of an edit on a measured donor

## Claim

A donor selected from measured spectra can carry most of the graph while localizing a single bond still decides the entire score. Train on every verified donor of actual absent and counterfactually omitted molecules. Enumerate all legal destinations, retain the complete drawing, merge symmetry and exchange-path duplicates, and learn a conditional distribution over exact products. Preserve the donor and the unchanged part of the observation while changing one placement. Match the resulting complementary fragment masses, transferable hydrogens and local environments under the same physical and inverse evidence on every rival. Treat the location posterior as a conditional factor of a single generative search. A method that also generalizes across chemically changed formulas can recover structures without any catalogue member at the measured composition.

## Attempts

### 2026-12-12: Conditional edit placement

[rel-placement](../experiments/2026-12-12_discovery_rel-placement.md) uses FIT-only witnesses to fix a known parent and edit type and asks whether the actual product is distinguishable from the full legal neighborhood.

Failure locus: pending

### 2026-12-12: Held conditional likelihood

[40290](../experiments/2026-12-12_discovery_rel-placement.md) learns product identity over all symmetry-collapsed legal alternatives. On FIT genuinely unlisted, nontrivial fixed donor questions, H 363 owners .48155→.59782 RR and formula-changing broad support 605 owners .74382→.83048. Removing all same-parent and same-formula downstream training examples yields .59289 and .82563. The first cut and separate Structure terms drive most of both gains.

Failure locus: inputs. Correct donor and operator were fixed by contact. Only 363 of 1,790 genuinely unlisted owners have H support and 672 have an unrestricted formula-changing parent at a known composition. Conditional probabilities are measured only on these paths. Determining which parents actually support novel molecules remains open.

### 2026-12-12: Marginalize the parent

[rel-branch](../experiments/2026-12-12_discovery_rel-branch.md) evaluates conditional product probabilities on every authorized donor alternative, with the correct contact unknown and no access to occupied positions during scoring. Compare exact support, fixed-list scoring and branch probabilities separately.

Failure locus: pending
