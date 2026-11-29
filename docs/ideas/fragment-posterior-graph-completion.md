---
idea: fragment-posterior-graph-completion
title: Compose complete graphs from a posterior over spectral fragments
status: open
since: 2026-11-28
pitch: Infer alternative overlapping subgraphs from observed product ions and infer a complete molecular graph jointly with the precursor formula.
---

# Compose complete graphs from a posterior over spectral fragments

## Claim

Infer a distribution over overlapping molecular subgraphs from observed product ions and their relationships across acquisitions. Complete a molecular graph jointly with its precursor formula, allocating probability over competing subgraph explanations and a branch with no committed anchor. Use admitted structure graphs to propose chemically coherent missing pieces and to price the complete graph. Infer attachment and bond alternatives from the same measured spectrum. The graph search can combine fragments from different families and introduce bonds and atoms absent from any complete reference structure.

## Attempts

### 2026-11-28: Admitted donor and spectral support census

Only 2/193 clean V5 K48 z_np misses have a witnessed ≤6-edit path among their four closest
admitted Morgan neighbours. The exact nearest graph over the full roster remains unresolved.
Forward-v4 explains 78.17% of TIC with the known truth and reserved formula ranking reaches
148/193 misses within five. Those results bound donor-local repair and show mass feasibility
where the full graph is still absent. A spectral-localization control is needed before building.

Failure locus: inputs

[Admitted NP support](../experiments/2026-11-28_ideate-reach_admitted-np-support.md)

### 2026-11-28: Residual exact-core localization challenge

Among 131 z_np misses outside V5 K48 and MassSpecGym with the correct formula in the
five-slot menu, spectral and mass-only top-five exact cores each reach two, on disjoint
queries. One spectral core has a one-cut witness. Right-spectrum formula routing still
gains 5.69 pp [1.48, 10.57] on the wider 123 matched residual bags. This drops the
mandatory exact measured-anchor variant and leaves graph localization conditional on
formula as the deciding read for the soft variant.

Failure locus: inputs

[Matched localization challenge](../experiments/2026-11-28_ideate-reach_fragment-localization-challenge.md)

### 2026-11-28: Nested origin test at equal marginal peak support

Fixed common-loss edges and fitted-to-neither-spectrum elemental origin controls
qualify only 13/131 routed z_np misses. Same-formula drawing-pair accuracy is .423
right versus .554 matched foreign, delta −.131 [−.465,+.231]. The spectrum supplies
too few qualifying relations under this rule for a standalone lane. A broader
generation objective can still use ambiguous, partly matched observations.

Failure locus: inputs

[Nested origin test](../experiments/2026-11-28_ideate-reach_nested-fragment-localization.md)

### 2026-11-28: Weak-ion matches on fixed local graph rivals

Only 21 of 131 routed residual queries provide matched right and foreign views
with masses in ranks 41–128. The exact mass support adds +.021 [−.084,+.127]
pair accuracy and −.018 after the nominal density control. Sparse coverage
caps the standalone branch. This assay leaves earlier learned weak-peak
signal on W1 isomers and other ways to represent ion-channel evidence open.

Failure locus: inputs

[Weak-ion locality](../experiments/2026-11-28_ideate-reach_weak-ion-locality.md)

### 2026-11-28: Same-carrier complementary fragment cuts

Protonated scans support a true complementary one-cut pair for 11
routed residuals and a rival pair for 13. Four have at least one
truth-only comparison. Right-minus-foreign accuracy is +.0036
[−.0236,+.0297]. Independently paired scans add zero true query
coverage. This leaves complementary product observations available
as optional channel constraints without a hard-anchor justification.

Failure locus: inputs

[Same-carrier complement](../experiments/2026-11-28_ideate-reach_same-carrier-complement.md)
