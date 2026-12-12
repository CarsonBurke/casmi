---
idea: prospective-np-replay
title: Measure discovery on previously unseen natural-product chemistry
status: open
since: 2026-12-11
pitch: Build physical development populations from acquisition and chemistry alone, isolate the same unfamiliar series throughout fitting and retrieval, and compare search under genuine catalogue absence.
---

# Measure discovery on previously unseen natural-product chemistry

## Claim

Discover structures where actual spectra are available but prior models and searchable inventories have weak support. Pair naturally missing structures with chemically comparable hidden and visible catalogue members. Blind the scorer and proposer to labels, log every unsupported route, and reserve the last word on transfer for independent source families.

## Attempts

### 2026-12-11: Isolate a fresh acquisition and chemistry cohort

[Far panel](../experiments/2026-12-11_discovery_far-panel.md) supplies 159 naturally missing targets, 324 hidden members and 256 controls in a measured-only environment with all members of each query's analogue class removed from training and donor roles. The existing Writer includes 602 direct positives and cannot establish transfer on this set. The new population tests structural generalization across training sources. The source has no timsTOF measurements after the enrolled NP proxy and non-e180 restriction, leaving an independent instrument transfer test open.

Failure locus: comparison

### 2026-12-11: Natural absence under a held source

[Natural incidence](../experiments/2026-12-11_discovery_natural-incidence.md) predicted 9.19 absences vs 159 from a held GNPS group, AUROC .54463 [.47808,.61128]. A [new panel design](../experiments/2026-12-11_board_panel-feasibility.md) has sufficient broad-chemistry capacity after exclusion and refitting.

Failure locus: comparison. Natural absence is concentrated in one source and most held NP-like absences lack support under the strict historical V34 acquisition definition.
