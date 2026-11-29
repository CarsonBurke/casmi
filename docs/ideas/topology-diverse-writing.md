---
idea: topology-diverse-writing
title: Allocate structure draws across graph topology modes
status: open
since: 2026-11-28
pitch: Infer a spectrum-conditioned distribution over cycle count, unsaturation placement and branching, then reserve generation effort for distinct topology modes.
topics: generation, c3-absent-truth
---

# Allocate structure draws across graph topology modes

## Claim

Spend generator compute first on uncertainty about whole-graph topology. Infer a distribution over
the partition of formula-derived unsaturation into rings and multiple bonds and over the location
of those bonds and branches. Write across competing topology modes with budget proportional to
their uncertainty and proposal supply. Posterior graph generation inside each mode preserves
open support for structures absent from every catalogue.

## Attempts

### 2026-11-28: Formula-conditioned ring allocation gate

The true cycle-rank class is already represented on 144/152 well-filled clean z_np
K48 misses and 115/121 well-filled misses outside both V5 and MSG with a correct
top-five formula. Among formula-supported z_np, the Writer modal count beats the
formula-only admitted NP modal count by 51/127. A count quota has too few new classes
to explain the missing exact graphs. Finer topology and localization remain open.

Failure locus: objective

[Ring allocation record](../experiments/2026-11-28_ideate-reach_formula-topology.md)

### 2026-11-28: Exhaustive draw support before the shortlist

The raw clean z_np draw curve reaches 7, 9, 14 and 15 of 204 truths at 64, 128, 256
and 512 attempts. Four raw exact keys lie outside the final K48 shelf. Reserving
eight or sixteen early candidates recovered neither the previously evicted keys
nor any final-shelf misses. Allocation can matter during creation, but this tape
has too little exact support for a broader reordering rescue.

Failure locus: budget

[Frontier census](../experiments/2026-11-28_ideate-reach_raw-draw-frontier.md)
