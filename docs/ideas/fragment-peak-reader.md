---
idea: fragment-peak-reader
title: Read structures by matching the measured spectrum to their fragments
status: open
since: 2026-11-28
pitch: "Rank isomers by which fragments explain their observed peaks and which expected fragments are missing."
topics: architecture, forward-model, neural-ranker
---

# Read structures by matching the measured spectrum to their fragments

## Claim

A spectrum reader can distinguish isomers by identifying which candidate
subgraphs could produce each observed ion at the measured collision energy.
The reader learns to assign the observed intensity to compatible fragment
structures, penalize expected ions that are absent, and account for ions
that need rearrangements beyond the enumerated cuts. Train this decision on
exact-identity rivals so that the same observations can arbitrate between
catalogue candidates and newly generated structures.

## Attempts

### 2026-11-28: Native reader preflight

The [Arm A implementation](../experiments/2026-11-28_specworld_specreader-frag.md)
uses sparse formula-grouped attention over native fragment origins and
a soft all-fragment path. Matched ions explain peak intensity, and
unobserved valid variants contribute missing expected fragment mass.
The full-peak packed update replay measured 11.24 ms and 70.72% warm GPU
activity across 4,096 updates on 64 V4 owners.

Failure locus: data. The current archive leaves three-cut
overflow drawings and the full training proposal pools unresolved.
The profile measures execution on the legacy-rival slice. Ranking
accuracy and shortcut behavior on the frozen panels remain open.
