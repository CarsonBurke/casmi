---
idea: novel-local-transduction
title: Measured mass directs a reversible local graph transducer
status: open
since: 2026-12-12
pitch: Search a catalogue at precursor masses offset by exact graph changes, then localize those changes by which observed ions the unedited graph explains and which require a shifted subgraph.
---

# Measured mass directs a reversible local graph transducer

## Claim

A missing connectivity and a missing molecular formula can both have many nearby catalogue witnesses. Each reversible local graph edit fixes a neutral mass difference independently of its location. Invert that arithmetic on measured precursor channels to retrieve graphs at the *other* mass, even when no known molecule has the target formula. Compute the joint distribution of precursor, parent, edit and location from the query. The spectrum can anchor conserved parts through ions that should stay put. Shifted or broken ions then distinguish locations. Embed the written products with the same structure model used for retrieval. Collapse all paths ending at one physical identity and keep uncertainty on unsearched paths. Learn graph edits compositionally, so a missing ring, heteroatom pattern or side chain can be explained by more than one step without requiring a donor fragment with that connectivity.

## Attempts

### 2026-12-12: Reversible drawing census

[Exposed-development witness audit](../experiments/2026-12-12_discovery_novel-witness.md) measures the coverage available from single local moves and the incremental support over 39020.

Failure locus: pending

### 2026-12-12: Reversible support result

The [audit](../experiments/2026-12-12_discovery_novel-witness.md) found exact parents for 97/97 masked NP, 78/141 masked E180 and 23/89 naturally unindexed. Thirteen of fifteen newly supported natural misses have an unindexed formula. Parent availability has a large gap across sources.

Failure locus: inputs

### 2026-12-12: Shifted parent retrieval

[Blind parent retrieval](../experiments/2026-12-12_discovery_novel-parent.md) uses measured mass with physical edit differences before any target formula lookup.

Failure locus: pending

### 2026-12-12: Blind shifted-parent retrieval result

[39492](../experiments/2026-12-12_discovery_novel-parent.md) reached seven naturally unindexed molecules without indexed target formula, 30/97 masked NP and 3/141 masked E180. Weighting each path by reciprocal number of possible location outcomes increased writer RR .07682→.14122 on masked NP. Truncating parent proposals before integrating graph support missed 65 of the 95 curated NP possibilities or more, subject to alignment between literal and metric equivalents. Constant source odds produced no new historical integrated firsts.

Failure locus: inputs
