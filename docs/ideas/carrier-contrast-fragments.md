---
idea: carrier-contrast-fragments
title: Infer fragments from controlled carrier changes
status: open
since: 2026-11-28
pitch: Use independent acquisitions of the same unknown under different ion carriers to identify fragment compositions and charge sites.
topics: formula-adduct, forward-model, c3-absent-truth
---

# Infer fragments from controlled carrier changes

## Claim

Infer a fragment graph by tracking complementary product ions when the same unknown is measured
under different precursor carriers. A carrier perturbation distinguishes fragments that hold it
from fragments that keep their original ion mass. Combine the resulting constraints with precursor
formula and open graph generation. Observations of the same fragmentation mechanism in admitted
measured structures can transfer to a query that has only one acquired carrier.

## Attempts

### 2026-11-28: Same-query carrier availability

A generous mass-compatible same-domain census yields just 15/193 z_np V5 misses and 36/416
W1 C3 parent misses with different carriers. Every z_np witness is a proton/sodium pair.
A mandatory paired-carrier generation route has less than +.006 board upside at .30
conditional RR. This does not test transfer from measured carrier pairs to singly acquired
queries.

Failure locus: inputs

[Acquisition coverage](../experiments/2026-11-28_ideate-reach_cross-carrier-coverage.md)
