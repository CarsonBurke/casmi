---
idea: ion-depth-projection
title: Read ion trajectories along the measured depth of fragmentation
status: open
since: 2026-12-12
pitch: Recover which products emerge and disappear as the observed fragmentation proceeds, and search by those paths.
---

# Read ion trajectories along the measured depth of fragmentation

## Claim

Two molecules sharing a fragment inventory can produce it by different pathways. Read each measured scan as a distribution of retained and lost mass. Infer a common reaction coordinate from that distribution across instruments, then recover trajectories of specific ions, including intermediates which disappear as their descendants emerge. Match a structure to these trajectories by learning its fragmentation pathways and charge migration. The same sufficient statistics can drive database retrieval and constrain which parts a missing structure must contain.

## Attempts

### 2026-12-12: Low-order trajectory in nominal mass space

[Ion depth](../experiments/2026-12-12_discovery_ion-depth.md) adds a centered depth moment and a mean of compressed scan measurements to Duplex.

Failure locus: pending.

### 2026-12-12: 41089 comparison

[41089](../experiments/2026-12-12_discovery_ion-depth.md) found depth −.00317 against the pooled scan mean on the common supplied inventory, +.00212 joint. Neither simultaneous interval excludes zero.

Failure locus: unexplained. The scalar, attenuated and charge-agnostic summary could collapse a nonlinear pathway and conflate different acquisition types.
