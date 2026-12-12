---
idea: inventory-from-precursors
title: Identify the sampled inventory from other precursor masses
status: open
since: 2026-12-12
pitch: Infer which physical collections supplied an unknown cohort using normalized full-inventory precursor distributions and transfer their odds to disjoint isomer competitions.
---

# Identify the sampled inventory from other precursor masses

## Claim

Every procurement channel samples a distinct distribution of molecular compositions. Estimate the composition distribution from each complete open inventory, including source size, overlaps, acquisition response, missing chemistry and uncertainty over carrier and neutral mass. Use the other queries' precursor measurements alone to infer the mixture of inventories that generated the cohort. Hold out the whole target formula neighbourhood, so an attractive spectrum match or highly named candidate cannot explain its own source. Separate sources only where the mass distributions identify their mixture.

Project this distribution back to the probabilities of specific compounds conditional on the target formula. Molecules that look equally natural and have the same public popularity can belong to very different inventories. The same independently inferred collection can favor a rare standard, identify a plausible missing structure and lower the odds of familiar catalogue entries. A cohort can thereby reveal selection odds even when each individual spectrum has no distinguishing evidence.

## Attempts

### 2026-12-12: Composition likelihood and isomer decisions

[Inventory inference](../experiments/2026-12-12_discovery_inventory-inference.md) tests source recovery under matched popularity, altered chemistry and omitted inventories before interpreting exposed cohorts.

Failure locus: pending
