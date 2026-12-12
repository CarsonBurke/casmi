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

### 2026-12-12: Omitted inventory and exact price bound

[41770–92](../experiments/2026-12-12_discovery_inventory-inference.md) identifies the dominant represented inventory in 95/96 synthetic 400-owner mixed campaigns. Dropping the full source still puts .7695 of the mass on other named sources. W1, H1 and NP500 log mass gains +.149 to +.248 nats coincided with absolute conditional RR changes below .0003.

Failure locus: inputs. Selection and score scale are both limiting. Composition adaptation can improve a broad background or compensate for an unmodeled inventory. The same changes need not transfer to the likelihood of an isomer conditional on formula. At half-log scale even choosing a different ideal source against every challenger permits at most +.00215 W1, +.01314 H1, +.00276 NP500 on these fixed eligible schedules.
