---
idea: reaction-memory
title: Read complementary ion populations as local reactions
status: open
since: 2026-12-12
pitch: Estimate conditional fragmentation and charge retention from repeated oriented chemical environments on other molecules, including observed failures to activate.
topics: forward-model, inverse, library-matching
---

# Read complementary ion populations as local reactions

## Claim

An unmeasured molecule can have a well-measured reaction program. Every observed precursor offers multiple routes to fragment ions. The same cut can leave a detectable charged fragment on either side, both across many molecular copies, or neither. A transferable reaction library should count each opportunity, then ask which endpoint retains charge and what complementary ions or subsequent products occur under the actual energy and carrier conditions. Index local oriented chemical environments, including both sides of the cut, then refine by distant charge sinks, competing reactions and the whole molecule. Reliable and ambiguous witnesses have different weight. Learn a transition kernel over these reactions conditioned on the measurement regime. Its likelihood can distinguish candidates with identical formula and nominal product support, localize changes in generated molecules and constrain structure search. It should still work when whole families are withheld and a donor pointing to a candidate identity is never seen.

## Attempts

### 2026-12-12: Comparable K1 bridge partitions

[First assay](../experiments/2026-12-12_discovery_reaction-memory.md) uses four whole-family exclusions, matched side masses, all four joint activation outcomes, and paired real offers.

Failure locus: pending
