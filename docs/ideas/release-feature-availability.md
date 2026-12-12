---
idea: release-feature-availability
title: Verify which decision features reach raw inference
status: open
since: 2026-12-11
pitch: Ground every release decision in the evidence actually available to the serving model, including the path each missing value took.
---

# Verify which decision features reach raw inference

## Claim

Give every decision feature a testable contract from raw inference to the exact conditional decision. Record when the comparison exists, which candidate supplied each input, whether a default replaced it, and its effective contribution after clipping. Compare those distributions on identical decision paths before assigning value to an offline improvement. This exposes missing or substituted evidence even when the final list looks plausible. A model can then learn reliable routing when a candidate has no measurement and use the best independent evidence available for each rival.

## Attempts

### 2026-12-11: Check v13 source evidence at raw inference

[Release feature audit](../experiments/2026-12-11_discovery_release-features.md) reproduced all 425,583 terminal scores on two archived traces. Rank and level reached all 816 W1 and eight H1 two-sided decisions. W1 inverse absence defaulted on 71, including 57 with a different covered member. The best hypothesis slot capped the earlier-release flag at 50/400 on v8 visible layouts. Conditional v13 bounds identified 39/40 ranks in an older visible rehearsal.

Failure locus: inputs. The v13 visible receipt records a stub. Earlier slots establish constraints and the H1 execution establishes availability on eight selected queries. Actual v13 source distributions across the visible set and hidden inference remain unobserved.
