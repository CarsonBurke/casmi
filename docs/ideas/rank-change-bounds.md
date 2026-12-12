---
idea: rank-change-bounds
title: Bound rank changes before observing the answer
status: open
since: 2026-12-11
pitch: Measure exactly how much changing a ranking can affect reciprocal rank for any possible answer, using only the submitted keys.
---

# Bound rank changes before observing the answer

## Claim

Before trusting a predicted gain on a different population, bound the realizable difference on the actual lists. Compute the change in reciprocal rank for every key appearing in either submission. Include zero for an answer outside both. The minimum and maximum are attained by legitimate choices of the answer under unrestricted query-level outcomes. These bounds are label free and apply at every hidden prevalence. A route with tiny possible gains cannot deliver a large improvement. The endpoints identify exactly which changed keys drive the stakes and which ranking changes are immaterial even when a score distribution shifts dramatically.

## Attempts

### 2026-12-11: Writer gate and global weights

[Portable issuance](../experiments/2026-12-11_discovery_arbiter-issue.md) found 9/845 first-place changes between global and gated weights. Mean top-25 overlap .87517. Without assigning any probability to the unknown keys, the possible mean RR change still spanned −.10412 to +.11408. This bounds what either list can buy. Estimating a direction without trusted labels would need additional assumptions about the true key.

Failure locus: comparison
