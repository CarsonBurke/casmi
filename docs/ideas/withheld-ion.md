---
idea: withheld-ion
title: Infer fragment assignments using the evidence of every other measured ion
status: open
since: 2026-12-12
pitch: Let all physical assignments revise one another through shared bond endpoints, with exactly zero direct self-support even when many trajectories lead to the same peak.
topics: architecture, inverse, forward-model
---

# Infer fragment assignments using the evidence of every other measured ion

## Claim

Make each observed product ask which other products implicate the same attachment and which support the complementary fragment. Form the conditional posterior over competing primary, chain and cyclic paths. Send messages through the two directed bonds that delimit each product. A peak with many possible physical explanations must never be able to provide its own corroboration via any of them. A learned, separable kernel of two observations that vanishes on the diagonal makes this possible in linear work. Use the sums of content and content times observation features for every directed endpoint. Subtract the recipient feature times the summed content. Even if several paths predict that peak, their direct contributions vanish. Preserve both orientations and let the molecule be revised over several rounds. Make subsequent search request the missing sites where the observed evidence cannot be accounted for.

## Attempts

### 2026-12-12: Coherent alternatives

[Withheld ion](../experiments/2026-12-12_discovery_withheld-ion.md) tests a single exact centered information update, with global and metric controls.

Failure locus: pending

### 2026-12-12: Measured 39425 and 39484

[Attribution and raw grades](../experiments/2026-12-12_discovery_withheld-ion.md). The extra channel learned useful volume, but historical first-place changes lost three net and the raw change was unresolved. The training objective compared one composition at a time.

Failure locus: training-signal
