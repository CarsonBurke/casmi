---
idea: spectral-graph-contrast
title: Learn which graph relations explain changes between measured spectra
status: open
since: 2026-12-11
pitch: Train one reversible graph and spectrum model on local differences between real isomers, with ambiguous fragment assignments retained through relational updates.
topics: architecture, forward-model, generation
---

# Learn which graph relations explain changes between measured spectra

## Claim

The same structural change should predict the change in measured ion behavior and be recoverable from that change. Remove the distinguishing bonds of related isomers to form one shared partial graph. Predict its alternative completions from each spectrum and the signed change in ion occurrence and intensity from the alternative graphs under matched acquisition. Share the state linking atom pairs, fragment alternatives and peaks. Train on real rival graphs and the model’s own incorrect completions. Preserve multiple explanations through relational updates and marginalize equivalent completions into one metric key. This unifies judging a proposed structure and inventing a better one.

## Attempts

### 2026-12-11: Joint candidate and peak evidence

[Recycled V35](../experiments/2026-12-11_v35_relation.md) preserved a relation between competitors through shared observed ions. On 530 ambiguous measured comparisons recycled minus independent was +.002516 [−.001385,+.006733]. On 845 strict development decisions it was −.004476 with a simultaneous interval of [−.012043,+.003090]. The paired architecture can separate identical marginal counts in a constructed example. This attempt supplied already reduced ion explanations and a complete-choice label, without alternative fragment assignments or local covalent labels.

Failure locus: inputs

### 2026-12-11: Exact supervision of the hidden bond

[Bridge supervision](../experiments/2026-12-11_discovery_bridge-supervision.md) canonicalized two unmarked pieces and scored exact product membership after adding a bond. In one constructed example two answer populations share both endpoint marginals. A joint head had maximum gradient 1/3 versus below 1e−14 for an additive head. Representative and raw marginal losses can have identical parameter gradients when symmetry is already enforced, while equal-action normalization can favor products reachable by more paths. This used synthetic channels and supplied pieces. Real spectroscopic separation, masked-graph support and blind repair remain unmeasured.

Failure locus: inputs

### 2026-12-11: Marginalize all valid one-bridge reconstructions

[37772](../experiments/2026-12-11_discovery_bridge-marginal.md) checked all 1,024 labelled five-vertex graphs. A four-carbon chain can result from three physical bond cuts and two distinct fragment pairs. The loss sums probability over the actual generating events, with exact derivatives even for a lone alternative. Ring closure and generation of the pieces remain outside this loss.

Failure locus: implementation
