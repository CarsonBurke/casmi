---
idea: graph-event-posterior
title: Infer molecular identity by resolving structural alternatives at every level
status: open
since: 2026-12-11
pitch: Use one normalized posterior for every partial molecular graph, with each observation updating odds among its possible completions.
topics: architecture, generation, retrieval-recall, neural-ranker
---

# Infer molecular identity by resolving structural alternatives at every level

## Claim

Treat a partial structure as the event that the correct metric key satisfies its constraints. At every disjoint structural split, learn a chemistry prior over children and how the measured bag changes their odds. A catalogue key is a fully resolved event. A novel structure is a completion of a less resolved one. Train the same state from both directions by enforcing that a parent’s probability is the sum of its disjoint children’s probabilities and that equivalent sequences of questions agree on the same final event. Learn whether a change in graph odds predicts a change in the distribution of an independent observation.

Use the catalogue and spectral library as indexed evidence for unresolved questions, with a branch for completions absent from memory. Train on whole keys even when retrieval misses. The [design review](../molecular-inference-2026-12-11.md) describes how this extends [open support](open-support-key-posterior.md) and [structural contrasts](spectral-graph-contrast.md).

## Attempts
