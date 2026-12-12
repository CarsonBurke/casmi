---
idea: nested-slate-posterior
title: Train on nested candidate sets by conserving probability at fixed evidence
status: open
since: 2026-12-11
pitch: Teach the judge what search can recover by hiding and revealing groups of keys under a shared evidence state.
topics: architecture, decision-layer-2q, generation
---

# Train on nested candidate sets by conserving probability at fixed evidence

## Claim

Train one distribution over distinct metric keys and an outside event on paired views of the same query. Hold the observation and full evidence encoding fixed. Hide whole proposal families from the output, then reveal them. On the smaller view the outside probability must equal the larger view’s outside probability plus the probability of the newly exposed keys. Shared keys retain their mass. Learn the coarse prediction without seeing the hidden logits, supervised by observed truth membership and a stopped, coarsened full prediction. Include natural misses on both views.

Distil this into a search policy that predicts the incremental reciprocal rank of each available expansion before paying for it. A real search can uncover new explanatory evidence and revise all odds. Use the fixed-evidence identity only for output masking. Train search value from paired issued lists including losses on displaced truths. This realizes the [open-support posterior](open-support-key-posterior.md) under a fixed serving budget.

## Attempts
