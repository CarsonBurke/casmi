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

### 2026-12-11: Predict withheld mass and choose which list to expand

[Half-list training](../experiments/2026-12-11_v35_nested.md) hides half the candidates before encoding, holding the full teacher fixed. The event target is the sum of full teacher probabilities over hidden candidates, averaged with the hard absence label. On 2,998 measured choices [the independent judge](../experiments/2026-12-11_v35_nested-grade.md) found .161603 vs .162481 event log loss. Revealing a quarter of lists by the learned scores gave .731432 RR vs .609504 at random, with matching width budgets. Hard supervision tied that result. The conditional ordering was frozen.

Failure locus: comparison. Every missing answer was guaranteed to be present on expansion. In real search an accurate outside estimate can direct the budget to cases the generator cannot solve. Test action-specific recovery and displaced answers under a genuine open-support process.
