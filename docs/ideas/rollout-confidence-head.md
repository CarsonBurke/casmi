---
idea: rollout-confidence-head
title: Confidence head trained on the model's own rollouts
status: open
since: 2026-11-11
pitch: a head trained on the model's own candidate lists predicts each candidate's distance to the truth: graded targets on near rivals
topics: training-recipe, neural-ranker
---

# Confidence head trained on the model's own rollouts

## Claim

From the AlphaFold 3 mapping (2026-11-11, lead).

Confidence head trained on the model's own rollouts (stop-grad). Analogue: generator + scorer produce a
candidate list at current weights during training; a head predicts each candidate's binned distance to
the truth (MCES / Tanimoto bins, like PAE/PDE bins), not just a softmax label. Graded targets give
gradient on near rivals that a one-hot softmax spends almost nothing on, and it is self-generated hard
negatives by construction.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-11: first-principles review (architect-wild, read-only; an argument, not a measurement)

Verdict: survives as self-mined hard negatives; distance bins auxiliary at most.

Failure locus: review

## Revision 2026-11-27

The user (2026-11-27), on AF3: its generator is a diffusion model trained by supervision, and its confidence head is
trained on its own sampled outputs by supervised regression on how wrong each sample was, not by RL. They called
this route "quite promising. We don't have to do RL".

So, at full strength: sample from the current generator (`one-step-deep-generator`) and pool the samples with the
database shortlist. Regress each sample's distance to the truth (MCES or Tanimoto bins, plus exact key match),
stop-gradient into the generator. Rank the whole pool with that head. It gives graded supervision on exactly the
near misses the generator makes, it is self-mined hard negatives by construction, and its targets come with the
data, so there is no reward model or policy gradient to destabilise.
