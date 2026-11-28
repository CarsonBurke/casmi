---
idea: self-mined-hard-negatives
title: Hard negatives made by the model
status: open
since: 2026-11-09
pitch: the best wrong structures are the model's own near-misses; each round's decoys are the previous round's top wrong answers
topics: training-recipe, neural-ranker
---

# Hard negatives made by the model

## Claim

**Hard negatives made by the model.** Once a decoder exists, the best wrong structures are its own
near-misses (AlphaFold's confidence head is trained on rollouts). Each round's decoys are the previous
round's top wrong answers.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-28: Share Writer V5 rollouts with the SpecReader arms

The clean Writer decoded all 240,400 V4 owners. Its
1,115,174 exact-key negatives join same-formula V7 rivals
and one- to three-move edits in an 11,190,696-row shared
roster. Exact truth keys and V4 blocked keys are excluded.
Source bits preserve overlaps within the owner slates.

Failure locus: none. All four input partitions passed
independent admission. This build measures coverage and
cost. The three reader arms own the training and held reads.
[Shared roster record](../experiments/2026-11-28_ranker-union_specreader-hard-negatives.md).
