---
idea: af3-training-practice
title: AlphaFold 3 training-data practice
status: open
since: 2026-11-11
pitch: cluster-weighted sampling, staged crops, per-ability checkpoint selection and surgical cross-distillation
topics: training-recipe
---

# AlphaFold 3 training-data practice

## Claim

From the AlphaFold 3 mapping (2026-11-11, lead).

Training data practice: cluster-weighted sampling (by scaffold cluster size), staged training with
larger "crops" late (here: larger candidate sets / more spectra per query), checkpoint selection on a
weighted mix of cell metrics with per-ability resampling when one ability overfits. Cross-distillation
against hallucination: training on other models' outputs to fix a specific failure mode (not to imitate).

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-11: first-principles review (architect-wild, read-only; an argument, not a measurement)

Verdict: keep.

Failure locus: review
