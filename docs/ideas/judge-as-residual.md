---
idea: judge-as-residual
title: Judge as a residual
status: open
since: 2026-11-09
pitch: train the judge's logit on top of the fixed forward and inverse scores, so every gradient goes to what they get wrong
topics: neural-ranker
---

# Judge as a residual

## Claim

**Judge as a residual.** Train the judge's logit on top of the fixed forward and inverse scores of each
candidate, so every gradient goes to the queries those get wrong and the fused ranking is what is
optimised. Needs the reference scores on training candidates out of sample (the inverse model has seen
the training truths), e.g. by folds.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts
