---
idea: conditioning-dropout
title: Conditioning dropout
status: open
since: 2026-11-11
pitch: drop each conditioning channel during training so every part of the model works alone and together
topics: training-recipe
---

# Conditioning dropout

## Claim

From the AlphaFold 3 mapping (2026-11-11, lead).

Conditioning dropout at p .2 (trunk dropped into the generator / confidence head) so each part is
usable alone; we have channel dropout in the judge, extend to every channel incl. the alignment stack.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-11: first-principles review (architect-wild, read-only; an argument, not a measurement)

Verdict: keep.

Failure locus: review
