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

### 2026-12-11: Omit correlated evidence in the catalogue inverse

[38194 and 38204](../experiments/2026-12-11_discovery_round-fit.md) measured .52534 vs .52845 RR@25 and 37 vs 46 strict both-right among 169 matched representative pairs. Real scan subsets reached .53135 and 40. Neither estimated change in RR resolved under simultaneous inference.

Failure locus: training-signal. The channel masks remove correlated observations without preserving physical complementarity or modeling why a channel disappeared. Acquisition subsampling retains those correlations. Neither is an isolated measurement of generator conditioning.
