---
idea: joint-token-cross-encoder
title: One joint token set: candidate atoms and query peaks
status: open
since: 2026-11-11
pitch: candidate atoms and query peaks as one token set with a fragment-match pair channel: a pairformer cross-encoder for the top rows
topics: architecture, neural-ranker
---

# One joint token set: candidate atoms and query peaks

## Claim

From the AlphaFold 3 mapping (2026-11-11, lead).

One joint token set ("complex"): candidate atoms + query peaks as tokens, atom-peak pair channel seeded
by "atom is inside an enumerated fragment whose formula matches peak u" (like AF3's token_bonds channel),
Pairformer over the union for the top rows. A cross-encoder with a structured pair prior instead of a
factorised dot product. Expensive, so top rows only (the judge's place), but potentially the strongest
reader of near-isomer differences (98 % of the near-pair deficit is relative intensity of shared peaks).

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-11: first-principles review (architect-wild, read-only; an argument, not a measurement)

Verdict: late, small residual (judge J/JD .174 alone, +.009 beyond forward+inverse).

Failure locus: review
