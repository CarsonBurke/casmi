---
idea: conditional-generation
title: Conditional generation instead of enumeration
status: open
since: 2026-11-11
pitch: a cheap structure generator (edits or diffusion over graphs, seeded from retrieved neighbours) on an expensive spectrum trunk, sampled widely and ranked by the scorer, reaches truths no database or exchange holds
topics: generation
---

# Conditional generation instead of enumeration

## Claim

From the AlphaFold 3 mapping (2026-11-11, lead).

Conditional generation instead of enumeration. AF3's generator is a cheap module conditioned on an
expensive trunk, sampled many times and ranked by the confidence head ("5 seeds x 5 samples, top
ranked"). Analogue: a structure generator (edit/diffusion over graphs, seeded from retrieved neighbours,
like templates) conditioned on the spectrum trunk, sampled widely, ranked by the scorer. Attacks the
truths no database or exchange reaches.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-11: first-principles review (architect-wild, read-only; an argument, not a measurement)

Verdict: drop (reach is seed-limited, M4).

Failure locus: review
