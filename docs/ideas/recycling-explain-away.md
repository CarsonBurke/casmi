---
idea: recycling-explain-away
title: Recycling: analysis by synthesis
status: open
since: 2026-11-11
pitch: feed the top candidates' predicted spectra, or the peaks they leave unexplained, back into the trunk and rescore: iterative explain-away of near rivals
topics: architecture
---

# Recycling: analysis by synthesis

## Claim

From the AlphaFold 3 mapping (2026-11-11, lead).

Recycling / analysis-by-synthesis. Feed the current top candidates' predicted spectra (or the residual:
measured peaks the top candidate does not explain) back into the query trunk and rescore; train with
random number of cycles and stop-grad as AF2/AF3. Iterative explain-away for the near-rival case.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-11: first-principles review (architect-wild, read-only; an argument, not a measurement)

Verdict: drop (one candidate's residual is its likelihood).

Failure locus: review
