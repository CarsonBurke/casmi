---
idea: late-interaction-judge
title: Late-interaction judge: score the whole database, not a shortlist
status: open
since: 2026-11-09
pitch: a cached spectrum-blind candidate tower plus one or two peak-atom layers scores every same-formula structure of the 91M, not a shortlist
topics: retrieval-recall, architecture
---

# Late-interaction judge: score the whole database, not a shortlist

## Claim

**Late-interaction judge: score the whole database, not a shortlist**. A candidate tower that never sees
the spectrum can be run once per structure and cached (atoms and a few pair summaries per molecule); the
spectrum is encoded once per query; one or two layers of peaks x atoms attention decide. Scoring is then
a small head over cached tensors: every same-formula structure of the 91M per query instead of 500, which
removes the shortlist cut and retrieval misses, and training sees hundreds of rivals per step for the
price of 16 now.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## First test

- Fails if: interaction that late cannot tell isomers apart; test against the full judge on the same rivals.

## Attempts

### 2026-11-12: notepad status tag (migrated)

The notepad marked it `[building: design Revisions 4-5]`. No result was recorded.

Failure locus: pending
