---
idea: response-judge
title: Judge one-spectrum structural responses independently
status: open
since: 2026-12-11
pitch: Make it difficult for a model to appear to recognize a structure by distinguishing a pair only when both acquisition margins are visible.
---

# Judge one-spectrum structural responses independently

## Claim

Split pairwise evidence into a response to the measured structure and a persistent preference for one drawing. Hold out whole formula and skeleton components, verify the independently computed reference margin for every scan, and require a gain on one-spectrum predictions with overlapping chemical evidence. This distinguishes improved identification of unknown structures from assignment of two known measurements and allows direct investigation of which mechanism helped.

## Attempts

### 2026-12-11: Matched structural responses and raw FoldA controls

[Response judge](../experiments/2026-12-11_v33_response-judge.md) independently verified the frozen 3,204-pair roster, local reference and signed margins. The full reader gained .14368 in one-scan accuracy on the 261 near pairs relative to local_query. Raw Forward achieved .84004, full .81513 and physics .83429. The no_edit reader gained .18008 over paths when given physical evidence.

Failure locus: comparison. Comparing only to local_query would conflate access to a strong physical predictor with learning a better decision. The matched raw controls do not establish additional discrimination from this reader. The same component split has already informed development and the timsTOF proxy confounds instrument and library.
