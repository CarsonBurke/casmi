---
idea: novelty-belief
title: Know when the truth is not in the database
status: open
since: 2026-11-09
pitch: a calibrated per-query 'not in any database' belief sets how generated and database rows share the 25 slots and conditions the ranker
topics: c3-absent-truth, decision-layer-2q
---

# Know when the truth is not in the database

## Claim

**Know when the truth is not in the database.** A calibrated per-query "novel" probability decides how
generated and database candidates interleave in the 25 (novel-first scored .074, database-first .484;
the right answer is per query). The 25 slots as a portfolio: expected reciprocal rank under the
posterior, no slot spent on a duplicate under the metric's key. The same belief should condition the
ranker: the stage diagnostic (2026-11-10) shows the trees demote 73 of 149 pub C3 truths that a single
spectrum score ranks first, because their evidence for known compounds counts against truths that have
none. Two rankers (known, novel) mixed by the belief, or the belief as a feature with interactions.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-28: separate ranking confidence from search utility

At the same 342-request W1 budget, a low gap has −.00462
[−.02338,+.00825] reordering oracle difference versus low top
score. Low top score adds only +.00264 [−.00101,+.00602] in
the insertion oracle. Native confidence ranks difficult owners
but does not separate ranking errors from missing proposals.
[Record](../experiments/2026-11-28_ideate-order_native-margin-routing.md)

Failure locus: inputs
