---
date: 2026-11-25
line: c3-iterate
arm: w1-v3-absence
status: planned
result: Replacement v3 W1 score job 25997 is pending. The fixed CPU routing comparison awaits its paired tapes.
topics: c3-absent-truth, eval-protocol, shortlist, shortcut-leakage
code: scripts/editsearch/c3_w1_v3_gate.py
scratch: data/tmp/c3_w1_v3_absence_20261125/
---

## 2026-11-25 · Matched v3 absence routing at fixed W1 budgets

The [v2 exact read](2026-11-25_c3-iterate_w1-live-score.md) found +.008310 MRR@25
at 20% requests, where only 228 of 550 requested slates lacked their truth. The
[v2 archived intervention](2026-11-25_c3-iterate_w1-absent-replay.md) captures 43 of
140 known rescues at that budget. Higher v3 training absence accuracy motivates a
held routing test. It does not specify whether the added requests are actionable.

Compare fixed v2 and fixed-9576 v3 on the same 2,750 W1 bags, with and without the
same archival donor sidecar. Verify matching backbone, ordered candidate IDs and
native acquisition and packing digests. Seal all four pre-injection probability
tapes before reading original W1 truth support and the earlier v2 intervention.
Sort by probability descending and qid ascending. Use the already recorded
5%, 10%, 15%, and 20% budgets, with missing probabilities excluded before sorting.

Measure truth-absence precision, requests and truth-present requests outside the
470, and capture of the 140 known v2 rescues. Report the observed v2 reciprocal-rank
contribution and paired family interval for the change in captured contribution.
The archived score contribution measures routing only. It cannot establish
v3's net MRR or a live donor effect. A serving release needs the separately
registered permutation gate and updated evidence for any changed candidate slates.
Predict greater or equal true-absence precision at 20%, with uncertain change in
rescues. No budget or threshold is selected from this panel.

The original 25897 skipped after an upstream failure. Follow replacement 25997.
Minimum work is one signed input pass and one sort per arm plus four fixed paired
contrasts per donor mode. Estimate 3–20 CPU-s (floor 2) and .6–1.6 GiB peak anon
(floor .45). Use two CPUs, 3 GiB and 90 seconds under cpujob. Use zero GPU.

CPU test job 26011 passed the five focused checks for equal-budget sorting,
independent absence and archived rescue counts, and exact receipt and row order.
`c3-w1-v3-absence-after-25997.service` is active and follows the replacement job.
It runs the sealed read from snapshot `d1c92bdb8fc4` on a successful exit.
The v3 score tape is still pending.
