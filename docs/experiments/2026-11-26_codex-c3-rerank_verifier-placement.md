---
date: 2026-11-26
line: codex-c3-rerank
arm: verifier-placement
status: completed
result: "Verifier-augmented family-OOF joint W1 .69245 vs writer .69035 (+.00209 [.00036,.00379]) and frozen-slot blend .69235 (+.00009 [-.00203,.00205]); .700 missed."
topics: c3-absent-truth, eval-protocol, writer, shortcut-leakage
code: scripts/c3_rerank/placement.py
scratch: data/tmp/c3_rerank_20261126/verifier-placement
---

## Prediction and matched control

The original fixed-action writer–E2E blend improved W1
.69035→.69235 with a perfect-order ceiling of .69738
at those actions. Test whether verifier evidence also
improves skip, count and insertion boundaries. Freeze
both verifier checkpoints, generated candidates, blind
routes, family folds, incumbent scores, guard and
remaining hyperparameters. Verify exact reproduction
of the original guarded writer control before reading
the augmented policies.

Use two fixed features per reader at each candidate
(standardized score within the request and descending
rank percentile) and each query (highest raw score and
top1–top2 gap). Both readers enter jointly. Fit candidate
only, query cost only, and their joint arm. The primary
read is the joint guarded multi-key policy at risk 1.
Use original conditional-softmax penalty .01, 84
cost neighbors, and all existing ordered skip/count/
slot actions. Estimate every coefficient, scale and
displacement distribution on other families. Report
the original parent and writer controls, paired
strict/disjoint/C3 deltas, C1/C2 losses, changed
actions and exact issues. Predict +.001–.006 over
writer at the joint policy, with uncertainty about
the .700 requirement and no held choice of an arm.

A crossfit risk is that the old writer posterior set
the original comparison's K48 membership, and a
training fold's archived posterior can see the
current outer test fold. Use verifier features only
on complete lists at width ≤48, determined by the
pre-placement candidate count. Whole requests above
width 48 contribute missing verifier features. Use
the original complete candidate roster in every arm.
Frozen verifier values are taken directly from the
readers, without the archived OOF posterior, its
ranks, reciprocal-rank fusion, or selected actions as
training features. On full unchunked E2E bags, the
reader picks its comparative context by likelihood.
The archived W1 parent and writer ancestry are shared
across arms, and the evaluation is retrospective.

Estimate 15–45 CPU-s per combined run (analytic floor
7 CPU-s), 2 CPU slots, 3 GiB host cap, anon forecast
1.4 GiB and floor .7. Reuse sealed archived score
tapes and compute all four arms over one parent
geometry. The fit is CPU only.

[Original writer action fit](2026-11-26_codex-c3-open_w1-c3-oof-placement.md) ·
[Frozen readers and actions](2026-11-26_codex-c3-rerank_frozen-proposals.md)

## Measured result

27041 reproduced the writer-only guarded and all-route
action tables exactly. The score features cover 16,038
keys across 486 complete routed lists. The original
writer channels remain available for the 61 overwidth
lists. Two routed requests have no candidate. All
19,283 original keys and all 549 routes remain in the
matched fit and decision denominator. No truth key or physical scan ID crosses the
inherited folds. The complete lists retain pre-existing physical collation order.
Likelihood ties or numerical order sensitivity at the
E2E context cutoff were outside this comparison.

| Guarded policy | Strict MRR | Disjoint MRR | Exact issues | Issued keys |
| --- | ---: | ---: | ---: | ---: |
| Writer only | .69035 | .65937 | 130 | 1,088 |
| Verifier candidate features | .69258 | .66273 | 135 | 1,022 |
| Verifier top/gap in action cost | .69058 | .65969 | 130 | 1,068 |
| Joint verifier | .69245 | .66242 | 135 | 992 |

The joint arm changes 298 guarded slot patterns and gains
+.00209 [+.00036,+.00379] strict, +.00305
[+.00052,+.00564] disjoint and +.00570
[+.00190,+.00974] C3 against the matched writer,
with family-paired intervals. It preserves C1 MRR,
changes C2 by -.00055 [-.00192,+.00063] and causes
zero top-25 evictions. Verifier candidate features
alone gain +.00223 [+.00053,+.00394] strict.
Action-cost features alone gain +.00022
[-.00063,+.00106], with C2 -.00078
[-.00188,-.00002]. The prespecified joint arm is
+.00009 [-.00203,+.00205] versus the frozen-slot
writer–E2E blend, measured on the same 2,736
queries paired by family. The .700 gate is missed.
The joint policy reduces the issue count with a
similar MRR to the frozen-slot blend. The data
support a candidate-order improvement and leave
extra ranking benefit from action calibration
unresolved.

The combined fit took 10.60 CPU-s and .62 GiB
anonymous peak. The focused complete-list test
passed. [Signed OOF report and action tables](../../data/tmp/c3_rerank_20261126/verifier-placement/report.json)

Final compatibility checks rerun the eight affected
fixtures together through CPU admission, with 2 CPU
slots and a 1.6 GiB cap. Forecast .003 CPU-h
(floor .001) and .65 GiB anonymous peak.

27050 passed all eight fixtures. Whole-job anonymous
peak was .52 GiB. Pytest measured a 429 MiB peak
in the native-packing fixture on its first reader import.
