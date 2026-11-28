---
date: 2026-11-28
line: ranker-union
arm: clean-writer-c3-routing
status: completed
result: "On 739 masked W1 C3 owners, clean V5 K16 union recall .806 versus .667 with the historical route (+.139 [.114,.166]). On 438 parent misses, 328 decoded an exact compatible key, 317 reached K48 and 295 reached K16. C3 OOF MRR .360→.578."
topics: c3-absent-truth, writer, generation, retrieval-recall, eval-protocol, neural-ranker
parent: 2026-11-28_ranker-union_clean-writer-reach-and-order.md
scratch: data/tmp/ranker_union_20261128/clean-writer-c3-routing/
---

## 2026-11-28: clean-writer-c3-routing (ranker-union)

Decompose the loss on the signed 739 W1-disjoint C3 owners
using the clean Writer V5 checkpoint already sampled on every
query. Expect the historical 20% route to exclude more than
half of the newly reachable K16 truths. Expect some K48 misses
to contain a compatible exact key below the issuance cap.

Measure formula availability, formula-compatible exact decode
reach over all 512 draws, certified K48, K16 and family-held
MRR@25 in that order. Overlay the archived Stage-2-native
549-slot prefix and acquisition guard with identical physical
scan IDs to isolate historical query admission at fixed draw
streams. This is a same-query counterfactual for the old route.
The clean all-query candidate does not apply that gate. Report
both total C3 and new reach beyond the exact masked parent.

Use the committed clean Writer receipts, the sealed late exact
keys and the established family-held ranker. The analytic floor
is a scan of 147 MiB of frozen draw arrays and exact lookup for
only completed finite attempts in the truth-compatible routes
of K48 misses, at most 378,368 draws before those filters.
Use the existing token deduplication and persistent key cache.
Predict 250–1,800 CPU-s and .8–2.5 GiB anon, four CPUs, 3.5 GiB
cap and 800 s through cpujob. No GPU work. H2 stays sealed.

[Clean generation](2026-11-28_writer-analog_writer-v5-v4.md) ·
[Archived router](2026-11-27_writer-analog_s2-native-c3-router-replay.md) ·
[C3 losses on the incumbent](2026-11-28_ranker-union_c3-reach-vs-order.md).

### 2026-11-28 · C3 ranking and the historical route

The clean selected checkpoint is `8bed6d33`. On all 739 C3
owners its K16 append and family-held incumbent recipe refit
raise MRR@25 from .36029 to .57831 (+.21802 [.18625,.24947]).
Newly reachable keys contribute +.23785 [.20835,.26697].
Shared-key ordering contributes −.01983 [−.02725,−.01266].
The ranker baseline is the signed Stage2-v5.3 shelf (323 C3
truths), while the masked proposal baseline is the historical
legacy K128 and V7 K512 union (301 C3 truths).

The archived 549-slot Stage-2-native prefix includes 309 of
the 739 C3 owners. Its acquisition guard admits 275. All matched
ordered scan IDs and guard decisions agree with the physical
replay. For the 438 masked-parent misses, the all-query K16
Writer reaches 295. The archived prefix retains 200 and the
guard retains 192, losing 95 to the query budget and eight to
the acquisition rule. It retains 203 of the 317 new K48 truths.
The registered majority-loss prediction fails for newly
reachable K16 truths (103/295 lost). The route is a historical
counterfactual over one fixed clean draw stream.

### 2026-11-28 · Exact raw decode frontier

| Stage | All 739 C3 | 438 masked-parent misses |
| --- | ---: | ---: |
| Compatible formula issued to the decoder | 696 | 411 |
| Compatible exact truth in any of the 512 draws | 561 | 328 |
| Exact truth among the K48 offers | 541 | 317 |
| Exact truth among the K16 offers | 502 | 295 |
| K16 exact truth under the archived 549-slot prefix | 218 | 200 |
| K16 exact truth after the archived acquisition guard | 204 | 192 |

Of the 143 masked-parent misses remaining after all-query
K16, 27 lacked a compatible formula prompt, 83 had a compatible
prompt with no complete finite exact-key draw, 11 were below
K48 and 22 were in ranks 17–48. Removing the historical route
at fixed K16 raises C3 union recall from .66712 to .80650
(+.13938, 95% paired family CI [.11397,.16622]).
Increasing all-query issuance from K16 to K48 raises recall
to .83627 (+.02977 [.01762,.04288]). Retaining every
compatible exact decoded key would reach .85115. The ranker
on its own extended shelf places 340 of the 739 C3 truths
first and 605 in the top 25.

Job 29156 stopped before draw resolution on an acquisition
return-value mismatch. The corrected job 29157 inspected
41,720 additional eligible attempts, using 577.50 CPU-s,
176 scoped wall seconds and 2.99 GiB peak anon. The observed
anon exceeds the 2.5 GiB prediction with four chemistry
workers, inside the 3.5 GiB cap. The raw acquisition guard
inputs were verified against their archived byte digests.
The historical route overlay and held refit are development
evidence. H2 stayed sealed.

[Trace and custody](../../data/tmp/ranker_union_20261128/clean-writer-c3-routing/trace/report.json) ·
[Guard inputs](../../data/tmp/ranker_union_20261128/clean-writer-c3-routing/acquisition-guard.json) ·
[Paired recall intervals](../../data/tmp/ranker_union_20261128/clean-writer-c3-routing/paired.json).
