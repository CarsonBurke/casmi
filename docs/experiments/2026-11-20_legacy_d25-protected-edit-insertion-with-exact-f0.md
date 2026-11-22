---
date: 2026-11-20
line: legacy
arm: d25-protected-edit-insertion-with-exact-f0
status: legacy
result: exact-F0 protected edit insertion: native net -.001092 [-.003611,+.002018] (uniform -.002769), inserted on 394/2,750, 7 C3 truths into top 25, 0 C2; masked-W1 F0 ordering reaches 17/96 far vs c2 9/96; gate missed
topics: editsearch-guided, decision-layer-2q, neural-ranker
parent: Frozen-f0 checkout-only merge
moved_from: ABLATIONS.md line 18001 at b2b89c7b
---
### D25 · Protected edit insertion with exact F0 (2026-11-20)

Frozen policy from Astra 51b6cb0. On each of the 2,750 historical
native queries, use the first 16 new keys from at most 24 wave-one
drawings. Require complete native F0 on every eligible edit and every
actual .510 top-25 issuer. If the best edit strictly exceeds all
incumbent F0 scores, insert it at rank 2 and preserve every incumbent's
relative order. Otherwise abstain. The original rank 1 is immutable.
The lead's final pre-read gate was +.002 native net RR and a paired
formula-cluster 95% lower bound above zero.

Blind proposal preparation took 713.91 scoped CPU-s, 3.09 GiB process
RSS and 1.78 GiB scoped anonymous. It retained 36,217 insertion-eligible
keys across the panel and 73,562 total edit pairs including all D24
diagnostic proposals. The actual eligibility cut reached 24/138 C3
misses (14 public and 10 E180) carrying .012288 native weight, and
12/96 far misses (6 public and 6 E180) carrying .011440. The raw corpora
were unchanged.

Physical preparation extended the shared graph and fragment stores by
69,918 and 62,703 records in 46.08 scoped CPU-s. Review found that the
archived q drawing can differ from the emitted .510 spelling. The
expanded plan used exact issued SID and ordered acquisitions for all
68,375 incumbent pairs. It reused the prepared fragment records and
took 4.03 scoped CPU-s, 2.75 GiB process RSS and 1.33 GiB anonymous.
The first fast F0 lease, job 22064, read 245,854 supported views
with zero unread. It used all four packaged buckets and 31 s wall,
1.26 GiB device, 2.43 GiB process RSS and 2.97 GiB scoped anonymous.
One of 64 archive controls exceeded the preregistered .01 nat absolute
tolerance (median .000817, max .015549), so no mixed-score policy
result was issued. A companion read refreshes exactly the 96,502
reused archive slots and repeats the same 64 controls under the same
runtime. This stage leaves the insertion rule unchanged.

Job 22070 refreshed the reused views in 15 s wall, with zero unread,
1.26 GiB device, 2.38 GiB process RSS and 2.80 GiB scoped anonymous.
The same-runtime repeat controls had median zero and max 2.38e-7
nat. The primary rule used only those two fresh score partitions.
Complete F0 covered 73,530/73,562 edits and 68,325/68,375 actual
incumbent pairs. Gathering and issuing used 3.17 scoped CPU-s. The
two GPU leases totalled 46 s wall and 114 scoped CPU-s, below the
reservations. All four archived readers loaded without compilation.

| Panel | Native gross C3 contribution | Native displacement | Native net | Uniform net within panel |
|---|---:|---:|---:|---:|
| Full 2,750 | +.002019 | −.003111 | −.001092 | −.002769 |
| C3 miss 138 | +.002019 | 0 | +.002019 | +.025362 |
| Far C3 miss 96 | +.001907 | 0 | +.001907 | +.020833 |
| Full public | +.002019 | −.001793 | +.000226 | −.003493 |
| Full NP | 0 | −.001318 | −.001318 | −.006167 |
| Full E180 | 0 | 0 | 0 | −.000834 |

Native values share the full-judge denominator. The full native paired
95% interval is [−.003611, +.002018]. Its uniform counterpart is
[−.004051, −.001495]. The policy inserted on 394/2,750 bags (85.67%
abstention), including 45/138 misses. It put seven missing C3 truths
into the top 25, four public and three E180, and recovered zero C2
truths. No C2 or C3 firsts changed. It lowered the RR of 120 already
listed truths (46 C2, 69 C3, five C1) and evicted two C3 truths from
the top 25. There were 2,339 abstentions where the best edit did not
beat the incumbent, 15 empty insertion rosters and two unread
incumbent rosters.

The separate masked-W1 diagnostic ranks the full D24 edit/c2 union
in the top 25 on 17/96 far misses, compared with 9/96 for c2.
Its gross native RR contribution is +.006986 vs +.002103 for c2.
All 12 eligible far hits reach the mixed top 25 when F0 orders
the masked W1 roster. The fixed .510 issuer places four. This
difference is material even with the same edit prefix. The
protected rule missed the +.002 native net and positive-CI gate.
No serving or scale-up followed.
[Frozen policy](data/tmp/denovo_edit_net_20261120/policy.json) ·
[Predictions](data/tmp/denovo_edit_net_20261120/PREDICTIONS.md) ·
[Same-runtime parity](data/tmp/denovo_edit_net_20261120/gather_f.json) ·
[Paired outcomes](data/tmp/denovo_edit_net_20261120/issue.json).

