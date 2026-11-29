---
date: 2026-11-28
line: ideate-order
arm: native-margin-routing
status: completed
result: "At 342 requests W1 native low gap reaches +.07515 reordering/+.03998 clean K16 insertion oracle, low top score +.07976/+.04262. Paired low-gap reordering difference −.00462 [−.02338,.00825], low-top-score new-key difference +.00264 [−.00101,.00602]. Both predictions missed."
topics: decision-layer-2q, neural-ranker, eval-protocol
---

## 2026-11-28: native-margin-routing (ideate-order)

### Cycle 7 · Predictions before the read

Existing C3 routing uses E2E absence and writer evidence. A budget
allocation based solely on native ranker behavior could distinguish
uncertain ordering from missing candidates. Freeze 20% request
capacity of signed W1 disjoint owners, excluding the one owner with
no score tape. Compare selecting the smallest native top-two gap with
selecting the lowest native top score. Rank each confidence within
the archived held fold to align scales without labels. Allocate the
same query budget to each policy. Bind existing clean K16 exact keys
and parent absence without recomputing a generator.

Count how much recoverable RR is reached by each routing arm under
three separate interventions. Perfect reordering of reached truths,
perfect insertion of new exact K16 truth keys, and the two combined.
Report random allocation at the same rate and oracle labels separately.
The selection arms use the existing nomination shelf and never read
these oracle labels. Both buy zero verified full-chain gain.

Predict P=.70 that low gap yields higher routing enrichment of the
reached-order rescue budget than low winner score. Predict P=.75 that
low winner score exceeds low gap by ≥.01 W1 class-weighted new-key
insertion oracle. Keep zero hidden-absence transfer as a sensitivity.
If low gap does not distinguish the decisions, kill this margin-based
splice as a way to choose acquisition versus search compute. Expected
3–10 CPU-s, floor .6 CPU-s for three projected tape reads, .8 GiB RSS.
No fits and no GPU.
[Existing C3 router](2026-11-27_writer-analog_s2-native-c3-router-replay.md) ·
[K16 native proposal ceiling](2026-11-28_kaggle_active-v8-v7fix-append.md)

### Result

Both predictions miss. For 342 requests, low gap finds 149 native
ordering misses and 76 new exact K16 keys, while low top score
finds 129 and 81. Low gap has lower weighted reorder headroom
(+.07515 vs +.07976), since the other route finds more valuable
losses. Paired difference −.00462 [−.02338,+.00825]. The low-score
insertion advantage is +.00264 [−.00101,+.00602], under +.01.
Random allocation reaches about +.0345 reordering and +.0318 insertion
under the same arithmetic. All these are rank-one oracles.

With zero hidden-absence transfer, low gap offers +.05900–.06319
reordering and +.01368–.02050 new-key insertion. Low top score
offers +.06503–.06885 and +.01449–.02178. Combined support therefore
remains high on the projected W1 mixture, at +.07952–.09063
for low top score. At 20% realized net conversion and no additional
harms that implies +.0159–.0181; neither the conversion rate nor the
W1-to-board transfer is established. The native parent presence and
all-request clean K16 union reproduce the archived 439 misses and
302 added truths. The one unscored owner is in the metric denominator.

Failure locus: inputs

The confidence cues locate hard cases, but the raw gap and top
score do not isolate intervention type. The held-panel writer
noninferiority failures still apply, and the W1 class mix uses
simulated absences. A research router should estimate expected
benefit separately for additional evidence and additional nominees.
[Reproducer](../../data/tmp/ideate_order_20261128/native-margin-routing.py) ·
[Digest receipt](../../data/tmp/ideate_order_20261128/native-margin-routing.json)
