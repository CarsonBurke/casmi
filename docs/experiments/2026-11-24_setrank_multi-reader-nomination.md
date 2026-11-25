---
date: 2026-11-24
line: setrank
arm: multi-reader-nomination
status: completed
topics: shortlist, retrieval-recall, neural-ranker, metric-key, eval-protocol
result: "four-reader W1 union retains 2,020 at 64 (+89) and 2,107/2,218 at 128 (+176 vs Kin2 64, +50 vs Kin2 128); 267/287 Kin2 64 misses persist within true formula; archived diagnostic, n=2,750."
code: scripts/setrank/union_w1.py, src/casmi/setrank_nomination.py
scratch: data/tmp/setrank_20261124/
---

## 2026-11-24 · Cover complementary reader heads before SetRank

Compare Kin2-only nomination with a multi-reader union at 64 and 128
on the same current, physical W1 roster. The union ranks unique keys
by their best rank across current Kin2, S1-P joint, self-withheld
analog and library similarity. Reciprocal rank fusion with offset 60
breaks minimum-rank ties. Score ties receive the worst rank of the
tied block. Missing channels abstain. Zero library and analog
similarity denotes no match. Drop unavailable or superseded inputs
at the adapter. Choose the physical drawing supplied by the first
best-ranking reader. Repeat with archived forward likelihood for
sensitivity.

The lead's quick audit found +108 truths at K64 and +193 versus
Kin2 K64 at union K128. No saved receipt was found in the record
search. The fixed current W1 record measures 1,931/2,750 retained
at Kin2 K64 and full support of 2,218. Reproduce its exact drawn
slate before comparing. Report per-cell exact-key recall,
one-sided rescues and losses at equal cap, and Kin2's known-formula
counterfactual. This counterfactual tests whether the shortlist
gap persists after removing every wrong-formula rival.

Prediction. Union K64 gains at least 65 queries over frozen Kin2
K64. Union K128 keeps more than 2,075 of the 2,218 reachable truths
and beats widened Kin2 K128. At least 90% of the original Kin2
attrition remains in the known-formula counterfactual. Zero
multi-store formula units. The multi-reader output is an archived
diagnostic until those channels pass acquisition and ancestry
qualification. It will not replace the frozen input to job 24957.

Compute. Minimum is the raw physical row join, at most five score
projections, one within-query key ranking per channel and two key
sorts. Expect below .03 CPU-h and below 2.5 GiB peak anon including
mmap-independent copies. Use cpujob with two CPUs and a 4.5-GiB
cap including file buffers, 0 GPU-s. The 128-slot model support
adds no trained result. Its attention cost will be measured on
the actual admitted list-length mix before any GPU fit.

### 2026-11-24 · Verification registered after the first replay

Job 24993 confirmed 2,020 and 2,107 truths at union 64 and 128.
The finalized adapter reuses channel ranks across both arms. Publish
negative nomination rank as the proposal score and retain the raw
Kin2 value in its own column. This preserves the union when the
IsoFormer adapter orders or recaps candidates. Use its explicit
128-slot option for the new artifact after the frozen read.

Predict identical candidate order and diagnostics, under .025
CPU-h and 2.5 GiB anon. The minimum is five channel rankings rather
than repeated ranks for the four shared channels. Reuse the same
cap, with 0 GPU-s.

### 2026-11-24 · Read

The current keyed pool has 2,218 reachable truths on 2,750 W1 queries.
The Kin2 64-slot replay exactly matches the frozen physical slate.

| Nomination | Truths at 64 | Truths at 128 | Reachable truths retained at 128 |
|---|---:|---:|---:|
| Kin2 | 1,931 | 2,057 | 92.7% |
| Four-reader union | 2,020 | 2,107 | 95.0% |
| Union with archived forward likelihood | 2,040 | 2,119 | 95.5% |

The four-reader union adds 89 net truths at 64 and 50 at 128. At
128 it rescues 100 Kin2 misses and loses 50 Kin2 hits. Relative to
Kin2 at 64, the wider union gains 176 truths. NP C2 rises from
94/113 to 106/113, NP C3 from 85/97 to 92/97, and pub C1 from
105/136 to 131/136. Across all 1,146 C3 queries, the perfect-ranking
ceiling rises from .4817 to .5332. The wider slate raises the
all-query ceiling from .7022 to .7662.

Kin2 at 64 removes 287 truths present in W1. Restricting it to
the known formula leaves 267/287 misses (93.0%). The 128-slot
union has 351,632 physical rows and zero formula units spanning
packed stores. Its proposal score encodes union order for
downstream scoring and recapping, with Kin2 stored separately.

The estimates use archival joint, analog and library scores.
S1-P has measured W1 C1 owner exposure, and the recorded analog
and library scores lack common acquisition-copy qualification.
Forward likelihood is a sensitivity arm only. Use the generic
nomination rule with certified reader inputs for the strict fit.
The frozen read in job 24957 keeps its original Kin2 slate.

CPU job 24993 used 18.93 CPU-s within the replay scope. Job
24997 shared ranks, used 11.25 CPU-s in the corresponding scope
and reproduced the physical nominee order exactly. The final
job measured 1.58 GiB peak anon and 2.03 GiB with page cache.
All 23 focused tests passed, including the 128-slot scorer.
[Nomination receipt](../../data/tmp/setrank_20261124/w1-union.json)
