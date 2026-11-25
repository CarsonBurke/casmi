---
date: 2026-11-24
line: setrank
arm: current-w1-roster
status: completed
topics: dev-panels, neural-ranker, metric-key, shortlist
result: "1,370,803 W1 keyed rows bind current Omni/Kin2 scores; 175,824 nominees, one source per formula unit; full reach 2,218/2,750 .8065, top64 1,931/2,750 .7022 and C3 552/1,146 .4817. Kin2 top64 MRR .3462."
code: scripts/setrank/current_w1.py
scratch: data/tmp/setrank_20261124/
---

## 2026-11-24 · Current-acquisition W1 nominee roster

The uk64 audit found old acquisitions and different proposal readers
on the truth-formula and other-formula shards. Build one physical
nomination using Omni/Kin2 EMA 2822 with FP16 arithmetic across all
three shards. Bind each score to the native query's current readable
scan IDs. Collapse each metric key at its highest finite score, with
ik14 as the deterministic tiebreak. Store the packed source and row
for a full-context comparative reread. Labels enter only recall.

Prediction from the independent metadata read. All 1,370,803 keyed
physical rows of the W1 union have current scores, producing 175,824
nominees across 2,749 nonempty queries. No nominated formula spans
packed stores, so a comparative reader can reuse existing packed
molecules. Expected exact-key recall includes 85/97 np C3 and 356/585
pub C3 queries.

Minimum work is three scan-ID comparisons, one projected score merge,
one key sort, and two compact parquet writes. Expect below .02 CPU-h,
0 GPU-s, and 1 GiB anon. Run under cpujob with two CPUs and 4 GiB cap.
The receipt hashes the source runs, scores, packed tables, and the
query and shortlist rosters.

### 2026-11-24 · Full support replay registration

Job 24946 confirmed all nomination counts. Recompute its receipt with
the full keyed W1 truth reach beside top-64 reach. This separates the
loss of candidate admission from the loss before the shortlist. The
fixed nominations must remain identical. Predict full recall above
.90 overall and more than .50 for C3. The extra work is one exact-key
semi-join, below .02 CPU-h total, 0 GPU-s and under 1.6 GiB anon.

### 2026-11-24 · Read

Jobs 24946 and 24965 found current scores for all 1,370,803 keyed
rows and selected 175,824 unique-key nominees across 2,749 nonempty
lists. The three packed sources contribute 128,855/43,841/3,128 rows
(w1/w1-rest/w1-fix). Every nominated formula unit stays in one
physical store. The sole empty query stays in the denominator.

| Scope | Queries | Full W1 keyed reach | Top-64 reach | Top-64 Kin2 MRR@25 |
|---|---:|---:|---:|---:|
| All | 2,750 | 2,218 (.8065) | 1,931 (.7022) | .3462 |
| C3 | 1,146 | 641 (.5593) | 552 (.4817) | .2204 |

The preregistered .90 full-reach expectation fails. Of the .6538
unweighted gap to 1.0 on this W1 population, .1935 comes from truth
absent before nomination, .1044 from nomination removing a reachable
truth, and .3560 from ordering errors among nominees. For C3 those
terms are .4407, .0777 and .2613. Widening admission alone can recover
only the middle term. SetRank's omitted event can help decide when
to seek stronger candidates. This record measures reach on fixed W1.
Hidden-set reach remains unmeasured.

The CPU roster job used 2.61 CPU-s within the measured plan scope,
with 1.41 GiB sampled anon including the import footprint.
[Current slate receipt](../../data/tmp/setrank_20261124/w1-current.json)

### 2026-11-24 · Binding verification registration

Rebuild the same CPU plan with explicit FP16 and packed-formula
checks and hash the two output parquets. The independent source
inspection found no packed formula mismatch on any nominee.
Predict identical reach and nominee order, under .02 CPU-h,
0 GPU-s and 1.6 GiB anon. The comparative jobs use the already
frozen per-source proposal slices.

Job 24978 verified FP16 receipts, packed formulas and exact row
coverage. The counts were unchanged. It used 2.58 CPU-s in the plan
scope, 1.43 GiB sampled peak anon, 0 GPU-s. Output parquet digests
are in the current receipt.

### 2026-11-24 · Fold support audit registration

Apply the five-fold cache contract to the actual current W1 slate.
Count fit, calibration and test groups, then count fit candidate
rivals vetoed by the calibration and test truth-key embargo. The
stored map closes families and exact keys among query truths.
Prediction. Every fold qualifies, and the rival veto removes
fewer than 1% of fit rows because siblings mostly share families.
Minimum is five in-memory semi-joins over 175,824 slate rows.
Expect below .005 CPU-h, 0 GPU-s and 0.5 GiB anon.

All five fold plans passed the exact-key and registered-family checks
on the frozen slate. Their three-fold fit complements contain
1,516/1,515/1,516/1,514/2,189 queries, and the separate calibration
folds contain 955/280/954/282/279. The exact truth-key rival veto
removed zero fit rows on this roster. This measures the stored family
labels. It leaves cross-panel series qualification to the source audits.
[Fold-plan receipt](../../data/tmp/setrank_20261124/w1-folds.json)
