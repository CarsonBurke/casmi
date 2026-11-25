---
date: 2026-11-25
line: c3-iterate
arm: w1-kaggle-budget
status: completed
result: "Frozen W1 5% gate adds 19 support keys with zero drops and +.004740 MRR@25. Exact 2,878 replacements at both worker counts. Four workers 22 s / 2.876 GiB anon; two workers 28 s / 1.674 GiB anon."
topics: c3-absent-truth, generation, eval-protocol, retrieval-recall
code: scripts/editsearch/c3_w1_live_profile.py, src/casmi/absent/live_beam.py
scratch: data/tmp/c3_w1_live_beam_20261125/profile-batched-05/
---

## 2026-11-25 · Four-worker wall and memory for the W1 5% gate

The [matched W1 read](2026-11-25_c3-iterate_w1-live-score.md) measures a fixed top-5% gate
at +.004740 MRR@25 and allocates 30.47 nomination CPU-s from its 550-query production
profile. The actual top-5% wall time and peak memory are unknown. Run the 137-query
label-blind prefix alone. Use the signed pre-injection W1 ABSENT ranking, ordered by
descending probability and then ascending qid. Keep the same four-worker, 16-request
wave schedule, same guarded K8/K8/K4 founder inputs, same K128 slate, and same bounded
replacement rule as 25950. Four workers matches the local Kaggle rehearsal.

Require exact ordered raw and issued drawing parity against the 137-query prefix of
25950 before joining the existing held-only score read. Then report paired support
gains, losses and top-25 capture from that read without re-scoring. This records a
fixed budget and does not calibrate an absolute probability on the held queries.

Minimum is one label-blind roster projection, 137 guarded founder preparations and
the distinct exact-key waves. Forecast 25–40 nomination CPU-s (floor 22), 35–60
in-scope CPU-s (floor 25), 14–35 s attempt wall and 1.8–3.2 GiB peak anon (floor 1.2).
Use four CPUs, 5 GiB memory, 90 seconds including cache preparation, CUDA hidden and
zero GPU via cpujob. The backend is the local shared store and CPU at Kaggle worker
count. Kaggle CPU speed, cache layout and full pipeline contention remain separate.

## 2026-11-25 · Two-worker subprocess budget

The live S2o adapter invokes `casmi.isoformer.kaggle_serve` with `min(2, workers)`.
Measure the same frozen prefix at two granted CPUs and workers in case the hook
runs at that boundary. Nomination parameters and parity checks stay fixed.
Registration also covers this arm's output at
`data/tmp/c3_w1_live_beam_20261125/profile-batched-05-w2/`.
Forecast 25–40 nomination CPU-s, 35–60 in-scope CPU-s, 22–48 s attempt wall and
1.5–3.0 GiB peak anon. The same analytical work floor applies. Use two CPUs,
5 GiB memory, 90 seconds and zero GPU via cpujob.

## 2026-11-25 · Exact parity, cost and held W1 coverage

Each worker configuration received its declared CPU count. Both completed 137 gated requests,
changed the same 134 bags and issued all 2,878 ordered replacements identically to the 25950
prefix. This includes the raw drawing order, exact keys and retained incumbent counts. The W1
floor .9757371228 selects the same 137 queries without a tie spilling across the boundary.

| CPU job | Workers | Attempt wall | Nomination CPU-s | Scoped CPU-s | Peak anon GiB | Cgroup peak GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 25977 | 4 | 22 s | 28.51 | 47.27 | 2.876 | 4.752 |
| 25978 | 2 | 28 s | 26.86 | 36.28 | 1.674 | 3.877 |

Scoped CPU includes guarded founder preparation. Cgroup peak includes filesystem pages.
This is a local shared-store measurement under the two Kaggle worker counts. The 6 s
difference is a single comparison under controlled admission, with concurrent jobs.
Candidate materialization and native GPU rescoring belong to the end-to-end serving read.
The signed no-donor W1 read uses the same drawings at both counts. Support rose
2,107 to 2,126 of 2,750, with 19 gains and zero drops. All 19 gained truths reached the
top 25, including 18 in the earlier 470-query C3 intervention. Full-panel MRR@25 lift
is +.00474026 (95% CI [.00236485,.00735663], 2,150 families).
[Parity and held result](../../data/tmp/c3_w1_live_beam_20261125/kaggle-gate05-workers.json)
