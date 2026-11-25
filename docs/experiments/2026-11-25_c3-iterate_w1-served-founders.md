---
date: 2026-11-25
line: c3-iterate
arm: w1-served-founders
status: completed
result: "Served-only K8 DB + K4 spectral at the frozen 5% W1 gate gains 21/2,750 truth keys, zero drops, retaining 18/19 full-founder gains. 22 s local wall, 37.75 nomination CPU-s. Support read."
topics: c3-absent-truth, generation, eval-protocol, retrieval-recall
code: scripts/editsearch/c3_w1_live_profile.py, scripts/editsearch/c3_w1_served_read.py
scratch: data/tmp/c3_w1_served_founders_20261125/
---

## 2026-11-25 · Frozen 5% gate with served-only founders

The [matched four-worker replay](2026-11-25_c3-iterate_w1-kaggle-budget.md) gained 19 truth
keys with no drops and +.004740 MRR@25. Its historical and Spec2FP DB lanes share a
restricted scoring roster. The Kaggle adapter has no Spec2FP scorer or weights.

Use only the top eight eligible listed DB drawings by raw plain-W1 rank and the existing
four guarded spectral founders. The DB order is derived directly from the signed full
issue archive. Apply the exact-key veto before deduplication and truncation. Do not open
the external Spec2FP scoring tape or apply its finite-score eligibility filter. Keep
the same frozen 137 requests, primary formula, acquisition order, copy quarantine,
16-request batches, K128 background, preserved prefix, and original search limits.
Ranks within the filtered DB lane are consecutive. Spectral slots preserve their
original one-based ranks after veto. This controls the source substitution on held W1.
Actual Kaggle pool and donor transport require their own signed inputs.

Freeze the new ranked drawing tape before opening held keys. Compare exact support
with the same full-founder 137-query treatment over the full 2,750. Measure retained
rescues, new support, truth losses, and exact structural overlap. Predict 10–18 of the
19 full-founder support gains are retained. No score inference from the support read.

The minimum is one projected input pass, guarded founder records for the selected
137 bags and batched exact-key work on the issued prefixes. Expect 15–35 nomination
CPU-s (floor 12), 30–60 scoped CPU-s (floor 20), 15–35 s attempt wall and 1.7–3.1
GiB peak anon (floor 1.2). Use four CPUs, 5 GiB, a 90 s cap and zero GPU. The late
read checks both exact output prefixes and opens the W1 labels once. Estimate 2–12
CPU-s (floor 1) and .45–1.4 GiB anon (floor .4), two CPUs, 3 GiB, 90 s and zero GPU.

## 2026-11-25 · Held support and runtime

CPU 26014 issued 2,584 exact replacements across 133 of the 137 gated bags. CPU 26018
verified the full ordered gate, formula, spectra and independent founder receipts before
opening W1 keys. The full-founder reference returned 2,878 replacements across 134 bags.
The two arms share 1,413 query-key proposals and 1,412 exact drawings.

| W1 founder lanes | Truth support | Gains | Drops | Gains in screened 470 |
|---|---:|---:|---:|---:|
| Incumbent | 2,107 / 2,750 | 0 | 0 | 0 |
| Historical W1 and Spec2FP DB plus spectral | 2,126 / 2,750 | 19 | 0 | 18 |
| Served W1 DB plus spectral | 2,128 / 2,750 | 21 | 0 | 20 |

Served-only retains 18 of the 19 full-founder gains and reaches three other truths.
The four-worker run took 22 s attempt wall, 37.75 nomination CPU-s and 54.80 scoped CPU-s.
Peak anon was 2.97 GiB. The reference used 22 s and 28.51 nomination CPU-s on the local
shared host. These are distinct matched runs under controlled admission. The late read
took 1.16 scoped CPU-s and .77 GiB peak anon. The prior +.004740 W1 MRR@25 belongs to the
full-founder score tape. There is no matched rank result for the served-only drawings.
CPU 26019 passed 16 focused tests.
[CPU profile](../../data/tmp/c3_w1_served_founders_20261125/profile/profile.json) ·
[Held support](../../data/tmp/c3_w1_served_founders_20261125/read.json)
