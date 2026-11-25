---
date: 2026-11-25
line: iso-kaggle
arm: h1-eager-padding-budget
status: completed
result: "H1 three-shape padding uses 326M edge slots for 64M real edges. Full per-bag shapes hit Omni's compile limit. Tight emission shapes preserve 18,432 IsoFormer/ABSENT bits and all ranks on 24 bags, change 195 Omni channel values, and take 76.88 versus 44.80 s in the paired read."
topics: kaggle-serving, compute-infra
scratch: data/tmp/iso_kaggle_20261125/h1-eager-padding-budget
---

## 2026-11-25: h1-eager-padding-budget (iso-kaggle)

The live Stage 3 v2 H1 qualification (25878) used 342 wall s and a 14.7 GiB process VRAM peak for 154 bags. Its Omni stream used 323.84 s against 12.55 s for IsoFormer. The current shared reader allocates three quantile shapes even when eager on SM75. Bound the part of the work attributable to geometry padding, using the exact 19,703 ordered rows, count archive and complete acquisition lists from that qualification.

Run the shared CPU batch planner with its three shapes, twelve quantile shapes and a separate native shape per bag. Compare summed allocated peak, edge, fragment and item-row capacities and collator transfer bytes. Require exactly equal batch ends, candidate order and counted arrays. The single-bag geometry is a lower bound for the padded planner, and count-derived live instances/edges provide the arithmetic minimum. The max shape need not change. Predict 15–50% fewer allocated edge slots and 10–35% fewer collator bytes from twelve shapes. Timing, output equivalence and physical T4 behavior require separate device evidence.

The profile reads only projected slate metadata and the existing graph/spectrum indices and count arrays. Minimum 1 CPU-s and .45 GiB RSS for imports and indices; estimate 4–11 wall s, 4–12 CPU-s and .6–1.05 GiB RSS. Use one CPU, 2 GiB cap and 45 s time limit. Zero GPU-s, VRAM and SM busy.

CPU 25914 preserved 154 whole-query batch boundaries. The true 63,858,688 edges occupy 326,369,280 slots with three shapes, 210,649,088 with twelve and 66,949,760 with individually fitted shapes. Twelve shapes reduce edge slots 35.5% and collator transfer bytes 27.4%. Per-bag shapes reduce edge slots 79.5% and transfer bytes 63.6%. The largest edge and instance capacities are equal across all three plans. The CPU job took 8 wall s, including imports, with .14 CPU-s inside the planner and .53 GiB peak RSS. [Geometry receipt](../../data/tmp/iso_kaggle_20261125/h1-eager-padding-budget/geometry.json)

### 2026-11-25 · Device comparison

The 25878 snapshot left FlexAttention selected on SM120. Its parity and resource measurements describe the native 5090 dispatch. Force the SM75 SDPA branch for this device comparison. Select 24 label-free H1 bags at evenly spaced candidate/acquisition-instance ranks up to the 88th percentile. Keep the exact ordered slate, signed library sidecar, checkpoint, counts, and complete scans from 25878. Retain the existing three shapes in A and fit an individual eager shape per bag in B. Run A B B A in one lease. Stop after the first B if any IsoFormer channel, ABSENT value, ranking or physical row differs. Report warmed and whole-call speeds and peaks per arm.

The A B B A read needs 96 whole-bag evaluations, at least 20 useful GPU-s and 19 CPU-s. Forecast 65–200 wall s, 65–220 CPU-s, 2.0–3.5 GiB peak RSS, 5–10.8 GiB process VRAM and 55–85% mean GPU busy. Expect B at 55–80% of A's whole-call time after startup. Use three CPUs, a 4.5 GiB host declaration, 12 GiB VRAM with an 11 GiB allocator cap, priority 2 and 240 s per attempt. Device memory on the omitted wide H1 tail and throughput on an actual T4 remain outside this comparison.

Device job 25915 uses frozen snapshot `e53511913aab`. [Comparison driver](../../data/tmp/iso_kaggle_20261125/h1-eager-padding-budget/profile.py)

Job 25915 exited before CUDA initialization. The scratch filename `profile.py` shadowed the standard library module imported by Torch. It took 2 wall s and 2 CPU-s, peaked at .4 GiB anon, and used zero GPU busy and VRAM. Prevent Python from prepending the script directory with `python -P`. Repeat the fixed snapshot, sample and resource forecast.

Retry 25946 uses the same snapshot. The isolated import and all six frozen benchmark input digests passed on CPU. The selected 24 bags contain 3,072 candidates and 34,816 candidate/acquisition instances, with at most 21 scans per bag.

Job 25946 completed A in 72.29 wall s and stopped in B when Omni query attention exhausted the shared 16-variant FlexAttention cache. Forcing the IsoFormer SM75 branch leaves Omni's compiled attention active. The attempt took 131 wall s and 139 CPU-s, with 2.9 GiB anon, 10.3 GiB peak process VRAM, 20% process SM busy and 4,136 page-cache reclaim events without memory-full stalls. Full per-bag shapes are unsuitable for this dispatch.

### 2026-11-25 · Tighten emission while retaining attention shapes

Keep the baseline graph and query shapes. Fit only the instance, item-row, fragment pair, peak and edge capacities to each intact bag. These capacities determine emission work and leave the three Omni attention shapes intact. On the same 24-bag sample, compare A B with the same signed inputs, exact six-channel and ranking requirement, and stop if either fails. Forecast 85–150 wall s, 95–170 CPU-s, 2.3–3.4 GiB peak RSS, 8.9–10.8 GiB process VRAM and 35–70% GPU busy. The two reads need at least 11 useful GPU-s and 11 CPU-s. Expect the treatment's warm Omni event time to fall 10–30%. Retain three CPUs, 4.5 GiB RAM, 12 GiB VRAM with an 11 GiB allocator cap, priority 2 and 180 s.

Device job 25954 uses the same frozen source snapshot and inputs. [Emission comparison driver](../../data/tmp/iso_kaggle_20261125/h1-eager-padding-budget/compare_emission_caps.py)

Job 25954 completed both arms. The tighter emission shapes preserved all 18,432 IsoFormer and ABSENT values bit for bit, along with all 3,072 ranks and physical row order. They changed 71 `omni_score`, 39 `omni_ll`, and 85 `omni_r_cell` values. All other Omni columns matched exactly. Wall time went from 44.80 to 76.88 s and the total Omni event window from 42.16 to 75.44 s. Peak allocator reservation was 9.58 GiB for A and 9.61 GiB for B. B used a distinct combined shape for every bag, so the steady timer excludes different bags between arms. The read provides a same-lease total comparison with one execution per arm. It used 130 wall s, 137 CPU-s, 3.0 GiB RSS, 2.7 GiB anon, 10.3 GiB process VRAM and 29% process SM busy. Keep the incumbent three shapes for shared serving. [Device receipt](../../data/tmp/iso_kaggle_20261125/h1-eager-padding-budget/emission/profile.json)
