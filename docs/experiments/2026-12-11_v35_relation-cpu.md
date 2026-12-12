---
date: 2026-12-11
line: v35
arm: relation-cpu
status: running
result: unknown
topics: speed, neural-ranker, kaggle-serving
code: scripts/v35/profile_relation_cpu.py
---

## 2026-12-11: relation-cpu (v35)

### 2026-12-11 · Prediction and cost

[Relation](2026-12-11_v35_relation.md) retains all rivals and contracts reusable
ion and candidate factors. [Fast correction](2026-12-11_v34_fast-correction.md)
could omit output edges for selected nominees on the older graph. Recycled
messages carry every rival's first update into the next. Retain every edge,
including its masks and reduction order. [Layout cost](2026-12-11_v35_layout-cost.md)
illustrates the value of grouping work around physical layout. Here the
[signed planner](2026-12-11_v35_slates.md) uses 43 batches, 41 candidates
on 2,047 of 2,053 scans, 38.59 measured ions per candidate on average. A
49 × 41 × 48 FP64 call uses 23.5 MiB per 32-wide activation and 47.1 MiB
for the feed-forward hidden layer. The local 9900X has two 32 MiB L3 domains.
Independent acquisitions allow much smaller working sets on CPU.

Use synthetic arrays and freshly constructed evaluation models only. No
stored measurements, old scores, GPUs, fits or grades. Keep the trained
architecture and tensor shapes including unequal padding, empty ion votes,
identical physical rows and a nonzero return projection. One CPU and no
thread pools. Time candidate canonicalization on random and repeated global
values, normalization, dtype conversion and all three model calls separately.
Predict dense inference dominates even with repeated globals. Compare the
original recycled forward with slicing the batch axis alone at 2, 4 and 8
scans per call. Use interleaved forward and inverse order after warmup.
Record exact logits, weak order and timing. A changed comparison disqualifies
the formulation. If it changes any finite value, isolate the reduction before
adoption. Expect ≥1.3× on the wide input. If preprocessing dominates, optimize
the stage responsible instead. Do not modify the signed issuers.

Pilot via cpujob 3G, one CPU, 46s. Floor ~2 CPU-s for imports and ~1–3 CPU-s
for 1.2M intermediate candidate-ion cells with ≥24 GFLOPs and repeated dense
intermediates. Predict 5–18 CPU-s (.005 CPU-h), .95 GiB RSS versus a .4 GiB
import floor plus at least two 23.5 MiB tensors. Use casmi.usage. Retain
only the reproducible harness and record.

### 2026-12-11 · Dense path and readout investigation

37649, one CPU. Process 3.10 CPU-s, .975 GiB RSS, .642 GiB peak sampled
anonymous. Synthetic 49 × 41 × 48 FP64 recycled calls took 228.918 and
229.545 ms. Splitting along the acquisition axis at eight, four and two
scans averaged 116.65, 105.43 and 99.40 ms. Four and eight preserved every
score. Two changed eight scores by up to 5.55e−17 with all orders and ties
unchanged. Single stage measurements gave 4.810 ms random global
canonicalization, 4.645 ms with all global rows identical, 13.435 ms
normalization, 2.632 ms conversion, 160.075 / 117.663 / 221.667 ms for
the three models. A second sort strategy has little scope here.

The final width-32 to scalar projection can take a different reduction
path on a short tail. Test identical inputs and activations using hooks
at the readout, two-scan slices vs whole. Preserve the original scalar
projection shape if it is the source of drift. Compare an aligned alternative
with no extra module implementation if the two-scan drift disappears for
whole groups of four. Include odd ion widths, narrow, short, global-only,
and singleton cases. Select a method only if every FP64 value including
tied copies matches on these synthetic checks. CPUjob 1 CPU, 3G, 40s.
Minimum model import, one full and two sliced calls, .55 GiB/2 CPU-s.
Estimate .95 GiB, 3–13 CPU-s (.0037 CPU-h). No data or GPU.
