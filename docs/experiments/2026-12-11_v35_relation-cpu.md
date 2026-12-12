---
date: 2026-12-11
line: v35
arm: relation-cpu
status: completed
result: "One CPU, synthetic 49×41×39 repeated-global batch. All three models plus preprocessing and restoration 393.41→173.38 ms (2.27×). Exact FP64 votes across three workload shapes."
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

### 2026-12-11 · The first readout layer

37659 used 1.85 CPU-s, .991 GiB RSS, .605 GiB sampled anonymous. The two-scan
split changed **zero** pooled readout inputs. The first difference was the
68 → 32 linear layer (1,177 changed hidden values, max 1.78e−15). Its SiLU
and scalar projection changed 1,046 and 38 values respectively, before the
global baseline was added back. A four-scan split had zero differences at
all hooks. Across eight further synthetic shapes the aligned split had
zero differing logits, including three small workloads needing no split.

Freeze the opt-in method for [CPU evaluation](../../src/casmi/v35/relation_cpu.py)
at 4,096 candidate-ion positions rounded down to complete groups of four
scans, with at least four scans per tile. Retain a tiny remainder in the
preceding tile if it has fewer than four candidate rows. This keeps the
original model implementation, normalization and reduction axes intact.
Test all arms, repeated equal scores, small and ragged shapes, a singleton
tail and rejection of wrong mode, dtype or device. Retain it only on exact
equality. Independent CPUjob fixtures 3G, 1 CPU, 34s. Floor 1.5 CPU-s for
imports and two calls, .45 GiB. Expect 3–9 CPU-s (.0025 CPU-h), .8 GiB RSS.

Time the whole synthetic physical-array-to-three-arm-logit call, including
canonical ordering on deliberately colliding globals, normalization,
conversion to FP64 and restoration. Warm both methods then A B B A one
thread. Primary 49 × 41 × 39 from 37171 with sensitivity 49 × 41 × 48 and
512 × 4 × 45. Compare exact logits per original position for every arm,
including invalid padding before restoration. Expect all-arm forward
speedup >1.5× on primary, overall >1.4×. CPUjob 3G, 1 CPU, 49s. At least
~3 CPU-s for 18 calls of roughly .1–.5s plus imports. Estimate 6–20 CPU-s
(.0056 CPU-h), .95–1.25 GiB RSS vs ~.5 GiB for imports and live tensors.
No trained arrays or checkpoints. No production gate or latency claim.

### 2026-12-11 · Reference ties

37665 passed the exact reference equality assertion, then failed a further
assertion that all duplicate physical rows within the batch receive equal
scores (paired and recycled, 72 × 4 × 39). As in [lineage](2026-12-11_v35_lineage.md),
the CPU reference itself can split identical inputs. Preserve all actual
reference ties and strict comparisons. Keep the exact score test unchanged
and compare duplicate-row order to the untiled model directly. Rerun the
five fixtures under the same budget as above (37665 wall 3s, .43 GiB
anonymous). No model changes.

### 2026-12-11 · Interleaved whole-reader experiment

37674 passed [five fixtures](../../tests/test_v35_relation_cpu.py) in 2.04s
pytest time, .43 GiB sampled anonymous. 37676 used one thread, 6.35 process
CPU-s, 1.014 GiB RSS, .586 GiB sampled anonymous within the measured scope.
[The harness](../../scripts/v35/profile_relation_cpu.py) preserved all 18,027
original-position logits across the three synthetic workloads, including
their exact comparisons. Both paths produced only negative infinity for
padding. Times include the physical sort, normalization, precision conversion,
three forward calls, validation and vote restoration. Excludes imports,
graph generation, upstream spectral prediction and serialization.

| Batch × candidates × peaks | Full ms A1 / A2 | Tiled ms B1 / B2 | Ratio |
|---|---:|---:|---:|
| 49 × 41 × 39 | 398.930 / 387.882 | 175.827 / 170.932 | 2.269× |
| 49 × 41 × 48 | 446.943 / 449.531 | 212.953 / 207.403 | 2.133× |
| 512 × 4 × 45 | 418.185 / 388.993 | 192.929 / 191.568 | 2.099× |

At the primary shape the three forward calls alone went from 387.01 to
166.75 ms, 2.32×. The sort with all global values identical cost 2.65–2.90
ms. These timings apply to synthetic inputs on this CPU and software stack.
Use `casmi.v35.relation_cpu.score(model, x, g, w, valid)` only on eval-mode,
CPU FP64 calls after standard normalization. Preserve the original complete
batch for comparison on different environments and weights. Signed scoring,
training, GPU inference and grades are unchanged.

### 2026-12-11 · Width sweep prediction

The first arithmetic counterexample involved width × batch modulo four.
Check all 42 supported candidate widths on synthetic random inputs, real
padding and repeated physical rows. Exercise an aligned split with trailing
groups of one through five scans. Include all three arms. Expect bit-exact
preservation. Require it for broad usage. One CPUjob, 1 CPU, 2G cap, 26s,
expected 2–9 CPU-s (.0025 CPU-h) vs imports plus ~.4M candidate-ion
positions evaluated twice and three models ~2 CPU-s. Expected RSS .8 GiB
vs ~.45 GiB import plus active tiles. Zero GPU.

### 2026-12-11 · Width sweep

37698 checked 393,026 padded candidate-ion positions, 50,193 valid
logits and 3,755 adjacent ties on synthetic acquisition batches with
widths 1 through 42. All arms retained every value, including padding.
3.12 process CPU-s, .730 GiB RSS, .395 GiB sampled anonymous. This adds
shape coverage for the one-thread CPU path. It does not establish equality
to GPU, multi-thread BLAS or a release binary.

Reproduce the timed comparison below. The other harness modes are
`pilot`, `trace` and `sweep`.

```sh
scripts/host/cpujob --mem 3G --threads 1 --time-limit 49s --name v35-relation-cpu-bench -- \
  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m scripts.v35.profile_relation_cpu bench
```
