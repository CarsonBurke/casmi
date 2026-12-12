---
date: 2026-12-11
line: v33
arm: ordered-grid
status: completed
result: CUDA 36679, 5 initialized K128 bags. Ordered compact repeats passed 5/5 and 1 GiB retention 10/10 vs native repeats 2/5. Native, ordered, retained averaged 111.45, 111.95, 111.25 ms. No stable speed gain.
topics: speed, forward-model, training-recipe
---

## 2026-12-11: ordered-grid (v33)

### 2026-12-11 · Registration

[36618](2026-12-11_v33_grad-order.md) isolated repeated CUDA reductions on identical tensors as the largest source of gradient disagreements on three initialized K128 training bags. [36525](2026-12-11_v33_matched-k-grad-numerics.md) fixed a trained probe by also replaying serving shapes. The records search found no independent ordered compact option. Measure the cost and repeatability of adding `--ordered-grid-reductions` to the compact training path using the same row reduction arithmetic as matched replay. The selected K32 pack, missed-truth handling, importance weighting, numerical guards, dropout and other kernels stay fixed. A compact pass still has a different shape from serving. Keep the default unchanged.

Use the five fold-1 training positions 0, 2, 4, 5 and 8 and all checkpoint, shard and row hashes of [36497](2026-12-11_v33_grad-retention.md). Same initialized nonzero judge readouts, one immutable prepack per case, K128/Kgrad32 in BF16. N uses the native sums and original checkpointing. O enables ordered reductions. R enables ordering and 1024 MiB activation retention. Warm each arm once while checking padded work, charge, replay counts and removal of all instrumentation. Time N O R R O N on each, two calls per arm, with synchronized wall and CUDA stage times as in 36497. The pooled O/N time ratio is primary. Also measure R/O and R/N and report allocated peaks. No optimizer, grading, holdout, test or tuning.

Predict O costs 3–18% extra over N due to ordered sorts and launches. Predict R saves 2–10% vs O from activation reuse. Require identical RNG and masks throughout, unchanged padded work before backward, and gradient cosine above .99999 with unchanged top-1 and top-25 sets in all O/O and R/O comparisons. Report N/N and O/N separately as controls for native repeatability and changed rounding. No threshold change for compact pre-substitution or training validation. Flag changes in R/O beyond O/O and any missed criterion. Timing these five cases says little about the large-shape tail.

CPU tests under cpujob with 2 GiB, one CPU and 40s. Expect 7–18 CPU-s and .8–1.1 GiB peak RSS vs ~4 CPU-s and .55 GiB minimum to import, run synthetic forward/backward, verify the trainer, serving and numerical guards. No worker GPU jobs. For the lead's CUDA cost comparison, floor ~4.7 GPU-s for the 45 scoring calls at 36497's initialized rate plus loading and gradient readback. Expect 18–47 GPU-s, .005–.015 CPU-h and 3–4 GiB peak RSS vs ~1.7 GiB minimum for runtime, pack and gradient sets. Predict 4.5–6.5 GiB VRAM vs ~2.8 GiB allocated peak from 36497. Use mlq priority 2, 5G host, 8G VRAM, two CPUs and 78s. No persistent data beyond queue logs.

```sh
scripts/host/gpuscope --mem 5G --vram 8 --time-limit 78s -- .venv/bin/python .worktrees/v33-ordered-grid/scripts/v33/profile_ordered_grid.py --device cuda
```

### 2026-12-11 · Implementation and CPU verification

Both matched and ordered compact use `JointForwardPairformerConfig.uses_ordered_grid` to route every joint row sum through the same FP32 segmented reducer. The setting covers discovery, gradient selection, all-grad scoring, supervised missed truths, the direct numerical probe, and the evaluator. It preserves the training backend when loading these new checkpoints for serving. The original native path and legacy loader behavior remain the defaults. Compact keeps the selected pack and activation allowance. Matched retains serving geometry for numerical reference. The paired option `--audit-k-grad-replay-pair --ordered-grid-reductions` compares the two geometries with row order held fixed.

CPU 36665 passed 19/19 in 16.35 CPU-s and .74 GiB peak anon. Its paired fixture used 2.02 CPU-s. Reduced it to one bag with two gradient slots. After integrating the latest packing and matched grid writeback, 36675 passed 27/27 at 6c3e61c52, including all prior ordering and retention controls, in 16.94 CPU-s and .72 GiB peak anon. The BF16 CPU probe warns of a fallback RMSNorm kernel for FP32 weights. No test exceeded its CPU budget. Coverage includes missed-truth gradients, a deliberately corrupted compact pass rejected by the guard, unchanged selected shape, EMA reload, paired comparison, and instrumentation removal before timing.

### 2026-12-11 · CUDA measurement

36679 on 6c3e61c52 succeeded, mlq attempt 30616 stdout SHA256 8970c377…8543c7b. Every call preserved expected masks, RNG states and 399 active gradients. Native and ordered work traces were identical. R saved 14 cascade and seven energy replays on the same padded work seen in 36497. There were no auxiliary misses on these five cases.

| Training position | N ms | O ms | R ms | Replays saved |
|---|---:|---:|---:|---:|
| 0 | 123.36 | 108.12 | 103.10 | 7 |
| 2 | 100.83 | 103.95 | 105.04 | 4 |
| 4 | 111.86 | 111.92 | 113.10 | 3 |
| 5 | 130.90 | 136.72 | 138.47 | 2 |
| 8 | 90.31 | 99.02 | 96.54 | 5 |
| Mean per call | 111.45 | 111.95 | 111.25 | |

O/N pooled 1.0044 and median case ratio 1.0310. O was slower on four cases. N had a slow first call on position 0, 137.66 vs 109.06 ms. As a sensitivity check omitting that whole case raises O/N to 1.0408. R/O pooled .9938 and median 1.0105. R/N pooled .9982. Both predicted pooled effects were larger than observed. Mean CUDA event times N/O/R in ms were 74.23/77.43/78.94 forward, .498/.466/.478 loss and 36.71/34.04/31.81 backward. Retention saved backward work. The small pooled wall difference depends on one case.

| Comparison | Passes | Minimum gradient cosine | Max absolute gradient shift | Max total logit shift |
|---|---:|---:|---:|---:|
| N/N | 2/5 | .999987646 | .013495 | .001265 |
| O/N | 2/5 | .999987420 | .007813 | .001309 |
| O/O | 5/5 | .999999961 | .000244 | 2.38e−7 |
| R/O | 10/10 | .999999961 | .000244 | 4.77e−7 |

No top-1 or top-25 set changed. Native comparisons moved internal ranks by at most one. O/O and R/O preserved every rank, physical score, loss and pre-substitution diagnostic. Their only observed output changes were in the context residual and associated total scores, with double the maximum total shift in R/O. These initialized rows support compact ordering for matched-gradient audits. The [trained checkpoint pair](2026-12-11_v33_ordered-pair.md) separately tests geometry. Keep ordering and retention opt-in.

Peak allocation N/O/R 2.03/2.03/2.74 GiB, reserved 4.20 GiB. Wall 23.15s, 18.52 CPU-s including wrapper, 3.29 GiB process RSS, 2.69 GiB anon. Page cache raised total memory to 4.75 GiB with 98 MemoryHigh events and zero max events or kills. The reclaim and first-call asymmetry limit sub-percent time claims. Three 10-second gpulog samples tagged 36679 averaged 81.0 W including startup. The 30 timed calls occupied just 3.35s of that span.
