---
date: 2026-12-11
line: v33
arm: ordered-grid
status: running
result: unknown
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
