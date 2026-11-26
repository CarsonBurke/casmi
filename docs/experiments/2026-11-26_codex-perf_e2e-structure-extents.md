---
date: 2026-11-26
line: codex-perf
arm: e2e-structure-extents
status: planned
result: unknown
topics: speed, training-recipe, eval-protocol
code: src/casmi/isoformer/train_s3.py
scratch: data/tmp/codex_e2e_perf2_20261126
---

## 2026-11-26

On the sealed eight-draw replay, S2 uses 10–15 of 30–32
token rows, and S3 uses 11–22 of 56–57 rows and 209–674
of 1,293–1,790 fragment chunks. Graph encoding accounts
for 79.69 ms of the correlated trace's summed device time.
Read exact physical prefixes on the CPU, quantize capacities
to a small set of sizes, and slice the same resident packed
views. Keep fragment and token placement, live formula
ordinals, sparse route keys, acquisition rows, and candidate
slots fixed. Skip lattice and edit batches. Compare this
cumulative arm with the Round 1 fast replay, including the
accepted common-state arithmetic for rotary and the S2 loss.

The analytic minimum is the paired eight-draw resident window
plus the same six-step warm trajectories and step-0/5
observations. Forecast 8–28 useful GPU-s, 0.03–0.10 CPU-h,
4–5 GiB host anonymous and 9–12.7 GiB VRAM. Declare 6G host,
16 GiB device and 4 CPUs, with a six-minute cold limit.
Expect the native encoder and row reductions to save
25–65 ms beyond the cumulative rotary, expanded-axis and
compiled-loss result. Require every common-state threshold,
score order and channel parity from the preceding record.
