---
date: 2026-11-26
line: codex-perf
arm: e2e-rope-compact
status: completed
result: "Rotary, constant columns and native expanded-only prefix compaction improve the paired resident median from 270.89 to 245.73 ms. Steps 0/5 have identical losses and score ordering. Whole-device power 313.3 to 289.1 W."
topics: speed, training-recipe, eval-protocol
code: scripts/iso_unfreeze/joint_step_perf.py
scratch: data/tmp/codex_e2e_perf2_20261126
---

## 2026-11-26

In trace 26743, the head accounts for 5,942 model and 2,780
intensity launches. The axial stack alone accounts for 29.16 ms
of summed device time, with additional time from candidate
and atom blocks separately. Fuse the axial rotary input and
adjoint with separate fp32 operations and a single conversion
to BF16. Read the original query tables directly, sharing each
row across candidates. Remove repeated host-to-device constant
index transfers in kinetics and intensity. Compare both arms
on the Round 1 fast path and also measure counted native extent
compaction against that same baseline.

Require the Round 1 step-0/5 common-state thresholds, identical
score orderings, and an exact rotary forward/adjoint unit test
including the actual head-major storage strides. Record both
paired wall time and whole-device watts; score evaluation keeps
the eager rotary path.

The lower bound is eight paired resident steps plus six state
updates per arm for parity and warmup on the same recorded
geometry. Predict 10–45 useful GPU-s, 0.04–0.12 CPU-h including
compilation, host anon 4–5 GiB and at most 12.7 GiB VRAM, with a
6G host cap, 16 GiB reservation, four CPUs and a six-minute
limit. The new kernel eliminates the materialization of two
full-width fp32 rotary tables and four temporary grids per
Q/K call; expect 10–30 ms from head traffic and reduced launch
overhead. Counted compaction may remove additional device work.

### Measured replay

Job 26754 measured 270.889 → 245.730 ms over 16 interleaved
pairs. The included first pair took 866.6/831.4 ms after a
late compile in both arms. Arm medians remain the registered
statistic. The baseline warm loop mistakenly used the tighter
expanded shape. Timed baseline steps used original geometry,
and candidate and reference both had untimed parity steps.
Later replays warm each arm at its own geometry.

The profiler counted 20,543 → 20,399 ordinary launches
and 27 → 5 stream waits. With extended launches included,
it counted 21,337 → 21,217. This comparison combines the
fused rotary path, constant column transfers and compacted
expanded geometry. It does not estimate the marginal effect
of rotary. Whole-device power averaged 313.3 → 289.1 W,
and the job used 4.61 GiB peak anonymous host memory.

At common steps 0/5, both losses matched bitwise, gradients
had relative L2 errors 1.43e-4/2.01e-4, and weights
4.51e-8/2.92e-7. Maximum score differences were 9.54e-7
and 1.34e-7 with every sampled rank unchanged. The two CUDA
rotation fixtures matched values, strides and adjoints
bitwise in BF16 and FP32. CPU job 26755 passed 106 targeted
tests. The replay qualifies numerical parity for the sampled
training steps. Full-fit held-panel parity is unmeasured.

[Paired replay receipt](../../data/tmp/codex_e2e_perf2_20261126/round2-compact.json)
