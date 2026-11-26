---
date: 2026-11-26
line: codex-perf
arm: e2e-rope-compact
status: planned
result: unknown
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
