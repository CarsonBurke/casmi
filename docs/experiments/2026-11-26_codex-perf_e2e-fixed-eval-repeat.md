---
date: 2026-11-26
line: codex-perf
arm: e2e-fixed-eval-repeat
status: planned
result: unknown
topics: speed, eval-protocol
code: scripts/iso_unfreeze/joint_step_perf.py
scratch: data/tmp/codex_e2e_perf2_20261126
---

## 2026-11-26

The cumulative fast fit passes common-state training in
26776, but its first direct-eval S3 likelihood and combined
score differ by 9.54e-7. The new bitwise eval criterion missed.
Measure unmodified A/A against the same acquired masks and
physical draw. Observe three repeats of the original and
candidate eval arithmetic at fixed identical weights on the
same model and original dimensions. Compare every output and
complete rank order. If reference repeats are bitwise exact,
retain the pre-Round 2 evaluation forward wherever the new
arithmetic differs. If reference repeats vary, report the
observed exactness limit without changing the registered
criterion after the result.

The minimum is eight S2/S3 fixed-weight eval forwards
without backward or optimizer state. Predict 1–8 useful
GPU-s, 0.01–0.045 CPU-h and at most 4 GiB reserved device
and 3.5 GiB host. Use a 4 GiB PyTorch allocator limit, 5 GiB
device reservation, 4.5G host, four CPUs and three minutes.
