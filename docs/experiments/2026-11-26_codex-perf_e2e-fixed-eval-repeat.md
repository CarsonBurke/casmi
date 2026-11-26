---
date: 2026-11-26
line: codex-perf
arm: e2e-fixed-eval-repeat
status: completed
result: "Unchanged eval repeats differ by 9.54e-7 on the same S3 scores. Candidate repeats stay within 4.77e-7. All A/A and A/B score orders are identical."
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


### Measured repeat

Job 26789 ran all reads on the same model, exact weights,
source input and eval geometry. Each of the three unchanged
A/A reads differed by up to 9.54e-7 on S3 likelihood and
scores. The three A/B reads differed by at most 4.77e-7,
4.77e-7 and zero. All rank permutations were identical.
Bitwise score equality is stronger than this reference's
repeated execution achieves. No parity tolerance was
changed. This is fixed-weight evidence on the signed draw.
A full training rollout followed by held-panel evaluation
was outside the replay.

The job ran 15 s and measured 4.1 GiB peak device and
2.5 GiB host anonymous, inside its declared envelope.

[Fixed-weight A/A and A/B receipt](../../data/tmp/codex_e2e_perf2_20261126/fixed-eval-repeat.json)
