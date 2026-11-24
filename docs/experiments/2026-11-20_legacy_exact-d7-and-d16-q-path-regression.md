---
date: 2026-11-20
line: legacy
arm: exact-d7-and-d16-q-path-regression
status: legacy
result: FP32 reference regression passes on exact D7 and D16 paths: max path-sum error 2.15e-5 nat CPU, 1.21e-5 CUDA, compiled q172005 replay total 3.81e-6 nat (gate .006); tests added
topics: inverse, likelihood-q
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 19916 at b2b89c7b
---
### Exact D7 and D16 q path regression

Bind q144187 to denovo's signed D7 path, its two ordered acquisitions
and the step-15000 A checkpoint. Bind q172005 to the exact 44-token
T-D/D1 overlap, using its seven recorded acquisitions and 16-token
prefix. Gate each CPU and CUDA path total at .006 nat. Separately
check the compiled D16 width-eight prefill and width-512 suffix
against dense scoring on the same memory. Enforce the .006 gate
before and after the cache transfer as well as on the path sum.
The explicit FP32 workspace must disable ambient autocast during
prefill. Historical AMP continues to use the existing sampler mode.

Predict 4–12 CPU-s for the eager CPU and GPU fixture builds, versus
2 CPU-s minimum and up to 1.4 GiB anonymous versus .35 minimum.
The compiled transfer needs about 1–3 GPU-s of actual instance
service, with ~.5 GPU-s useful packed work. With its model and
width-512 FP32 KV buffers expect peak device ≤4 GiB versus
roughly 2.5 GiB compulsory state, .032 CPU-h versus .004 minimum,
and 18–85 wall-s. Lease 115 s including lowering and test startup.
Run the same two exact paths on both devices and the transfer on CUDA.

Job 22198 passed the two exact CUDA regressions. Maximum path-sum
error across q144187 and q172005 was 2.15e-5 nat on CPU and 1.21e-5
on CUDA. The largest CPU–CUDA difference on either dense or cached
score was 1.95e-5. The compiled q172005 replay passed with prefix,
suffix and total errors of 2.38e-6, 7.70e-6 and 3.81e-6 nats,
respectively. The entire GPU test wrapper took 26 s, 32 CPU-s and
2.2 GiB peak anonymous. The focused CPU suite passed 45 tests,
with three queued CUDA tests skipped. The D7 fixture, original
T-D plan and raw sampled tape are bound by their recorded digests.

[Exact regression tests](tests/test_denovo_precision_regression.py) ·
[Queued CUDA receipt](data/tmp/e2s_20261109/logs/denovo-d7-d16-fp32-regression.log)

