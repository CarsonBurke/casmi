---
date: 2026-11-25
line: iso-kaggle
arm: stage3-async-telemetry
status: running
topics: architecture, speed, compute-infra
code: src/casmi/isoformer/train_s3.py, tests/test_isoformer_fixed_step.py
result: "Stage 3 removes six scalar host reads per ordinary update. The fixed two-update checkpoint and rounded training telemetry match the fixture; six CPU tests passed. GPU throughput pending."
---

## 2026-11-25: stage3-async-telemetry (iso-kaggle)

The clean Stage 2 slice `25463` advanced 3,322 updates in 1,616 wall s. It used 2,625 CPU-s, 5.29 GiB peak anon, 12.37 GiB device memory and 46.3% attributable GPU busy over 1,622 sampled seconds. MemoryHigh recorded 5.97M reclamations with 78.5 s memory-full stall, which accounts for under 5% of wall time. It shared the card throughout. Sampled epoch-0 steady ranges gave about 413 ms/update and 53% process busy. Epoch-1 intervals measured 274–530 ms/update and 40–71% process busy with different co-tenants. The slice predates current Stage 2 deferred diagnostics.

Stage 3 still forces a host read of the gradient norm before the optimizer and reads five scalars per update for logging. Defer all six until the log interval. Retain the original FP64 serial sums in update order and the current validation, loss, optimizer and checkpoint semantics. Probe the fixed-fit CPU fixture at its real log boundary and run checkpoint tests. Forecast 6–20 wall s, 5–20 CPU-s, .65–1.3 GiB RSS, zero VRAM and 0% GPU busy. Lower bounds are 3 CPU-s and .4 GiB RSS from imports and the two-update fixture. Use two CPUs and 2.5 GiB through `cpujob`. Throughput impact requires a same-work paired GPU read.

CPU 25539 passed all six tests. The fixed fixture issued its update-2 checkpoint and read its one expected training log with pinned metric and gradient-norm values. It used 6.07 wall s, 5.54 CPU-s, .52 GiB RSS, zero VRAM, zero busy and zero MemoryHigh. The ordinary training path now has one batched telemetry read at the log interval. The dedicated profile path retains explicit timing synchronization.
