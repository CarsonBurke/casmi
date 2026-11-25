---
date: 2026-11-25
line: iso-kaggle
arm: stage2-phase-attribution
status: completed
topics: compute-infra, speed, architecture
code: src/casmi/isoformer/train.py
result: "24 Stage 2 updates ran in 39 wall s. Warm updates averaged 216.94 ms, with 2.92 ms host prefetch wait. Per microbatch the backbone, PeakBag, forward and loss/backward stream intervals averaged 32.66, 1.51, 32.18 and 39.14 ms."
---

## 2026-11-25: stage2-phase-attribution (iso-kaggle)

The clean 25463 training slice had 46.3% attributable busy across mixed co-tenants. Its [hardware read](2026-11-25_iso-kaggle_stage3-async-telemetry.md) cannot assign the loss across CPU collation, device-side data preparation, model and optimizer. Measure device stream intervals separately in the existing short profile. These intervals include host submission gaps and contention. Measure the existing loader wait and whole lease alongside them. Use the cached three-epoch donor plan and same architecture as 25463, its established gauge weight and a fresh deterministic initializer. The profile freezes the first 48 ordered microbatches, executes 24 updates, and reports 19 after the existing warmup. The newer Stage 2 diagnostics path and current co-tenants differ from 25463.

CPU tests cover the Stage 2 training data/optimizer and the model, with 25–70 s wall, 23–65 CPU-s, .9–1.9 GiB RSS, zero GPU and 0% busy. The lower bound from focused model fixtures is 21 CPU-s and .5 GiB resident. Use two CPUs, 3 GiB and 95 s. GPU profile forecast 25–95 wall s, 25–120 CPU-s, 3.7–5.8 GiB host RSS, 8.5–12.4 GiB VRAM and 20–65% whole-lease busy. The same 24 updates need at least about 6 GPU-s based on the measured short steady windows in 25463, and a 17 CPU-s / 2.5 GiB host floor to load the real packs and collate their 48 batches. Use 7.5 GiB host, 12.75 GiB VRAM, four CPUs, a 145 s cap and priority 2. Report compute phases, loader work, peaks and busy before proposing a throughput change.

CPU 25593 passed 35 cases; the CPU optimizer fixture failed when the compiler queried visible CUDA capability and the test guard blocked initialization. It used 6.07 wall s, 5.85 CPU-s, .68 GiB RSS, zero GPU usage and zero MemoryHigh. No GPU attempt was admitted. Repeat with CUDA explicitly hidden in the CPU job. Forecast 5–14 wall s, 5–14 CPU-s, .65–1 GiB RSS, zero device memory and 0% busy, with a 4 CPU-s / .5 GiB import and fixture floor. Keep the 3 GiB and two-CPU reservation. The short GPU profile retains its original registration and depends on the passing CPU gate.

Hiding CUDA reached cold CPU NorMuon compilation. CPU 25595 hit the shortened deadline after 35 wall s, 33.39 CPU-s and .98 GiB RSS, with zero MemoryHigh and device use. Dependent GPU 25596 was skipped. Restore the 95 s CPU deadline and keep CUDA hidden. Forecast 35–82 wall s, 32–85 CPU-s and .95–1.6 GiB RSS with zero VRAM and 0% busy. Compilation and the known test floor account for at least 32 CPU-s and .9 GiB unless the previous cache write has already finished.

CPU 25600 found a truncated CPU `.so` on the shared compiler cache path after the prior timed-out compile. It used 8.09 wall s, 7.68 CPU-s and .69 GiB RSS, with zero MemoryHigh or GPU. Dependent 25601 was skipped. Isolate only the CPU test compile cache in experiment scratch so the GPU profile keeps its shared cache. The CPU forecast remains 35–82 wall s, 32–85 CPU-s, .95–1.6 GiB RSS, zero VRAM and 0% busy under 95 s. The input work remains the same.

CPU 25602 passed all 36 tests in 70.67 wall s, 69.90 CPU-s and .80 GiB peak RSS. Cold NorMuon compilation accounted for 64.63 CPU-s in the optimizer test. Zero MemoryHigh, VRAM and GPU busy. GPU 25604 uses the frozen snapshot `790bda7e9d27` and depends on this passing gate.

## 2026-11-25 · Profile result

The 19 post-warmup updates averaged 216.94 wall ms each. Prefetch wait was 2.92 ms per update, about 1.35% of the window. The first five updates took .61 s of host prefetch wait. Measured per microbatch stream means were 32.66 ms frozen backbone, 1.51 ms PeakBag, 32.18 ms IsoFormer forward and 39.14 ms loss/backward. Optimizer/diagnostics cost 4.14 ms per update on that stream. These CUDA event intervals include host gaps and co-tenant wait. The attribution bounds what host dequeue wait could save in this sample; it does not bound device allocator pressure, a cold first batch or every held roster. Profile diagnostics run every update here. No nonfinite values occurred. The prior timed-out test's zero-byte CPU compiler module was moved aside after confirming no process had it open. The accepted GPU profile used the normal shared compiler cache.

GPU 25604 took 39.0 wall s and 49.87 CPU-s. Peak RSS was 5.23 GiB, including 4.78 GiB anonymous, and peak process VRAM was 10.13 GiB. It saw 35,949 MemoryHigh events and 1.9 memory-full seconds. The wrapper attributed 12.4% utilization across the lease, and the 40-second gpulog sample attributed 2.7%. Cold initialization, CPU setup and contention contribute to the full-lease denominator. The same-lease comparison uses warm update wall time and exact final state as its primary pair of checks. [GPU log](../../.snap/logs/stage2-phase-attribution.log)
