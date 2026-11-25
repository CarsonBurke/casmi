---
date: 2026-11-25
line: iso-kaggle
arm: stage2-eager-w1-throughput
status: running
topics: kaggle-serving, speed, compute-infra
code: src/casmi/isoformer/serve.py
result: "The 128-query eager FP16 profile is registered after the trainer comparison; GPU 25623 pending."
---

## 2026-11-25: stage2-eager-w1-throughput (iso-kaggle)

The previous [representative serving job](2026-11-24_iso-unified_serve-k128-throughput.md) stopped at FlexAttention, and retry 25424 was cancelled before admission. The serving owner handed off the open utilization read when moving to C3. Measure the actual eager SM75 dispatch and the first audited clean Stage 2 checkpoint, which already matches native scores and ranks bit for bit across 4,096 candidates. Stage 1B has different head dimensions. Use only the audited checkpoint SHA-256 and frozen Kin2 backbone. Keep the model in shadow and avoid a second native forward on this throughput fixture.

Reuse the sealed 512-query W1 roster (65,416 visible-panel nominees). Select 128 intact queries at equally spaced positions by candidate × scan count and qid, with the endpoints. Preserve physical candidate and scan order. One whole K128 unit per batch, eager FP16 attention, exact counted widths, two worker threads and a 12.25 GiB PyTorch cap. Profile the staged runtime on the 5090 dispatching the SM75 branch. Both physical T4 throughput and complete Kaggle end-to-end time require hardware evidence.

Forecast 75–200 wall s, 64–215 CPU-s, 2.3–4.4 GiB host RSS, 5.5–11.2 GiB process VRAM, and 25–70% whole-lease busy. A warm visible-16 lower bound over this W1 geometry is roughly 20 GPU-s, 25 CPU-s, 1.2 GiB host and 3 GiB device. Use 5.5 GiB host, 13.5 GiB VRAM, priority 2, two CPUs and 265 s. Queue after the Stage 2 paired training profile reaches a terminal state so they compete for no simultaneous capacity. [Registered driver](../../data/tmp/iso_kaggle_20261124/profile-w1-sm75.py)

GPU 25621 uses snapshot `68fcced39c66` and the existing sealed shadow package runtime. It holds no lease while waiting for 25614.

Cancel unstarted 25621 to move its dependency to the trainer comparison that covers both changes. The GPU command, runtime package, W1 input cohort, resource forecast, and 265 s cap are identical.

GPU 25623 reuses snapshot `68fcced39c66` and queues after 25622 reaches any terminal state.
