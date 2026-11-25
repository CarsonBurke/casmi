---
date: 2026-11-24
line: spec2fp
arm: cuda-profile
status: completed
topics: inverse, training-recipe
code: scripts/spec2fp/train.py
result: 50 updates in .342 CUDA-s (6.84 ms per update), 3.7 GiB process VRAM, 19.24 s cold compile, 8% whole-lease GPU busy.
---

## 2026-11-24: cuda-profile (spec2fp)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Real-shape CUDA training profile

Use the [resident pack](2026-11-24_spec2fp_resident-fit-pack.md), receipt SHA256 7f6cd2623231c1ea77fb060992d9cd53989e739f213e76ad4686b5309b7a1706, and the [reader protocol](2026-11-24_spec2fp_formula-residual-reader.md). The full objective runs BF16 with 256 bags and 96 peak slots. The main bitwise cohort contributes 123 public NP, 56 other public and 45 Enveda-180 bags per update. An additional 32 public bags contribute the certified candidate-list loss only. Physical spectra come from within the same owner-stratum row. Acquisition dropout and independent CE/intensity jitter run inside capture. Enforce a 25% physical Enveda-180 scan cap on every sampled batch. Verify all array digests on CPU and check their stat signatures before transfer. Use a real optimizer update and sample through the resident graph for each of 50 timed replays, after three warm compile steps.

**Compute forecast.** Reserve 5 GiB host memory and 6 GiB VRAM at priority 2 for at most 210 s. The resident representation is 1.4 GiB. The irreducible four-layer forward/backward dense projection floor is about .39 TFLOP per repetition plus the fingerprint heads and attention. Estimate .1–.5 GiB optimizer, model and CUDA state, about 1.5–2.5 GiB transient saved activations plus capture storage, and 1–5 GPU-s of warm updates for the profile. The job reads and transfers 1.4 GiB once. Expect 1.6–3.8 GiB host peak during compilation, with approximately 0.8 GiB minimum for the runtime and compiler state. Measure compile, staging and whole-lease activity separately and use the observed timing and reservation to size the full fit.

## 2026-11-24 · Measured profile

GPU job 25058 took .34194 CUDA-s for 50 measured updates and .34198 s host wall over the same window. The whole attempt took 26 s and was 8% GPU-busy. Cold compile and priming took 19.24 s. Device peaks were 2.81 GiB tensors allocated, 3.02 GiB caching allocator reserved and 3.7 GiB process VRAM from the lease audit. Anon peak was 1.7 GiB. The optimizer counter confirmed 53 updates including priming. The inputs were fully resident before the timed window, and the measured warm time is within .1 ms of its CUDA event time. A warm full fit uses the same compiled shapes and optimizer graph.

The host logger gives 174 W mean board power and 31% device activity over its 20 s sampled overlap. This is whole-card telemetry including the concurrent Gemini training lease. The profile process peak was 3.7 GiB.
