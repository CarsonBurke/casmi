---
date: 2026-11-24
line: iso-kaggle
arm: stage1-runtime-control
status: completed
topics: kaggle-serving, speed, compute-infra
code: scripts/kaggle/isoformer_fp16_parity.py, kaggle/build_assets.py
result: "Stage 1B matched every FP32 score bit and all ranks on 2,048 visible-16 K128 nominees using eager SM75-path FP16 on the 5090. Peak VRAM 3.13 GiB, whole lease busy 11.4%."
---

## 2026-11-24: stage1-runtime-control (iso-kaggle)

The [guarded shadow overlay](2026-11-24_iso-kaggle_union128-overlay.md) is waiting for the model line's clean Stage 2 fit and NP500 permutation gate. Use the older, independently audited Stage 1B Step 2973 as a serving control on the exact visible-16 union-128 slate. The [shared reader's separate throughput experiment](2026-11-24_iso-unified_serve-k128-throughput.md) uses 512 W1 queries and captured replay. This read tests the archived Kaggle runtime on the real 16-query slate against native `score_bags` using the eager SM75 dispatch and matched hit widths.

## 2026-11-24 · Registrations

Stage a local control bundle with the normal builder pinned to source `d8e01bdc` and Stage 1B `ef778b0b9f458964100c87283f90a2fc3591facffb3aea947a548c25f3bac85a`, retaining the S2o Kin2 checkpoint. The stage has the same 8–40 wall s, 7–25 CPU-s, 1.1–1.9 GiB RSS and zero GPU envelope as the original shadow bundle. Its floor is 5 CPU-s, .6 GiB host and a read of the staged files to seal the bundle. Use a 3 GiB cap and two CPUs.

Read 2,048 candidates on the existing counted pack in both the deployed joint and native FP16 readers, with deterministic CUDA, eager attention and the SM75 branches exercised on the 5090. Test all score bits and physical ranks. Forecast 19–52 wall s, 15–44 CPU-s, 2.0–3.3 GiB RSS, 3–5 GiB device peak and 10–45% whole-lease utilization on this small fixture. Floors are roughly 4 GPU-s for 32 comparative reads, 4 CPU-s for imports and scheduling, .8 GiB host and 1.9 GiB device. Allow 100 s, 4.5 GiB host, 6.5 GiB device, two CPUs and priority 2, with a 5.75 GiB allocator cap. Treat Stage 1B results as a control for transport and execution. Stage 2/3 and physical T4 measurements have their own gates.

CPU 25398 staged the local control bundle in 14.14 wall s and 10.35 CPU-s with 1.05 GiB RSS, zero MemoryHigh and zero GPU. GPU 25401 uses snapshot `36429574a28a` and the staged runtime after that CPU dependency. It is a small eager control alongside the separate shared-reader throughput experiment.

## 2026-11-24 · Stage 3 comparator fixture

The later qualification driver checks both ABSENT routing channels when emitted and records the manifests and both score-file digests. It also verifies checkpoint revocation before initializing CUDA. Test a probability drift, a signed zero drift, a missing routing channel, and an exact reorder. The focused CPU fixture should spend 3–12 wall s, 3–12 CPU-s, .5–1.1 GiB RSS and zero GPU, with a 3 CPU-s and .4 GiB import floor. Use one CPU and 2 GiB via `cpujob`. This comparator change leaves the Stage 1 score channels and comparison in the queued control unchanged.

CPU 25407 stopped before assertions because the entry-point `pytest` does not place the `scripts` namespace on its import path. Peak RSS was .52 GiB with zero GPU. Load the harness by its file path, as other staging tests do. Retry the same fixture under the registered forecast.

CPU 25409 passed the exact comparator fixture in 5.77 pytest s. The attempt used 7.07 wall s, 5.74 CPU-s, .51 GiB RSS, zero MemoryHigh and zero VRAM. It caught signed-zero drift with equal numeric ranks and probability drift on both rows.

## 2026-11-24 · Visible control result

Job 25401 matched all four score columns bit for bit, with zero rank mismatches across 16 complete 128-candidate units. The shared read took 29.09 s and native took 14.93 s. CUDA events attributed 15.52 s to Omni's first bucket rounds and 9.94 s to 13 steady Omni batches. The IsoFormer events totaled .64 s and host loader wait was .11 s. The attempt used 51.8 wall s, 53.8 CPU-s, 2.55 GiB RSS, 2.46 GiB anon, 3.13 GiB device and zero MemoryHigh. Whole-lease busy was 11.4% from the wrapper and 13.2% from independent 50 s gpulog sampling. The large first-bucket intervals include host enqueue gaps. This measures the eager parity path, while the separate captured W1 profile measures serving throughput. [Receipt](../../data/tmp/iso_kaggle_20261124/stage1-visible-control/parity.json)
