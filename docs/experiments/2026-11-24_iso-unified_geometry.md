---
date: 2026-11-24
line: iso-unified
arm: geometry
status: completed
topics: compute-infra, speed, training-recipe
code: scripts/iso_unified/geometry.py
result: Sealed all 2,381,993 exact edge-count rows with 2,107,311 borrowed and 274,682 new counts. Maximum window 16.
---

## 2026-11-24: geometry (iso-unified)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Stage only missing kinetic geometry

The signed [Omni-NP population and edges](2026-11-24_omni-np_joint-fit.md) cover 1,417,203 of 2,381,993 candidate/acquisition pairs required by [Stage 3 lists](2026-11-24_iso-unified_lists-s3.md). Reuse exact Stage 2 count rows where the recorded base graph generation matches. Check sampled common pair counts exactly. Expect 50–85% of the 964,790 remaining pairs to be present in Stage 2. Prepare only residual missing pair buffers with the native count collation code. Expected cost .02–.05 CPU-h, floor .01 CPU-h for comparison, mmap gather and buffer write. Expected 1.4–2.6 GiB peak anon, minimum 1.0 GiB, three CPU slots and 4.5 GiB total cap. Attempt bound 330 s, no GPU. Register the actual pair/fragment count floor before any GPU count.

## 2026-11-24 · CPU projection and GPU count prediction

Job 25200 found 690,108 additional exact Stage 2 count hits (71.53% of initially missing rows). All overlapping sampled counts agree. It staged only 274,682 missing pairs across 100 native buffers. These contain 148,711,929 fragment/peak tests and take 1.13 GB on disk. CPU staging used 10.19 CPU-s, 1.37 GiB peak anon, and 4.28 GiB including page cache.

At 16.61B tests per 431 s in the original Stage 2 archive, the measured GPU floor is 3.86 GPU-s. Forecast 3–12 GPU-s of count work plus compile, buffer startup and output. Allocate 3.0 GiB host memory (estimate 1.3–2.1 GiB anon, .7 GiB floor for runtime and buffer rings), 3.8 GiB VRAM (estimate 1.5–2.9 GiB, .9 GiB minimum physical kernels/buffers/context), priority 2, three CPU slots and a 125 s cap. Merge count rows on CPU using the sealed physical pair ordering. The merge reads/writes ~40 MiB and should use <2 CPU-s and <.6 GiB anon.

## 2026-11-24 · Complete counted pack

GPU job 25214 counted the 274,682 new pairs, with 2.0 GiB process VRAM, 1.45 GiB anon and 22 s whole-lease wall. The cold staged job measured 7% job GPU busy. CPU 25217 used .61 CPU-s and .55 GiB anon to seal all 2,381,993 pair rows with widest observed match window 16. The final edge receipt is bound to the original Stage 3 roster and kmine2 row generation.
