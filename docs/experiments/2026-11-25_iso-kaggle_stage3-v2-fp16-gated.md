---
date: 2026-11-25
line: iso-kaggle
arm: stage3-v2-fp16-gated
status: stopped
topics: kaggle-serving, eval-protocol, shortcut-leakage
code: kaggle/build_assets.py, scripts/kaggle/isoformer_fp16_parity.py
result: "Independent Stage 3 v2 permutation MRR@25 .1517 exceeded .11. Shadow staging and W1 FP16 parity skipped without attempts."
---

## 2026-11-25: stage3-v2-fp16-gated (iso-kaggle)

The [signed K128 preflight](2026-11-25_iso-kaggle_stage3-library-projection.md) verified the four panels' physical candidate, acquisition and geometry bindings. Begin trained-model parity on the eight registered W1 K128 bags, covering 1,024 candidates and 2,304 counted graph–acquisition pairs. Both paths must read the same exact staged head and V2 backbone, use the same signed sidecar and compare every FP32 score and ABSENT channel bit and physical rank. Force the eager SM75 FP16 dispatch on the 5090. A physical T4 and a signed live donor producer remain separate gates.

CPU staging depends on success of owner job 25753. Verify its report's explicit gate and permuted NP500 MRR@25 ≤ .11 before copying weights. Require the held RAG score receipt to name the frozen head SHA `39e867c654a4beda05a9495370a7cde86d9c7fed6ee892c83e75e688e2217fc8` and independent V2 backbone SHA `f07f0c89c9b07407beef21fb67e3765b7cdca5748a3f62986ec82336d5a1d3ea`. Stage a local shadow bundle with archived runtime `c8a6fa54` and bind the gate, source scores and weights in the qualification receipt. No upload or serving activation. Forecast 10–32 wall s, 8–30 CPU-s, .9–1.9 GiB peak RSS, zero VRAM and 0% GPU busy. The staging floor is the exact two-weight copy and overlay verification, at least 5 CPU-s and .65 GiB. Use two CPUs, a 3.5 GiB cap and 95 s through `cpujob` inside its dependent mlq allocation. [Stage driver](../../data/tmp/iso_kaggle_20261124/stage-v2-fp16-gated.sh)

The first GPU read depends on successful staging. Forecast 18–62 wall s, 16–64 CPU-s, 2.2–4.0 GiB host RSS, 4.5–9.8 GiB peak process VRAM and 20–55% whole-lease busy. The two exact comparative passes require at least 4 GPU-s, 8 CPU-s, 1.15 GiB host and 3.5 GiB device memory. Use priority 2, two CPUs, a 5.5 GiB host cap, 11.5 GiB declared VRAM, a 10.5 GiB Torch allocator cap and 100 s. Keep the native held checkpoint comparison local and separate from promotion.

CPU 25768 waits for 25753, and GPU 25770 waits for 25768. The archived scoring code and parity runner match the relevant files in frozen snapshot `b3678bcc24ac`. The latter excludes the pending isotope-column CUDA Graph change. W1 sidecar manifest SHA `ce90a61931f702acaf6862bf6e049d14ca805352eb255a28200dc4878c841264` matches the preflight. Queued dependents reserve no running CPU or GPU allocation.

## 2026-11-25 · Stage 3 v2 fails the independent gate

Job 25753 reported NP500 permuted MRR@25 of .1517 against the .11 ceiling and exited 1. Its eval lease used 230.87 wall s, 263.29 CPU-s, 3.13 GiB peak host RSS and 16.7 GiB peak process VRAM. The wrapper measured 39% GPU busy and 84,009 MemoryHigh events. Both dependent jobs skipped before admission. This checkpoint remains out of the Kaggle bundle. [Independent permutation report](../../data/tmp/gemini_20261124/stage3_v2_eval/np500_k64_perm_report.json)
