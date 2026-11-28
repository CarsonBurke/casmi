---
date: 2026-11-27
line: specworld
arm: core-v1
status: planned
result: unknown
topics: architecture, training-recipe, shortcut-leakage, neural-ranker
code: src/casmi/specworld/trunk.py, src/casmi/specworld/retrieve.py, scripts/specworld/train_stage1.py
scratch: data/tmp/specworld_core_20261127/
---

## 2026-11-27 · Shared trunks and whole-formula retrieval

The [SpecWorld design](../specworld-design.md) sets the shared trunk contract. The [NeuralMS V4 experiment](2026-11-27_neural-ms_direct-v1.md) verified the signed graph, measured scan and matched-control roles. The [W1 writer rescue record](2026-11-27_writer-analog_w1-c3-rescue-v5-24k.md) identifies the 111 pruning misses. The frozen error ledger has 91 of them inside the 1,713 donor-disjoint W1 queries. The catalogue prefix of the shared drawn-graph cache aligns with all 90,821,723 isomer-store drawings.

Train on sampled signed same-formula rival lists plus matched wrong-spectrum controls. Use normalized sqrt peak intensity, up to four measured scans per owner, and up to 96 observed peaks per scan. Alternate rotary heads encode pairwise m/z and neutral-loss differences. The first fit isolates the spectral and molecular retrieval heads with analog context disabled. The trunk also accepts dual-shift analogs and atom states for joint training. The attention-derived site cue requires edit supervision to establish calibration. For outer evaluation, score the whole formula slice, counting one slot per metric identity at the best drawing score. Label truth-formula scope as conditional. Report fixed K64 NP500 right/perm alongside this conditional retrieval, plus W1 disjoint, the frozen K128-pruned cohort, and H1. The wrong-spectrum uniform objective suppresses null variation during fit. The rank-based perm and rho gates require measurement.

Expected direction is higher recall than the legacy retained list at common depth, with recovery among the pruning cohort and NP500 K64 perm MRR@25 ≤ .100. Coverage, top-48 versus top-128, and rank share on the matched K64 roster are decisive separate readouts. H2 remains sealed.

### Signed fit profile prediction

At 12 owners, K16 signed lists, mean 26 atoms over up to 192 unique encodes and about 160 peaks across each of 24 right/wrong views, the forward and two adjoints require about 170–190 GFLOP/update. At 100 effective BF16 TFLOP/s, the dense math lower bound is about 1.8 ms/update. Peak and slot reductions add roughly 30 million elements per 32-update profile. Expected warm GPU event spans are 6–25 ms and host loader/launch costs under 20 ms/update. Profile eight warm and 24 measured updates on the real role tape. Allow ahead-of-time compilation and physical verification within a 7 min job limit. Predicted anon peak 3.5 GiB (5G declaration), native CUDA peak 1.8–3.0 GiB (5 GiB declaration). Reuse opens of the signed V4 graph and scan arrays, with no feature regeneration. The component fit budget is set after measuring compiled throughput and observed padding.

### First profile and compact-control amendment

Job 28001 succeeded on 240,400 signed owners, 1,601,698 scans and 259,757 eligible wrong-spectrum primaries. It measured 42.0 s wall, 60.8 CPU-s, 2.36 GiB anon and 1.43 GiB peak device memory. The first profile encoded both views for every owner, including duplicate right views when an admissible wrong spectrum was unavailable. The compact path encodes right spectra plus only wrong-spectrum rows with at least two safe candidates. For the same K16 graph workload, expect spectral arithmetic to fall by about 35–40% and live GPU memory to stay within the first profile's peak. Reprofile at 4G host / 2.5 GiB device with the same receipt, draws and measurement count.

### One-pass fit and exact evaluation budget

The compact profile (28005) completed all updates in 112 s including compilation (153 CPU-s, 2.7 GiB anon, 1.3 GiB device). The CPU-only input check (28004) bound the frozen panels and counted 3,390 queries, 3,035 distinct truth formulas, 8,261,601 catalogue drawings and 24,787 fixed NP500 drawings in each of its two acquisition lanes. The first input check (28003) rejected the rebased filesystem device identity. The existing signed V4 device rebind receipt resolved the difference while retaining the original input identity checks.

Fit one traversal of the 240,400 signed owners with batch 12 (20,034 updates, including the last partial batch), K16 rivals, .25 wrong-spectrum weight, native BF16 and fixed final EMA. The compact profile's measured arithmetic was about 117 GFLOP/update. The dense math floor is about 24 GPU-s at an assumed 100 effective TFLOP/s. Profile spans suggest about 140–275 GPU-s and a 250–450 s warm wall range, with 3–5 unique shape compiles and enough variance margin in the 14 min attempt limit. Forecast 2.8 GiB host and ≤1.7 GiB VRAM. Declare 4G / 2.25 GiB.

For the outer read, reuse the catalogue graph memory map and project a formula's slots once per model across all three held panels. Estimate 1.4 PFLOP for forward graph encoding before padding (8.26M × 26 atoms × 4 layers × 12 × 2 × 256²), about 14 GPU-s at 100 effective TFLOP/s. The bounded dense attention, launch/pinning and mmap paths will raise this. Expect roughly 200–400 GPU-s from ~43k graph tiles plus spectra and slot retrieval. The 1 KiB cached output per drawing is held for only the current formula. Declare 5G host / 3 GiB VRAM, from a predicted 3.3 GiB anon and 2 GiB device peak, with a 22 min attempt limit covering cold compiles and streaming reads.

### Matched acquisition amendment before evaluation

The archived right and permuted K64 proposals nominate their rows independently. They share 9,629 of 24,787 drawings, with fewer than two shared rows in 72 queries. Keep both historical nominations for their original MRR gate. Rescore every right-nominated drawing with the permuted acquisitions to measure the second permutation MRR and median Spearman on a fixed slate. Both acquisitions reuse the right-hand slot cache. The extra 24,787 dot-product reads do not add graph encodes.
