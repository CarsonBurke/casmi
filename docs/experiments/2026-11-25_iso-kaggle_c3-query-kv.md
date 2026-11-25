---
date: 2026-11-25
line: iso-kaggle
arm: c3-query-kv
status: completed
topics: generation, writer, speed
code: src/casmi/denovo/fast_decode.py, src/casmi/denovo/model.py, src/casmi/aligned/writer.py
result: "Compact query-owned K/V matched real GPU draws, scores, completion and RNG exactly. Conditioning storage 3 GiB to 6 MiB; peak reservation 6.01 to 3.01 GiB. No repeatable decode speed claim."
---

## 2026-11-25: c3-query-kv (iso-kaggle)

The writer's existing multi-query no-prior path cut blind `w=0` latency by 3.2–5.0×. In the current shared `GuidedDecodeWorkspace`, each K/V and mask becomes a dense draw-width copy whenever more than one query shares a workspace. Keep one immutable conditioning projection per physical query. At FP32 or BF16, feed each query's draw rows through the original four-dimensional SDPA geometry, using a stride-zero K/V view and preserving draw order. Keep autoregressive self K/V per draw and leave the original dense option available for the A/B. This tests whether lower resident memory and update traffic outweigh one additional cross-attention launch per physical query. The separate no-donor fast path belongs to the writer script owner.

The CPU fixture compares projected and rebound memories in a two-query workspace with mixed valid and empty context, both conditional-only and guided paths. Compare sampled IDs, conditional and prior scores, done mask and generator state exactly. Forecast 6–17 wall s, 5–17 CPU-s, .55–1.05 GiB RSS, zero VRAM and 0% GPU busy. Lower bounds are 4 CPU-s and .45 GiB for imports and local fixture writes. Use two CPUs, 2.5 GiB and 40 s. A real GPU speed or parity claim requires a clean certified writer, signed acquisition tape and a separate paired registration.

CPU 25780 passed eight tests in 3.03 wall s with 2.64 CPU-s and .43 GiB peak RSS. Zero VRAM, MemoryHigh and busy. The dense and per-query paths preserved all draw IDs, both FP32 scores, masks and generator state before and after switching which physical query has analog context.

## 2026-11-25 · Paired GPU decode on archived measured spectra

Start on the archived `lossless_s0` writer used by the existing stage-1 comparison. Freeze eight measured NP500 queries spread over the physical scan-count range. Take each query's first archived physical candidate formula without reading truth labels. Reuse the writer's ordinary hypothesis input builder. Record the exact checkpoint and score input digest before decoding. This establishes performance and equivalence on the measured conditional path only. Context-equipped CUDA parity and leaderboard evidence are separate. Forecast for CPU tape preparation 8–30 wall s, 7–32 CPU-s, .7–1.7 GiB RSS, zero VRAM and GPU busy. The floor is 4 CPU-s and .45 GiB for loading the config, archived spectra and annotation arrays. Use two CPUs, 3 GiB and 55 s. [Tape builder](../../data/tmp/iso_kaggle_20261124/prepare-c3-cache-profile.py)

Decode A/B/B/A with 512 draws per query, graph chunks of 23 tokens, two queries per workspace, no formula prior and the same generator state per arm. A uses tiled conditioning and B query-owned conditioning. Report graph setup independently from rebound and sampled draw time. Require exact equality of draw IDs, score bits, done masks and final generator state to A before any runtime adoption. Expect 80–280 wall s, 60–360 CPU-s, 2.1–4.0 GiB RSS, 5–9 GiB process VRAM and 20–65% lease busy including compilation. The floor is 8 GPU-s, 9 CPU-s, 1 GiB RSS and 2.5 GiB VRAM for the four real draw passes and one resident model. Use two CPUs, 5.5 GiB host, 10 GiB VRAM, priority 2 and 325 s. [Paired decode](../../data/tmp/iso_kaggle_20261124/profile-c3-query-kv.py)

CPU 25785 wrote the signed eight-query tape in 11.10 wall s with 11.01 CPU-s and .56 GiB peak RSS. Zero VRAM, GPU busy and MemoryHigh. GPU 25786 depends on that receipt and runs snapshot `d8a4e0628c44`. [Tape receipt](../../data/tmp/iso_kaggle_20261124/c3-kv-inputs.json)

Review found that inferring grouped draw layout from the mask shape could change ordinary callers that broadcast a mask over per-draw K/V. Carry the known draw width explicitly on the compact cache and reject beam reordering of that fixed-layout cache. Cancel 25786 before admission to test the revised path. Repeat the eight focused CPU cases, including this ownership check. Forecast 3–9 wall s, 2–8 CPU-s, .4–.9 GiB peak RSS, zero GPU busy and VRAM. The floor is 2 CPU-s and .35 GiB for imports and fixtures. Use two CPUs, 2.5 GiB and 30 s. Retain the original GPU forecast and tape.

CPU 25790 passed all eight tests in 3.03 wall s with 2.78 CPU-s and .43 GiB peak RSS. Zero VRAM, MemoryHigh and device busy. GPU 25791 waits on this gate and uses the corrected snapshot `6625d4d12c02`.

GPU 25791 matched every draw, both FP32 score files, completion masks and final generator states across A/B/B/A, eight queries and 512 draws per query. Conditioning K/V storage fell from 3,221,225,472 to 6,291,456 bytes (512× smaller). Maximum allocator reservation fell from 6.01 to 3.01 GiB. Decode intervals were 2.13/3.28/3.30/3.44 s, with setup 7.93/6.51/.06/.07 s. The final warm A was slower than either B, while the first A was faster than both. This establishes a memory win on conditional-only decode and leaves a repeatable latency gain unproven. Leave the explicit option for callers that need a smaller lease. CUDA parity for context and nonzero guidance remains outside this read.

The attempt used 33.28 wall s, 37.56 CPU-s and 1.94 GiB peak RSS with 6.72 GiB peak process VRAM and zero MemoryHigh. Wrapper GPU busy 28.5%, gpulog 23.5% over 40 sampled seconds including setup. Use a 7–8 GiB declaration for this paired ordinary-evidence configuration if repeating it. Different context width or query count needs its own peak. [GPU parity and memory receipt](../../data/tmp/iso_kaggle_20261124/c3-kv-profile.json)
