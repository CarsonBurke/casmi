---
date: 2026-11-25
line: iso-kaggle
arm: stage2-eager-w1-throughput
status: completed
topics: kaggle-serving, speed, compute-infra
code: src/casmi/isoformer/serve.py
result: "Bounded cut gathers kept all four FP16 score channels bit-exact over 1,024 H1 rows and reduced shared peak reservation 9.55 to 5.77 GiB. W1 completed 16,264 candidates at 8.61 GiB process VRAM and 47.2% gpulog busy."
---

## 2026-11-25: stage2-eager-w1-throughput (iso-kaggle)

The previous [representative serving job](2026-11-24_iso-unified_serve-k128-throughput.md) stopped at FlexAttention, and retry 25424 was cancelled before admission. The serving owner handed off the open utilization read when moving to C3. Measure the actual eager SM75 dispatch and the first audited clean Stage 2 checkpoint, which already matches native scores and ranks bit for bit across 4,096 candidates. Stage 1B has different head dimensions. Use only the audited checkpoint SHA-256 and frozen Kin2 backbone. Keep the model in shadow and avoid a second native forward on this throughput fixture.

Reuse the sealed 512-query W1 roster (65,416 visible-panel nominees). Select 128 intact queries at equally spaced positions by candidate × scan count and qid, with the endpoints. Preserve physical candidate and scan order. One whole K128 unit per batch, eager FP16 attention, exact counted widths, two worker threads and a 12.25 GiB PyTorch cap. Profile the staged runtime on the 5090 dispatching the SM75 branch. Both physical T4 throughput and complete Kaggle end-to-end time require hardware evidence.

Forecast 75–200 wall s, 64–215 CPU-s, 2.3–4.4 GiB host RSS, 5.5–11.2 GiB process VRAM, and 25–70% whole-lease busy. A warm visible-16 lower bound over this W1 geometry is roughly 20 GPU-s, 25 CPU-s, 1.2 GiB host and 3 GiB device. Use 5.5 GiB host, 13.5 GiB VRAM, priority 2, two CPUs and 265 s. Queue after the Stage 2 paired training profile reaches a terminal state so they compete for no simultaneous capacity. [Registered driver](../../data/tmp/iso_kaggle_20261124/profile-w1-sm75.py)

GPU 25621 uses snapshot `68fcced39c66` and the existing sealed shadow package runtime. It holds no lease while waiting for 25614.

Cancel unstarted 25621 to move its dependency to the trainer comparison that covers both changes. The GPU command, runtime package, W1 input cohort, resource forecast, and 265 s cap are identical.

GPU 25623 reuses snapshot `68fcced39c66` and queues after 25622 reaches any terminal state.

## 2026-11-25 · Memory failure at the cut gather

GPU 25623 failed inside `FragmentEncoding.fragment_states`, where an eager fp16 call materializes the float32 `(fragment slots, 3, hidden)` directed-cut gather before reducing across the three cuts. It requested 1.92 GiB at 11.83 GiB resident under the 12.25 GiB PyTorch cap. No W1 output was issued. The attempt used 21.2 wall s, 23.11 CPU-s, 2.66 GiB RSS (2.43 GiB anonymous), 11.9 GiB process VRAM and zero MemoryHigh. Wrapper busy was 11%, gpulog busy 8.3% across 30 sampled seconds. Keep the same roster and contraction order. Bound the eager temporary in destination-row tiles before repeating the same performance read.

## 2026-11-25 · Bound the eager cut temporary

Tile only eager no-grad FP16 fragment accumulation in destination rows. Keep the same GEMM, table reads, three-cut reduction dimension and FP32 addition order before converting to the original activation dtype. Bound the cut index-select tensor to 256 MiB and use one FP32 output for the epilogue. Other execution modes retain their existing implementations. CPU tests compare the output's bit representation over multiple tile sizes. Forecast 7–30 s wall, 7–31 CPU-s, .55–1.3 GiB RSS, zero VRAM and 0% GPU busy, with a 4 CPU-s and .4 GiB lower bound for imports and fixtures. Use two CPUs, 3 GiB and 65 s. Score and rank parity on the real eager FP16 runtime is the GPU gate.

### Bounded temporary GPU receipts

Clone the frozen runtime source by reflink and substitute the single tested forward model module (SHA-256 `c2c5cdc832e2f55726dada008ba5b184b0f0e1850f5d0fb77131290cd71bb16d`). Use the same staged weights and the archived H1 eight-query exact score receipt. Match every FP32 score bit and hence physical ranks. A prior H1 allocation attempted a 1.38 GiB cut intermediate, so tiled code is exercised at real sizes. Forecast 20–48 wall s, 19–57 CPU-s, 2.1–3.6 GiB RSS, 8.5–11.3 GiB process VRAM and 17–52% whole-lease busy. The minimum is 6 GPU-s, 4 CPU-s, .8 GiB host and 6.5 GiB device. Use 5 GiB host, 11.75 GiB VRAM, an 11.0 GiB allocator cap, two CPUs, priority 2 and 95 s. [H1 comparison driver](../../data/tmp/iso_kaggle_20261124/qualify-bounded-cuts.py)

After exact H1 parity, repeat the same 128-query W1 workload, eager stage settings and reservations from 25623, with this single source change. W1 stays at the 12.25 GiB allocator cap and 13.5 GiB admission declaration. Forecast 75–210 wall s, 64–225 CPU-s, 2.3–4.4 GiB RSS, 8.5–12.7 GiB total VRAM and 25–70% busy. The original compute and memory floors apply. Establish fit before comparing throughput.

CPU 25716 passed 15 tests, with four GPU cases skipped, 8.09 wall s, 7.43 CPU-s and .55 GiB peak RSS. Zero MemoryHigh, VRAM and GPU busy. GPU 25718 depends on this gate; GPU 25719 waits for exact H1 parity. Both use frozen snapshot `2412e2ca8957` and the reflinked runtime with only the bounded forward module changed.

### Exact H1 and admitted W1

GPU 25718 returned all 1,024 H1 scores and every FP32 score bit and rank agreed with the archived original reader. The shared call took 21.18 s and its reserved memory fell from 9.55 to 5.77 GiB (−39.7%) on the same batch sizes. The lease took 28.7 wall s, 30.75 CPU-s, 2.64 GiB peak RSS (2.39 GiB anon) and 6.49 GiB peak VRAM. It had zero MemoryHigh, 24.1% wrapper busy and 16.8% gpulog busy over 30 seconds. [H1 parity receipt](../../data/tmp/iso_kaggle_20261124/bounded-cut-h1.json)

GPU 25719 successfully read all 128 eager SM75 W1 queries, 16,264 candidates and 40,328 physical instances, using the unchanged 12.25 GiB allocator cap. There are up to seven scans per query. It used 161.2 lease s, 172.90 CPU-s, 2.99 GiB peak RSS (2.48 GiB anon), 8.61 GiB peak process VRAM and zero MemoryHigh. The wrapper attributed 47.0% GPU busy and gpulog 47.2% over 170 seconds. The shared call took 154.15 s, with 147.73 s in the Omni CUDA event intervals, 4.47 s in the IsoFormer head intervals and .24 s waiting for the CPU batch producer. Those intervals include contention. This is a fit and throughput read on the 5090 SM75 branch. The physical T4 rerun and 80% utilization gate remain open. [W1 profile receipt](../../data/tmp/iso_kaggle_20261124/first-clean-w1-sm75.json)
