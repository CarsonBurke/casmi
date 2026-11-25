---
date: 2026-11-25
line: iso-kaggle
arm: w1-capture-eager
status: stopped
topics: kaggle-serving, speed, compute-infra
code: src/casmi/isoformer/serve.py, src/casmi/cuda_graph.py
result: "Eager reference emitted scores; CUDA capture hit two CPU-to-device constant constructions, including kinetic statistics padding in 25757. No capture parity or speed result."
---

## 2026-11-25: w1-capture-eager (iso-kaggle)

The [paired W1 attribution](2026-11-25_iso-kaggle_iso-only-omni-extractor.md) found 0.6% steady Omni stream savings from dropping the unused readout and 42.2% whole-lease GPU busy. [Earlier CUDA capture](2026-11-24_iso-unified_serve-k128-throughput.md) did not finish its FP16 head. Retain the exact qualified 32-query W1 input, early shadow-safe checkpoint, eager SM75 FP16 head, one whole query per unit and bounded cut gather. Compare ordinary eager Omni against the existing fixed-shape `GraphedForward` option in A/B/B/A. Count first-bucket setup independently of repeated buckets. Require all score channels and physical output order to match, measure both whole-call and warmed Omni timing, and use the existing no-compile T4 dispatch. Use actual 5090 hardware and treat capture performance on T4 as unmeasured.

Forecast 125–225 wall s, 120–260 CPU-s, 2.5–4.3 GiB host RSS, 8.8–12.0 GiB peak process VRAM and 40–75% whole-lease busy. Capturing each shape costs at least one real warmup and pool allocations, so prioritize meaningful steady savings with a credible amortization. Analytic minima for the four reads are 23 GPU-s, 22 CPU-s, 1.1 GiB host RSS and a 4.5 GiB geometry/device working set. Use priority 2, two CPUs, 5.5 GiB host, 13 GiB VRAM with a 12.5 GiB allocator cap, and 270 s. [Paired driver](../../data/tmp/iso_kaggle_20261124/profile-w1-captured.py)

GPU job 25748 is bound to snapshot `b3678bcc24ac` and the passing CPU gate 25746.

GPU 25748 wrote eager A's scores, then CUDA capture stopped in fused isotope geometry. PyTorch advanced indexing constructed a temporary CPU list index and copied it during capture. Move the fixed isotope-weight column indices into a nonpersistent device buffer for both eager and dense form. The attempt used 45.40 wall s, 48.54 CPU-s, 2.71 GiB peak host RSS and 6.7 GiB peak process VRAM. Gpulog busy 26.8%, zero MemoryHigh events. Preserve A's original score bits for an independent pre-change reference. Repeat the same A/B/B/A plan, cap and resource forecast after the two touched CPU test panels. CPU gate forecast 9–32 wall s, 7–31 CPU-s, .65–1.55 GiB RSS, zero VRAM and GPU busy. Minimum 6 CPU-s and .5 GiB. Use two CPUs, 3 GiB and 55 s.

CPU 25749 hit 55 s before completing the broad emission suite. It used 53.76 CPU-s and 1.89 GiB peak RSS with zero VRAM or MemoryHigh. The dependent GPU 25750 received no attempt. Restrict the gate to emission equivalence and edge geometry, the compiled/fused definitions and the joint/native IsoFormer comparisons. Forecast 8–24 wall s, 7–25 CPU-s, .6–1.75 GiB RSS, zero VRAM and 0% GPU busy. Minimum 6 CPU-s and .5 GiB for imports and the fixture. Retain two CPUs, 3 GiB and 55 s. The paired GPU forecast and sample remain unchanged.

CPU 25751 completed ten selected cases and then timed out at 55 s. It used 52.11 CPU-s and 2.04 GiB peak RSS, with 1,683 MemoryHigh events and no GPU activity. The dependent GPU 25752 received no attempt. Run the four existing joint/native parity cases plus the small formula-only geometry and zero-offset checks. Leave the GPU fused proof to the paired old/new eager/capture read. Forecast 6–16 wall s, 5–17 CPU-s, .55–1.2 GiB RSS, no VRAM and 0% GPU busy. Minimum 5 CPU-s and .45 GiB for imports and fixture. Use two CPUs, 3 GiB and 35 s. No change in the GPU forecast or registered 32-query fixture.

CPU 25755 passed all six tests in 8.09 wall s with 7.15 CPU-s, .62 GiB peak RSS and zero MemoryHigh, VRAM and GPU busy. GPU 25757 uses snapshot `31c9363e198b`, the same fixed sample and the saved pre-change eager score file.

GPU 25757 passed the earlier list-index site and hit another host-constant upload at kinetic statistics padding during CUDA capture. The attempt stopped after 20.17 wall s, 22.59 CPU-s, 2.69 GiB peak RSS and 6.69 GiB process VRAM, with zero MemoryHigh and 40.7% wrapper busy. The paired capture arms remain unqualified. Keep the independently tested eager runtime for the Stage 3 shadow package. The exact candidate code remains in the frozen snapshot.
