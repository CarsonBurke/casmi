---
date: 2026-11-25
line: iso-kaggle
arm: iso-only-omni-extractor
status: completed
topics: kaggle-serving, speed, architecture
code: src/casmi/isoformer/backbone.py, src/casmi/isoformer/serve.py
result: "Iso-only matched 15,904 FP32 score values and physical order on 32 W1 queries. Warm read 27.12 vs 27.16 s, with equal 6.01 GiB maximum allocator reservation. Kept incumbent."
---

## 2026-11-25: iso-only-omni-extractor (iso-kaggle)

The [W1 eager dispatch read](2026-11-25_iso-kaggle_stage2-eager-w1-throughput.md) spent 147.73 of 154.15 s in Omni stream intervals and 4.47 s in the IsoFormer head. The W1 ranker already has its Omni score channels. For the extra nominated head read, omit the incumbent-only prior, cell/list readout and channel assembly through the existing native IsoFormer extractor. Preserve the same S/Q/emission states, counted caps and hit/edge overflow checks. The diagnostic shared reader can still emit both models' channels. This optimizes the extra pass and leaves actual same-checkpoint activation reuse for its own qualification.

CPU tests cover old and new serving, full packed backbone equality, overflow metadata and the frozen alternative-backbone call. Forecast 7–24 wall s, 6–23 CPU-s, .65–1.45 GiB RSS, zero device memory and 0% GPU busy, at least 5 CPU-s and .45 GiB from imports and packed fixtures. Use two CPUs, 3 GiB and 45 s through `cpujob`.

Select 32 intact queries at equally spaced positions in the qualified 128-query W1 fixture by physical candidate-scan volume and qid. Read the exact same packed arrays, candidate order, first-clean shadow checkpoint and bounded FP16 forward module. Alternate A/B/B/A in one lease, with A returning both readers and B returning IsoFormer only. Require exact FP32 score bits and ranks on each arm relative to A. Report wall and stream times by arm. Expected 115–215 wall s, 95–240 CPU-s, 2.3–3.9 GiB host RSS, 6.6–9.8 GiB device peak and 35–75% whole-lease busy. Analytic minima are 20 GPU-s, 22 CPU-s, 1.1 GiB host and 4.5 GiB device. Use two CPUs, 5.5 GiB host, 11 GiB VRAM, a 10.5 GiB allocator cap, priority 2 and 290 s. This is the SM75 eager path on the 5090. [Paired driver](../../data/tmp/iso_kaggle_20261124/profile-iso-only.py)

GPU 25729 compared 3,976 candidates and all four learned score channels. Every arm had identical FP32 bits and physical output order, implying unchanged ranks with the same tie order. Wall A/B/B/A was 40.55/27.22/27.03/27.16 s. The first A paid 11.37 s extra in cold first-bucket Omni intervals versus the final A. Compare warm A's 27.16 s with B's 27.12 s mean. Its 23.07 s steady Omni stream interval fell to 22.93 s, about 0.6%, with unchanged maximum allocator reservation across arms. It spent 131.12 lease s, 138.93 CPU-s and 2.94 GiB peak resident memory. GPU process peak 6.73 GiB, wrapper busy share 46.6%, gpulog 42.2%, one second of full memory pressure and zero MemoryHigh. CPU 25728 passed 18 tests, and CPU 25745 covered both adapter signatures in the wider 23-test set. The runtime shortcut was dropped because it saved little compared with S/Q/emission while adding a second output mode. V2 and incumbent Kin2 have different learned weights, preventing exact reuse of their backbone activations. [Paired receipt](../../data/tmp/iso_kaggle_20261124/iso-only-w1.json)

The two writes within each arm had identical Parquet file digests. The input slate and one output per arm retain the exact candidate index and score evidence. [Slate](../../data/tmp/iso_kaggle_20261124/iso-only-w1-slate.parquet) · [Joint output](../../data/tmp/iso_kaggle_20261124/iso-only-w1-3.parquet) · [Iso-only output](../../data/tmp/iso_kaggle_20261124/iso-only-w1-2.parquet)
