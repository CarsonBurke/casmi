---
date: 2026-11-25
line: iso-kaggle
arm: w1-capture-eager
status: running
topics: kaggle-serving, speed, compute-infra
code: src/casmi/isoformer/serve.py, src/casmi/cuda_graph.py
result: unknown
---

## 2026-11-25: w1-capture-eager (iso-kaggle)

The [paired W1 attribution](2026-11-25_iso-kaggle_iso-only-omni-extractor.md) found 0.6% steady Omni stream savings from dropping the unused readout and 42.2% whole-lease GPU busy. [Earlier CUDA capture](2026-11-24_iso-unified_serve-k128-throughput.md) did not finish its FP16 head. Retain the exact qualified 32-query W1 input, early shadow-safe checkpoint, eager SM75 FP16 head, one whole query per unit and bounded cut gather. Compare ordinary eager Omni against the existing fixed-shape `GraphedForward` option in A/B/B/A. Count first-bucket setup independently of repeated buckets. Require all score channels and physical output order to match, measure both whole-call and warmed Omni timing, and use the existing no-compile T4 dispatch. Use actual 5090 hardware and treat capture performance on T4 as unmeasured.

Forecast 125–225 wall s, 120–260 CPU-s, 2.5–4.3 GiB host RSS, 8.8–12.0 GiB peak process VRAM and 40–75% whole-lease busy. Capturing each shape costs at least one real warmup and pool allocations, so prioritize meaningful steady savings with a credible amortization. Analytic minima for the four reads are 23 GPU-s, 22 CPU-s, 1.1 GiB host RSS and a 4.5 GiB geometry/device working set. Use priority 2, two CPUs, 5.5 GiB host, 13 GiB VRAM with a 12.5 GiB allocator cap, and 270 s. [Paired driver](../../data/tmp/iso_kaggle_20261124/profile-w1-captured.py)

GPU job 25748 is bound to snapshot `b3678bcc24ac` and the passing CPU gate 25746.
