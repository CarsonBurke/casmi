---
date: 2026-12-12
line: discovery
arm: prospective-streaming
status: completed
result: "Bit-identical 401.806M positive-peak read cost 10.06 CPU-s / .206 GiB anonymous vs 14.38s / 2.929 GiB. 538,549 retained scans had clipped peaks."
topics: speed, eval-protocol, shortcut-leakage
code: scripts/discovery/prospective_streaming.py
scratch: data/tmp/discovery_prospective_streaming_20261212/
---

## 2026-12-12 · Batch size cannot bound read-ahead

Records search for pre_buffer and iter_batches returned no direct prior. [39519](2026-12-12_discovery_prospective-b4-guard.md) and [39488](2026-12-12_discovery_prospective-botanical-guard.md) read 2,539,608 original public records with 2,048 and 8,192-row batches and nearly identical 3.7 GiB anonymous peaks. In 39519 anonymous mappings of 934, 922, 855 and 130 MiB grew during that pass. PyArrow defaults to pre_buffer=True in this environment. Test explicitly disabling read-ahead over memory-mapped input, and verify bitwise parity of the observation stream and counts of indexed records with any original positive peaks absent after clipping.

Two independent scope measurements under cpujob with one CPU each. Original 5 GiB, bounded 2 GiB, 50s each. Per pass expected 7–22 CPU-s (.0062 CPU-h), floor ~4 s for reading and validating 3 GB raw peak pages. Baseline predicts ≥2.7 GiB anonymous vs mapped <.8 GiB anonymous. File-backed pages up to 3 GiB, can evict under pressure. Measure the full dataset once per measurement as the cumulative buffering defect can arise across row groups. Predict 5–15% of already indexed observations have a longer positive list. No labels, no GPU, no protected role input. Reuse the lower memory path for the extended exclusion.

## 2026-12-12 · Full projection

39563 bounded / 39566 default agree on the complete peak-list and offset digest `c8261f2a26c8fea001adf94cb56b044a2075b99174a7fe2771e9a3d7c997023e`. 401,806,233 finite positive mass and intensity pairs, 30,674,988 on 354,832 rows entirely absent from the corpus. Among 2,184,776 already stored rows, 538,549 had more positive peaks on the raw acquisition. They accounted for 247,724,901 peaks, including 95,635,833 omitted in the corpus. This quantifies the size of a blind spot, not whether those additional ions are reliable. Include both views when checking copies.

The mapped no-read-ahead pass used 10.063 CPU-s, .206 GiB sampled anonymous, 1.879 GiB RSS. The baseline used 14.375 CPU-s, 2.929 GiB sampled anonymous, 3.089 GiB RSS. Reader configurations jointly affect page placement and pre-fetching. Timing order is uncontrolled, so rely primarily on memory. The new raw overlap check consumes `scripts.discovery.prospective_streaming.batches()`, which sets explicit `memory_map=True, pre_buffer=False` and keeps the physical ordinal. Do not alter old receipts signing the previous code. Receipts `bounded.json` c41a95b4a9aabf34ae6c007ed8c999703d8a71fb2ea1448292317192ae7652dd and `reference.json` c73e1c2af399f13b13b84960ee33fac9c66353d4acbb7237d1e368ba4a5929e3.
