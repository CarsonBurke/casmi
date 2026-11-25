---
date: 2026-11-24
line: analog-ctx
arm: entropy-parity
status: completed
topics: analogs, speed
result: "Hybrid entropy kernel 2.36× faster (16.07 to 6.80 CPU-s) with all 115,529,196 scores bitwise equal across 95 real np500, clean_z and H1 scans."
code: scripts/analog_ctx/entropy_parity.py
scratch: data/tmp/analog_ctx_20261124/entropy-parity.json
---

## 2026-11-24 · Entropy duplicate-detection parity

The [judge analog bank](2026-11-19_legacy_judge-analog-channel.md) spent 426 of 457 wall-s searching its frozen index. `casmi.records find 'hybrid search'` identified its prior profile and `find 'frozen-entropy-index'` identified the frozen W1 replay. The current guarded coverage spends several hundred CPU-s on its first panel. In the search's hot loop, the backend concatenates and merge-sorts direct-hit and loss-hit spectrum IDs to find duplicates. With index peaks separated by 50 mDa, each 40 mDa window contains at most one peak per spectrum. Stamp direct matches by spectrum ID, then lookup loss IDs against that stamp. Keep spectral scoring and top-K selection unchanged.

Predict bitwise equal full score vectors on 96 acquisitions sampled at uniform offsets from the np500, clean_z and H1 scan populations, in both polarities, with each acquisition searched by both implementations. Predict 1.2–1.8× search CPU speedup. Run alternating order in a single process and prime each polarity once on real rows outside the timed comparison. Forecast .012 CPU-h and 0 GPU-s, minimum .004 CPU-h based on search of peak posting lists and checking about 96 million comparison positions. Predicted anon RSS .36 GiB, minimum .03 GiB for score rows and timestamp work plus mapped peak postings. Run through cpujob with one core and a 1.5 GiB cap and a three-minute limit. The score reads are a parity and cost profile on the real path.

### 2026-11-24 · Result

Job 24914 searched 95 usable acquisitions. One sampled np500 acquisition had no cleaned peaks. Both polarities were represented in each panel. All 115,529,196 score entries were bitwise equal. The legacy kernel used 16.069 CPU-s and the stamped kernel 6.801 CPU-s (2.36×). Panel ratios were 2.27× for np500, 2.36× for clean_z and 2.46× for H1. The full read used 23.71 CPU-s, 0.802 GiB peak anonymous and 1.340 GiB inclusive. The profile excludes per-query shortlist selection from the kernel ratio.
