---
date: 2026-12-11
line: discovery
arm: round-issue
status: running
result: unknown
topics: inverse, retrieval-recall, eval-protocol, metric-key
code: scripts/discovery/round_grade_issue.py, tests/test_discovery_round_grade_issue.py
scratch: data/tmp/discovery_round_grade_20261211/issue/
---

## 2026-12-11 · One complete issue for the multi-arm inverse comparison

[38138](2026-12-11_discovery_scan-grade.md) used the [original full index](2026-12-11_discovery_refit-catalogue.md), 20,785,817 representatives and 88,171,434 scores per arm. Its archive and [38066](2026-12-11_discovery_isomer-grade.md) retired dense score matrices. Recover exact 38057 catalogue predictions in the same physical pass as the new models. [The replay bank](2026-12-11_discovery_catalogue-replay.md) must reproduce the old bits and every original slot. The [separate judge](2026-12-11_discovery_round-grade.md) owns accuracy forecasts, candidate lookup and scoring. Neither this issuer nor training receives the answer ledger. Exposed TRAIN family fold 0, supplied true composition, 18,038 queries including 446 missing witnesses, 106,004 scans. No sealed or held acquisitions. No deployment claim.

Prediction before scoring. Reproduce all baseline top positions and near-rival results including ties. Expect zero FP32 disagreements between the shared normalized-bit implementation and each eligible model's own candidate scoring on actual profile tiles. Keep the original 8,192-row tiling, column order and FP32 arithmetic from 38066. Do not split the final 9,472-coordinate dot product. Reuse the normalized prefix only when its definition is exactly the original one. Other candidate definitions use their actual forward pass. Read each packed candidate once per sweep, transfer all scores without top-k pruning, check finiteness and preserve arm order. Hash the complete dense output before any scoring. Keep the receipt and release the transient only after the independent judge has completed and the owner has authorized retirement.

### Cost and checks before execution

Synthetic tests via cpujob 2 CPUs 3G, limit 30s each, no GPU, estimate 2–7 CPU-s (.002 CPU-h) per pass and .9 GiB RSS vs 1.5 CPU-s and .43 GiB for imports. Test projected inputs and reordered queries, arbitrary model counts, fallback candidate functions, ragged support, tail tiles, ancestry, coverage and score corruption. No model training.

For six new models and a control, 7 × 98 TFLOP in the first structure layer alone, and 7 × 4.45 TFLOP for the historical rectangle products. The 23.95 GB cold read costs at least 3.8s from 38137 and is overlapped. The core compute floor at 60 TFLOP/s sustained FP32 is ~12s plus other layers, stores and launch overhead. Each normalized full-width buffer is .302 GB per tile. Reusing the prefix instead of normalizing and concatenating 6 more times saves at least 18 TB of memory traffic if every model qualifies. Minimum persistent device allocation ~7.4 GiB for seven dense query matrices, 2.47 GB scores and all model parameters, with one extra tile working set and allocator reserve. Predict ~11 GiB reserved, ~2.5 GiB process RSS and ~1.6 GiB anonymous vs 1.5 GiB host floor for authentication and lifting spectra in small blocks. Forecast 6–15 GPU-s and 6–13 CPU-s for a real profile of three disjoint 262,144-row windows, no prices published. Full sweep forecast 25–49 GPU-s, 18–45 CPU-s, 2.9 GiB RSS and 11.5 GiB reserved. Use mlq and gpuscope only under lead authorization, 2 CPUs, 4G host, 14G VRAM, 29s profile and provisional 67s full sweep. Reassess after profile and actual arm count.
