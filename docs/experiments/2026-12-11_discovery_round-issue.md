---
date: 2026-12-11
line: discovery
arm: round-issue
status: completed
result: "38199 issued 617,200,038 finite FP32 scores across seven models in one 25.780s catalogue sweep. All seven optimized candidate paths matched native scores exactly on the checked tiles."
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

## 2026-12-11 · Software checks before profiling

38177 passed five synthetic tests and 38188 passed all seven, including a tiny LocalModel interacting across four channels, exact candidate prefix sharing, changed receivers, off-window sentinels and unsigned or corrupted scores. Pytest 1.76s and 1.82s, .45 and .44 GiB peak anonymous. The updated code checks a profile tile from the start of each window, a full-sweep tile at the beginning of issuance and every output for finiteness. The receiver reuses one device table per physical feature projection. Store the seven dense price rows in catalogue, pair, local, smooth, views, regular, combined order. Use the same calculations for the control and all new query and candidate representations. Different structure definitions retain their own post-projection weights.

Check the real receipt metadata and source declarations via cpujob 2 CPUs, 3G, 24s. This reads only control fit provenance, plan, counts and catalogue addressing metadata. It accesses no catalogue answer array or scores. Estimate 2–7 CPU-s (.002 CPU-h) and 1 GiB RSS vs 1.5 CPU-s and .4 GiB for imports. No GPU.

38192 verified full score shape [7, 88171434], the exact physical owner and ragged offset hashes 3df8969b and 97e9c1ae of 38064, the 38057 checkpoint hash, role and plan pin, and the eligibility of all seven candidate structures for a shared normalized prefix at contract f82973b7. It read no inference outcomes. 1.75 CPU-s, .833 GiB process RSS and .420 GiB anonymous. [Issuer](../../scripts/discovery/round_grade_issue.py) 066ed1bb and [tests](../../tests/test_discovery_round_grade_issue.py) ready for the lead-run profile. Commands under admitted GPU execution are `python -u -m scripts.discovery.round_grade_issue profile --fit <fit-receipt-hash>` and `python -u -m scripts.discovery.round_grade_issue issue --fit <fit-receipt-hash>`.

## 2026-12-11 · 38198 preflight

The 38194 fit pin f2e57ab3a99f574c999d040202f4f24ec4ec59856cbc379d9ad6662c152a9109 passed. All seven representations shared the normalized prefix and passed the per-window score check. Three actual disjoint windows of 262,144 representatives took .392, .353 and .345s with .051, .051 and .055s packed reads. Peak 1.80 GiB RSS, 1.15 GiB sampled anonymous, 8.54 GiB allocated, 9.72 GiB device reserved. Project 28.8s for the catalogue plus loading and serialization, 34–43s, ~.011 CPU-h, 2.5 GiB RSS and 11.5 GiB device. Use 2 CPUs, 4 GiB host, 14 GiB device, 57s limit to cover the first full write and memory traffic variation. Keep the tape for the upcoming matched rotation comparisons.

## 2026-12-11 · Complete issue 38199

[Receipt](../../data/tmp/discovery_round_grade_20261211/issue/scores.json) 509a509e3d9fc0d97db248a2d4faee249cb2399baaee77e1e33d345151aaf8e7, 4,011 bytes. The [fit](2026-12-11_discovery_round-fit.md) f2e57ab3 and 38057 catalogue control passed physical provenance. The start and end checks bound the same 20,785,817 representatives, 18,038 owners and 88,171,434 ordered slots per model. One pass through 23,945,261,184 packed bytes covered 2,540 tiles and 234,695,464 rectangle positions per model. Seven independent learned candidate towers shared the one normalized bit prefix. The first full-issue tile also passed exact equality against native scores for every arm. All 617,200,038 retained prices were finite. The dense FP32 payload digest is 959d91151f3608200da37e16cdcbc535baccc84ce8b9505a9d12f0d0e5a7989d, 2,468,800,152 bytes, stored in arm order. Keep this payload for [rotating-rival comparisons](2026-12-11_discovery_rotation-issue.md).

Catalogue loop 25.7805s with 3.7875s summed host reads. Per model 3.683s against 6.449s per model in the two-model 38137 sweep. This ratio includes different workloads and amortization over more arms. No isolated kernel speedup claim. Process 29.997 CPU-s, scope 28.919 CPU-s in ~31 seconds, process peak RSS 2.274 GiB, sampled anonymous 1.155 GiB, scope peak including file cache 3.160 GiB. CUDA allocated 8.539 GiB and reserved 9.717 GiB. Outcome and historical-grade parity checks belong to the [independent judge](2026-12-11_discovery_round-grade.md).
