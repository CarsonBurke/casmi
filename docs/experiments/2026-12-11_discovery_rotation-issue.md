---
date: 2026-12-11
line: discovery
arm: rotation-issue
status: completed
result: "38231 froze both 18,038-owner rotation predictions over 88,171,434 slots each. 705,371,472 bytes. Matched grade 38232 .538268 and .541350 RR@25 with formula supplied."
topics: inverse, retrieval-recall, eval-protocol, metric-key
code: scripts/discovery/rotation_grade_issue.py, tests/test_discovery_rotation_grade_issue.py
scratch: data/tmp/discovery_rotation_grade_20261211/issue/
---

## 2026-12-11 · Replay each rotating-fit reader over the exact earlier competition

Search for rotation-support and round-issue located the [fixed comparison](2026-12-11_discovery_round-issue.md), [rotated fitting sample](2026-12-11_discovery_rotation-support.md) and [fit protocol](2026-12-11_discovery_rotation-fit.md). The scored candidates remain exactly the same as the fixed comparison. Issuance has no answers, training-only targets, grades or held data. Adaptive TRAIN development, supplied formula for 18,038 queries. Keep all 88,171,434 comparisons per arm, including complete tails and the 446 queries without an indexed representative. Keep full FP32 values and the old tie, role and exposure contract. Runtime flags identify the exact earlier issue and associated fit receipts, plus the fresh fit. The grade loads both sealed dense tapes, verifies their complete payloads, then streams each arm's prices in turn. The earlier controls are shared directly. No recomputation of a candidate for a previously issued checkpoint and no persistent duplicate score rows. Always include the authentic 38057 catalogue control. For every treatment also require the corresponding nonrotating counterpart. Expectations for accuracy belong to the fit and grade records.

Prediction. Expect exact projection and score parity for the optimized 9,472-wide FP32 kernel versus each native model on the first tile of every profile window. Expect the full issue to have 2,540 tiles, one 23.95 GB read and no new queries absent from coverage. With two fresh arms infer near 12s in the main comparison loop using [38137](2026-12-11_discovery_scan-grade.md). Existing post-fit controls may be reused only with matching model definitions, receipt hashes and physical population.

**Compute before running.** Unit checks through cpujob, cap 3G, two CPUs, 30s, 2–7 CPU-s and .9 GiB peak RSS versus 1.5 CPU-s and .43 GiB for imports. Exercise one to three rotating fits, conditional input routing, mismatched pins, corrupted prior and current tapes and score ownership including shared controls. No model training. One CPU metadata check against the earlier bound issue under the same budget. GPU only under lead admission. With two new fits expected 5–12 GPU-s and 4–11 CPU-s for the three-window profile, 2.2 GiB RSS and 5.5 GiB reserved, minimum 3s and 1.4 GiB host for source authentication, query encoders and stream setup. Full issue expected 13–25 GPU-s, 10–24 CPU-s, 2.5 GiB peak host RSS and 5.5 GiB reserved vs ~9s and ~1.5 GiB host for reading 23.95 GB, ~196 TFLOP of first-layer projections, remaining inference and two score rows. Provisional 2 CPUs 4G host 9G device via mlq and gpuscope 25s profile, 43s issue. Update allocations after measuring and finalizing arm count.

## 2026-12-11 · Matched issue preflight

The fixed 38199 tape contains 2,468,800,152 bytes plus its receipt, SHA-256 509a509e3d9fc0d97db248a2d4faee249cb2399baaee77e1e33d345151aaf8e7, linked to the 38194 fit f2e57ab3a99f574c999d040202f4f24ec4ec59856cbc379d9ad6662c152a9109. [The rotation issuer](../../scripts/discovery/rotation_grade_issue.py) hard-binds both as defaults. 38209 passed all six synthetic checks in 2.13 pytest seconds, .45 GiB peak anonymous. That includes changed prior and current file bytes, a single smooth arm without a new catalogue fit, a mixed registry with reordered entries, one-time control mapping, wrong negative release, unsigned receipts and no duplicate stored columns. 38210 reconstituted the actual seven-row prior issue binding and byte length without reading outcomes. Process 1.13 CPU-s, .786 GiB RSS, .38 GiB sampled anonymous. Prior dense contents will be verified by the judge before any answer read.

The lead has selected catalogue and pair. The logical grade order is catalogue, pair, rot_catalogue and rot_pair. Only the two new rows require GPU inference. Their file has 705,371,472 bytes, staged in 64 MiB chunks. Keep both prior and new dense scores through the [matched grade](2026-12-11_discovery_rotation-grade.md). The GPU commands in the declared admission are `python -u -m scripts.discovery.rotation_grade_issue profile --fit <rotation-fit-receipt-hash>` and `python -u -m scripts.discovery.rotation_grade_issue issue --fit <rotation-fit-receipt-hash>`.

## 2026-12-11 · 38230 profile

The 38224 fit 00dda81bf0d99128360327022907c3360223cd9ba2590e7e643ac87a4f422afc authenticated. 38230 reproduced exact FP32 dot products on representative tiles with .128–.170s on the two later 262,144-row windows. Both use the same explicit normalized candidate prefix. 3.97 CPU-s, 1.792 GiB peak RSS, 1.154 GiB sampled anonymous, 3.296 GiB allocated and 4.203 GiB device reserved. Projection 11–14s for catalogue plus 4–7s startup and serialization, ~.006 CPU-h. Use 2 CPUs, 3 GiB host, 6 GiB device, 29s limit to cover I/O variance.

## 2026-12-12 · Complete issuance

38231 signed `issue/scores.json` at `27bcc3dbd13ce646869c12d533415c137e311db876208ee74f0098f640ded3ee`. Both arms share the 20,785,817-row stream. The retained `issue/scores.f32` digest is `5377ba14632e51f2da364b36a85a6df2df92f08702ed7c3935615e89f212597b`. The scan took 9.454s including 3.667s of reads. 12.05 process CPU-s, 1.855 GiB RSS and 1.155 GiB sampled anonymous, 3.294 GiB allocated and 4.203 GiB reserved on device. The [grade](2026-12-11_discovery_rotation-grade.md) and [diversity study](2026-12-11_discovery_round-diversity.md) use these exact rows, no re-encoding.
