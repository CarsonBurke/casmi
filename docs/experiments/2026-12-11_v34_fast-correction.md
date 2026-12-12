---
date: 2026-12-11
line: v34
arm: fast-correction
status: completed
result: "Exact requested V34 scores on 34,615 slots in each layout. Top-two correction against all rivals took .451s vs 2.242s full graph-major (4.98×), .344s vs 2.387s scan-major (6.95×), one CPU after Forward."
topics: speed, forward-model, shortlist
---

## 2026-12-11: fast-correction (v34)

### 2026-12-11 · Exact incident edges

[The raw reader](2026-12-11_v34_raw-reader.md) always projects the entire comparison graph. [Geometry](2026-12-11_v34_calibration-geometry.md) demonstrated nonadditive calibrated edge margins. Weakening the competition to a smaller induced graph [changes outcomes](2026-12-11_v34_slate-contract.md). For a caller requesting only selected outputs, retain every rival to each requested node. The centered raw likelihood needs no edges. The least-squares correction of one candidate uses only its incident edges, reducing n(n−1)/2 evaluations to m(2n−m−1)/2 for m nominated nodes. Keep clipping, pair-specific weights, common shifts, edge order, complete n denominator, dot product shape and subsequent scan aggregation identical. Retain the original full set of measured Forward inputs.

Compare against [37056](2026-12-11_v34_slate-model.md) on the instrument-corrected physical projection 22df6343. Use only authenticated offsets, membership, scan and molecule IDs, issued observations and the signed unlabelled score reference. No grade, nomination tuning, truth labels or replay panels. Measure raw-only, top two, five, 25 and all slots by the raw centered mean with input-order tie breaking as workloads. These are synthetic workloads on real data, no change to production policy. Require exact FP64 and within-set order equivalence on every requested raw, conditional and shared output. Stress empty observations, duplicated roster slots, unsupported slots, arbitrary caller-supplied selection, noncanonical graph order and the error from dropping unselected rivals.

Fixtures on one CPU via cpujob 2G / 45s. Minimum Numba, NumPy and tiny graph .25 GiB and ~1 CPU-s cached, expect .6 GiB RSS and 2–11 CPU-s. Real projection under cpujob 2G, one CPU, 48s. Warm both on one true scan. Time baseline and top-two correction interleaved A B B A, plus the other workloads once. 36972 took 2.78 CPU-s including 1,681,201 edges, array verification and writes. Minimum one authenticated 208 MB physical load plus the actual requested contacts, ~3–5 CPU-s and ~.32 GiB RSS including mappings. Predict 8–22 CPU-s (.0062 CPU-h), .6–.9 GiB peak RSS. Expect top-two workload under 12% of full edge count and >2× speedup on correction wall. Wider nominations may break even. No Forward execution, GPU or new data products.

### 2026-12-11 · Incident projection at 7db257b76

37262 passed four fixtures in 2.38s. 37268 verified exact FP64 and ranking for every requested score in all workloads. Serial baseline 2.328 and 2.475s. Raw top-two corrected against all original rivals .762 and .463s, ratio 3.92×. Raw scores alone .012s. Five nominees .779s, 25 nominees 2.166s, all slots 3.116s. Edges 162,055 / 389,740 / 1,435,450 / 1,681,201. 12.51 CPU-s, .484 GiB RSS, .184 GiB sampled anonymous. A full request has no omitted edges, so the sparse path is unwarranted. Numerical parity on the already scored grid does not imply identical candidates after changing the first-stage policy.

### 2026-12-11 · Follow-up before measurement

Dispatch the original complete projection when no edges can be skipped, avoid accumulating unused endpoint totals and keep peak scratch smaller. Include an explicit graph-major reordering of the same signed observations, matching the runtime order of the distinct keys. Keep the original 37268 workload and compare against the full graph-major scores. Expect exact order and equality at least to the same-layout computation, 3–5× on two nominees and no full-request penalty beyond raw centering. Fixtures as above. Two complete CPU passes for both layouts under cpujob, 2G, one CPU, 65s total. Minimum one authenticated projection, graph-major reindex, same warmed lower bound twice, ~6 CPU-s and ~.55 GiB. Expect 19–33 CPU-s (.0092 CPU-h), peak .85 GiB RSS including mapped files. Retain no reordered file.

### 2026-12-11 · Graph-layout baseline discrepancy

37312 passed all four fixtures. 37316 verified all requested scan-major scores and stable orders exactly. Full 2.475 / 2.299s, top two .344 / .343s (6.95×), raw .01184s, five .707s, 25 1.703s, all slots routed to the complete projector 2.157s. It then stopped before any graph-major sparse call. Reordering the original grid and using the original complete projector changed one conditional value among 34,615 by 1.7763568394002505e−15 compared with the scan-major reference. No order changed.

Hypothesis before rechecking the graph-major workload alone. Reordering only the signed forward and basis arrays before slate_model.readout reproduces that same delta due to matrix-vector rounding near the tail, even with identical projection bytes. Require zero differences for every score under the same physical input layout and compare strict and tied order to the original publication. Keep both differences visible and fail on any additional score difference. CPU job 2G, one CPU, 48s as above. Minimum one warmed projection pass plus two extra signed array reads, ~4 CPU-s, .4 GiB RSS. Estimate 9–21 CPU-s, .8 GiB RSS.

### 2026-12-11 · Exact layout-matched verification

37335 reproduced the single 1.7763568394002505e−15 discrepancy by only permuting the signed projected coordinates and raw scores before readout. No edges were evaluated in this control. Neither stable order nor ties changed. Recomputing both full and sparse graph-major potentials then matched those layout-specific values exactly for every workload. The [implementation](../../scripts/v34/fast_correction.py) preserves the row order and full dimensions of the matrix-vector product, even for sparse requests.

| Workload | Evaluated edges | Scan-major s | Graph-major s |
|---|---:|---:|---:|
| Original full projection | 1,681,201 | 2.387 | 2.242 |
| Raw only | 0 | .012 | .011 |
| Top two | 162,055 | .344 | .451 |
| Top five | 389,740 | .707 | .659 |
| Top 25 | 1,435,450 | 1.703 | 1.934 |
| All requested | 1,681,201 | 2.157 | 2.245 |

Baseline and top-two times average the paired A B B A observations. Other times are single passes. Graph-major 37335 used 10.90 CPU-s, .630 GiB peak RSS and .346 GiB sampled anonymous. Rerun [the proof](../../scripts/v34/fast_correction_check.py) via cpujob with two layout checks under one 65s cap.

```sh
scripts/host/cpujob --mem 2G --threads 1 --name v34-fast-correction-layouts --time-limit 65s -- env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m scripts.v34.fast_correction_check
```

Use only when the caller actually consumes a subset of the calibrated scores. Unrequested corrections are NaN, raw scores are available on all supported slots. Selected candidates retain every rival including those with unrequested outputs. Absolute scores differ if the input slate is changed. This is an opt-in downstream projection proof. No speed claim includes candidate generation, raw-spectrum encoding, Forward, data transfer or parallel scoring. No production nomination policy was changed or evaluated for accuracy.
