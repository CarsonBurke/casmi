---
date: 2026-12-11
line: v34
arm: fast-correction
status: running
result: unknown
topics: speed, forward-model, shortlist
---

## 2026-12-11: fast-correction (v34)

### 2026-12-11 · Exact incident edges

[The raw reader](2026-12-11_v34_raw-reader.md) always projects the entire comparison graph. [Geometry](2026-12-11_v34_calibration-geometry.md) demonstrated nonadditive calibrated edge margins. Weakening the competition to a smaller induced graph [changes outcomes](2026-12-11_v34_slate-contract.md). For a caller requesting only selected outputs, retain every rival to each requested node. The centered raw likelihood needs no edges. The least-squares correction of one candidate uses only its incident edges, reducing n(n−1)/2 evaluations to m(2n−m−1)/2 for m nominated nodes. Keep clipping, pair-specific weights, common shifts, edge order, complete n denominator, dot product shape and subsequent scan aggregation identical. Retain the original full set of measured Forward inputs.

Compare against [37056](2026-12-11_v34_slate-model.md) on the instrument-corrected physical projection 22df6343. Use only authenticated offsets, membership, scan and molecule IDs, issued observations and the signed unlabelled score reference. No grade, nomination tuning, truth labels or replay panels. Measure raw-only, top two, five, 25 and all slots by the raw centered mean with input-order tie breaking as workloads. These are synthetic workloads on real data, no change to production policy. Require exact FP64 and within-set order equivalence on every requested raw, conditional and shared output. Stress empty observations, duplicated roster slots, unsupported slots, arbitrary caller-supplied selection, noncanonical graph order and the error from dropping unselected rivals.

Fixtures on one CPU via cpujob 2G / 45s. Minimum Numba, NumPy and tiny graph .25 GiB and ~1 CPU-s cached, expect .6 GiB RSS and 2–11 CPU-s. Real projection under cpujob 2G, one CPU, 48s. Warm both on one true scan. Time baseline and top-two correction interleaved A B B A, plus the other workloads once. 36972 took 2.78 CPU-s including 1,681,201 edges, array verification and writes. Minimum one authenticated 208 MB physical load plus the actual requested contacts, ~3–5 CPU-s and ~.32 GiB RSS including mappings. Predict 8–22 CPU-s (.0062 CPU-h), .6–.9 GiB peak RSS. Expect top-two workload under 12% of full edge count and >2× speedup on correction wall. Wider nominations may break even. No Forward execution, GPU or new data products.
