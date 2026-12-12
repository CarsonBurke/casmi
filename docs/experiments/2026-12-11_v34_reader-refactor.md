---
date: 2026-12-11
line: v34
arm: reader-refactor
status: completed
topics: forward-model, shortlist
result: "Warmed projection 2.19× and 2.16× faster with four CPUs on 129,024 and 108,848 synthetic edges, every score byte identical. 101 tests and both packaged CLI comparisons passed."
---

## 2026-12-11 · Live V34 raw reader

Review of 21 assigned files found that the [isolated scorer](2026-12-11_v34_raw-reader.md) in 9cd915eae uses the exact pinned [whole-slate model](2026-12-11_v34_slate-model.md) complete-graph reduction. Each acquisition computes its own unordered edges and node values. Matrix-vector readout follows once across the original graph-first layout. Preserve this ordering, FoldA block membership, public package entry point, all original pins and existing receipts. Separate live scoring from package and file I/O. Compare a bounded parallel projection by complete scans to the same pinned serial kernel, restoring the original node order before readout. Preserve empty measurements and duplicate slots. Reject a returned grid with invalid scan ids even if its mixed-radix key collides with a real slot.

Use only deterministic synthetic physical grids for this record. No chemistry, benchmark data, archived grades, training, GPU or promotion. Check every score bit (including NaNs), old and new blocking for a mixed roster, empty scans, overlapping query aliases, graph-major order, wrong assignment and misplaced data. The independent reviewer runs the isolated raw command comparison separately. Tests via cpujob, two CPUs 3G and 55s cap. Floor ~2 CPU-s and .4 GiB for imports, expect 4–20 CPU-s (.0056 CPU-h) and ~.9 GiB resident including Numba. Alternate serial and 4-core warmed projection on 64 scans × 64 distinct candidates at 40 selected peaks, 129,024 unordered edges per call. Repeat on mixed widths and empty measurements. Small slates retain serial execution. Predict 1.4–3× faster projection for 4 cores if kernel cost dominates. Require exact parity and measured benefit before keeping parallel execution. This timing isolates the physical projector, excluding Forward, scan parsing and disk reads. CPUjob 4 CPUs, 3G cap and 77s, one native thread per worker. Approximate floor .15 CPU-s per wide reduction for ~.5G scalar operations and 10 MiB input. Estimate 7–40 CPU-s (.011 CPU-h) including imports, warm and all repeats, .9 GiB resident vs .4 GiB startup plus .1 GiB input and temporaries. Additional synthetic suite via cpujob, 2 CPUs, 4G, 90s, estimate 8–35 CPU-s (.010 CPU-h), ~1.2 GiB resident with imports ~.6 GiB floor. No retained benchmark products.

### 2026-12-11 · Runtime parity and cost

37259 passed 8/8 checks on the new [serving runtime](../../src/casmi/v34/serving.py) and existing raw entry fixtures. The isolated reader checks inventory and asset pins before importing the active runtime. Input blocking retains the 16,384 slot-acquisition target and all scans for each owner. Returned graph rows and scan ordinals must pass independent range checks before mapping back to caller order. This prevents a wrong (row, scan count) from impersonating (row + 1, 0). Small complete graphs retain the pinned serial projector. At least 16,384 edges, multiple independent scan groups and a second CPU are required for parallel projection. Each group keeps the original reduction, with a single dense readout on restored graph-major nodes.

37261 used four admitted CPUs, one native thread per pool. Warmed the serial and parallel functions once each and alternated them four times. Each timed pair used the same [synthetic sample](../../tests/test_v34_serving_runtime.py). All three float64 arrays matched byte for byte on every pass.

| Input | Edges | Mean serial ms | Mean new ms | Speedup |
|---|---:|---:|---:|---:|
| 64 widths of 64, 40 ions each | 129,024 | 146.9 | 67.1 | 2.19× |
| Eight repeats of widths 1,2,64,36,5,128,16,74 and lengths 0,6,48,30,13,28,0,20 | 108,848 | 96.7 | 44.8 | 2.16× |

Process 3.39 CPU-s, inference scope 3.23 CPU-s, .198 GiB peak RSS and .095 GiB peak anonymous. Cached Numba dispatch and the NumPy-only projection stayed below the cold-import budget. The initial small test command finished in 1 s, .01 GB reported resident by cpujob during its short sample. 37278 passed 93/93 related synthetic checks with .53 GB resident. The [independent packaged CLI comparison](2026-12-11_v35_raw-equivalence.md) compared manifests 817be55c and 4d873f23. 37271 and 37282 reproduced every original slot for all three scores, 197-slot serial and 485-slot parallel cases. Existing package and source pins remain unchanged. These figures cover CPU projection and synthetic correctness. They give no estimate of end-to-end latency, model quality or target GPU behavior.
