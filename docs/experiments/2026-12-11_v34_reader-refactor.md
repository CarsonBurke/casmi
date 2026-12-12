---
date: 2026-12-11
line: v34
arm: reader-refactor
status: planned
topics: forward-model, shortlist
result: unknown
---

## 2026-12-11 · Live V34 raw reader

Review of 21 assigned files found that the [isolated scorer](2026-12-11_v34_raw-reader.md) in 9cd915eae uses the exact pinned [whole-slate model](2026-12-11_v34_slate-model.md) complete-graph reduction. Each acquisition computes its own unordered edges and node values. Matrix-vector readout follows once across the original graph-first layout. Preserve this ordering, FoldA block membership, public package entry point, all original pins and existing receipts. Separate live scoring from package and file I/O. Compare a bounded parallel projection by complete scans to the same pinned serial kernel, restoring the original node order before readout. Preserve empty measurements and duplicate slots. Reject a returned grid with invalid scan ids even if its mixed-radix key collides with a real slot.

Use only deterministic synthetic physical grids for this record. No chemistry, benchmark data, archived grades, training, GPU or promotion. Check every score bit (including NaNs), old and new blocking for a mixed roster, empty scans, overlapping query aliases, graph-major order, wrong assignment and misplaced data. The independent reviewer runs the isolated raw command comparison separately. Tests via cpujob, two CPUs 3G and 55s cap. Floor ~2 CPU-s and .4 GiB for imports, expect 4–20 CPU-s (.0056 CPU-h) and ~.9 GiB resident including Numba. Alternate serial and 4-core warmed projection on 64 scans × 64 distinct candidates at 40 selected peaks, 129,024 unordered edges per call. Repeat on mixed widths and empty measurements. Small slates retain serial execution. Predict 1.4–3× faster projection for 4 cores if kernel cost dominates. Require exact parity and measured benefit before keeping parallel execution. This timing isolates the physical projector, excluding Forward, scan parsing and disk reads. CPUjob 4 CPUs, 3G cap and 77s, one native thread per worker. Approximate floor .15 CPU-s per wide reduction for ~.5G scalar operations and 10 MiB input. Estimate 7–40 CPU-s (.011 CPU-h) including imports, warm and all repeats, .9 GiB resident vs .4 GiB startup plus .1 GiB input and temporaries. Additional synthetic suite via cpujob, 2 CPUs, 4G, 90s, estimate 8–35 CPU-s (.010 CPU-h), ~1.2 GiB resident with imports ~.6 GiB floor. No retained benchmark products.
