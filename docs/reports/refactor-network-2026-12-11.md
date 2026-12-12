# V34 training and slate review

This review covers active V34 scripts outside the raw reader, physics, slate inputs, slate model and
nomination grid families. The v33 effort stopped before edits. The nomination, slate-prior and
slate-judge experiment records dated 2026-12-11 describe the fixed comparisons. This is engineering
verification with synthetic inputs only. No outcome, protected panel or GPU is required.

## Verification budget

The synthetic checks use one CPU thread per native pool under two-CPU admission. A 139,808 × 108
float64 feature buffer occupies 115 MiB, plus 22.5 MiB for equal-decision moments. The previous
normalization allocates up to two additional full buffers. Expect a 0.4–0.8 GiB process including
imports and under 15 CPU seconds to compare both paths, a minimum of one square-and-reduce and
one scale-and-clip over the matrix. The targeted synthetic suite should use under 1.5 GiB and
25 CPU seconds including Torch, Numba compilation and test startup. Reserve 2–3 GiB per job.

## Changes and measurements

CPU-only comparisons used the same arrays in each implementation, interleaved calls, one BLAS
thread and measured process CPU. Temporary allocation peaks include returned buffers tracked by
tracemalloc. Inputs were synthetic, shaped to reproduce the fit and projection axes. These are
component costs, with no claim about end-to-end speed or ranking quality.

| Operation | Old → new CPU | Old → new peak allocation | Job |
| --- | --- | --- | --- |
| Equal-decision scale and clip, 27,292 queries × 139,808 total slots × 108 features | 376.72 → 38.08 ms | 230.4 → 27.1 MiB | 37299 |
| Marker preparation for four treatments | 7.53 → 2.71 ms | 15.1 → 10.9 MiB | 37299 |
| All nine formula policies, 34,615 slots | 29.14 → 12.95 ms | 4.16 → 4.19 MiB | 37299 |
| Same policies, 25% slots unsupported | 25.13 → 12.97 ms | 3.74 → 3.77 MiB | 37299 |
| Direct prior, five folds | 3.18 → 2.04 ms | 15.2 → 7.0 MiB | 37299 |
| Direct prior, eight folds | 3.63 → 2.36 ms | 14.5 → 6.3 MiB | 37299 |
| Drawing census, 710,345 pairs | 54.71 → 16.34 ms | 54.6 → 28.5 MiB | 37354 |
| Only exact fingerprint ties needed | 54.71 → 1.80 ms | 54.6 → 7.8 MiB | 37354 |
| Three-arm subset projection, 1,723,219 edges | 28.22 → 17.15 ms | 13.9 → 13.9 MiB | 37354 |
| Paired intervals, 845 owners, 581 families, 345 arms, 1,256 contrasts, 8,192 draws | 2.46/2.06 → 0.75/0.70 s | 379.2 → 121.7 MiB | 37391 |

* Nomination and tail fits consume private feature buffers. Complete-query blocks preserve per-query
  reduction order and the pooled mean. The issuer still supplies clipping. Full matrix and law
  arrays matched exactly. All five fits on a smaller ragged fixture matched coefficients, scales,
  gradients, objective values and iteration counts. Original and corrected transfers share one
  signed vote reader with their respective physics bindings.
* Prior issue gathers one fold at a time and reuses its private rows. The response and route consumers
  reuse metadata from the same authenticated receipt as its arrays, closing a second unchecked
  metadata read in the route builder. The route coefficient solve is also available before removal.
  Formula grouping sorts keys only, retains input order for log sums and reuses Direct mass across
  four arms. Both fold counts and all nine policies matched exactly, including missing coverage.
* The drawing audit and calibration cache share ordered upper-triangle indexing. Exact ties address
  only those pair locations. The census uses a bit per slot and the cache reindexes a retained edge
  once across all arms. Full counts, endpoints, projected scores and sparse tie order matched exactly.
* Bootstrap differences are reduced in blocks of 32. Each draw keeps one maximum standardized error
  for the simultaneous interval. The complete output dictionaries agreed exactly across the large
  comparison and smaller menus with 1, 32, 33, 776 and 1,080 contrasts. The registered menus, gates,
  family resampling, thresholds and experiment artifacts are unchanged.

Jobs 37299, 37354 and 37391 used 5.05, 1.56 and 6.48 CPU-s with process RSS peaks
0.69, 0.36 and 0.67 GiB. Job 37289 initially rejected a synthetic prior packet with invalid negative
weights. Job 37299 used admissible positive weights. Tests 37277, 37352 and 37384 passed 40, 34
and 26 checks respectively with overlapping files and anonymous peaks 0.54, 0.51 and 0.48 GB.
