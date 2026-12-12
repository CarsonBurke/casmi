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
