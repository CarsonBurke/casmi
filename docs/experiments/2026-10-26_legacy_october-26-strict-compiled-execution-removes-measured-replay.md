---
date: 2026-10-26
line: legacy
arm: october-26-strict-compiled-execution-removes-measured-replay
status: legacy
result: strict compiled execution removes measured replay variation: all 132 real LLs byte-identical across 14 routes and both shapes (MLQ 15124); no speedup or MRR claim, 15094 stays failed
topics: forward-model, speed, compute-infra
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6488 at b2b89c7b
---
### October 26: strict compiled execution removes measured replay and padding variation

MLQ 15124/12066 succeeded once, 54.287 s lease/48.405 s consumer, 5.535 GB peak allocated GPU.
All 132 real LLs are byte-identical across all 14 routes and both shapes; independent reconstruction
of all 23 comparisons/588 pair margins passes. Same weights, native BF16 compiled model, strict
native CUDA reducers/workspace; no whole-model eager, CPU or precision substitute. Seven actual
index_put calls/three amax scatters per program (raw scatter counter 12 included comments).
The .65 conditional exact-repeat forecast occurs; no global/cached parity or MRR result follows.
Original 15094 remains failed and v3_set unrun.

Steady sparse-probe calls take 1.199–1.263 s. CPU reduction audit: 69,317 query-real pair entries
of 1,900,032; 1,830,715 finite dummy entries in one group. Padding is masked AFTER LSE; an assumed
−inf omission was rejected before implementation. Faithful precomputed-segment/repeated-dummy
primitive benchmark is in preparation; no claimed operator or model speedup yet.
[Raw result, independent review and next engineering contract](docs/history/forward-numerical-contract-2026-10-26.md#completed-strict-execution-15124).

