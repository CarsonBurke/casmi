---
date: 2026-11-20
line: legacy
arm: physics-frozen-f-terminal-teacher-for-d11
status: legacy
result: frozen F step-4737 EMA FP32 CPU teacher scored 1,520 graph/scan requests (380 drawings, 76 fit bags), all log likelihoods finite; CUDA parity not tested; GPU job canceled; no ranking result
topics: forward-model, generation
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16086 at b2b89c7b
---
### Physics · Frozen F terminal teacher for D11

The signed denovo fit plan supplied 1,520 physical graph/scan requests,
covering 380 exact drawings and 304 corpus scans. Both candidate embargoes
and D10 formulas/scans were checked before preparation. All graph IDs
matched the shared physical drawing store and all cached atom/bond arrays
matched the drawn graph. No fragment records were generated. Preparation
used 1.785 CPU-s / .444 GiB anonymous plus .356 CPU-s / .071 GiB for the
physical graph byte comparison.

The protected GPU queue delayed the native CUDA lease, so the integrated
FP32 CPU reference scored the same prepared instances from f0 step 4737
EMA. All 1,520 log likelihoods are finite, covering all 760 required
paired drawing/scan rows across the 76 supported fit bags. The score table
retains unrounded float32 values, graph IDs and original corpus scan IDs.
The receipt declares CPU FP32. Numerical equality to archived CUDA BF16
scores was not tested. The CPU read used 38.23 CPU-s, 1.286 GiB anonymous
and 1.843 GiB process RSS. GPU job 21975 was canceled before start.
No GPU or D10 inference was performed. The scalar teacher may be
in-sample for F, and denovo's held-out comparison remains separate.
[Scores](data/tmp/physics_20261119/d11_f_teacher/scores.parquet) ·
[Receipt](data/tmp/physics_20261119/d11_f_teacher/receipt.json).

