---
date: 2026-11-21
line: bench
arm: clean-np-replay-admission-and-channel-retention
status: unknown
result: unknown
---
## 2026-11-21 · Clean NP replay admission and channel retention

The old donor fit hit its 12 GiB cap before its first fold.
A file-backed fixture reproduced model text and OOF predictions
exactly. Streaming aligned evidence reduces the 17,489,089-row
candidate frame to 3.25 GiB. Keeping complete queries in bounded
sampling batches retained the exact random and hard-negative
selection and reached 2,612,780 ordinary and 1,824,884
cleared-copy training rows. The combined process still hit its
9 GiB cap constructing the first LightGBM fold, with 8.77 GiB
anon already resident. The split-process sampler published the
exact signed matrices in 115.04 CPU-s and 8.89 GiB peak anon.
The separate native trainer constructed the first fold from those
files with the candidate frame released. Its fixture also agrees
exactly in model text and OOF scores.

Clean compare now records all-bag per-channel RR and truth-score
availability for inverse, library, analog and forward channels on
the truth-formula shortlist. It retains the prior conditional F
read as well as issued stage1/stage2 ranks. The aggregate requires
the exact 1,488 development IDs and the 1,439 in-window subset
and joins frozen board-sensitivity weights by panel ID.

The CPU overlap baselines use the same weights independently of
GPU scoring. Inverse shared/unseen-formula RR is .461/.557
uniform, .281/.547 under the full public-probe weights, and
.292/.564 in the .119 prior stress case. Report their respective
weighted denominators alongside later stack results.
[Replay predictions](data/tmp/bench_20261120/refit/whole-source-v2/np-series/REPLAY-PREDICTIONS.md) ·
[CPU overlap baselines](data/bench/series-guard/board-sensitivity-v1/formula-overlap-baselines.json)

