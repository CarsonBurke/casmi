---
date: 2026-11-19
line: legacy
arm: d1-formula-masked-graph-probability-on-clean-z
status: completed
result: formula mask leaves the writer's canonical deficit: clean z expected P512 .105 (nine paths .108) vs archive reach .180; four decode-law policies all miss the +.025 gate; no decoder rerun
topics: generation, dev-panels
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 12506 at b2b89c7b
---
### D1 · Formula-masked graph probability on clean z (2026-11-19, completed, GPU 21698)

A step 15000, 688 clean-z v3 identities, 2,173 spectrum acquisitions, and nine distinct
cached wpack2 spellings per identity. The model and holdout hashes and the pinned
novel-read revision are in the result. The 358,245 target positions were scored under both
spectrum-conditioned and formula-only contexts with one context encode and cross projection
per bag. Teachers were forced through complete cached paths under the formula mask. The
mask matches the incremental decoder's admissibility logic. The parallel BF16 forward
is a reconstruction of that law, with separate numerical kernels.

| Clean-z group | Realized archive reach | Canonical path, expected P512 | Nine known paths, expected P512 | Nine known paths, expected P512 among archive misses |
|---|---:|---:|---:|---:|
| All (688) | .18023 | .10534 | .10817 | .00634 |
| NP-like (171) | .08187 | .05105 | .05145 | .00278 |
| Other (517) | .21277 | .12329 | .12694 | .00771 |

The first spelling's median NLL was 19.4483 unmasked and 19.4471 masked. Median worst-three
NLL was 10.3399 in both. For NP-like it was 14.0370 in both. Most of the measured canonical
deficit survives the real formula mask. The median draw-to-50% estimates for the **known
spelling subset** among archive misses were 735 million overall and 12.4 billion NP-like.
These are upper bounds on draws needed for the whole graph under the corresponding independent
draw law. The nine-path estimate trails the observed archive. Unsaved trajectories,
archived sampling RNG and finite-sample variation can all contribute to the gap.

Expected known-path reach at 512 from cooling, warming, prior floor and evidence-temperature
was .10559, .10625, .09660 and .10718 overall, and .04948, .05179, .04832 and .05331 NP-like.
Every policy missed the positive gate of +.025 overall or +.020 NP-like. Decline a natural
decoder rerun for these four laws. Increasing probability on correct graph identities remains
the direction for clean-z reach. The cached traversal gain was small, so the graph-marginal
training objective must be judged by new natural keys at fixed decode work. Retraining
and policy differences over uncached spellings remain open.

Job 21698/17294 completed once. 19.22 scoped CPU-s, 36.12 s through the GPU read path,
68 s wrapper wall, 1.44 GiB process RSS, 1.12 GiB scoped anonymous peak, 0.80 GiB allocated
device peak. The eager read path includes temporary per-length projection gathers, CPU
evidence staging and transfers. Its wall time is larger than the arithmetic-only floor
and also 1.1 s beyond the upper read forecast. The whole-process RSS overran the prediction
by .34 GiB and the anonymous peak by .47 GiB. The read has no stage-wise host allocation or
GPU activity trace. Profile an actual training path before using these measurements to
budget further jobs. [Protocol](data/tmp/denovo_20261119/PREDICTIONS.md) ·
[Resources and endpoints](data/tmp/denovo_20261119/decoder_law.json) ·
[Cached spelling scores](data/tmp/denovo_20261119/spelling_scores.parquet)

