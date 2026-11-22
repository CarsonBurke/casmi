---
date: 2026-11-22
line: bench
arm: pub-c2-outcome
status: unknown
result: unknown
parent: 2026-11-21 · Guarded refit inverse on matched bench-v3 pub C2
---
### Pub C2 outcome

All 769 strict matched truth-on-shortlist bags have their exact
ordered bench scans. Their 769 truth owners were excluded from
training, no equivalent owner appears in checkpoint selection,
and all 769 truths have finite scores in every channel. Ten of
the 779 bench-v3 pub C2 bags lie outside the historical
truth-on-shortlist cohort. Nine of those also lack a supported
labelled truth in the truth-formula pool. One has a truth
drawing in the full pool (qid 1051). Ten rival drawings remain
without metric keys.

| Score | Catalogue inv_v3 | Catalogue refit | All keys inv_v3 | All keys refit |
|---|---:|---:|---:|---:|
| Joint mean | .51846 | .48019 | .25731 | .23685 |
| Joint max | .51585 | .46638 | .24390 | .21754 |
| XE mean | .51200 | .50337 | .24931 | .23291 |
| XE max | .50469 | .48237 | .23531 | .21677 |

Joint mean refit minus incumbent is −.03827 [−.05941, −.01709]
on catalogue, and −.02045 [−.03977, −.00065] over all keys.
The refit catalogue-minus-all gap is .24333 [.22231, .26491].
Each interval is a paired 20,000-query-resample bootstrap.
The 7,207,792 physical rows bind to 15,865,063 drawing–scan pairs.

Exclusive MLQ jobs 22598, 22604, 22603, 22600 used 526.48
GPU-s and 249.30 CPU-s, with 2.22 GiB peak reader anon. Scoring
took 473.08 s inside the CUDA reads. The four packs took
1,708.65 CPU-s, with 3.66 GiB peak anon and 98.08 GB worker
writes. Pub has 1.27× as many physical drawings per drawing–scan
pair as NP (.454 against .357). Together with the greater block count,
this reduced the usefulness of the NP cost extrapolation. The census used
26.47 CPU-s. Final CPU aggregation and its preparation used
15.72 and 22.61 CPU-s. The four jobs ran at priority 3 after
the running fit drained.
[Signed result and per-query binding](data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/pub/result.json) ·
[Release layout](data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/pub/README.md)

