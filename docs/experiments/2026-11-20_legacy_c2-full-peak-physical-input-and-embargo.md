---
date: 2026-11-20
line: legacy
arm: c2-full-peak-physical-input-and-embargo
status: legacy
result: full-peak c2 graft vs released-support control, exact .510 placement: judge +.001001 [-.000125,+.003145] matched (one C1 query), no C2 lift from extra peaks; keep .510
topics: inverse, architecture, spectrum-density
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20612 at b2b89c7b
---
### c2 full-peak physical input and embargo

The frozen Enveda confirmation panel denies seven of the 1,024 signed
continuation fit bags and their 231 candidate paths on normalized
formula. There are zero key overlaps or unresolved entries. Both arms
use the remaining 1,017 bags and 31,626 paths with the same original
physical scans and candidate IDs. The fit has 962,490 cleaned raw peaks,
741,042 at the corpus limit and 100,536 at released reader support.
Native eval has 1,578,997, 1,113,449 and 219,172, respectively. Released
support drops more than half the peaks in 1,451/2,750 eval bags under
either full policy. The sparse raw extension verifies exactly the
registered top 512 on all 1,312 cap-hit scans and recovers 686,996
additional peaks without duplicating the stored portions.

The stored preflight used .089 CPU-s, .093 GiB scope anonymous and .273 GiB
RSS. Raw preparation and hashing used 14.48 CPU-s, .533 GiB scope anonymous
and .844 GiB RSS. The anonymous working set exceeded the .20 GiB analytic
minimum because the projected source row groups require Arrow decompression
buffers in addition to the sparse selected output. A 1,024-row decode batch
kept it below the .65 GiB forecast for that path. Six CPU fixtures passed
for native peak selection, raw subset verification and ragged bag order.
No fit or GPU profile is part of this preflight.
[Predictions](data/tmp/physics_20261119/c2_peak_graft/PREDICTIONS-INPUT.md) ·
[Raw input receipt](data/tmp/physics_20261119/c2_peak_graft/input_raw/peak_input.json) ·
[Stored input receipt](data/tmp/physics_20261119/c2_peak_graft/input_stored/peak_input.json).

#### Signed c2 recurrence marks

Calibration used the restored physical peak views of the 1,017 admitted
TRAIN bags. It compared distinct same-owner, same acquisition-context
repeat scans with shifted-mass controls, skipping two duplicate scans.
Complete formula groups stayed on one side of the split. Of 279 repeat
pairs, 227 were in fit and 52 in holdout. Pluskal/Orbitrap supplied the
only supported acquisition cells (199 fit pairs, 10,609 peaks, matched
and shifted rates .890 and .00028). On 2,671 held-out peaks, recurrence
log loss was .253 with height and .277 with height marginalized.

The 2,335 Enveda timsTOF fit scans had recorded collision-energy sequences
but zero exact same-owner settings repeats. The mark bias is neutral
there, with amplitude available as a regular peak feature. The calibrated
mark likelihood therefore tests recurrence on Pluskal and cannot support
a claim about faint Enveda peaks. The raw-restored fit used .790 scoped
CPU-s, .129 GiB anonymous and .312 GiB RSS. No GPU. The disjoint-bin unit
test checks the candidate-specific undetected-bin term, export-censored
support and normalized probabilities over all observation outcomes.
[Mark receipt](data/tmp/physics_20261119/c2_full_peak/peak_marks.json) ·
[Predictions](data/tmp/physics_20261119/c2_full_peak/mark_prediction.md) ·
[Normalization test](tests/test_aligned_peak_marks.py).

**Staged graft CPU parity.** The admitted raw fit uses 962,490 peaks
across 1,017 signed TRAIN owners, compared with 100,536 peaks at released
support. Both arms keep the same released quota-118 compatibility trunk and
receive a zero-output-initialized adapter over their respective peak input.
The adapter keeps the decoder memory size fixed and uses packed cross-attention
over the peaks. Frozen c2 and the zero graft matched memory and score bits
on CPU across three fit-batch sizes (10,525, 15,175 and 31,607 raw peaks,
seven represented canonical bucket paths per arm). CPU parity and host
preparation used 22.87 CPU-s, .845 GiB anonymous, 1.496 GiB RSS. The
first try timed out when it needlessly rescored all rivals in each sampled
list on CPU. Using one canonical spelling per occupied length bucket
kept the exact parity check and removed the redundant rival work. The
measured 22.87 CPU-s also exceeds the revised 6–14 s forecast because the
scope includes once-only top-118 annotation for all fit bags and repeated
legacy encodes required by the reference Scorer comparison. The measured
memory matches the revised budget.

Only Pluskal provides enough calibrated repeat support for a nonzero
intensity mark likelihood in this fit. Enveda still contributes relative
intensity features. Absolute likelihood bin normalization and censoring
are tested separately, with no such absolute score added to this graft.
[Preparation receipt](data/tmp/physics_20261119/c2_peak_graft/input_raw/parity.json) ·
[Profile price and decision rule](data/tmp/physics_20261119/c2_peak_graft/PREDICTIONS-TRAIN.md).

**Paired full-source c2 graft, exact .510 placement.** Jobs 22199 and
22200 fit the same new adapter for 256 updates on 1,017 train lists
and 31,626 exact spelling paths per pass. The old writer was frozen.
The full arm used every cleaned source peak in each bound acquisition,
including restored tails. The control used the exact released peak
support. Both used the same capacity, mark model, training loss and
ordered lists. Final 64-update mean losses were .102598 and .102550.
Each fixed-proposal read covered 1,347,720 canonical paths and 935,017
compatible exact slots. Astra's replay issued all 2,750 bags.

| Native MRR@25 contrast | Judge | C2 | C3 | C2 firsts won/lost |
|---|---:|---:|---:|---:|
| Full minus .510 | +.000194 [−.004583,+.005603] | +.003688 [−.004203,+.013805] | −.004475 [−.011063,+.000690] | 6/21 |
| Released-support graft minus .510 | −.000807 | +.003845 | −.004571 | 6/21 |
| Full minus released-support graft | +.001001 [−.000125,+.003145] | −.000157 [−.000479,0] | +.000096 [−.000013,+.000316] | 0/0 |

The full arm passes all three specified point thresholds. The matched
comparison gives no C2 lift attributable to extra peaks and the observed
judge gain is larger in the less-clipped stratum. The full-versus-.510
C2 gains among highly clipped cases are also present in the control,
including identical firsts. Keep .510 on this evidence. The comparison
tests the frozen-proposal scorer, and the learned mark bias was neutral
for Enveda due to no eligible exact repeats.

| Loss at release | Judge-weighted queries (C2) | Full minus .510 judge / C2 | Full minus control judge / C2 |
|---|---:|---:|---:|
| >50% | 598 (297) | +.004708 / +.016859 | +.000126 / −.000007 |
| ≤50% | 1,152 (595) | −.002894 / −.002364 | +.001599 / −.000226 |

The raw >50% stratum covers 1,451 of all 2,750 bags. The table excludes
zero-weight bags. Intervals use the paired formula-cluster bootstrap.
[C2 firsts, strata and all confidence intervals](data/tmp/physics_20261119/c2_peak_graft/input_raw/placement/paired_summary.tsv) ·
[Exact replay and hashes](docs/history/c2-full-peak-placement-2026-11-20.json).

22195 passed the zero-graft CUDA parity and backward profile, pricing the
initial chain at 552 GPU-s. 22201 spent 100 s before an asynchronous
misaligned-address CUDA fault in the new attention path. The traceback
does not identify the kernel. A length-bucketed math backend masks pad
keys and keeps padded peak work below twice actual peaks. It agreed
with an independent per-bag reference on odd and empty lengths. Both
reads used this same backend with the original fitted checkpoints.
Recovery profile 22206 passed at 64 native owners and a maximum 13,316
peaks per bag and repriced the chain at 638 GPU-s including the failed
work. Actual occupied GPU-s were 11 (profile), 39/38 (fits), 100
(failed read), 7 (reprofile) and 180/181 (reads 22207/22208), totaling
556. Fits peaked at 1.601 GiB scoped anon, 2.393 GiB RSS and 11.37 GiB
allocated device. Reads peaked at 1.908 GiB anon, 2.564 GiB RSS and
1.905 GiB device. Replay 22209 used 5.25 CPU-s and 1.442 GiB scope anon.
The combined preflight suite passed 33 tests, and the recovery attention
fixtures passed three. [Predictions and measured-path budgets](data/tmp/physics_20261119/c2_peak_graft/PREDICTIONS-TRAIN.md) ·
[Original profile](data/tmp/physics_20261119/c2_peak_graft/input_raw/profile.json) ·
[Recovery profile](data/tmp/physics_20261119/c2_peak_graft/input_raw/read_profile.json).

A reduction of the paired per-query rank file found 39 rank changes
among the 1,750 positive-weight queries. A single C1 query moving
from second to first contributes +.001000 to the +.001001 matched
headline change. The other rank changes sum to about +.000001 after
weighting. The reduction used .011 scoped CPU-s and .027 GiB anon.
[Paired per-query ranks](data/tmp/physics_20261119/c2_peak_graft/input_raw/placement/per_query.parquet).

**Astra independent replay and fixed-precision comparison.** Astra checked
both checkpoint and score-export digests and independently sorted the exports
into the frozen slots. All 68,725 issued keys and ranks and all 2,750 truth
ranks matched for each arm and its rank-one-locked variant. Thirteen of the
39 differing positive-weight truth ranks change RR@25. Qid 1507 (C1) is
the single rank-two to rank-one move in the matched comparison.

Against the untouched FP32 decoder / 118 quota origin on identical slots,
the full arm changes native judge by +.000814 [−.004134,+.006270], C2 by
+.004901 [−.003273,+.015069] with 9 firsts won and 21 lost, and C3 by
−.004566 [−.011225,+.000500]. These are fixed-proposal placement differences.

Full minus the released-support graft has the following native headline
contributions by initial .510 truth rank. Values use the global native
weight denominator, so they sum to the matched headline change.

| Initial .510 truth rank | Positive-weight queries | Contribution |
|---|---:|---:|
| 1 | 946 | −.00001146 |
| 2–25 | 622 | +.00097446 |
| Outside 25 or absent | 182 | +.00003788 |

[Fixed-precision origin ranks](data/tmp/c2rank_20261119/discriminative/result/placement_origin118/per_query.parquet) ·
[Paired graft ranks](data/tmp/physics_20261119/c2_peak_graft/input_raw/placement/per_query.parquet).
