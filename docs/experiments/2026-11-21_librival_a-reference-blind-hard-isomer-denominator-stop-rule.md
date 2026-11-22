---
date: 2026-11-21
line: librival
arm: a-reference-blind-hard-isomer-denominator-stop-rule
status: completed
result: hard-isomer (top-48 mined) denominator LR: fixed NP C2 library rivals with BF>10 fall 10/19 to 1/19 but C1 truths' BF>10 also fall 18/32 to 2/32; AUC stays near chance (.449 -> .474); stop rule registered, closed in sibling record
topics: library-matching, likelihood-q
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 28406 at b2b89c7b
---
### 2026-11-21 · librival: a reference-blind hard-isomer denominator · stop rule

One bounded round. Replace only LR's measured-isomer alternative with rivals selected by a
reference-blind serving score, applying the same selection inside each acquisition-matched
contrast. Preserve equal positive and negative total weight per contrast and identity weighting
across acquisitions. Use the same guard, formula partition, scoring/aggregation and matched LIB and
masked controls. No benchmark or held confirmation query enters the LR learner. No tuning on the
NP C2 or C1 endpoint. Reuse the existing controls whose fit rows, folds and shared inputs match.

Promote only if fused all-row NP C2 LR − matched LIB is positive and the paired 95% lower bound
exceeds −.005, and if both fused C1 cells meet the previous preservation rule (nonnegative point
and lower bound at least −.015). Failure of any requirement closes the line with a closing entry
and hands the residual prioritization problem to prior2. Report overlap of lower/higher BF bands
with fixed NP C2 library rivals by rival type in either case. A different drawing of the same
competition metric key is a truth alias and cannot be a scored false rival.

Predict the harder denominator lowers the fraction of supported fixed NP C2 false rivals above BF
10 from 10/19 to no more than 7/19 on common support. NP C2 LR − matched LIB near +.004, with the
main risk an interval wider than the promotion tolerance, and C1 within ±.01. No GPU unless needed
to obtain a genuinely reference-blind mining score, in which case stage and price it first through
mlq. Price the opportunity/miner join from the actual input sizes before running it. Reuse prior
LR fit and scoring price (80 CPU-s, ≤1.2 GiB anonymous), one matched ranker arm (1,050–1,200
CPU-s, ≤4 GiB anonymous), and one paired read (<20 CPU-s, ≤1.5 GiB anonymous). Retain separate
agents.slice scopes and the shared worker cap.

**Miner census, registered before read.** Use the signed historical v3_frag inverse two-tower nominations
in `data/decoys/mined.parquet`, up to 48 candidates from the serving 10 ppm DB window per source molecule.
This miner reads spectrum and candidate representations. It uses no spectral library similarity or reference
availability as scorer inputs. The historical miner saw training molecules, so it is an exposed nomination
source, while the new LR rows remain panel-guarded. Restrict nominations to the pre-existing guarded,
same-formula, matched cross-collection opportunity index. Expect overlap for at least 25% of anchor keys,
at least 1,000 independent formulas, and fewer measured hard rivals than ordinary alternatives per contrast.
Count retained contrasts and class/anchor coverage before locking the exact sampler. Approximately 10 CPU-s,
≤1 GiB anonymous, minimum one projected scan of the three mining columns plus one compact opportunity
projection. Zero GPU. Rival-type overlap read should classify at least half the eligible NP C2 leaders
using the cached partitions. Predict the glycoside-position and other positional cells jointly have a
higher BF>10 share than other classified rivals, with small-cell uncertainty. The type read is <12 CPU-s,
.9 GiB anonymous, and at most about 150 distinct cached structures.

**Sampler lock after census.** The top-48 nominations retain 67,917 pair rows, 26,888 of 54,506
original contrasts, 3,901 of 8,417 anchors, and 2,215 of 4,263 formulas (1,806 fit, 197 calibration,
212 locked test). Both census support predictions pass. Use all recorded nominations that match the
guarded measured isomer and acquisition. Retain the original positive in each surviving contrast
and rebalance eligible negatives. No contrast uses a substitute positive. About half the original
positive opportunities have no nominated alternative and leave together with their negatives.
This narrows the numerator's acquisition/chemistry population as well as making the denominator
harder, so the contrast tests the mined recipe as a whole. Keep the fully paired ranker comparison.
Do not use the narrower above-truth-rank subset. Census cost 3.31 CPU-s, .473 GiB peak anonymous,
.716 GiB RSS and 484.7 MB physical reads including signing. Zero GPU.

**Fixed-rival evidence.** Use the highest fused matched-LIB non-truth under the original shortlist,
then keep library keys. There are 31 fixed NP C2 library rivals, of which 19 have LR scores
from both readers. The comparison cohort is the 32 supported NP C1 truths, identical across reads.
The relation classifier uses the registered observation-partition cache and requires agreement
across available library drawings.

| Rival or truth | Total | Common supported | Original BF > 10 | Hard BF > 10 | C1 truth-over-rival AUC, original → hard |
|---|---:|---:|---:|---:|---:|
| Positional | 10 | 6 | 3 | 0 | .505 → .542 |
| Glycoside position or linkage | 1 | 1 | 1 | 0 | .063 → .219 |
| Other same-formula | 20 | 12 | 6 | 1 | .453 → .461 |
| Stereo-collapsed false rival | 0 | 0 | — | — | — |
| All fixed NP C2 library rivals | 31 | 19 | 10 | 1 | .449 → .474 |
| NP C1 truth | 40 | 32 | 18 | 2 | — |

Type-specific AUC compares against all supported C1 truths and is descriptive at these counts.
Positional and glycoside cases jointly exceed 10 at 4/7 before mining versus 6/12 for other
same-formula rivals. The single glycoside case cannot establish a type ordering. Stereo-only
variants share the competition key and are ineligible distinct false rivals. The 60 NP C2
queries with multiple truth drawings include tautomer aliases. They carry no separate
stereochemical outcome. The hard LR meets the predicted reduction in false BF>10, but also
compresses the true tail. Median log BF goes from 2.62 to .57 for false rivals and 2.40 to .50
for C1 truths. The comparative AUC stays near chance. Type read 2.70 CPU-s, .487 GiB anonymous,
.673 GiB RSS. [Type overlap and per-key file](data/tmp/librival_20261121/hard/types/rival_types.json).

Hard-conditional locked formulas contain 4,933 pair rows across 212 formulas. Pair error is
.2096 from LR and .2001 from fragment entropy, Brier .1842 and cross-entropy .5408. The weighted
BF>10 rates are 9.95% for same identity and 0.26% for measured-isomer pairs. The lower tail
rates than the previous lock are on a harder selection and smaller formula population.
Bench coverage is 9,481 candidate keys on 2,157 queries, two fewer keys than the original.
LR fit and score 6.02 CPU-s, .229 GiB peak anon and .465 GiB RSS. It touched 73.1 MB of
compact peak slices and issued 413.2 MB of physical reads. Fit-only guard 2.43 CPU-s,
.344 GiB anon and .570 GiB RSS. Zero GPU. [Hard LR receipt](data/tmp/librival_20261121/hard/evidence/lr.json).

**Secondary paired comparison, registered before ranker output.** On the frozen evaluation query rows,
compare the hard-denominator arm directly with the original LR arm as well as with matched LIB.
Predict most movement is within RR ±.02. This determines if changed Bayes-factor scale actually
recovers rank positions under the shared readout, and does not change the stop rule.
Reuse the paired query-score files. Less than 2 CPU-s, .3 GiB peak anonymous, zero GPU.

