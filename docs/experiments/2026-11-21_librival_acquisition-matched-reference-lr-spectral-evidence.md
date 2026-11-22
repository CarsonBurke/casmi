---
date: 2026-11-21
line: librival
arm: acquisition-matched-reference-lr-spectral-evidence
status: completed
result: reference LR pair error .0965 vs fragment entropy .0994 on locked formulas (planned -.02 missed); xpanel .2253 vs .2330 (-.0077 [-.0264,+.0099]); 2.26% of weighted isomers exceed 10:1; calibrated, little added discrimination
topics: library-matching, likelihood-q
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 28245 at b2b89c7b
---
### 2026-11-21 · librival: acquisition-matched reference LR · spectral evidence

The metadata selector retained 259,318 train-side pair rows from 8,417 anchor keys (54,506 same-identity,
204,812 same-formula isomer). Each exact query/acquisition contrast had one positive and equal weighted
positive and negative mass. Formula buckets produced 207,719 fit rows across 3,439 formulas, 26,257
calibration rows and 25,342 test rows across 416 formulas. Fifty-two pooled acquisition conditions met
the twelve-formula support rule. The logit scale was 1.093.

| Spectral pair read | Fragment entropy error | Conditional LR error | LR − entropy |
|---|---:|---:|---:|
| Locked formulas, weighted matched pairs | .0994 | .0965 | −.0029 |
| Held near-isomer xpanel, common supported (531 query keys) | .2330 | .2253 | −.0077 [−.0264, +.0099] |

Locked-formula cross-entropy was .3345 and Brier .1057. A 10:1 ratio was exceeded by 52.9% of weighted truths
and 2.26% of weighted measured isomers. These pass the Brier and tail predictions. The planned .02 pair-error
improvement over fragment entropy did not occur. On the guarded near-isomer panel, exact matching retained
3,885/7,863 query × rival pairs (49.4%), LR support retained 3,846 of those (99.0%). Actual train opportunity
rows had zero overlapping keys, physical scans or mirror groups. Error is substantially higher on these closer
isomers even in matched acquisitions. The learner provides calibrated magnitude on its sampled contrasts,
with limited evidence of improved discrimination over plain fragment entropy.

The eval opportunity set contains 36,997 pairs, of which 27,453 had supported conditions. They yield 9,483
candidate scores across 2,157 benchmark queries. A separate fit-only copy drops 6,127 held or mirror reference
opportunities across the entire benchmark, with 8,246 candidate scores remaining. Among eligible fit groups,
the audit found 15 removed opportunities across six query/key pairs. The full evaluation table is otherwise
unchanged and retains independent references for C1.

| Step | CPU-s | Peak anon GiB | Peak process RSS GiB |
|---|---:|---:|---:|
| Select and write opportunity tables | 7.66 | .284 | .559 |
| Fit and read LR | 25.91 | .404 | .560 |
| Held xpanel confirmation | 5.11 | .273 | .509 |
| Fit-only reference exclusion audit | 4.59 | .411 | .641 |
| Rerender guard-filtered fit scores | 2.64 | .318 | .505 |

Zero GPU. LR fitting/scoring touched 210.3 MB of compact peak slices before accounting for shared rows
between training and benchmark. Cgroup physical reads were 1,002.8 MB across 195,897 operations. Xpanel
touched 7.35 MB of peaks and read 318.9 MB physically, including metadata, code and cache misses. Both
used sorted scan-row gathers with mmap random advice, and cold I/O remains the main measured overhead.
[Learner and receipt](data/tmp/librival_20261121/continuous/evidence/lr.json).
[Held confirmation](data/tmp/librival_20261121/continuous/xpanel/xpanel_lr.json).

**Fit receipt reconciliation.** Omni-full edited its own `readout.fit` while these controls were running,
adding `held_rows` and documenting the same issue. Librival bypasses that entry point and supplies its
own held row mask. A source diff confirmed that the two bound readout file revisions have identical
helper implementations for all functions called by the three fits. The paired reader recognizes
those two exact digests and still checks the fit-row digest, formula-fold digest, data inputs, versions
and shared parameters. Its ranker script receipt allows the LR arm's explicitly bound fit-only reference
guard amendment.

**Fixed-rival diagnostic, registered after the paired cell read.** The C1 gate passed, while fused NP/pub C2
lost RR and pub C2 losses were concentrated on queries whose LIB best non-truth is measured. Read the LR
of that fixed non-truth before any treatment reranking. Select a single metric-key rival by the highest fused
LIB score, with metric-key order breaking exact ties. Separately read the LR of known C1 truths. Predict over
5% of supported fixed library rivals in pub C2 exceed 10:1, versus 2.26% in matched held-formula negatives.
This is descriptive selection into the incumbent's hard false tail, with evaluation at candidate rather than
pair level. Price as a repeated paired read plus sorting a narrow fixed-rival projection, <20 CPU-s and
≤1.5 GiB anon. Zero GPU.

