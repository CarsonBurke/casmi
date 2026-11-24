---
date: 2026-11-24
line: npneg
arm: served-rivals
status: running
result: unknown
topics: inverse, training-recipe, np-chemistry, shortcut-leakage
code: scripts/inverse2/npneg/composition.py
---

## 2026-11-24 · Composition audit, registered before the read

Compare S1-P’s expected occupied local negative slots with the frozen plain W1
shortlist in `data/eval_lists/v1`. Use uniform weighting per query as the primary
estimand and report the pooled slot/row shares beside it. For S1-P, one spectrum
per eligible measured owner is sampled uniformly each epoch. The expected
counts under the uniform decoy draw are obtained from each owner’s eligible
rows, clipped at the 15 real slots. In-batch negatives are a separate retrieval
channel and are outside the local cross-head composition. Use the archived
catalogue provenance of W1 rows and join archived database drawings and measured
corpus metric keys onto the training decoys.

Class precedence is measured, COCONUT/LOTUS, PubChem-only, generated-only, other
catalogued/unclassified. Also report inclusive NP membership. For W1, bind the
truth’s formula even when the truth was absent and deduplicate by (query, metric
key), taking the first plain W1 drawing. Report the full list and same-formula
slice independently. The omni comparison in model.md §2.11 says 34% NP members;
the lead’s step-change evidence item 6 says 11–12% unmeasured NP members on the
truth-present same-formula slice. Neither provides S1-P’s denominator.

Prediction: S1-P’s NP-member share is lower on the local sampled slots than on
W1 np’s truth-formula slice. S1-P’s ordinary decoys hold corpus and catalogue
structures, so its generated-only share is zero. W1’s generated-only share
should exceed half its np same-formula rivals. An np500 identity overlap in the
initializer would prevent calling the same panel held out for any continuation.

CPU audit budget: 0.06 CPU-h and 0 GPU-s. The minimum work is the required
projection of provenance onto decoy identities, the frozen W1 projection, and
one pass over eligible local decoy spans. Peak anonymous RSS estimated 1.5 GiB
with about 0.5 GiB for decoded join inputs, masks, and eligible-owner arrays.
Admission cap 3 GiB, two CPU threads. No RDKit featurisation or negative list
materialization is required for this composition read.

### Audit amendment before admission

Also read the strict same-formula outrankers by frozen plain W1 score, with ties
excluded, and the same-formula rival distribution conditional on truth presence.
Project the existing DB flags onto exact training drawings and stratify training
owners into Enveda-180-only, public catalogue NP and other public. Expect the
unmeasured NP offset to be larger when targeting W1 outranks than when targeting
all same-formula rows. Check the 500 panel keys against S1-P's corrected held-out
split and sampler. Save the provenance projection by decoy-table row for recipe
construction. The audit includes one streaming DB pass and uses a 4 GiB cap for
the join, projected training arrays and the evaluator's legacy table overhead.
Job 24711 reached the config loader and exited on the completed run's stored
`shape` metadata. Retry with that computed field removed from the option
overrides. The inputs, estimands and budget are identical.

Job 24712 reached the memory cap loading the evaluator's large legacy source
tables and was cancelled. The local training draw only needs OWNER and DECOY.
The retry omits the unused source tables and reads NP provenance from the
catalogue's COCONUT/LOTUS rows. All other DB-origin decoys are PubChem.
The exact np500 negative check keys possible overlaps by the existing
`exclusions.audit_table` implementation. The positive check covers every
corpus owner with a matching audited key. The bag-model record found 439 of the
500 panel truths occur in the corpus. The others still enter the negative
check. Updated budget 0.10 CPU-h, peak 2 GiB estimated, 4 GiB cap.

## 2026-11-24 · Composition results

Job 24717 used 17 CPU-s, 0 GPU-s and peak 1.61 GiB anon. The
[full receipt](../../data/tmp/npneg_20261124/composition.json) preserves the
original generated flag and residual category. A projected source check found
that all 439,596 raw listed rows in the residual have `guided=true`, with no
measured or catalogue flag. Combine them with explicit generated rows for the
four-way comparison. The table gives mean share per nonempty query, with the
pooled slot/row share in parentheses. Rival classes use measured precedence.

| Scope | Queries | Unmeasured NP member | PubChem-only | Generated | Measured | Same formula |
|---|---:|---:|---:|---:|---:|---:|
| S1-P local sampled negatives | 244,199 | .75% (.72%) | 64.35% (64.20%) | 0 | 34.90% (35.07%) | 100% |
| S1-P Enveda-180-only owners | 167,223 | .08% (.08%) | 58.28% (58.23%) | 0 | 41.64% (41.69%) | 100% |
| S1-P public catalogue NP owners | 514 | 6.26% (6.27%) | 85.26% (85.24%) | 0 | 8.48% (8.50%) | 100% |
| S1-P other public owners | 76,462 | 2.16% (2.11%) | 77.50% (77.35%) | 0 | 20.33% (20.54%) | 100% |
| Plain W1 full, np | 250 | 11.87% (11.92%) | 25.47% (25.79%) | 61.07% (60.69%) | 1.59% (1.60%) | 85.83% (85.68%) |
| Plain W1 full, pub | 1,499 | 11.51% (11.59%) | 27.83% (28.09%) | 59.29% (58.93%) | 1.38% (1.40%) | 77.01% (76.85%) |
| Plain W1 full, e180 | 1,000 | 7.12% (7.10%) | 48.06% (48.14%) | 41.45% (41.40%) | 3.36% (3.36%) | 58.65% (58.91%) |
| Plain W1 truth formula, np | 250 | 11.18% (11.96%) | 19.68% (19.32%) | 67.78% (67.29%) | 1.36% (1.44%) | 100% |
| Plain W1 truth formula, pub | 1,488 | 10.52% (12.27%) | 19.58% (19.41%) | 68.68% (67.04%) | 1.22% (1.29%) | 100% |
| Plain W1 truth formula, e180 | 998 | 3.18% (4.15%) | 38.33% (39.13%) | 55.29% (53.41%) | 3.19% (3.30%) | 100% |
| Plain W1 strict truth-formula outranks, np | 104 | 37.56% (36.01%) | 15.21% (13.24%) | 20.64% (40.58%) | 26.59% (10.17%) | 100% |
| Plain W1 strict truth-formula outranks, pub | 631 | 38.25% (26.80%) | 15.58% (17.22%) | 23.90% (48.28%) | 22.27% (7.70%) | 100% |
| Plain W1 strict truth-formula outranks, e180 | 158 | .04% (.93%) | 36.96% (39.42%) | 33.62% (48.86%) | 29.37% (10.79%) | 100% |

S1-P sampled an expected 3,639,010 occupied local negative slots. Its 0.75%
unmeasured NP share is 15.8× below the full plain W1 np list and 50.1× below
np's strict outranks by query. The 34% omni figure belongs to another
shortlist comparison. The plain W1 full-list NP share including measured NP
members is 12.86% on np and 12.36% on pub. Training membership uses exact
catalogue drawings and the measured corpus. W1 uses archived provenance.

All 500 np500 metric keys match corpus owners in the corrected identity
archive. Every matching owner is in S1-P's audited held-out split. An exact
metric-key scan of 153,450 possible formula-composition matches found 500
equivalent rows in the ordinary decoys and zero eligible after the sampler's
two exclusions. The earlier 439 count was narrower than the corrected-key
lookup.

## 2026-11-24 · Registered matched read

Primary standalone result is joint-mean expected RR@25 over all 500 frozen
same-formula catalogue lists. Read inv and cross-head means, W1 expected RR@25
over the fixed plain W1 rows, and np/pub splits by truth NP membership and
class. Fused primary is board-weighted expected RR@25 from family-OOF
`e-m1-noprov@300+2q`, built with each arm's six inverse columns and constant
writer scores. Report np and pub non-members independently. Reuse frozen S1-P
scores and its round-300 noprov fit. Score each final-EMA checkpoint on the
same acquisitions and rows. Report arm minus S1-P and arm minus editft control
alongside the signed control-seed1 minus control gap and paired 95% intervals.
The gate is np500 +.030 or better over S1-P and positive fused lift over S1-P.

Predictions before scoring the controls. Control minus S1-P joint np500
within ±.015. The absolute control-seed gap is below .01 on np500 and
.005 on fused boardw. Targeted negatives could improve NP-isomer margins
without changing fusion because omni already carries some of the same evidence.

Scoring each continuation needs 303,162 np500 DB rows and 1,371,319 W1 rows.
Measured predecessors are S1-P W1 (23263, 170 s, 5.8 GiB anon, 23.78 GiB
torch reserve) and the original np500 pass (382 s for two 815k-row passes,
5.1 GiB anon). The scaled minimum is about 235 GPU lease seconds per arm.
Budget 280 GPU-s and 0.11 CPU-h per arm, cap 14 GiB host for reader file pages
and 24.5 GiB VRAM, four CPU threads. Score jobs have an 8-minute limit. A
round-300 fused fit per new arm projects the fixed feature columns and trains
five family folds, about 0.24 CPU-h versus the 600-round predecessor's
0.45 CPU-h and 2.77 GiB anon. Declare 5 GiB, four threads, 9-minute limit.
The final paired read shares the metric-key projection across arms, processes
the frozen W1 rows and calculates RR. Budget 0.10 CPU-h, 2.5 GiB anon against
about 0.35 GiB of minimum working arrays, 5 GiB cap and four threads.

## 2026-11-24 · Continuation design, registered before preparing slots

For non-Enveda-only training owners, give each 15-slot bag quota six unmeasured
NP members, two PubChem-only, three generated-only and four measured. The np/pub
strict-outrank distribution is close to 38/15/23/24 by query. The existing
formula table supplies ordinary isomers, the hard table adds graph-similar NP
members, and the generated table supplies that owner's same-formula edits.
Use unique candidate metric keys in each bag. The full shortlist includes many
lower-scoring candidates and some alternative formulas. With one epoch of
training, this arm spends its local slots on the truth-formula comparison that
accounts for 96.5% of NP/pub 2–25 blockers in the Gemini anatomy record.

The recipe uses positive spectra, order, optimiser, 955 steps and final EMA
from the editft control. Keep the ordinary draw distribution for Enveda-only
owners, whose W1 losses rarely involve unmeasured NP members. Availability is
determined from training formulas. Reallocate unfilled quotas to available
rivals, prioritising NP, generated, measured and then PubChem, and report the
realised mix and fraction meeting the NP quota. The category comes from
existing provenance and candidate source, with no feature input for class.
The existing unscoped `lists-novel-z-all-s1` manifest contains S1-P's
exclusions and adds protected-key and scaffold masks for hard/generated rows.
The trainer checks the plan digest and re-verifies every selected row.

Prediction before preparation. Public NP exposure rises from 2.2% to at
least 8%, with substantially higher coverage in formulas with NP chemistry.
Scarce supported NP isomers are the main reason the pooled realised exposure
may fall below the 38% query target. Expect generated exposure 20–35% in
public draws. Predict standalone np500 delta +.025 with plausible range
−.015 to +.065, fused boardw +.004 (−.010 to +.018) and larger movement in
np/pub non-members than in the board-weighted aggregate. A null at low NP
coverage would constrain this table support and recipe.

Preparation projects the database flags for eligible hard and generated
drawings and scans two existing tables once. Minimum roughly 12 CPU-s and
0.8 GiB for compressed input scans, matching projected drawings and the
final plan. Budget 0.06 CPU-h, peak 2.8 GiB anon, 6 GiB cap, two threads.

### Scoring admission amendment

The scheduler reports 24.1 GiB available beside the desktop. Jobs 24721
and 24722 were queued at 24.5 GiB, which cannot admit at the observed
capacity. Replace them with an 8,192-row scoring block, half the default,
to reduce the resident block's molecule-token slab. Use a 23 GiB declaration
against the predecessor's 23.78 GiB torch reservation and the expected
block working-set reduction. Candidate pairs and aggregation are identical.
