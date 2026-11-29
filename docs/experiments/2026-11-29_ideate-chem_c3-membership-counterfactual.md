---
date: 2026-11-29
line: ideate-chem
arm: c3-membership-counterfactual
status: completed
result: "Restoring catalogue metadata moves 86 of 376 old C3 issued losses to rank 1, +.02028 nominal weighted RR [.01663,.02392]. Nine lack exact counterfactual support. Masked PubChem-present truths account for .08279 of the original .08544 in-list ceiling."
topics: c3-absent-truth, catalogue-prior, eval-protocol, shortcut-leakage
---

## 2026-11-29: c3-membership-counterfactual (ideate-chem)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Prediction before reading masked feature values or replay scores

W1 v2 removes true catalogue drawings before edit/guided
generation and withholds own spectra. Predict at least 95%
of reached C3 truth rows have zero PubChem popularity and
unset catalogue flags in the deployed ranker's inputs (P=.85).
Expect the ranker to benefit from restoring those inputs, but
stock writer rows have no LightGBM input. Predict 30–90 of
376 old in-list losses resolve to rank 1 and .008–.020 of
nominal board RR is explained by the mask (P=.60). Fewer
than 30 resolutions or less than .008 nominal credit falsifies
that sized prediction. Freeze rows, spectra and fitted weights.
Restore direct catalogue metadata from the served snapshot by
candidate standard identity, and report unsupported aliases.
Recompute query/formula-relative features; replay the signed
ranker and the deterministic writer placement using archived
likelihoods. Exact masked control parity and available writer
reads are prerequisites for an exact issued claim. Report any
conditional replay separately. Do not restore the excluded
truth's own spectra in this structure-only counterfactual.

Compute floor is reading memberships and touched query
slates plus prediction by five shipped boosters. Budget
roughly 60–180 CPU-s and <1.5 GiB anon with bounded batches,
two CPUs and a 3 GiB admission cap. No H2, GPU or fitting.

[Exact location baseline](2026-11-29_ideate-chem_c3-issued-location-census.md) ·
[Unmasked membership certificate](2026-11-28_ideate-chem_unmasked-catalogue-transfer.md)

### What the two class labels mean

The v2 W1 harness drops matching true rows from the DB/library
candidate output immediately after `build_candidates`. It also
applies C3 truth-aware exclusions to edit and guided seeds,
and applies the shared held-library and per-query analog
exclusions. The pool merges give newly created rows zero
popularity and false membership flags, with no fresh
catalogue annotation lookup. The frozen feature compiler
uses the raw flags and log counts, combined prior gaps
and percentiles, and formula-level aggregates. Writer-only
rows do not pass through either LightGBM stage. Slot fill
uses membership on listed rows, with a separate written
hypothesis branch.

The repository's archived account quotes the host C3
definition as “not in PubChem.” The mirrored description
defines C1 by public spectral references and allows
PubChem or COCONUT structures without those references in
C2. The hidden truth roster, class prevalence, catalogue
snapshot details and membership in other catalogues are
unverified. The board's probe-based .20–.27 pertains to
our snapshot and the submitted masks. PubChem-known truths
that lack only reference spectra can carry their true
structure priors on the board and belong to C2 under
that description.

[Archived host definition](2026-11-09_legacy_e180-c3-is-a-simulated-deletion-the-hidden-no-db-class-is.md) ·
[Board probe assumptions](2026-11-20_kaggle_board-probes-for-the-hidden-population-cpu-only.md) ·
[Indexed competition-description mirror](https://www.kaggle.com/code/evgendvorkin/enveda-casmi-2026/input?scriptVersionId=350922451)

### Native Stage 2 result and downstream replay gate

Of 853 signed Stage-2 truth drawings on 640 owners, the
stock inputs have one PubChem flag, one COCONUT flag, zero
LOTUS flags, and zero library flags or direct library scores.
Each PubChem count field is positive on just one row.
The served table would supply 682 PubChem flags, 507 positive
literature counts and 663 positive synonym counts by exact
standard identity. It supplies 687 catalogue annotation
witnesses overall. Among the 376 issued losses, the native
slate reaches 163 owners with 198 truth drawings. The
annotation join covers 170 drawings on 162 owners.

On all affected archived Stage-2 slates, masked booster
predictions reproduce the signed values bit for bit.
Restoration changes top-1 counts from 39 to 104 of 162
(70 entries, five exits), and native RR from .47568 to
.76406. The median restored truth score moves by +1.57129.
This is a Stage-2 diagnostic. Exact issuance still has C2
fusion, insertion and slot fill. The other 214 issued
losses include 213 stock writer truths and one graph truth
without an exact standard annotation witness.

Job 30410 used 16.37 CPU-s and .31 GiB anon
(2.69 GiB including cache). The first queued launch was
cancelled before start when static inspection found the
historical environment lacked the modern receipt module.
The downstream masked fixture reproduces the literal list.
Replay the 162 covered native slates using stock writer
reads and draws. If the top formula changes, retain the
archived formula only for the conditional result. Compare
exact independent-owner changes and joint-cohort RNG
coverage separately. A full changed-cohort run would
require fresh writer reads where coverage fails.

Downstream cost floor is two passes over about 80,000
shortlist rows, plus reads of the signed ranking archives.
Based on the archived worker and signed owner fixture,
expect up to 240 CPU-s, about 160 s wall including source
verification and subprocess starts, and 1.2–1.5 GiB anon.
Reserve two CPUs, 2.5 GiB and a 240 s runtime limit.

### Issued-list result

The masked CPU replay reproduces the complete stock
literal list on all 162 patched owners. The native
writer shortlist stays fixed. Under an independent
owner intervention, 154 have exact downstream support.
Two change the served formula and seven lack A′ and F0
for a newly selected metric-key witness, with one owner
in both groups. Carry the other 213 writer-only truths
at their signed ranks because this intervention cannot
alter their inputs. Treat one graph-generated truth
without an exact standard annotation witness as
unresolved.

| Outcome among the 376 old rank-2–25 truths | Count |
| --- | ---: |
| Rank 1 | 86 |
| Rank 2–25 | 278 |
| Outside issued top 25 | 3 |
| Unresolved | 9 |

Among the 154 exact patched owners, 86 reach rank 1
(49 graph-generated, 37 other listed) and 124 improve.
Eleven worsen. The supported paired effect is **+.02028**
nominal board RR with a family bootstrap interval
[+.01663,+.02392]. Allowing every one of the nine
unresolved outcomes any RR from 0 to 1 gives
[+.01920,+.02226] and 86–95 rank-1 outcomes. The
fixed-archived-formula diagnostic reaches 87 rank-1
outcomes and +.02057 on its supported subset. In a joint
intervention, earlier changed formulas leave the draw
stream unverified on another 14 patched owners. Exact
paired comparisons here use one owner's intervention
at a time, so the preceding draws are fixed.

The rank-1 count lands within the preregistered 30–90
range on resolved owners. The supported RR effect is
slightly above the .020 point-range forecast. The
restored metadata accounts for about **24%** of the
old .08544 weighted in-list headroom in this restricted
W1 replay. Of the full .08544, **.08279** already sits
on 366 certified PubChem-present masked owners, including
**.04526** on 203 stock writer truths with no native
Stage-2 truth row. The 10 genuinely PubChem-absent
in-list owners account for **.00266** at W1's original
prevalence. All 10 are stock writer successes left
unchanged by reinstating catalogue features. Neither
the W1 prevalence nor the simulated known-writer credit
has a genuine-absence transport estimate.

Failure locus: comparison. The original .08544 is an
oracle on a deletion simulation. The controlled replay
quantifies the metadata component on already scored
truths while holding the retrieval pool and Stage 1
fixed. It cannot recover the availability, seed and
candidate-set changes from admitting a real catalogue
truth upstream. The difference .06516 is consequently
a residual W1 ceiling, with no claim to board transfer.
Use true catalogue-absent owners to evaluate C3 ordering
and the unmasked present cohorts to evaluate known
truths. This test gives no support for changing the
board's popularity prior globally.

Job 30418 used 67.77 CPU-s in 65 s with .88 GiB
anon and 2.38 GiB including cache. No H2, training,
GPU or board score read.

[Native replay and receipt](../../data/tmp/c3_membership_counterfactual_20261129/stage2-binding.json) ·
[Native metadata and rank counts](../../data/tmp/c3_membership_counterfactual_20261129/stage2-report.json) ·
[Exact downstream owner table](../../data/tmp/c3_membership_counterfactual_20261129/writer-owner-ranks.parquet) ·
[Issued replay summary](../../data/tmp/c3_membership_counterfactual_20261129/issued-report.json)

### 2026-11-29 · Writer scores by genuine absence on issued losses

Before reading paired scores, predicted a lower c2
formula-only prior margin in genuinely absent writer
truths, with a smaller or inconsistent difference
after prior subtraction (P=.65 for the prior direction).
Join owner truth keys to the issued-loss tape and
select the first higher-issued same-formula rival,
independently of its score. Recover missing writer
formulas from the archived decode coordinates. Using
the earliest same-formula rival at any rank among
issued successes is a secondary read.

| Median truth-minus-rival margin | Genuinely absent (10) | Masked PubChem-present (203) |
| --- | ---: | ---: |
| c2 q | −1.70 | +.44 |
| c2 formula-only prior | −.277 | −.375 |
| c2 PMI | −.74 | +.75 |
| A′ | −.34 | +.35 |
| F0 per view | +.052 | +.034 |

All 213 pairs have scores for all tested channels.
Against higher writer-only rivals, q and A′ are
still lower in the genuinely absent stratum. F0 favors
the truth on 8/8 genuinely absent and 63/102 masked
present paired owners. The prior direction reverses
between the primary and secondary reads. In the
secondary read allowing any rival rank, median prior
margins are −.343 (15 absent) and +.058 (341 masked).
Subtracting the prior reduces the q gap, while PMI
still favors the masked group. The preregistered
direction is therefore mixed across comparisons.

Failure locus: comparison. The q and A′ margins flag
a possible selection difference for the promotion gate.
These comparisons condition on the stock writer
already issuing the truth, with only ten genuinely
absent losses. They cannot establish how any score
transfers to the complete absent population or separates
an absent query from a present one. No reader rerun,
fit, GPU or new board read.

[Prediction](../../data/tmp/c3_membership_counterfactual_20261129/writer-score-prediction.md) ·
[Paired margins and coverage](../../data/tmp/c3_membership_counterfactual_20261129/writer-score-contrast.json) ·
[Origin of the issued-score tape](2026-11-29_c3-order_truth-vs-leader-mechanism.md)
