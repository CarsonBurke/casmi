---
date: 2026-11-26
line: codex-modifinder-align
arm: site-diff
status: completed
result: "W1 fixed peak-shift score wins 12/18 positional pairs (4 ties, 2 losses) and adds +.00412 over analog alone, but full/noprov change .00000/−.00010, NP500 stacked −.00137, and zero swap support leaves Spearman undefined."
topics: analogs, library-matching, np-chemistry, shortcut-leakage, metric-key, eval-protocol
code: scripts/modifinder_align/run.py
scratch: data/tmp/codex_modifinder_align_20261126
---

## 2026-11-26 · Peak-shift localization on exact positional edits

The prior [analog localization read](2026-11-24_analog-ctx_mapped-fragments.md)
changed tie-adjusted NP500 pair accuracy by −.025 on 101 strongly
related pairs. Its graph comparison projected both drawings'
fragment masks under a greedy atom mapping. The [W1 soft
localization read](2026-11-25_iso-rag_diffspecnet-w1-ab.md) gained
+.01203 [0,+.02805] over typed shuffle on a weaker Morgan
baseline in 97 NP nonmembers, with no lift over the strong v4
incumbent. ModiFinder originally tested localization of known single-
modification pairs. Here a candidate-independent reference and
signed peaks estimate the edit position before reading candidate
drawings. Positional comparison requires the same actual
substituent on two sites, with the same ordinary spectral
similarity. [ModiFinder paper](https://doi.org/10.1021/jasms.4c00061).

Bind archived top-25 spectral neighbors for each physical query
lane, including independently retrieved NP500 swap neighbors.
Intersect with the signed measured V4 positive fit rows and
require the complete 3,406-key series/copy embargo plus exact
panel key exclusion. Carry the original candidate and query
denominators through all stages. Sign donor physical coordinates,
exact atom order and existing two-cut fragment masks. Use
the max recomputed modified cosine times cached Morgan Tanimoto
over admitted spectral neighbors as the analog control. Drop a
candidate's own key from its analog score.

For localization require one same protonated or deprotonated
carrier pair with abs(precursor delta) >.5 Da. Convert donor
product ion positions to neutral fragment masses, retain
reciprocal one-to-one unambiguous matches at 15 mDa, and require
at least two shifted and two direct pairs supported by proper,
nonwhole native donor fragments. Permit the existing ±2 H
fragment alternative convention. Assign equal mass to each
unique fragment mask per peak. Weight peaks by square root of
paired TIC divided by mask multiplicity. Use the eligible
donor with highest ModCos and tie-break by physical IDs.
Subtract expected random overlap at the same site and fragment
size. Balance shifted and direct weight equally. Compare
against a fixed donor atom-index shuffle within each element,
charge, aromaticity and ring class of the graph.

Test signed native candidate drawings with a precursor-consistent
formula and Morgan similarity at least .40 to the focal donor.
Use an exact single-bridge atom-difference witness, including
attachment, loss and substitution. Require a common H-capped
core covering at least half of both drawings and compare equal
edit descriptors with distinct donor-native site hypotheses.
Average symmetry-equivalent placements. Preserve nonmatches as
unscored standalone and zero increment under fusion. Primary
positional denominator is truth versus distinct metric keys with
the same formula, descriptor and focal donor, and with Tanimoto
to the donor within .02. Report strict wins, losses, and ties.
Show diagnostic coverage counters before each structural screen.

Read right and independently permuted NP500 historical K64,
W1 disjoint_1713 with its NP C2 and PubChem C2 cells, and H1
K128. Use canonical MRR@25 and family intervals. Use the raw
unscored-candidate contract for the standalone permutation
gate, and also report uniform-slot and neutral-fill MRR and their
support. Compute conditional median within-query Spearman on
common jointly scored drawings in the independent nominations,
counting undefined correlations separately. A missing median
cannot pass the .25 cap. Separately check the same-fold fused
strength on replayed permuted input. Fit no model. Calibrate
the nonnegative residual multiplier from 0, .125, .25, .5, 1,
2 or 4 by exact MRR@25 on the other four whole-family folds, with
lowest coefficient on ties. Read against ModCos × Morgan,
E2E v7 + Kin2 + S1P-XE, W1 full and noprov, and frozen H1 stage2.
Retain W1's full issued shelf in the full/noprov calculation.
Only scored native candidates receive structural increments.

Predict <.15 mixed-channel fragment coverage on each panel,
sparse single-attachment witnesses among Morgan-tied pairs,
and a positive but uncertain positional effect conditional on
their selection. Predict zero or at most +.005 overall MRR vs
the strong comparator. Raw perm should clear .100, but lack of
joint spectral support can leave the median undefined. Mass
and candidate support alone cannot establish swap resistance.
Advance only if both strict permutation checks pass and the
family-OOF residual improves the analog and strong comparators
on the declared panels.

No GPU. The analytic minimum is verification of the four
physical ledgers and one pass over their distinct physical
scan pairs, then exact drawn graph comparisons only on
mass-compatible, Morgan-supported rows and the seven OOF
scalar choices on fixed scores. Estimate 100–360 CPU-s
(minimum 35), .9–2.4 GiB peak anonymous (minimum .60) and
under 5.0 GiB inclusive, with 4 CPU slots, a 5.2 GiB cap
and a 480 s wall limit with archive hashing and cold Numba.
Use in-memory fixtures for exact sites and peak directions.
Estimate 5–20 CPU-s, 1.2 GiB cap, one slot, and 60 s for the
targeted tests.

### 2026-11-26 · Verify frozen panel bindings

Before fragment comparisons, open each four-lane panel once and
verify the input bindings. Expect 500 queries and 24,787 drawings
on each NP500 K64 lane, 154 queries and 19,703 drawings on H1 K128,
and 1,713 guarded, candidate-donor-disjoint W1 queries. Expect 39 NP
C2 and 435 public C2 queries in the latter. Require the full W1
shelf's raw full/noprov and writer-adjusted +2q values to reproduce
their exact K128 projection. The required work is one source
integrity pass and two immutable per-query +2q replays over the
selected full W1 rows. No fragmentation or scoring runs. Budget
30–55 CPU-s, 1.1–1.7 GiB peak anon, 2.7 GiB admission,
four CPU threads and 160 wall-s, including shared-host I/O.

Job 27199 verified both NP500 lanes at 500 queries and 24,787
drawings each with the exact metric keys and acquisition-bound
S1-P/E2E comparators. It then stopped because the native W1
acquisition table stores `bag_id` and physical spectrum ordinals.
The label ledger separately binds `bag_id` to `qid`. Match the
two acquisition archives by their complete `bag_id` and spectrum
identity before joining the signed query labels. Repeat only
unfinished W1/H1 bindings with the same CPU/RSS caps and a
105 wall-s limit. The first job used 1.1 GiB peak anon.

Job 27200 completed the remaining bindings in 28 wall-s
at 1.24 GiB peak anon and 1.25 GiB resident. The W1 disjoint
cohort has 218,896 native drawing rows and 853,685 original
full-shelf rows, with all four archived scores reproducing
on the native projection. Full-shelf MRR@25 on all 1,713
queries is .59447 full and .47875 noprov (.61066 and .54686
with the exact archived +2q). NP C2 and public C2 retain
39 and 435 queries. The H1 K128 cohort retained all 154
queries and 19,703 drawings.

### 2026-11-26 · Exact edit and peak matching fixtures

CPU 27201 passed all ten targeted fixtures for exact addition,
loss, substitution, symmetric attachment sites, reciprocal peak
matching and signed votes. It took six wall-s with .08 GiB peak
anon. Both the shared helper's old tolerance and the new explicit
15 mDa lane were tested.

### 2026-11-26 · Constant-vector permutation diagnostic

The campaign raw swap had zero jointly scored candidates. Its
neutral-fill diagnostic showed two spuriously finite correlations
even though every swapped value was the same. Enforce at least
two distinct values in each lane before accepting a correlation,
including for neutral fill. Recheck only the two saved feature
tables and one in-memory constant-vector fixture. Expect no
defined correlations in either read and no change to the raw
gates, ranks, fusion or candidate coverage. Estimate under five
CPU-s, .5 GiB anon, one thread, 900 MiB cap, and 35 wall-s. Keep
the original report and sign a separate correction receipt.

### 2026-11-26 · Frozen result

CPU 27202 finished in 355 wall-s with 92.0 CPU-s, 1.68 GiB
anonymous high-water and 4.97 GiB including reclaimable file
pages. The guarded pool contained 791,738 measured scans from
73,378 owners. The signed closure held 3,406 outer truth keys,
77,019 blocked keys and 477,600 blocked copy scans. All 2,367
distinct experimental truth keys belonged to that embargo.
Retained donor overlaps with held keys and registered copies
were zero. The four archived neighbor lanes contributed
5,786 / 5,682 / 12,984 / 2,633 admitted physical pairs in
NP500 right / swap / W1 / H1.
[Signed campaign report](../../data/tmp/codex_modifinder_align_20261126/read/report.json).

#### Coverage and positional discrimination

Counts in the early columns are queries with at least one
physical scan pair. A certified edit is a candidate drawing
with an exact single-attachment graph difference to the best
mixed-channel donor. The true drawing can count only if it
is present in the frozen nomination and also has a certified
edit. No required exact graph cache row was missing after
the candidate screen. The read used extant Morgan cache
entries, ranging from 95.0% to 98.5% of requested unique
drawings across the right panels.

| Panel | n | Admitted neighbor | Eligible mass and carrier | 2+2 raw peak pairs | 2+2 with fragment masks | Candidate score | Truth score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NP500 right K64 | 500 | 448 | 358 | 188 | 139 (27.8%) | 13 | 8 |
| NP500 swap K64 | 500 | 443 | 353 | 179 | 138 (27.6%) | 0 | 0 |
| W1 disjoint | 1713 | 1208 | 989 | 421 | 331 (19.3%) | 92 | 59 |
| H1 K128 | 154 | 154 | 79 | 31 | 19 (12.3%) | 3 | 1 |

W1 NP C2 had 15/39 fragment-eligible queries and four scored
truths. PubChem C2 had 118/435 eligible and 33 scored truths.
Heavy H1 had 1/49 eligible with no candidate edit. Heavy NP500
had 42/166 eligible with one scored bag and no scored truths.
Morgan and precursor compatibility admitted 271 / 0 / 6,420 / 72
candidate rows across the four lanes. Exact graph differences
reduced these to 37 / 0 / 1,450 / 9. Physical shift-pair
availability was higher than predicted; exact graph compatibility
and a listed truth sharply limited the usable ranking signal.

W1 had 18 strict Morgan-near positional pairs across seven
distinct families. Truth won 12, tied four and lost two
(strict 66.7%, tie-adjusted 77.8%). Equal-weight query
tie-adjusted accuracy was .800 with a family interval of
[.629, .943] across those seven families. NP C2 had 1/3/0
wins/ties/losses in four pairs, and PubChem C2 had 7/0/1
in eight. NP500 and H1 each had zero qualifying exact positional
pairs, so they have no pair accuracy estimate. This test
conditions on the strongest eligible reference having the same
single-attachment chemistry for both candidates. General
substitutions with multiple attachment sites and retrieval
beyond the frozen neighbor archive are outside that scope.

#### Five-fold family fusion and swap

| Panel | ModCos × Morgan MRR@25 | With localization | Change [95% family CI] |
| --- | ---: | ---: | --- |
| NP500 right K64 | .26847 | .26887 | +.00040 [−.00019, +.00150] |
| W1 disjoint overall | .08241 | .08653 | +.00412 [+.00165, +.00683] |
| W1 NP C2 disjoint | .14967 | .18406 | +.03439 [−.00131, +.09403] |
| W1 PubChem C2 disjoint | .17577 | .18313 | +.00736 [+.00061, +.01496] |
| H1 K128 | .07799 | .07799 | .00000 [.00000, .00000] |

W1's same-support typed shuffle reached .08150 on the analog
comparator. Raw localization reached .01529 on W1 against
.01074 for uniform ordering of the mapped support and .01322
for typed shuffle. The raw score was .01320 on NP500 right
and .00338 on H1. This score gives zero RR to unsupported
truths and uses exact metric-key tie handling.

| Strong comparator | MRR@25 | With localization | Change [95% family CI] |
| --- | ---: | ---: | --- |
| NP500 E2E v7 + Kin2 + S1P-XE | .65950 | .65813 | −.00137 [−.00409, .00000] |
| W1 full, all 853,685 rows | .59447 | .59447 | .00000 [.00000, .00000] |
| W1 noprov, same shelf | .47875 | .47865 | −.00010 [−.00030, .00000] |
| W1 full +2q, same shelf | .61066 | .61066 | .00000 [.00000, .00000] |
| W1 noprov +2q, same shelf | .54686 | .54685 | −.00001 [−.00004, .00000] |
| H1 stage2 | .50158 | .50158 | .00000 [.00000, .00000] |

Both disjoint C2 cells had zero effect on the full and noprov
heads. H1 release stage2 +2q and E2E v7 also stayed fixed.
The W1 strong-ranker figures carry all original candidate
scores, including candidates outside the native K128 feature
window. OOF coefficient selection used the other four
families' folds and the same slate for every score comparison.

Raw NP500 swap MRR@25 was .00000 on total abstention.
Neutral-fill MRR was .10099, identical to the uniform slate.
Across 9,629 common candidate drawings there were zero with
a finite localized score on both lanes. The median Spearman
is undefined and fails the preregistered gate. Strong stacked
swap MRR was .12450 before and after replaying the right
fusion weights. The swapped spectra retained plentiful raw
shifted and unshifted peak matches, while none of the nominated
candidates met the joint mass/Morgan screen for their
selected donor. Total abstention explains the raw MRR; it
does not demonstrate an order-sensitive localization result
under swap.

The tested rule gives a positional signal in a small W1 slice
and lifts the weaker analog control. The strong fusion and
correlation gates fail. Keep the experiment as evidence on
exact single-attachment pairs, with no ranker promotion.

CPU 27206 passed the constant-vector fixture and the saved
permutation replay in nine wall-s at .09 GiB peak anon. Both
raw and neutral-fill Spearman have zero defined queries after
requiring nonconstant vectors on both sides. The original
report preserves the first run; use the correction receipt for
the neutral-fill correlation.
[Corrected swap correlation](../../data/tmp/codex_modifinder_align_20261126/read/permutation-audit.json) ·
[Replay](../../data/tmp/codex_modifinder_align_20261126/recheck-permutation.py).
