---
date: 2026-11-24
line: npneg
arm: served-rivals
status: completed
result: "gate fails: joint np500 .51199 vs S1-P .51768 (−.00569 [−.01977,+.00793], seed gap +.00311); W1 joint boardw +.03590 [.01934,.06041]; noprov+2q boardw −.00502 [−.02104,+.01119], seed gap +.00025; public NP exposure 2.19% → 9.58%"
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

### Slot inventory result and revision before training

The initial plan (24725, 41 CPU-s, 5.71 GiB peak anon) reached 7.18% NP,
25.85% PubChem, 47.05% generated and 19.92% measured by public owner.
Of 77,242 public owners, 32.28% had any NP rival in the existing owned/gen and
ordinary formula lists and 9.66% met the six-slot NP quota. Excess generated
fill would make it the largest perturbation. This plan is superseded before
training. Its measured census remains in `plan-owned.json`.

Pool eligible graph-similar hard NP rows by formula across public training
owners, one row per key, to increase the rival bank with the same masked
tables. Keep six NP slots, make the other quotas one PubChem, four generated
and four measured, and backfill unavailable slots with ordinary PubChem
first. Four generated slots target about three occupied after availability.
Expect 8–12% unmeasured NP and 19–28% generated in the realised public mix.
Report the public support ceiling and avoid interpreting a capacity-limited
retrain as a match to the unconditional 38% blocker share. Continue with this
arm if it delivers a higher NP share than the initial plan and generated is
below 30%. The revision will read the same sources and requires one compact
formula bank. Budget 0.06 CPU-h, peak 5.9 GiB estimated from 24725, cap 7 GiB
and two threads. GPU-s remain zero until store preparation passes.

Tests for the fixed-plan path cover slot layout, exclusions, off-formula
rivals, self and duplicated keys, and defaults for historical checkpoint
recipes. Run the two inverse test files under a 4 GiB cap and two threads.
Budget 0.025 CPU-h, minimum one import and the existing fixture operations,
peak 1.5 GiB estimated and zero GPU-s.

### Formula-bank result and packed-store forecast

The revised plan (24729, peak 5.90 GiB anon) reaches 9.58% NP, 49.83%
PubChem, 22.51% generated and 18.07% measured by public owner. Public owners
with any NP support rise to 43.83%, and 13.75% meet the six-slot NP quota.
The achieved NP share is 4.4× the corresponding S1-P share (2.19% across
the two public strata), close to W1's ordinary 10.5–11.9%, and one quarter
of the strict outrank target. This arm tests a material NP exposure shift
under the available training formulas. The public PubChem surplus comes
from the catalogue fallback. Across all owners NP share rises from .75%
to 3.08%. [Plan receipt](../../data/tmp/npneg_20261124/plan.json)

Store job reads the exact selected source rows plus control validation
rows, including 1.16M regular decoys, 25k hard and 261k generated before
adding validation. Copy the regular records from the existing full part
in row order. Read shared graphs and fingerprints for auxiliary rows,
packing new fragment arrays for those rows. Minimum about 0.045 CPU-h
for the actual read/write volume and auxiliary packing, using the existing
full decoy build's 255 worker CPU-s over 2.36M rows as the packing reference.
Budget 0.075 CPU-h, 0 GPU-s, 6 GiB anon forecast including the worker imports,
9 GiB cap and four threads, six-minute limit. Unit coverage additionally
checks exact CSR subsetting of narrow and wide fragment records; same budget
as the fixed-plan tests.

Job 24730 passed 43 tests. The legacy inverse test file detected CUDA under
the CPU lease and ran its CUDA cases. Repeat the focused tests with CUDA
visibility disabled explicitly for the CPU test lease. The focused fixture
budget remains 0.025 CPU-h and 0 GPU-s.

Job 24735 passed 36 tests with 8 CUDA cases skipped, including nine
fixed-plan/CSR fixtures.

### Fine-tune admission

Use the already registered 955-step final-EMA comparison and predictions.
Editft control job 24528 used 291 lease-s, 4.3 GiB peak anon and 24.2 GiB
VRAM with its 8.24 GiB device molecule store. npneg's packed part set is
about 5.2 GiB. The fit retains 4,097 molecule slots and the same spectrum
capacity recipe. The control's 5.5 steps/s prices the 955 updates at 174 GPU-s
minimum. Budget 480 GPU lease-s and 0.18 CPU-h including compile, end validation
and checkpoint transfer. Estimated peak 5.1 GiB anon and about 22 GiB VRAM.
Declare 8 GiB host and 23 GiB VRAM, four CPUs, 14-minute hard limit at priority 2.

Packed store 24733 passed every fixed-slot check and built its five
molecule parts. It used 115 CPU-s and 4.50 GiB peak anon. Page cache reached
the 9 GiB scope's reclaim threshold during the sequential part build.
The ordinary decoy part has 1,175,286 rows and 3.31 GiB, from copying packed
records. The generated part has 260,866 rows and 1.06 GiB. Total molecule
part size is 5.39 GiB, including offsets.

Training job 24736, snapshot `fb6fd0738a8c`, and score jobs 24726/24728,
snapshot `18cdddaea28d`, are in priority-2 admission.

While the GPUs wait, read the archived S1-P level alone through the same
metric-key and fused path. This yields the baseline for all panels and
checks the archived standard before any new score is compared. Budget
0.025 CPU-h versus a minimum of one feature/identity projection and grouped
RR, 2 GiB peak anon estimate, 4 GiB cap and two threads, 0 GPU-s.

The baseline job 24737 reached uncached literal key generation for much of
np500. The frozen DB pool already uses the isomer store's metric identity
representatives within each truth formula, so cancel the full key fill.
The retry verifies the physical row bindings and uniqueness of those stored
identities, then resolves freshly checked metric keys for only the 500
labelled truth drawings. The expected-RR inputs still bind to the original
scores and formula-key representatives. Same CPU and memory budget.

Baseline job 24739 passed the identity, shortlist order and checkpoint
binding checks in 7.32 CPU-s (0.63 GiB peak anon, 3.80 GiB with file pages).
S1-P on np500 is .51768 joint, .53833 cross, .43720 retrieval. All 500
truths were scored. The registered joint target is at least .54768.
W1 np·non (97) is .13417 joint and .63988 noprov+2q. W1 pub·non (598)
is .18225 joint and .48073 noprov+2q. S1-P's boardw is .50995 noprov
and .62530 noprov+2q. All are expected RR@25 by metric identity.
[Reference read](../../data/tmp/npneg_20261124/eval-reference/read.json)

### Lower-cost scoring admission

Jobs 24726 and 24728 are still queued. The later fixed-shape scorer measurements
in inverse2's window-table record supersede the older 23.78-GiB reservation
used for their declarations. Job 24443 reserved 7.89 GiB with the same graph
tower and cross-head shapes. The larger W1 read adds under 0.8 GiB of resident
spectrum states, score arrays and formula annotations relative to that slice.
The 8,192-row block bounds the molecule state slab. Redeclare score leases at
10 GiB VRAM, 8 GiB host, four CPUs and the same 8-minute limit. This fits
beside more of the other GPU work.

Ahead of the leases, resolve both rosters through the shared fingerprint and
graph caches once and bind the row numbers to roster hashes and cache
generations. This moves repeated CPU lookup out of all three GPU leases.
The minimum is two exact cache-index projections over 1,674,481 rows,
about 26 MiB of row indices, and any existing stores' literal misses.
Budget 0.09 CPU-h, 0 GPU-s, 3.5 GiB peak anon forecast, 6 GiB cap, four CPUs.
With maps ready, score budget remains 280 GPU-s and 0.10 CPU-h per arm.
Map job 24742 succeeded with 14.8 CPU-s, 1.05 GiB peak anon and 5.70 GiB
including file pages. Its 26 MiB ledger is in `eval/maps`.
Control reads were requeued as jobs 24743 and 24744, snapshot `e29ce3444503`.

### Full NP catalogue capacity check

Count NP representatives for the same formulas in the existing isomer
store's NP-stratum index, without materialising candidates. For each
nonempty public training owner, cap the formula count at six and divide
the mean by 15. This upper-bounds the target-slot share before own-key,
measured-identity and protected-key exclusions. Also read the count capped
at 15 to price concentrating NP slots on formulas with abundant members.
Predict the six-slot upper bound below 25% over these unchanged training
owners. The minimum is one formula-group lookup per owner and a count
projection. Budget 0.004 CPU-h, 0 GPU-s, peak 0.7 GiB, cap 2 GiB and two CPUs.

Job 24745 confirmed a 23.13% upper bound with at most six NP slots per
owner. Among the 77,040 nonempty public owners, 72.75% have any indexed
NP representative at their formula, 47.32% have six, and 31.42% have 15.
Allowing all 15 slots to be NP raises the inventory upper bound to
45.43%. Matching the 38% blocker mix uniformly requires different
positive sampling or a conditional objective. A broader audited NP
bank could still increase exposure under the fixed positive roster.
These counts precede the mask and include measured NP members.
[Capacity receipt](../../data/tmp/npneg_20261124/np-catalogue-capacity.json)

### Dependent reads

Export the fixed step-955 EMA after training succeeds using the editft
exporter. The CPU stage reads one resumable checkpoint and writes about
145 MiB of inference weights. Budget 0.005 CPU-h, 1.2 GiB peak anon,
3 GiB cap, two CPUs and 0 GPU-s. Submit the treatment score after that
export and the three CPU ranker fits after each score. Each fit and the
final paired read use the registered cost and hardware bounds. The
dependencies hold no compute lease while waiting.

The chain is 24736 training → 24746 export → 24749 treatment score →
24753 noprov fit. Control score jobs 24743 and 24744 feed fits 24754
and 24752 respectively. Report 24755 waits for all three fits.
The control scorer used 162 lease-s with 3.4 GiB peak anon and
6.9 GiB peak VRAM. Seed1 used 156 lease-s, 3.3 GiB anon and 6.9 GiB VRAM.
Both completed the frozen 303,162 np500 rows and 1,371,319 W1 rows.

Read np500 for both controls while the noprov fits run. This isolates the
pure training-noise estimate from the subsequent fit and verifies the two
new score matrices on the registered standalone metric. Use the existing
query and identity projection, 0.005 CPU-h budget, 0 GPU-s and a 2 GiB cap
with two CPUs.

Job 24758 read all 500 truths. Joint expected RR@25 was .51768 S1-P,
.50703 control and .51014 control-seed1. Control continuation was
−.01065 [−.02539, +.00563] versus S1-P. The seed gap was
+.00311 [−.01312, +.01868] versus control. These are paired
95% intervals stratified by the frozen heavy-atom bins.
[Control receipt](../../data/tmp/npneg_20261124/eval/controls-np500.json)

Read both completed controls together after their noprov fits. Use a
private view of the two score directories and lab outputs so the full
four-arm report retains its own receipt. This verifies control-seed noise
on W1 and fusion. Budget 0.025 CPU-h, 0 GPU-s, estimated 1.4 GiB anon,
4 GiB cap and two CPUs.

Job 24759 confirmed exact roster order and the same family-OOF recipe
for both controls. The table gives expected RR@25, with 95% paired
family intervals for seed1 minus control. Unscored and missing truths
score zero.

| W1 read | S1-P | Editft control | Control-seed1 | Seed gap [95%] |
|---|---:|---:|---:|---:|
| Joint, np·non (97) | .13417 | .12776 | .13811 | +.01035 [−.01772, +.04081] |
| Joint, pub·non (598) | .18225 | .18932 | .17965 | −.00967 [−.02162, +.00148] |
| Joint, boardw | .14787 | .15400 | .15308 | −.00091 [−.01453, +.01200] |
| Noprov, boardw | .50995 | .48963 | .51160 | +.02197 [−.00163, +.05137] |
| Noprov+2q, np·non | .63988 | .65648 | .65173 | −.00475 [−.04762, +.04009] |
| Noprov+2q, pub·non | .48073 | .48076 | .48341 | +.00265 [−.00714, +.01292] |
| Noprov+2q, boardw | .62530 | .62066 | .62091 | +.00025 [−.02311, +.02465] |

Control fits 24754 and 24752 used 665 and 624 CPU-s, respectively, with
2.68 and 2.72 GiB peak anon. The report used 10.4 CPU-s and 0.90 GiB peak
anon. [Matched control report](../../data/tmp/npneg_20261124/eval-controls/read.json)

### Completed fine-tune

Job 24736 completed all 955 steps in 298 lease-s and 140 CPU-s.
It used 4.4 GiB peak anon, 21.3 GiB peak VRAM and 60% GPU busy share,
or about 179 busy GPU-s against the 174-s update forecast. The device
molecule store was 5.32 GiB. The audited initializer binding passed.
The first validation mix RR was .77496. Final EMA mix RR was .77004
against .77155 for editft control and .76796 for control-seed1 on that
diagnostic split. The registered read uses the step-955 EMA.

Export 24746 completed with 3.67 CPU-s and .71 GiB peak anon.
Checkpoint `runs/inverse/npneg-served-rivals/ema-final.pt` SHA-256
`924c6eca716c1464daace19872e438224cd8ab84881c6469477f5a15f6de48c7`.
The [input receipt](../../runs/inverse/npneg-served-rivals/inputs.jsonl)
records 955 batches with the fixed rival plan.

### Standalone treatment read

Score job 24749 has published all 303,162 np500 rows. Read the registered
standalone panel while W1 scores and its refit complete. Use the same
0.005 CPU-h and 2 GiB cap as the control-only np500 read, 0 GPU-s.

Job 24779 found .51199 joint expected RR@25 on all 500 truths.
Treatment minus S1-P was −.00569 [−.01977, +.00793] and treatment
minus editft control was +.00496 [−.01223, +.02274]. The same read's
control-seed gap was +.00311 [−.01312, +.01868]. The standalone
gate of +.030 over S1-P fails. The cross head moved −.01099 versus
the control, within its −.01433 seed gap. Retrieval moved +.00163
versus control, within its +.00726 seed gap. [Standalone receipt](../../data/tmp/npneg_20261124/eval/treatment-np500.json)

### W1 blocker diagnostic

Read the registered standalone joint scores on the frozen same-formula,
strict plain-W1 blockers. Use the best drawing per metric key and average
the within-source outrank fraction over queries that have a blocker of that
type. Split by true NP membership to distinguish a general NP penalty from
improved ordering of NP pairs. Predict a lower treatment NP-rival outrank
fraction on non-member truths versus editft control, with no comparable
fall on NP-member truths. This diagnostic reuses the four existing score
tables on approximately 10k blocker keys and the frozen W1 truths.
Minimum one column projection of each score table and grouped counts,
0.015 CPU-h budget, 0 GPU-s, peak 1.5 GiB estimate, 4 GiB cap, two CPUs.

Job 24780 used 3.94 CPU-s and .90 GiB peak anon. The table estimates the
fraction of baseline W1 blockers that still outrank the truth under the
joint inverse score. Lower is better. Seed gap and treatment delta are
against editft control, in percentage points.

| Truth cell, rival type | Queries | Blocker keys | S1-P | Control | Treatment | Treatment delta | Seed gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| np·non, unmeasured NP | 50 | 559 | 32.67% | 34.92% | 32.56% | −2.37 | −4.58 |
| pub·non, unmeasured NP | 209 | 1,353 | 34.33% | 31.31% | 31.41% | +.10 | +2.24 |
| np·member, unmeasured NP | 17 | 64 | 57.02% | 57.94% | 50.55% | −7.39 | −8.87 |
| pub·member, unmeasured NP | 210 | 980 | 45.62% | 45.78% | 46.55% | +.77 | −1.81 |
| np·non, generated | 31 | 650 | 39.71% | 42.08% | 38.74% | −3.35 | −8.51 |
| pub·non, generated | 180 | 2,877 | 43.58% | 42.47% | 39.65% | −2.82 | −1.04 |
| pub·member, generated | 94 | 1,326 | 52.99% | 53.38% | 49.48% | −3.90 | −.19 |

The NP-blocker changes stay inside the observed seed gaps and do not
consistently favour non-member truths. On pub, the larger clear direction
in the point estimates is fewer generated blockers outranking the truth.
This changes the interpretation of the arm. The largest absolute exposure
change on public owners was introducing generated negatives (0% → 22.51%).
NP exposure increased from 2.19% to 9.58%. This read resolves neither an
NP-specific ordering gain nor a global NP penalty under this recipe.
[Blocker receipt](../../data/tmp/npneg_20261124/eval/blockers.json)

## 2026-11-24 · Matched W1 and noprov results

All arms score the same frozen rows and acquisitions. The ranker swaps
all six inverse score columns, refits the same five family-OOF folds
for 300 rounds, then applies the frozen writer's +2q within formula.
Metrics are expected RR@25 by metric identity. The numbers in brackets
are paired 95% intervals. The seed gap always means control-seed1
minus editft control.

| Read | S1-P | Control | Seed1 | Treatment | Treatment − S1-P [95%] | Treatment − control [95%] | Seed gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| np500 joint (500) | .51768 | .50703 | .51014 | .51199 | −.00569 [−.01977, +.00793] | +.00496 [−.01223, +.02274] | +.00311 |
| W1 joint, np·non (97) | .13417 | .12776 | .13811 | .16034 | +.02616 [−.00055, +.05851] | +.03258 [+.00959, +.06119] | +.01035 |
| W1 joint, pub·non (598) | .18225 | .18932 | .17965 | .20123 | +.01898 [+.00662, +.03255] | +.01191 [−.00147, +.02712] | −.00967 |
| W1 joint, boardw | .14787 | .15400 | .15308 | .18377 | +.03590 [+.01934, +.06041] | +.02977 [+.01601, +.04794] | −.00091 |
| W1 noprov, boardw | .50995 | .48963 | .51160 | .52093 | +.01099 [−.00827, +.03041] | +.03130 [+.00904, +.06019] | +.02197 |
| W1 noprov+2q, np·non | .63988 | .65648 | .65173 | .64498 | +.00510 [−.02688, +.03849] | −.01149 [−.04007, +.01360] | −.00475 |
| W1 noprov+2q, pub·non | .48073 | .48076 | .48341 | .48135 | +.00062 [−.01075, +.01230] | +.00059 [−.01059, +.01136] | +.00265 |
| W1 noprov+2q, boardw | .62530 | .62066 | .62091 | .62028 | −.00502 [−.02104, +.01119] | −.00038 [−.01790, +.01581] | +.00025 |

**Gate fails.** Standalone np500 missed +.03 and the fused boardw
point estimate was negative. The treatment read improved standalone joint
RR on the W1 shortlist, including both non-member cells. It also gained
against the matched editft control on raw noprov boardw. The +2q read
absorbed that gain. The blocker diagnostic puts the clearest change on
generated rivals in pub, alongside seed-sized changes on NP blockers.
The arm altered generated and NP exposure together, and available
same-formula NP candidates limited the achieved NP exposure. The result
constrains this one-epoch recipe on those panels.

Treatment score 24749 used 144 lease-s, 258 CPU-s, 3.4 GiB peak anon
and 6.9 GiB peak VRAM, scoring 303,162 np500 DB candidates and 1,371,319
W1 candidates. Fit 24753 used 580 CPU-s and 2.80 GiB peak anon. Final
report 24755 used 18.6 CPU-s and 0.84 GiB peak anon.
The score matrices, params, output models and per-query receipts are retained.
Removed the regenerated ranker feature matrices, binned sets and duplicate
partial per-query reports after the final read.
[Full read and intervals](../../data/tmp/npneg_20261124/eval/read.json)
· [np500 per query](../../data/tmp/npneg_20261124/eval/np500-per-query.parquet)
· [W1 per query](../../data/tmp/npneg_20261124/eval/w1-per-query.parquet)
· [Treatment score receipt](../../data/tmp/npneg_20261124/eval/npneg/scores.json)

### 2026-11-24 · Gate noise thresholds

The np500 cutoff is max(+.030, +.02197), or +.030 over S1-P. The second
term is the absolute unfused noprov boardw seed gap. The matched np500
seed gap is +.00311. The measured np500 change was −.00569.

The noise threshold for the positive noprov+2q boardw change is +.00025,
the absolute fused seed gap. The measured change versus S1-P was −.00502.
Both comparisons fail their thresholds.
