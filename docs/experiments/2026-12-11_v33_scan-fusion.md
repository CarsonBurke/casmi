---
date: 2026-12-11
line: v33
arm: scan-fusion
status: completed
topics: architecture, forward-model
result: "Held-out fragment cosine .9830 vs .9628 equal mean for 82 covered official steps. Over 43 over-cap test owners, held-out TIC coverage .96244 to .99247 (+.03003 ± .02244 owner-normal 95%), losing 0 vs 4 adducts. Fold-1 +.02993 ± .00954 (264 owners). 14 tests. No rank result."
---

## 2026-12-11: scan-fusion (v33)

### 2026-12-11 · Prediction and scope

[Regime trust](2026-12-03_v12_regime-engine-trust.md) tested weighting different engines. [Stepped
CE](2026-12-03_physics_top8-tautomer-and-stepped-ce.md) measured readout changes within a scan and found
engine-dependent effects. [Advisor §1.1](../optimum_v2_advisor.md) suggests many test steps duplicate
single energies. In data/tmp/t198_reads_20261210/read3_stepped_ce.json the .99982 median cosine came
from 89 exact-CE-cover Enveda example scans with in-sample coefficients. Here the question is whether
an additional *measured* spectrum supplies distinctive fragment evidence once its constituent scans are
already present, including after the current serving caps. [Idea](../ideas/scan-evidence-fusion.md).

Use only unlabeled official test measurements and the pinned [fold-1 training inputs](2026-12-11_v33_training-slates.md).
Bind both by hash. Compare sanitized valid scans and current serving rows (first four, strongest 128 peaks).
Within each stepped spectrum, use same adduct, domain and precursor singles covering its collision energies.
Compare equal mean, best single, and nonnegative projection on linear intensities. Check the complementary
alternating fragment bins after fitting the coefficients on one half. Report sample attrition. Predict median
in-sample cosine above .97 under exact coverage on test and lower held-out cosine. Predict more than 10% mean
new fragment TIC in test single CE scans versus their best other single, especially across adducts.
Use the reference matcher tolerance and precursor margin, retain isotope peaks and report M+1-compatible
TIC with a shifted mass control. All reported differences are physical diagnostics on measured spectra.
This cannot identify the effect on molecule rank, provenance, or leaderboard transfer.

Test an observation-only fusion rule against ordinary sums for log likelihoods and the scan mean for
unmatched mass. Require exact replication invariance, permutation equivariance, finite bounded weights
on partial input, neutral behavior on empty input and explicit handling of unknown collision energies.
Compare how much the spectrum mean moves on appending a measured step to the constituents. This is a
sensitivity test, so also report genuinely novel support. The subsequent model comparison would need
the same train, replay, and serve rule.

Run scripts.v33.scan_fusion_read through cpujob, 2 CPUs, 4G cap, 0 GPU-s. Load each bound parquet once
and stream over owners. The minimum work is parsing ~17k scans, one small joint mass sort and at most
a few tiny projections per measured stepped bag, ~6 CPU-s, ~.9 GiB RSS including imports and raw input
rows. Estimate 15–45 CPU-s (.013 CPU-h), ~2 GiB RSS, <1.5 GiB anon. Allow a separate comparison at the
same bound if the read changes the design. Synthetic unit tests via cpujob, 2 CPUs, 3G cap, 0 GPU-s.
One Torch import and tiny fixtures, ~4 CPU-s and .7 GiB RSS floor, expected 7–15 CPU-s and ~1.2 GiB RSS.

### 2026-12-11 · Acquisition read, cpujob 36160

The issued train file has SHA-256 8c0b5b8e0527575cb4ea35291b127e22953c3aaf1b2d45fc45e51fb42598d37f
and official test has 2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0.
Use load_test_bags and ServeSpectraPacker, 512 peaks and all valid scans or 128 and four. Both uses
retain the packer's pmz + 2 cut. Squared packed weights recover linear TIC ratios. Greedy mass bins
span at most max(.01 Da, 10 ppm) from the lowest m/z. Fragments below precursor minus 1.6 Da. Within
the same instrument domain, adduct and precursor tolerance, require every reported energy present in
a single scan. The following measurements are owner means after averaging a bag's qualifying targets.
CV trains on alternating occupied fragment bins and evaluates cosine on the other bins, then reverses.
Single picks the best-fitting source within each fit half. NNLS projects onto the nonnegative cone
of all matching singles, mean gives each TIC-normalized parent equal weight. Exact cases had both
folds supported throughout. No truth, candidate or model score enters this read.

| Input | Owners | Scans | Stepped owners | Exact owners/scans | CV single | CV mean | CV NNLS | In-sample NNLS median | Fragment TIC unmatched by all parents |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fold 1 all | 6810 | 15322 | 3667 | 484/485 | .81542 | .96037 | .98604 | .99976 | .206% |
| Fold 1 served | 6810 | 14980 | 3665 | 376/376 | .80952 | .95870 | .99017 | .99986 | .205% |
| Official all | 400 | 1213 | 274 | 100/101 | .81494 | .96835 | .98288 | .99994 | .043% |
| Official served | 400 | 1142 | 269 | 82/82 | .79986 | .96280 | .98299 | .99993 | .055% |

Paired owner-normal 95% intervals for held-out NNLS minus equal mean on served scans are
+.03147 ± .00816 train and +.02019 ± .01284 test. This diagnostic uses separate mass bins from
the same acquisition. It does not establish independence of correlated fragments or cause of collection.
On served test, mean total variation from TIC-normalized projection is .01761 for exact and .23115 for
partial energy coverage. Partial coverage leaves 5.668% of fragment TIC unseen (163 owners, 168 scans).
For the 297 test owners with two or more nonempty single-energy fragment scans, on average 17.879% of
a single's fragment TIC is unsupported by even its best other single. Against a different energy of
the same source (273 owners) this is 9.717%, against another adduct (86 owners) 74.111%. Best measured
cosines are .64554 and .06979. Cross-adduct peaks can represent the same loss at different m/z.
For 160 test owners with at least three singles, the union adds 1.162 percentage points versus the
best other single. Known-CE replicates occur for 37 train owners (median best cosine .99968, mean
.92488) and zero served test owners. Replicate applicability beyond this sample remains uncertain.

Mass-only M+1 compatibility at the broad grouping tolerance is 40.216% of served official TIC vs
7.503% mean sidebands at three tolerance widths. This permissive test includes stronger peaks with tiny
lower neighbors. It cannot establish an isotope fraction. Job 36160 used 9.34 CPU-s, 1.11 GiB RSS,
.69 GiB peak anonymous, 0 GPU-s.

### 2026-12-11 · Fusion comparison prediction

Use the full profile TV residual of a complete stepped scan after NNLS (official mean .01867, train
.02609), retaining each unexplained measured bin. Keep incomplete steps because the unobserved
constituent may contribute new evidence even at shared masses. Share replicate intensity at each mass
up to the strongest signal present. Test the resulting summed and mean coefficients on actual inputs.
Predict at least 70% less mean TV movement than an equal mean when appending a fully covered step
to its parents, and exact invariance when cloning one input. Compare held-out acquisition prediction
on independent other-CE targets where available, with no labels. A smaller shift from singles alone
cannot establish an improved rank. Add a specificity check on M+1 TIC using the registered
[eligibility](2026-11-28_ideate-system_fragment-isotope-eligibility.md) peak criteria (.005 to .8 satellite
ratio, 5% base peak anchor >3 Da below precursor, 3 mDa tolerance, ±.027 and ±.039 Da sidebands)
on all observed adducts as a descriptive control. No isotope filter in fusion. Same CPU cap, prediction
and minimum as above for one additional pass plus the resulting per-owner reductions (~4 CPU-s).

### 2026-12-11 · Fusion read and cap prediction

CPU job 36186 used 13.64 CPU-s, 1.12 GiB RSS, .70 GiB peak anonymous. On fully covered steps,
mean TV shift of the original full-spectrum parent centroid is .03511 for equal mean versus .00120
for physical fusion on served fold 1, .03904 versus .00134 on served test (96.6% reduction).
Without serving caps, .03384 versus .00126 and .03690 versus .00094. A diagnostic clone of the first
scan in each served multiscan bag (4,370 train, 345 test) moved an equal mean .07741 and .08829 on
average respectively. Maximum movement after fusion was under 2e-16 in either set and effective
count changed at most 9e-16. One diagnostic clone would raise an ordinary sum's count by one.
Mean effective count was 2.746 train and 2.917 test for multiscan owners. There were zero distinct
same-source other-CE targets after complete step coverage in either set, so the planned independent
CE prediction is unavailable. Specific M+1-compatible fragment TIC was 1.802% train and 5.323%
test against .042% for the control offset averages in both. This narrower criterion does not reproduce
the advisor's 7.4% figure. It also cannot establish parentage. Job 36192 passed 10 of 11 fixtures
and exposed indexing of invalid w after filtering. Keep the original-length map for the filtered ions.

[C1 matcher](2026-12-06_c1_matcher-v6.md) tests selecting reference spectra, a different problem.
First-four loses 342 train and 71 official test scans. Compare to a deterministic greedy selection on all
128-peak valid scans, retaining the same first row as precursor anchor. Maximize additional full TIC
per measured mass and acquisition channel with a per-ion maximum across CE. Report channel preservation,
fraction of fragment TIC supported across all acquisitions and exclusive content of omitted rows.
Predict gain on both sets in coverage of measured fragment TIC and fewer wholly lost adducts on test.
Compare held-out mass bins as a control for fitting the same support objective. No model changes.
scripts.v33.scan_fusion_cap, hash binding as before, cpujob 2 CPUs, 3G and 0 GPU-s. Read both parquets,
pack each affected owner once, score on capped-size masks. Estimate 6–14 CPU-s, 1.3 GiB RSS versus
~5 CPU-s minimum and ~.9 GiB working floor. Repeat unit tests at the earlier declaration.

### 2026-12-11 · Capped selection and implementation

CPU job 36209 compared the same four-row budget and 128 peaks per row with first-row precursor
anchored. Greedy selection adds the largest sum of positive full normalized TIC excess above
previously selected peaks among scans of the same acquisition source. Break ties by a new source,
then the number of visible peaks and canonical scan metadata. A source requires a matching adduct,
instrument domain and precursor within max(.01 Da, 10 ppm). Coverage is the fraction of original
fragment TIC in a supported mass bin of the same source, averaged equally per nonempty target scan
and then per owner. The selected scans support themselves. Held-out selection recomputes choices
on alternating visible mass bins, scores only the other bins and pools the two disjoint contributions.
The age or provenance of the representative acquisitions remains unknown.

| Over-cap owners | Omitted scans | First-four coverage | Greedy coverage | Held-out coverage | Held-out paired change, owner-normal 95% | Distinct adducts lost across owners |
|---|---:|---:|---:|---:|---:|---:|
| Fold 1 (264) | 342 | .95958 | .99272 | .98951 | +.02993 ± .00954 | 16 to 0 |
| Official (43) | 71 | .96244 | .99617 | .99247 | +.03003 ± .02244 | 4 to 0 |

For omitted rows only, mean unsupported TIC drops .15459 to .02939 train and .13955 to .01168 test.
The omitted rows themselves change across arms. The official held-out contrast has 31 improved,
10 worsened and 2 unchanged owners, and train 106 improved, 38 worsened and 120 unchanged. The
43 official owners constitute 10.75% of all official owners, which limits interpretation of this
conditional gain. New evidence at a shared m/z can still differ in intensity or origin. Job 36209
used 5.55 CPU-s, 1.09 GiB RSS, .66 GiB peak anonymous.

The standalone [component](../../src/casmi/v33/scan_fusion.py) exposes select_scans on the all-valid
128-peak packed data before truncation. Apply its local indices to the corresponding raw scans,
instrument IDs and spectra IDs together. Preserve primary=0 for current precursor behavior.
On the resulting restricted rows run build_scan_plan(scan_evidence(spectra, scan_ids)) once per
bag. Transfer collate_scan_plans once per batch. ScanFusion returns weights usable with
reduce_chunk on values indexed by inst_ids and the final three columns of cand_map. Use sum for
ll_fwd, ll_obs, smooth_log_m and mean for unmatched_mass. Weight normalization uses the entire
bag before partitioning candidate-scans. Physical per-peak shares are exposed separately. Only the
optional learnable gate can adjust intermediate per-ion residuals via a bounded correction with
zero initialization. It preserves fully novel and fully explained ions. The high-level packer and
model remain unchanged. The candidate comparison, including Pass-1 scoring, peak allocation and
pretraining, requires matched regeneration. Exact coverage differs markedly, 5.52% train versus
20.50% test at the present cap. Avoid treating the train average as the expected board impact.

36215 exposed a test mutating its own roster across anchor cases, now fixed. 36217 passed all
14 [tests](../../tests/test_v33_scan_fusion.py), .47 GiB peak anonymous, including row permutations,
copy stress, empty and invalid spectra, weak unsupported ions, bounded gradients, partitioned
candidate reduction and held-bin selection. Ruff check and format check passed. Reproduction uses
[scripts.v33.scan_fusion_read](../../scripts/v33/scan_fusion_read.py) and
[scripts.v33.scan_fusion_cap](../../scripts/v33/scan_fusion_cap.py). No model, rank or leaderboard
measurement.

Failure locus: comparison. Physical coverage and invariance are measurable. Neither the centroid
perturbation nor within-bag mass-bin prediction establishes discrimination of close isomers.

### 2026-12-11 · Production adapter prediction

Integrate only the capped scan choice on feat/v33-scan-coverage, based on 5b160c113 with
[the shared raw builder](2026-12-11_v33_training-slates.md) and the verified release paths in
dd61ac377. Require explicit coverage-v1 in the matched replay policy. Keep original report,
argument and manifest defaults. Apply the tested selector to valid strongest-128 packed spectra
before Pass-1 and reuse the exact resulting rows for joint training, replay and serving.
Preserve uncapped reference and retrieval inputs. Predict identical default packed bytes, no dropped
metadata on invalid or empty inputs, exact compact scan ordering and score input digests in both
arms, and hard errors on disagreement between requested and recorded policy.
Run only the related synthetic tests through cpujob, 2 CPUs, 4G cap, no GPU-s. Test floor is
one torch import plus tiny fixture packs and raw serving closures, ~5 CPU-s, ~.8 GiB RSS.
Estimate 10–35 CPU-s and 1.6 GiB RSS including isolated release checks. A separate
pack-only check on the two pinned observations uses 3G and two CPUs at the previous cap-test
estimate. No ranking or private holdout use.

### 2026-12-11 · Production adapter byte check

Job 36260 passed 113 tests with two fixture errors after the import fixer removed the external
fixture. Re-exporting that fixture resolved them. Job 36261 passed all 11 focused policy and
alignment tests (.51 GiB peak anonymous). Job 36262 loaded ServeSpectraPacker directly from
5b160c113 and used both pinned parquets, grouping in production chunks of 32. Compare every
PackedSpectra field, grouped IDs, raw peak arrays and instrument IDs by shape, dtype and bytes.
Check default against first-four reference, and coverage-v1 against the original packer applied
to independently selected input rows from its uncapped output. All 6,810 fold-1 owners
(14,980 packed scans) and 400 official owners (1,142 packed scans) match in both arms.
6.11 CPU-s, 1.09 GiB RSS, .66 GiB anonymous, zero GPU-s. This checks row alignment and byte
parity against the standalone selector. It does not assert a score on either roster.

### 2026-12-11 · Release and training provenance follow-up

7d7c1a1cb integrated on main as 08163b4a8. CPU 36264 passed all 118 synthetic tests (1.12 GiB peak
anonymous). The largest isolated release test used 893 MB, beyond the ordinary 300 MB per-test budget,
while loading the generated package and its checkpoint in a separate process. Gate 2 and the staged
kernel accept the legacy v2 manifest by default. Only explicit --scan-selection coverage-v1 writes
a v3 manifest, so a v2-only kernel cannot silently ignore selection. Use the same option for the
gate and the treatment arm of masked_replay issue. The compare --scan-treatment path requires
the same checkpoint, writer, stack, assets and all other policies. No real ranks run.

After [acquisition quarantine](2026-12-11_v33_augment-acquisitions.md) and 3933af423, a training
export also needs the source library of every selected acquisition and signed quarantine of the
fit population. Reuse the signed vanilla training inputs read-only. Derive a coverage plan from
that immutable plan plus the fixed scan policy. Independently replay the packer's active row
ordinals and reject missing or displaced spectra, including same-precursor swaps. Require the
same exclusion and reach audit as vanilla. Predict exact ordinal recovery on the 6,810 fold-1
inputs and no model training, library or holdout access for this check. Read only test.parquet
and the original plan for a CPU-only packer roundtrip, estimate ~6–12 CPU-s and 1.3 GiB RSS,
floor ~5 CPU-s and .9 GiB from 36262. Synthetic end-to-end tests use tiny fixtures, no neural
training, 8–20 CPU-s and ~1.4 GiB RSS, floor ~4 CPU-s and .7 GiB. Both jobs with two CPUs,
3G cap and zero GPU-s.

### 2026-12-11 · Coverage source positions

CPU job 36277 read only the bound vanilla plan and 15,322 recorded observations. All 14,980
packed scan records byte-matched the reconstruction by source ordinal, including bins, energies,
intensities and adduct metadata. Of 264 capped owners, 256 change the selected set or order and
215 use a previously omitted recording. The packed data include 239 slots from beyond the first
four. 7.58 CPU-s, 1.11 GiB RSS, .69 GiB anonymous, 0 GPU-s. 36283 passed 44 synthetic tests
(.56 GiB anonymous), including the real training reader and source lookup on fixtures.

Pin the selected ordinals independently of the selector implementation. Compute the SHA-256 of
compact ordered JSON pairs of opaque ID and selected zero-based positions from the signed input.
Require byte verification and the same digest from the emitted ledger. This detects silent code
drift and swapped same-precursor measurements. One uncapped strongest-128 scan pass without
a model, 2 CPUs, 3G, 0 GPU-s, ~4 CPU-s and .9 GiB RSS minimum, expected ~7 CPU-s and 1.2 GiB.
Synthetic tests afterwards at the preceding bounds.

### 2026-12-11 · Signed fold-1 training route

f62feb42d on ed9251da9. CPU 36292 measured SHA-256
3bc70251b8c1e099d802a44905f541cb97268656bd060e9508b1436920feba18 for the 6,810 ordered
(opaque ID, selected positions) pairs, 4.90 CPU-s, 1.09 GiB RSS, .66 GiB anonymous.
The [training helper](../../scripts/v33/coverage_training.py) requires this digest when
reconstructing the export and checking its acquisition ledger. CPU 36295 passed all 64
focused synthetic tests (.57 GiB peak anonymous), including raw selected inputs through
shared-cache stage-6 assembly, library assignment, blocked-owner removal, a retrieval
miss, a ranking miss, a positive and the trainer audit. Same-precursor CE swaps, changed
library source, modified quarantine and altered source positions fail closed. Ruff passed.

Set --scan-selection coverage-v1 only on scripts.v33.training_slates prepare with a fresh
--root separate from the vanilla root. Later verify, export and pack use that same --root
and its signed choice. Inputs remain in the original root, including the original Forward
seed and numeric masks. No model fit or full training export was run. The 215 owners
using formerly omitted scans are counted before owner quarantine and retrieval misses.
Score impact and exposure of the measured scan gains in final training remain open.

Failure locus: comparison. The signed training path permits a matched ablation, pending
an actual paired training and raw scoring result.
