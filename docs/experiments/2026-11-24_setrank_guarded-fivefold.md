---
date: 2026-11-24
line: setrank
arm: guarded-fivefold
status: completed
topics: neural-ranker, eval-protocol, metric-key, shortcut-leakage
result: "guarded SetRank MRR@25 .4094 W1 (+.0166 vs GBDT), .6433 np500 (-.0157 vs linear), .1745 zero-shot H1 (-.0021 vs shared blend), W1 class offsets .4601 issued with C3 -.0706, zero C3 regressions with prefix guard at .4089. Gate missed."
code: scripts/setrank/prep_cv.py, scripts/setrank/fit_cv.py
scratch: data/tmp/setrank_20261124/cv/
---

## 2026-11-24 · First guarded neural and omission experiments

Prior reads. The cache qualification record identifies separate
families of eligible and exposed reader exports. The fixed
current W1 control has 175,824 scored rows. The 128-slot archival
nomination reach of 2,107 is diagnostic because its proposal
channels inherit exposure. AnalogCtx's signed fit and evaluation
cache is available on all three panels (main ff5d99c1).

- **np500.** Use the frozen blind Kin2 top 64 and exact-key metric.
  Read guarded Omni/Kin2, exact finite 1B, three simdata variants
  and the signed AnalogCtx output. Missing analog or 1B slots
  abstain. The separately scoped S1-P and writer scores do not
  affect this fit unless qualified by additional source evidence.
- **W1.** Build a fresh 128-slot nomination of current
  Omni/Kin2 and guarded AnalogCtx. Use the existing physically
  bound W1 acquisition and family map. This is a narrower union
  than the archive and scores only the two admitted reader
  families. The SetRank core receives their spectral channels
  with structure and acquisition context.
- **External H1.** Fit a separate NP500 arm using only the
  AnalogCtx and simdata channels shared with H1, which also
  have an H1 exclusion. Nominate on those shared inputs. Veto
  whole NP500 families linked to H1 by registered group,
  formula, Murcko or Morgan ≥.70, and veto H1 keys as fit
  rivals. The H1 candidate pool is the fixed served pool.
  Its proposal history remains an external scope limitation.

Build five whole-family folds. Three train, a separate fold fits
posteriors, and the remaining fold measures calibration and MRR.
Compare a matched per-candidate row network and two structural
attention blocks at width 32, four heads, 16 epochs and batch 64.
Both use listwise CE including omitted truth and exactly the same
score columns, training population and compute controls.
Fit no reader, writer or legacy forward weights. Keep H1 outside
SetRank and calibrator training from start to finish.

**Prediction before prep.** NP500 has 400–495 closed groups after
scaffold and Morgan closure; its 64-slot reach stays .946.
W1 two-reader union reaches above .73 on its full original
denominator. H1 shared nomination reaches above .60. Prediction
for the paired 16-epoch attention lift is 0 to +.02 MRR on np500,
+0 to +.018 W1, and uncertain zero-shot. The small held cells and
strong row inputs can make the structural treatment neutral.
Temperature calibration should reduce outer NLL over raw logits.
An exact, independent reference/candidate class witness is
needed for a strict C1/C2/C3 decision claim on W1.

**CPU prep budget.** No GPU. The minimum includes one projection
of each eligible physical score file, shared fingerprints and
scaffolds per distinct drawing and two packed byte arrays per
list pair. Expect np500 and shared packs each under .04 CPU-h
and 1.4 GiB anon. W1 has up to 351,872 key slots and 45M packed
pairs. Expect .1–.3 CPU-h including shared cache misses and up to
3.1 GiB peak anon. Use cpujob, two CPUs and 4 GiB per small
pack, four CPUs and 6 GiB for W1. Bypass neither queue.

### 2026-11-24 · Prep correction before GPU fitting

Job 25046 confirmed 500 queries, 485 closed families and 473 truth
keys on the fixed np500 64-slot roster. The source review verified
all 13,234 series-v2 family vetoes, all 51 extra weights-v3 owners
and the v2/v3 held-reference and NP/Enveda processed-copy scans
against S1-P's signed prepared fit and checkpoint-selection
populations. Found zero intersections with fitted or selected
acquisitions. Add S1-P xe to the qualified NP500 pack. The source
score and manifest enter the receipt. The known writer fit copy
still blocks writer PMI on this panel. No F0 columns enter.

For W1 calibration only, use the per-query pooled exact-key
catalogue and reference flags as candidate class proxies. The
class tags stay outside the neural inputs. The prior alias audit
found two disagreement cases among reachable exact truths on the
earlier W1 slates. Report mismatches on this slate and report the
class-conditioned policy under that proxy scope. Do not interpret
it as an independent-reference or board-calibration result.

### 2026-11-24 · Neural fit registration

Jobs 25049 and 25048 prepared 500/2,750 queries, 24,787/351,632
slots and true-key reach 473/2,032. Every outer fold trains for
16 epochs at batch 64 and width 32, with matched row and set arms,
fused AdamW at .002, deterministic weight initialization and compiled
CUDA graphs. Fit-only means and scales exclude embargoed rival slots.
No outcome-based epoch or architecture selection. Save raw fit,
calibration, test and any external logit receipts without fitting
temperatures on the GPU.

Compute floor. Approximate dense BF16 forward/gradient work is
.22 TFLOP for the five NP500 set folds and 3.3 TFLOP for W1 set;
at 209 TFLOP/s, about 1 and 16 arithmetic GPU-s. Both also need
row controls, masked score reads, optimizer, transfers and cold
graph compilation. Estimated active device time 15–50 and 35–110
GPU-s. Watch the gap against measured utilization. The input packs
are 5.4 and 96 MiB, and pair buffers are batch-local. Allow 2.5/3.5
GiB VRAM and 5 GiB host caps, two CPUs, priority 2, and 7/9-minute
limits to cover cold compilation. If either lease misses the
utilization target, record the measured gap before any repeat.

CPU readout will fit temperature and omitted bias on each
calibration fold. W1 adds two class-intercept offsets relative to
the catalogue-only group, fitted by exact-key NLL on the same
held fold. Keep true classes for grouped evaluation and use the
per-query key-class proxy only in the class-aware allocation.
Measure NLL, top-label ECE, MRR, and C3 separately. Compare fixed
reader blends and a matched CPU linear/GBDT only when their
inputs and folds are qualified and identical.

### 2026-11-24 · Acquisition transfer guard and CPU readout

Jobs 25054 and 25055 finished the np500 and W1 neural fits in
35 s each, with 1.3 and 1.5 GiB VRAM peaks and 1.8 and 1.9 GiB
host anon. GPU busy was 10% and 9%. Cold graph compilation
dominated the first fold and warm training took under 2 aggregate
device-seconds per panel. The preregistered arithmetic units
were off by 1,000. At the quoted 209 TFLOP/s, .22 and 3.3 TFLOP
correspond to approximately .001 and .016 GPU-s.

Before the H1 fit, verify the actual retained NP500 acquisition
rows against all 154 H1 queries' rows using exact peak signatures
and the canonical same-polarity contained cosine in precursor
windows. Expect zero direct or processed copies, 1–10 CPU-s plus
Numba startup, and under 1.25 GiB anon including peak vectors
and compiler. Use two CPUs and a 2.5 GiB cap. An intersection
blocks transfer before training.

For the CPU readout, compare a fixed normalized blend and a
ridge-regularized linear listwise CE fitted on the same three
outer-fit folds as the neural heads. Keep original raw logit
ties for rank-preserving global calibration. Use log posterior
for class-conditioned and transfer ranks. Compute canonical
expected RR for ties, deterministic issuance, exact-key NLL
with omission and top-label ECE. The CPU minimum is projecting
the prepared panels and aggregating predictions once per fold.
Forecast under .03 CPU-h and 1.2 GiB anon per readout, with
two CPUs, a 3 GiB cap and a 2-minute limit.

### 2026-11-24 · H1 fit registration

The first acquisition read (25061) found zero exact or contained
copies among 3,533 NP500 and 1,997 H1 input scans. Bind both
pack digests and additionally check the canonical equal-count
mirror rule down to one peak. Independent cross-check found zero
matches. Cap the guard at 2.5 GiB and two CPUs as above.

Transfer uses five NP500 fits with 491 queries after nine linked
queries were removed and calibrations on NP500 only. Use the
same row/set optimization and parameter widths as above. Capture
training CUDA graphs directly without Inductor, whose cold steps
dominated the previous identically shaped jobs. The matched
transfer arms share this numerical path. Arithmetic floor is
about 1 ms at advertised BF16 throughput. The previous 64-slot
NP500 lease peaked at 1.3 GiB VRAM and 1.8 GiB host anon. Budget
up to 1.6 GiB VRAM, declare 2 GiB and 3 GiB host, two CPUs and
priority 2. Allow 60 seconds for CUDA context, loading and capture.
Forecast less than 15 seconds of the lease, including about one
device-second after context initialization and before shutdown.
Read H1 on all 154 held queries with no H1 calibration or fit.
Aim to beat the frozen shared-channel blend and the matched row
arm. The older .2351 and .4693 H1 values use other reader sets,
so use those as contextual baselines. Budget the final CPU
readout at under .03 CPU-h/1.2 GiB anon, two CPUs and a 3 GiB cap.

### 2026-11-24 · Matched tree control and C3-preserving policy registration

The initial W1 read finds class offsets improve issued MRR from
.4094 to .4602 but lower the C3 cell from .2717 to .2010. Test a
single constrained decision policy. For each query and every
prefix through rank 25, require at least as many C3 proxies as the
spectral SetRank decision issues. Class offsets preserve the
within-C3 spectral ordering. That makes any exact C3-proxy truth
already issued by the baseline at least as early under the new
policy. The constraint uses only candidate scores and proxy tags.
Check zero observed issued C3 regressions and expect some overall
gain over .4094 from reallocating among C1 and C2. Both posterior
calibrations and labels remain frozen. Compare on the same W1
families with a paired family-bootstrap interval.

Add a fixed 96-round LightGBM LambdaRank control on the same
fit masks and bags. Use `casmi.rank.PARAMS` with a cap of 15
leaves, raw reader levels, within-slate standardized levels, the
same spectrum regime, and an explicit omission row. Use the same
held calibration fold and class-offset options. No ranker tunes
against a calibration or test fold. Expect the strongest tree
control to be within .03 of the corresponding linear arm.
Analytic work is 96 tree passes of at most ~211k fit rows per
outer W1 fold. Forecast under .06 CPU-h/1.4 GiB anon for W1
and under .02 CPU-h/0.8 GiB for each 64-slot pack. Use cpujob
with two CPUs, 2.5 GiB and a 3-minute cap per panel.

### 2026-11-24 · W1 non-member and board-weighted read registration

Compute portfolio and spectral MRR on the original `np·non`
and `pub·non` queries, plus the frozen board-weighted summary.
Reuse the archived audit's weighting and evaluation metadata,
which stay outside all fit and calibration operations. The
all-query reads and fitted policies stay fixed. Expect the
unconstrained C3 loss to appear more clearly in these slices.
CPU forecast and cap are the same as the matched W1 read.

### 2026-11-24 · Results

All values below use exact metric keys, keep omitted queries in the
denominator and integrate tied ranks. The matched neural row model sees
the same spectra, scores, masks and training schedule without attention.

| Panel | Queries | Truth reach | Fixed | Linear | GBDT | Row | SetRank |
|---|---:|---:|---:|---:|---:|---:|---:|
| np500, Kin2/64 | 500 | 473/500 | .6282 | .6590 | .6560 | .6503 | .6433 |
| W1, guarded union/128 | 2,750 | 2,032/2,750 | .3907 | .3927 | .3929 | .4040 | .4094 |
| np500, H1-shared union/64 | 491 | 462/491 | .5736 | .5865 | .5638 | .5784 | .5841 |
| H1, zero-shot shared union/64 | 154 | 96/154 | .1766 | .1756 | .1601 | .1722 | .1745 |

W1 attention adds .0054 vs row, family-bootstrap 95% CI
[.0014,.0092], and .0166 vs the best provenance-free matched
conventional arm, GBDT [.0108,.0222]. The np500 linear lead is .0157
[.0029,.0290]. H1 SetRank minus the matched fixed blend is -.0021
[-.0169,.0173]. The shared H1 ranker also misses the original .2245
five-reader sum. That sum and the .2351/.4693 blend/oracle use more
channels. H1 SetRank NLL is 3.866 (fixed 3.514), with predicted issued
MRR .2342 against .1745 observed. Transfer calibration is weak.

NP500 SetRank temperature and omission recalibration lower NLL from
1.5123 to 1.5032 and ECE from .0551 to .0467. The calibrated GBDT
achieves NLL 1.4564 and ECE .0522. W1 global SetRank calibration raises
NLL from 2.2137 to 2.2818 and ECE from .0254 to .0588. This read does
not establish a consistent benefit from global calibration.

| W1 issued policy | All | Boardw | np·non (97) | pub·non (603) | C3 (1,146) |
|---|---:|---:|---:|---:|---:|
| GBDT spectral | .3927 | .3295 | .3571 | .2919 | .2545 |
| SetRank spectral | .4094 | .3418 | .3702 | .3168 | .2717 |
| GBDT class offsets | .4385 | .4731 | .1989 | .1924 | .1673 |
| SetRank class offsets | .4602 | .4836 | .2405 | .2271 | .2010 |
| SetRank class offsets, C3-preserving issuance | .4090 | .3454 | .3702 | .3166 | .2717 |

Two of 2,032 reached truths disagree with the proxy class, both C2
tagged C3. Class offsets lower SetRank NLL to 2.0613 and ECE to .0470
relative to global calibration. Their overall gain comes with .0706
lower C3 issued MRR and .1297/.0897 losses on np·non/pub·non.
The prefix-constrained expected-MRR policy has zero observed exact
C3 regressions. Its all-query effect is -.00045 [−.00198,.00101].
The class posterior is identical for these two portfolios. The four
aggregate board probes alone do not identify class probabilities.

NP500 uses certified S1-P and finite 1B with Kin2,
simdata and AnalogCtx. W1 uses current Kin2 spectral channels and
AnalogCtx. The guarded two-reader slate has 186 additional omissions
relative to the 2,218 present anywhere on the W1 roster, and 718
omissions on the evaluation denominator. The shared NP500 → H1 fit
uses AnalogCtx and simdata only. It embargoes all H1 keys as fit
rivals and removes nine linked NP500 queries. Ancestral Kin2 ranking
negatives include H1 truth keys. H1's upstream proposal is the served
pool. The 25064 guard bound the packs and found zero equal-count,
exact or contained-cosine copies, with 12,098 contained-cosine
precursor-window comparisons. F0, writer lossless/analog and the
prior-exposed W1 writer `q` were excluded. Clean-z remains an archived
oracle only until candidate-level guarded scores are available.

The learned structural bias reads Tanimoto, Murcko and formula matches
in this experiment. The edit-distance flags are unset because the packs
contain no pair edit witness. Spectrum inputs are scan count, median
precursor mass and median peak entropy. Candidate embeddings and
per-peak residuals are absent from these packs.

The .02 improvement and probability gates fail. On these slates,
even perfect ranking stops at .9460 np500, .7389 W1 and .6234 H1.
Higher recall and new independent evidence are necessary for a rank-one
ceiling closer to 1.0. The lead's union/128 IsoFormer stage-2 slate,
certified out-of-fold reader caches and a broader held reader supply
are the next dependencies for evaluating that gain. This replicate
has zero claim on the 20k–100k training-scale target. The archive's
lossless fusion and served `+2q` remain exposure-scoped comparators.

CPU prep 25049/25048/25050 used approximately
8/70/29 CPU-s and peaked at .93/3.42/1.75 GiB host anon respectively.
Neural jobs 25054/25055 used frozen snapshot `c6c7f2ca80b8` and
25066 used `0ddae403c215`. Transfer capture without Inductor finished
in 9 s with 1.0 GiB VRAM, 1.3 GiB host anon and 7% measured GPU busy.
All three GPU jobs fell short of the 75–80% utilization target.
CPU controls 25076/25086/25075 used 4/13/4 wall-s and peaked below
.28 GiB anon. Final evidence is in `cv/{np500,w1,np500_shared}-read.json`,
with the prep receipts and exact transfer guard in the same scratch root.

### 2026-11-24 · Calibration rival embargo correction registered

Red-team review found one outer-2 held W1 truth as a rival in an
outer-2 calibration slate. The neural, linear and tree training masks
already exclude such keys from fit. Drop the single affected calibration
query from every arm in that fold, so neither the rival's original
attention activations nor its logit can affect calibration. Apply the
same condition on outer truths and any external truths across all
readout entry points. NP500 and the shared NP500/H1 packs had zero such
rows. Test the guard on a held-key fixture. Recompute W1 CPU read only
with the same data, policies and CPU budget. The W1 posterior values and
issued ranks above precede this correction.

Job 25098 excluded query 1327 from outer-2 calibration because its
slot 115 contained query 1212's outer-held key. Final calibration
counts for outer folds 0–4 are 955, 280, 953, 282 and 279.
All provenance-free MRR and matched-control deltas stayed fixed.
The class decision now issues .4601 overall and .4834 boardw.
The C3-preserving decision issues .4089 overall and .3453 boardw,
with zero C3 regressions, at -.00048 [−.00199,.00099] vs the spectral
decision. C3 and non-member slice numbers stay fixed at four decimals.
Final class NLL/ECE are 2.0613/.0470. `cv/w1-read.json` now contains
the corrected outputs and per-fold embargo counts.
