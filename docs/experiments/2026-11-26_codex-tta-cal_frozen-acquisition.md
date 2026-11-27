---
date: 2026-11-26
line: codex-tta-cal
arm: frozen-acquisition
status: completed
result: Inferred CE missed the frozen Forward-v3.1 gate on H1 (.19562 vs .20295) and W1 disjoint (.28010 vs .28339). Adding observation calibration reached .18865 and .28117. Both arms passed NP500 permutation and E180 safety.
topics: forward-model, formula-adduct, eval-protocol, shortcut-leakage, np-chemistry
code: scripts/tta_cal/stage.py
scratch: data/tmp/codex_tta_cal_20261126
---

## 2026-11-26 · Frozen acquisition-physics falsifier

[Direction 4](../../data/tmp/neon/DIRECTIONS.md) and
[Idea 5](../ideas.md) propose adapting to an unlabelled
batch. [Omni domain substitution](2026-11-22_omni-scale_qtof-gain-split-acquisition-rows-not-mass-sigma.md)
moved reader scores through acquisition and readout rows,
with a detrimental isolated sigma swap there.
[Omni far-scaffold diagnosis](2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from.md)
found the qtof configuration raised R while likelihood
fell. [IsoFormer E2E v3](2026-11-25_gemini_isoformer-e2e-v3.md)
already used learned spectrum energy features jointly.
The proposed test isolates adaptation on a frozen
generative scorer, with one unmodified acquisition view
and no model retraining or structure labels.

Bind the copy-closed native monoisotopic Forward-v3.1
step 7308 checkpoint, physical tiles, peak sidecars and
historical candidates. The reference is a deterministic
stride-32 sample after sorting the 1,601,698 signed
positive physical acquisition ordinals, with no sampling
by chemistry or performance. Use only raw m/z,
intensities, observed precursor/adduct/polarity/domain and
recorded CE metadata. The calibration object has no
molecular IDs, candidates, keys, or downstream scores.
Allocate equal weight to one copy of each physical scan.
NP500 right and swap share one map fitted to the union
of their unique physical acquisitions. H1 and W1 use
their own observation populations. W1 calibration sees
all signed query acquisitions, without knowing the
disjoint or E180 labels used for evaluation.

Use neutral-loss depth and visible precursor survival
as relative activation measurements. Missing precursor
is censored. Anchored effective-energy inference uses
recorded acquisition metadata only on the independent
copy-closed reference. Quantize on the fixed in-range
grid 15/25/35/45/55 in the scorer's recorded-energy
coordinate and shrink ambiguous observations toward a
reference baseline. Read the native missing energy, a
constant-grid prior control on the identical admitted
missing mask, and a scan-dependent point estimate on
that mask. Preserve all recorded CE vectors exactly.
Treat inferred CE as a model coordinate, not verified eV.
Known single-energy scans diagnose the cost of masking
their metadata without entering any ranking comparison.

The observation arm uses the same inferred energy
plus bounded batch shifts in mass precision, noise
logit and objective intensity exponent. Differential
isotope spacing, low-contrast occupancy and intensity
dynamic range are scan-only proxies. Absolute ppm
offset stays at identity without an independent mass
reference. A proxy is not necessarily identifiable as
instrument calibration or actual noise fraction. Leave
unsupported terms at identity. Native peak positions,
graph-item limit, candidate roster, checkpoint and
output aggregation stay fixed. If edges fail range
support or the native score replay differs from the
sealed reference beyond numerical parity, diagnose and
repair before reading differences.

Evaluate exact tie-aware canonical MRR@25 on H1 K128
n154, NP500 historical right and independent swap n500
each, W1 disjoint n1713, and separately disjoint W1
E180 n810. Report family-bootstrap intervals and
within-query right–swap median Spearman on finite
common canonical keys with varying scores. Require
H1 improvement, W1 disjoint nonnegative delta,
E180 delta at least −.002, NP500 swap MRR <= .100
and median rho <= .25. Compare the energy arm to the
constant prior on the same missing scans. Any isolated
benefit under a failed overall gate remains a diagnostic.

Predict H1 weak improvement if effective energy beyond
the learned missing row matters, with a meaningful
possibility that a single grid prior does as well as
spectrum inference. NP500 and W1 coverage of observed
energy should make the energy-only change sparse.
Predict bounded observation calibration is less
reliable when no isotope or independent mass anchor
is available. No labels or rank comparisons choose
per-scan parameters.

CPU staging uses one streaming pass over 50,054 guarded
reference scans and the four observation rosters.
Analytic floor 9 CPU-s, forecast 15–140 CPU-s, 1.1–2.2
GiB anon (floor .7), 6 GiB inclusive, two cores and
360 wall-s. Focused fixtures 5–25 CPU-s with .5 GiB
anon, up to 1.5 GiB inclusive, one core and 120 wall-s.

The native archived leases measured H1 26.9 s, NP500
right/swap 20.7/20.0 s and W1 72.6 s. Original
peak device 3.23 GiB and anon 3.03 GiB. The analytical
work is one native tile sweep, a constant and an inferred
CE emission for only needed conditions, and a reuse of
the latter for observation likelihood. Budget a
separate H1 falsifier lease at 5 GiB host, 6.5 GiB
device, four CPU slots, 330 wall-s. Analytic minimum
of 34 GPU-s and forecast 45–180 GPU-s including
initial graph compile. Use H1 to refine the launch
for NP500 and W1 before submitting those panels.
No fit or seed repeats. CPU held read 8–45 CPU-s
with a five-CPU-second floor, 5 GiB inclusive,
two cores and 200 wall-s.

### 2026-11-26 · Fixed implementation before staging

Use the implemented effective-energy grid
10/20/30/40/55/70 and a posterior mean, with the clipped
reference metadata median as the constant control on
exactly the same missing-mask coordinates. Fit four small
Huber coefficients from precursor mass, weighted depth
and observed survival against the independent reference
acquisition metadata. The depth and survival coefficients
are constrained to the physical signs. This is an
instrument-pooled fit in the scorer's input coordinate,
including values from different instrument CE conventions.
It is not a fit of model weights or target structures.
Apply four reference-relative observation adjustments
(two sigmas, a background gate shift and a weight
exponent) and keep the fifth, absolute offset, at zero.
Do not change reported CE, expand matching support,
or tune any threshold from ranks.

### 2026-11-26 · Scan-only calibration census

CPU 27322 sealed overrides in 22 job wall-s, 9.19
CPU-s, .65 GiB scoped anon and 4.44 GiB inclusive.
It read 50,054 copy-closed reference acquisitions, of
which 31,321 supply one recorded energy and usable
product observations. The constant control is 40 on
the scorer's coordinate. The fitted precursor-survival
coefficient reaches zero under the required sign.
Only 629 H1 scans have a visible precursor. H1 estimates
are therefore chiefly a neutral-loss depth coordinate.
A direct check of reported H1 energies is unavailable.

| Physical target | Distinct calibration scans | Recorded CE | Missing CE filled | Inferred CE p10/p50/p90 |
|---|---:|---:|---:|---:|
| H1 | 1,997 | 0 | 1,997 | 27.61/40.79/54.78 |
| NP500 right/swap union | 3,569 | 2,119 | 1,426 | 27.30/36.92/48.18 |
| W1 full | 6,759 | 5,021 | 1,710 | 25.70/36.03/47.53 |

Independently recorded single-CE masking improves MAE
relative to 40 on NP500 by 2.64 (17.47 to 14.84, n1,758)
and on W1 by 1.52 (13.68 to 12.16, n3,451). This is a
calibration-coordinate check, not a ranking or physical
collision-energy result. Both NP500 lanes bind exactly
the same map on their shared physical scans. W1's replay
covers 6,758 of the 6,759 calibration scans. The adaptive
noise and width terms hit conservative bounds on H1 and
some terms on NP500. W1 receives smaller changes. The
actual per-scope values and observation support are
sealed with the patches.

The first CPU staging run imported the registered posterior-
mean calibrator, but a concurrent working-tree edit changed
its source digest before publication. The numerical policy
has been restored. Rerun the same scan-only recipe without
source mutation into `sealed-patches/`, keep the earlier
numeric census only as a diagnostic, and require the new
manifest's exact calibrator digest before frozen scoring.
Same 6 GiB cap, two cores and 360 wall-s. The first measured
calibration stage required 9.19 CPU-s.

### 2026-11-26 · Exact H1 native parity and outer lease sizing

CPU 27328 resealed every numerical patch byte-for-byte
against the first run with the correct source digest.
It measured 7.30 CPU-s and .63 GiB scoped anon. GPU
27330 on snapshot `cc6ee880610c` completed all 1,181 H1
tiles and 255,562 candidate-scan instances in 69.0
scoring wall-s, 81.7 wrapper seconds, 2.42 GiB host anon
and 2.76 GiB measured VRAM. Full native parity covers
32,567,582 monoisotope edges with zero overflow and
max LL difference 4.95e-6 (mean 6.26e-8).
GPU busy was 34.6% including host launch and first
compilation. Both new CE forwards touch every H1 tile,
and the observation likelihood shares the inferred ion
logits. Reuse the frozen source and compiler cache.

For both NP500 lanes the native time was 40.7 s and
peak 3.22 GiB. With H1's measured memory multiplier,
expect device peak up to 4.4 GiB, host anon 2.7–3.4
GiB, useful minimum 45 GPU-s and 80–230 scoring wall-s.
Declare 4.5 GiB host, 5.25 GiB VRAM, four CPU slots
and 315 wall-s. For signed W1 full geometry's 5,737
tiles, skip the redundant CE paths on known-only tiles.
Native 72.6 s and peak 3.23 GiB. Expect host anon
2.8–3.6 GiB, VRAM 4.1–4.6 GiB, useful minimum 74
GPU-s and 140–335 scoring wall-s. Declare 4.5 GiB host,
5.5 GiB VRAM, four slots and 435 wall-s. Priority 2
for both leases. Use the full read cap of 6 GiB
inclusive because the matched W1 frame and page
cache previously reached 5.20 GiB in a related read.

### 2026-11-26 · H1 directional read

CPU 27333 reproduced archive MRR exactly on all 154 H1
queries. The signed slate has 126 supported truth keys.
Inference improves over constant 40 on the same 1,997
missing-energy scans, but neither improves on the
checkpoint's native missing-energy configuration.

| H1 K128 full-population MRR@25 | Score | Difference from native [95% family CI] |
|---|---:|---:|
| Native missing energy | .20295 | .00000 |
| Constant 40 | .15045 | −.05250 [−.09195, −.01518] |
| Scan-dependent inferred energy | .19562 | −.00733 [−.03727, +.02197] |
| Inferred energy plus observation patch | .18865 | −.01430 [−.04554, +.01430] |

Inferred minus constant is +.04517 [+.01858,+.07547].
The H1 gate already fails on point estimate. Complete
the independently registered NP500, W1 and E180 reads
to distinguish the safety behavior of the two settings.
[H1 directional read](../../data/tmp/codex_tta_cal_20261126/h1-read/report.json).

### 2026-11-26 · Additional E180 safety scope

Read all copy-guarded W1 E180 bags along with the
registered disjoint E180 safety gate. The full W1 GPU
tape already covers this cohort. Use the frozen W1
guard and exact candidate rows, and keep this scope
as a sensitivity with no threshold or selection change.
Expected additional <=5 CPU-s and <=.25 GiB anon,
within the same 6 GiB inclusive cap and 200 wall-s.

### 2026-11-26 · Final four-lane read

| MRR@25 unless specified | Queries | Native | Constant 40 | Inferred CE | Inferred CE + observation |
|---|---:|---:|---:|---:|---:|
| H1 K128 | 154 | .20295 | .15045 | .19562 | .18865 |
| NP500 right | 500 | .57976 | .57555 | .57959 | .57876 |
| NP500 table_perm | 500 | .09436 | .09397 | .09402 | .09292 |
| NP500 right–swap median Spearman | 415–416 | .20706 | .17649 | .16783 | .18035 |
| W1 disjoint | 1,713 | .28339 | .27639 | .28010 | .28117 |
| W1 disjoint E180 | 810 | .39444 | .39444 | .39444 | .39639 |
| W1 all copy-guarded E180 | 1,000 | .40679 | .40679 | .40679 | .40821 |

On W1 disjoint, the inferred and combined arms lost
.00329 [−.00788,+.00113] and .00222 [−.00690,+.00235].
Inferred CE left E180 unchanged. The observation patch
added .00195 [+.00009,+.00437] on disjoint E180 and
.00142 [−.00005,+.00325] on the full guarded E180 slice.
The NP500 right deltas were −.00017 [−.01389,+.01340]
and −.00100 [−.01474,+.01278]. These are paired 95%
family-bootstrap intervals. See the H1 directional
read above for its intervals and the contrast with
constant 40. Both treatment arms cleared the two
shortcut gates and E180 safety. Both missed H1 and W1
disjoint, so the tested calibration is closed.

The frozen checkpoint already learned a missing-CE
route. A scan-dependent posterior mean recovered
.04517 H1 MRR@25 over a constant fill, suggesting that
the spectral proxy carries useful conditional variation.
That mean is a single input to a nonlinear model.
Integrating the native likelihood over the grid or
calibrating absolute ppm against independent lock masses
remains untested. The H1 width and noise shifts hit
their bounds and reduced ranking with energy held
fixed across the two treatment arms. The individual
observation terms were varied jointly.

GPU 27331 replayed 1,860 NP500 right/swap tiles and
339,200 instances in 177.4 scoring wall-s, with
2.95 GiB host anon and 4.46 GiB sampled VRAM.
GPU 27332 replayed all 5,737 W1 tiles and 864,784
instances in 225.7 scoring wall-s, with 2.49 GiB
host anon and 4.73 GiB maximum reserved VRAM.
All three GPU leases together took 513 wrapper
seconds. NP500 and W1 busy sampled over the lease
were 27.8% and 47.4% under shared execution and
shape compilation. This measurement includes startup
and leaves throughput headroom for repeat scoring.
Native MRR was reproduced exactly in every lane.
The max absolute replay error was 5.49e-6 and no
native monoisotopic edge overflowed.

CPU 27336 produced the full read in 24 job wall-s,
10.05 CPU-s, 1.24 GiB peak anon and 2.53 GiB inclusive.
Calibration, replay and read fixture jobs 27327,
27325 and 27323 passed 12 tests in total.
[Calibration receipt](../../data/tmp/codex_tta_cal_20261126/sealed-patches/report.json).
[Replay receipt](../../data/tmp/codex_tta_cal_20261126/scores/scores.json).
[Final report](../../data/tmp/codex_tta_cal_20261126/read/report.json).
