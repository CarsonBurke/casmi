---
date: 2026-11-26
line: codex-tta-cal
arm: frozen-acquisition
status: planned
result: unknown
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
