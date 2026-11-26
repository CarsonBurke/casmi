---
date: 2026-11-26
line: path-ion-fit
arm: guarded-slate
status: completed
result: Fresh 3000-step PathIon passes NP500 permutation .0930 and H1 chloride 5/9; W1 clean pairs .5746 vs Fwd .7022 and disjoint fusion .5768 vs .5852 fail promotion.
topics: forward-model, architecture, eval-protocol, shortcut-leakage, training-recipe
code: scripts/path_ion_fit/train.py
scratch: data/tmp/path_ion_fit_20261126
---

## 2026-11-26 · Guarded PathIon fit

The equal-occupancy read separates emitted mass allocated to
observed ions from normalized intensity shape. The frozen W1
Fwd-v2 correction needs measured peak weights and per-peak
density relative to its slate. Train a compact forward model
whose route response depends on acquisition and charge
transition before aggregation, with a separate scan-only
null. Train the relative-density correction jointly using
only guarded, crossed same-formula slates. Positive-spectrum
likelihood and donor-centred classification are separate
objectives. Use no initial checkpoint or frozen learned
reader. Compare the same fit's plain emission and its
slate-relative score to distinguish their contributions.

Bind the complete W1, NP500 and H1 truth keys independently
of nomination. Reuse the signed V4 owner/series/drawing
and acquisition-copy embargo. Require zero blocked exact
truth keys in both positive and negative roles, zero
disallowed physical acquisition rows and compatible pack
identities. Validate the archived V4 joint-step ancestry
from its guard and actual plan. Do not load the predecessor
checkpoint referenced by the data recipe. If the signed
archive cannot clear the stricter union, identify the
affected draws before staging a narrower plan.

**Prediction and gates.** The learned relative-density
readout will particularly help cut-rich equal-occupancy
cases. Conditional intensity shape alone cannot recover
all of the H1 likelihood margin. The frozen score must
strongly beat E2E-v9 native Omni on the predeclared H1
heavy, sodium and chloride pairs and win at least 45%
of the chloride pairs. Match or exceed .7022 standalone
pair wins on the exact 1,548 exposure-cleared W1 pairs.
Require positive full-slate held-family fusion lift over
the signed W1 disjoint_1713 incumbent and read the .6107
absolute reference hurdle separately if its exact score
tape cannot be identified. Compare NP500 K128 standalone
and a fixed .5 times within-bag PathIon z-score added to
frozen E2E-v9 z-score. Table-permuted NP500 uses its
independently frozen DB K64 nomination, criterion
MRR@25 <= .10. Pair results and issued MRR have
different denominators. Lock the endpoint, coefficients
and evaluation scopes before scoring.

**Guard and staging forecast.** One scan of the signed
owner, truth, negative-role and copy ledgers with their
record digests. Derive no graphs. Estimate .035 CPU-h,
minimum .010 CPU-h, peak 1.4 GiB anon, minimum .5 GiB.
Use 3 GiB cap, two slots and zero VRAM. Stage only the
actual held candidate/scan projections and physical
geometry on CPU. Stream in fixed packs, estimate .10
CPU-h, minimum .04, peak 2.4 GiB anon, minimum .8
GiB. Use four slots, 4 GiB cap and zero VRAM.

**Model and GPU forecast.** Use the existing atom/graph
and sparse route pooling trunk at width 64, two layers.
Factor the path × condition × transition head with a
width-32 route response to avoid a path × transition ×
width allocation. Preserve the native legal ion table
and measurement window. Fixed endpoint 3,000 updates
over the existing comparative archive, with no held
metric used for selection. The leading cost is atom
pooling, 2.47M worst-case path/scan pairs and 42 charged
transition columns per shape. At 120–230 ms per step
the useful compute forecast is 360–690 GPU-s with an
analytic floor of roughly 260 GPU-s for the forward
and backward pair reductions and graph trunk. Time the
first representative shape windows as part of the actual
fit and exclude cold compile when estimating throughput.
Forecast 3.2 GiB peak host anonymous and 10–15 GiB
device including saved adjoints and resident shapes,
versus minimum 1.1 and 7.5 GiB. Initial cap 5 GiB
host, exploratory reservation 17 GiB device, four slots
and 18 min maximum. Held evaluation reads exactly
the full guarded K128 packs and independently nominated
K64 permutation rows. Forecast 75–210 useful GPU-s,
minimum 45, 2.5 GiB host and 4.2 GiB peak device,
before measuring the actual staged panel dimensions.
Use priority 2 and no exclusive lease.

[Equal-support assay](2026-11-26_frag-physics_equal-support.md) ·
[Frozen W1 correction](2026-11-26_frag-physics_w1-readout-ablation.md) ·
[Prior intensity and R control](2026-11-25_omni-np_v5-readout-intensity.md) ·
[Strict validation](../validation.md)

### 2026-11-26 · Guard, prepacking and native adjoint qualification

CPU 26842 cleared all 5,176 archived crossed-slate batches.
The independent audit rekeys the full 3,406 W1, NP500 and
H1 truths and checks 240,400 positive keys, 911,882 negative
keys and 540,208 unique physical acquisitions. The stored
guards veto 77,019 exact and structural/series keys and
477,600 copy scans. No guarded batch needs a row replacement.
Peak anonymous memory was 1.19 GiB. The model will start
from fresh weights. CPU 26847 stages exact evaluation
inputs, including W1's 351,632 scorable slots over all
2,750 bags. Replicate transfer staging only for the rare
large candidate/scan tiles that need geometry-preserving
subdivision, without changing any candidate, scan or peak.

Expose gate-free peak log-density directly from the fused
native kernel. Compare both its standalone and joint
likelihood vector-Jacobian products to the unfused
reference, including unsupported peaks and dummy rows.
Predict matched finite masks and agreement within 3e-4
absolute, 4e-4 relative. Use an actual CUDA unit test,
no training in the qualification. Forecast 3–12 useful
GPU-s, minimum below 1 s before Triton compilation,
.7–1.3 GiB device, .7–1.6 GiB host, two slots and an
80 s lease cap. The full fit charges only the fixed
endpoint if this kernel check passes.

W1 fusion uses the matched frozen full_2q replay and its
recorded family folds. One nonnegative residual coefficient
is fit on training folds only. The hard .6107 reference
remains an absolute bar even if the signed same-slate
control differs. NP500 and H1 receive no outer-fit
coefficients. The chloride criterion requires at least
5 of the 9 fixed pairs to win.

[Fit guard](../../data/tmp/path_ion_fit_20261126/fit-guard.json)

GPU 26851 passed all six selected native-kernel tests,
including signal-only and joint peak-density adjoints.
Eight wall seconds, 1.2 GiB anon and .6 GiB device.
The fit reuses the fused matching pass to read the
gate-free peak density and its exact partition adjoint.
Training uses fixed 35% acquisition-level CE masking,
candidate-direction and query-direction donor centring,
and a zero-start slate correction.

### 2026-11-26 · Fixed endpoint and held input seals

GPU 26852 uses frozen source 929887103002 with all 3,000
updates and the guard-bound V4 train tape. The exact A/B
for this falsifier is standalone native likelihood and
the same checkpoint with its learned slate correction.
Stages 26847/26848 retain 1,750,180 candidate/scan
instances across W1, H1, NP500 K128 and both independent
K64 arms. The H1 and NP500 restage splits oversize
physical tiles, verified against every original identity
and native edge count. Caps are 449,984 path pairs and
19.49 MiB uncompressed host buffers. Total staged reads
are roughly 2.16 GiB compressed. CPU peak was 1.1 GiB.

Score with resident device density arrays and reuse the
compact input graph separately for each bucket. Compute
peak-relative context across the full formula-slate
candidate set after all native tiles are emitted, using
external physical scan/peak offsets which do not depend
on tile membership. Keep both standalone likelihood and
correction. No truth labels enter the scorer. Forecast
95–260 GPU-s, analytic floor 60, 2.8 GiB host and 4.4
GiB device. Reserve 4G host and 6 GiB device under a
nine-minute cap. This includes both independently
nominated K64 arms used in the fixed permutation protocol.

The held scorer's CPU index audit reconstructs each scan
and same-formula slate peak group from the five sealed
instance maps. The expected counts are one physical peak
row per candidate/scan/ordinal and zero duplicates or
formula-crossing groups. Forecast .006 CPU-h, floor
.002, .9 GiB anon, minimum .35, two slots, 2.5 GiB cap.

CPU 26855 reconstructed all five complete score groups
without duplicate candidate/scan terms. W1 expands to
65,397,376 candidate-peak densities and 2,090,086
distinct formula/scan/peak context cells. Stage the
individual panel outputs atomically so a retry can reuse
a fully sealed completed panel. Replace queued 26853
before it starts. No scorer or admission changes.

### 2026-11-26 · Profile and fixed fit result

GPU 26852 fitted all 3,000 updates from fresh weights
with zero reported nonfinite/geometry events. Warm step
median was 17.21 ms, p90 18.75 ms. Fit elapsed was
121.47 s and wrapper wall was 128 s. The cold first
window was 70.14 s. The final reported training NLL
was 1.164 nats versus 3.138 in the first window.
PyTorch reserved 2.79 GiB, process peak device was
3.5 GiB and anonymous host peak was 3.2 GiB.
Whole-lease GPU busy was 46% including cold compilation.
The actual path is materially smaller than the forecast.
Use a 4.5–5 GiB device reservation for this recipe in
a repeat. The EMA is fixed at step 3,000 and bound
to the guard and checkpoint SHA. No eval result was
read for checkpoint selection.

[Fit result](../../runs/forward/path-ion-fit-guarded-v1/result.json) ·
[Step profile](../../runs/forward/path-ion-fit-guarded-v1/steps.jsonl)

CPU result aggregation will verify the five evaluation
manifest digests against the prediction receipt, replay
the historical comparison and score the matched ranks
and fixed endpoints. Forecast .012 CPU-h, minimum
.004 CPU-h for the sealed joins and grouped bootstrap,
1.4 GiB anonymous peak, minimum .6, two slots, 2.5 GiB
cap and zero VRAM.

### 2026-11-26 · Bounded held replay

GPU 26860 sealed H1 and all three NP500 reads, then the
W1 replay's process loader reached 1.63 GB shared-memory
transport at 2.45 GB anonymous. The 4G scope reported
67% full memory pressure after batch 4,096 of 5,737.
Cancelled before capwatch. Retain the four complete
SHA-bound panels. Replace W1's loader with native Zstd
decompression in a bounded two-thread prefetch using
pinned local buffers. The only change is host delivery,
with the same checkpoint, signed bytes, score function,
peak grouping and frozen gates. Predict zero growing
shared-memory transport, .02 CPU-h (floor .01), at
most 3.0 GiB anon, 3.4 GiB VRAM and 20–75 useful GPU-s
for W1. Keep 4G host, 4.5 GiB device, four slots and a
four-minute cap. Rebind completed lanes when publishing
the complete unified score tape.

### 2026-11-26 · Held verdict

The bounded replay in GPU 26884 reused the four verified
panels and sealed all 351,632 W1 rows in 38.23 s. Peak
anonymous was 1.8 GiB, total W1 wrapper 44 s, 3.6 GiB
device and 64% GPU busy. No shared-memory pressure or
native overflow remained. CPU 26890 bound every staged
manifest and the score digest, then generated paired
family intervals in 5.46 CPU-s at 1.38 GiB anon.

| Fixed pairs | n | PathIon LL | PathIon with slate correction | Omni native LL | E2E v9 | Archived Fwd LL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1, cleared archived Fwd exposure | 1,548 | .5720 | .5746 | .5717 | .6912 | .7022 |
| W1, cleared equal-occupancy rescues | 95 | .5895 | .5579 | .3947 | .3579 | .6947 |
| H1 heavy or Na/Cl | 58 | .4483 | .4138 | .2241 | .2414 | .5517 |
| H1 ≥550 Da | 40 | .3500 | .3250 | .2250 | .2250 | .5750 |
| H1 Na | 17 | .7059 | .5294 | .2941 | .2353 | .5882 |
| H1 Cl | 9 | .4444 | .5556 | .0000 | .2222 | .4444 |
| NP500 | 475 | .6179 | .6453 | .5768 | .5832 | .8063 (exposed) |

The H1 union improves by +.1724 [.0357, .3036] over
E2E v9 on fixed pairs. Chloride clears the 45% pair
threshold at 5/9, one additional win from the readout.
The readout costs three sodium wins. The heavy pair
gain of +.100 [−.075, .262] against v9 is uncertain.
The PathIon and Omni arms use native monoisotopic and
isotope windows respectively. Their comparison changes
both learned allocation and matching geometry.
On W1 equal-occupancy rescues, the fresh LL exceeds
Omni's LL by .195 but stays below the archived forward
reader. The correction contributes +.0026
[−.0125, .0171] on all 1,548 clean W1 pairs. The
combined W1 pair gap to archived forward LL is −.1276
[−.1585, −.0999], missing the gate. On the 1,547 exact
archived-head intersections the archive wins .7343.

| Full slate MRR@25 | n | PathIon | Matched comparator | Fixed fusion |
| --- | ---: | ---: | ---: | ---: |
| W1 guarded disjoint | 1,713 | .1815 | .5852 full_2q | .5768 held-family |
| W1 guarded | 2,736 | .1601 | .6296 full_2q | .6168 held-family |
| H1 K128 | 154 | .1087 | .2123 E2E v9 | .2045 |
| H1 heavy K128 | 49 | .0264 | .1465 E2E v9 | .1330 |
| H1 Na K128 | 21 | .1004 | .0963 E2E v9 | .1054 |
| H1 Cl K128 | 10 | .1254 | .1200 E2E v9 | .0583 |
| NP500 K128 | 500 | .5333 | .6307 E2E v9 | .6378 |
| NP500 true K64 | 500 | .5387 | .6158 E2E v9 | — |
| NP500 table_perm K64 | 500 | .0930 | .0971 E2E v9 | — |

W1 held-family fusion loses −.0084 [−.0128, −.0042]
against the fixed .5852 strongest matched incumbent.
It remains below the requested .6107 reference hurdle.
NP500 fixed fusion reads +.0070 [−.0031, .0179],
with positive point estimate and uncertain gain. The
permutation gate passes at .0930, including the signed
tail policy. The NP500 pair result versus v9 is
independent of legacy Fwd-v2 training, whose .8063 is
shown only for context.

This recipe fails promotion. The H1 pair signal and
NP500 permutation control survive. H1 heavy issued MRR
falls .1201 outright and .0135 with the fixed fusion,
despite the gain on fixed pairs. The correction improves
NP500 pair wins by .0274 [.0021, .0533]. The effect on
W1 pairs is .0026 [−.0125, .0171]. This decision applies
to the compact, jointly trained factorized path law.

[Sealed held scores](../../data/tmp/path_ion_fit_20261126/held-scores/scores.json) ·
[Final gate report](../../data/tmp/path_ion_fit_20261126/report/report.json) ·
[Per-query ranks](../../data/tmp/path_ion_fit_20261126/report/query_rr.parquet) ·
[Fixed pair margins](../../data/tmp/path_ion_fit_20261126/report/pair_margins.parquet)

### 2026-11-26 · W1 baseline clarification

The lead identified .61066 as the legacy+2q MRR@25 on
the 1.37-million-row slate. The issued W1 gate for this
experiment uses the exact K128 disjoint_1713 roster.
Its archived baselines are .573091 for full and
.585196 for full_2q. Remove the legacy-slate threshold
from the gate report. Recompute the same paired statistics
from the sealed predictions and require the same ranks
and numerical results for the matched lanes. This is a
CPU-only replay with the same 2.5 GiB cap and two slots
as CPU 26890. Expected .002 CPU-h, minimum .001, and
1.4 GiB anonymous peak.

[Legacy full-slate comparison](2026-11-26_codex-c3-open_w1-c3-oof-placement.md)

CPU 26895 reproduced every matched metric, issued rank,
pair margin and applicable gate exactly. Fusion gives
.576794 MRR@25. Its paired change is +.003703
[−.004356, +.011355] against full and −.008403
[−.012830, −.004231] against full_2q. The K128 gate
misses against full_2q. H1 and NP500 reads reproduce
from the same sealed scores.

[Corrected gate report](../../data/tmp/path_ion_fit_20261126/report-k128-gate/report.json)
