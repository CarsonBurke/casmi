---
date: 2026-12-12
line: discovery
arm: fit-routes-two
status: running
result: unknown
topics: inverse, architecture, speed, formula-adduct
code: scripts/discovery/fit_routes_two*.py, scripts/discovery/fit_routes_table.py
scratch: data/tmp/discovery_fit_routes_two_20261212/
---

## 2026-12-12 · Signed two-boundary observations across candidate formulas on FIT

Search for observed-path-mass, 39283, 39338 and 19548573 found [39283/84](2026-12-12_discovery_observed-path-mass.md), [39338/39](2026-12-12_discovery_observed-yield.md), [39383](2026-12-12_discovery_fit-routes.md), [39395](2026-12-12_discovery_trajectory-ladder-raw.md). Preserving the initial formula mass reduces two-boundary reciprocal rank by .01835 on the 1,438, yet the model makes worse cross-formula errors on heavy historical queries. Train with the same cross-formula competition and carrier selection used at prediction. Here measure the incidence, parity, memory and throughput only. No protected rows, labels, grades, board, training or model selection.

Build on [39027](2026-12-12_discovery_ion-two-cut.md), [39125/36](2026-12-12_discovery_observed-two-channel.md) and the [authenticated staged loader](2026-12-12_discovery_path-load.md). Reuse FIT geometry for exact shared drawings. Read K1 and K2 together on unmatched native graphs, including MolStore suffixes when available and valid. A topology correction disables cached masks on the affected row. Cache event reuse requires the same FIT owner, physical drawing and observation tuples and zero heavy isotope count. Preserve the virtual order under the signed K1 channel, then sum capacities by owner and restore logits to the real menu before the loss. Bind the source and all external digests.

Predict 30–60% reassignments on 70,902×128 real offers and ≥90% nonempty witnesses. Forecast .50–.95 billion events including isotope splits, ≤12 GB persistent projection. Require exact native-vs-cached parity and carrier replay. Predict ≤25 GiB resident on GPU once duplicate coordinates are removed. Treat excess memory, reordering or conditional failures as implementation issues.

CPU-only fixtures before first profile. Two CPUs, 3 GiB cap and 43 s per fixture group (.004 CPU-h and .95 GiB RSS, .5 GiB anonymous vs .001 CPU-h and .4 GiB import and Numba minimum). Representative FIT-only signed profile via cpujob, 4 CPUs, 6 GiB cap, 67 s. Estimate .012 CPU-h, 3.5 GiB mapped RSS and 1.5 GiB anonymous vs .006 CPU-h and .8 GiB anonymous for authenticated sources, traversal and comparison. Forecast .07 CPU-h for physical reorder plus reassignment, 6 GiB host, vs .025 CPU-h mandatory upstream hashing, cross-structure matching and output per 39027 and 39125. Profile and update before major jobs.

### 2026-12-12 · Shared native graph and occurrence fixtures

39507 dispatch failed on writable test buffers in the cached Numba graph quotient. Standardize local readonly views to the portable signature. 39512 exact mixed cache and native agreement across 64 atoms, 4 s and .44 GiB anonymous. 39535 the crossed-address test used an identical owner and drawing on the no-isotope arm. Correct the test. 39541 seven passing tests, 6 s and .49 GiB anonymous covering sparse drawing merge, altered masks and wrong slot address refusal, reassignment of shifted product and loss. Next profile a fixed 640 uniformly spaced TRAIN FIT menus from 39027 with observed channel profiles. Suppress half of eligible reuse to test both paths. Compare blockwise against a complete portable assignment. Forecast ~6M events, 99% support and 40–50% reuse. Initial recorded profile budget applies.

### 2026-12-12 · Sparse controls 39547

Actual FIT profile 640 physical and 640 virtual (this supplied-composition slice has no heavy transfers), 79,904 nonpadding offers, 39,958 with reuse. All 6,460,058 events and 1,242,402 ring rows agreed with the complete direct catalogue. 79,730 supported. 4.89 s authentication, 1.93 s geometry test, 3.93 s direct oracle, 1.21 s first parallel and .241 s warm sparse episode including exact comparisons. 23.24 CPU-s, 2.65 GiB mapped RSS, 1.22 GiB anonymous. Extrapolated to raw FIT with changed carriers expect 27–50 s four-core matching. Shared setup plus inventory and hashes add ~25 s. Approval for full run after dependency verification. Forecast .061 CPU-h and 3.4 GiB anonymous vs .033 CPU-h and 1.7 GiB anonymous required by upstream authenticators, ordered geometry and sparse matcher. Mapped RSS may include 5–10 GiB file-backed arrays, bounded tiles and page-cache reclaim. Four CPUs, 8 GiB cap, 159 s with cold NVMe and JIT. Archive replay CPU-only 4 CPUs 6 GiB 59 s, .011 CPU-h and 1.9 GiB anonymous vs .005 CPU-h and 1.3 GiB mandatory reads. Prior fixture-group budget applies to signed stream, table and calibration tests.

### 2026-12-12 · Explicit calibration and physical owner restoration

39578 both streaming fixtures passed through projection, signed bytes, profile restoration, isotope labels and changed-payload refusal, 8 s and .55 GiB anonymous. 39633 the initial sign check accidentally included other isotope allocations. A 13C label and one extra hydrogen differ by 4.47 mDa, so they can fit the same measured product. Keep both explanations. 39640 four passing fixtures, 6 s, .53 GiB anonymous. Direct synthetic C3H8 experiment with [M+H]+, two 13C atoms, +.36 mDa product and −.23 mDa loss independently recovered +.13 mDa precursor with the sign measured minus predicted. Checked 0, 1 and 2 retained labels, censoring and virtual-logit adjoints. The calibration API exposes the true base-10 signed ticks and full parent residual for each event. Exclude an altered K1 input even when a previous pin is copied. The large FIT builder now reads only the prior FIT signed coordinates, K2 observations and owner, mass and drawing hashes, excluding the unrelated legacy priors and K1 assignments. Repeat all touched fixtures under the same initial test budget.

Plan for signed FIT device profile after CPU verification. Four CPUs, 5 GiB host cap, 25 GiB device and 35 s at priority 2, subject to final projection bytes. 19–27 CPU-s (.0075 CPU-h), 12–19 GPU-s, 4 GiB mapped and 2.8 GiB anonymous, 17–22 GiB device. Minimum at 39379 ~6.6 s verification plus 2.2 s gradient pass, ~1.4 GiB anonymous and 15 GiB persistent uploads. Require packed CPU reference agreement including the virtual empty row, exact Torch vs Triton isotope restoration, consistency of precursor residual with unclipped product and loss, finite full-epoch synthetic gradients, no assignments outside the original slots or overflows. Run without fitting, targets or hidden roles.
