---
date: 2026-12-12
line: discovery
arm: recurrence-batch
status: completed
result: "40342 directed recurrent adapter. Zero differences on 342,633 sampled events and 2,249 CUDA graph replays without overflow. FIT 70.75 µs per B128 and 4.60 GiB extra resident, no outcomes."
topics: inverse, architecture, speed
code: src/casmi/inverse/recurrence_pack.py, scripts/discovery/recurrence_batch*.py
scratch: data/tmp/discovery_recurrence_batch_20261212
---

## 2026-12-12 · Exact directed links for omitted paths

Searches for cross-formula, 39845, path-fast and 39916 found [raw FIT](2026-12-12_discovery_cross-formula.md), [39916 support](2026-12-12_discovery_observed-tail-contrast.md) and [40162 signed recurrent events](2026-12-12_discovery_recurrence-routes.md). A recurrent match often belongs to many candidates. The likelihood should condition on the learned chemical path states explaining retained ions. Decode K1 and K2 directly into packed hidden coordinates alongside a mass, trajectory and acquisition vector. Apply a shared kernel to the measured and symmetrically displaced windows. Keep phase outside learned inputs and count one observation per supported competent path. Do not use targets, grades, test or prior outcomes for this experiment.

Profile schedule costs from signed offsets for raw FIT 4×128 and both raw products roles. Predict ~462k route events per FIT batch, maximum 700k–1M. Estimate .004 CPU-h via cpujob 2 CPUs, 3 GiB 56s, ~2 GiB mapped and .9 GiB anonymous vs 1 CPU-s to hash physical offsets and 1 CPU-s to reconstruct scheduling. Synthetic fixture tests via cpujob 1 CPU 2 GiB 45s, .003 CPU-h, .8 GiB anonymous against torch imports. No GPU before explicit estimates and authorization.

### 2026-12-12 · One pass over the route keys

For stable low-cost reduction, assign each distinct (candidate, component, window) an address. The signed route order need not group aliases. A uint16 local segment per event plus int32 slot offsets cost .52 GiB FIT and allow dense GPU reductions without a per-batch sort. Issue once, checking exact agreement with the signed support counts before publishing. CPU job 2 CPUs 3 GiB 61s, .007 CPU-h, estimated 2.3 GiB mapped and .9 GiB anonymous against ~.6 GiB imports, three passes through authenticated 3.1 GB compact events for hashing, integer projection and output. Reuse the segment issue for the CPU distribution. Raw schedule additionally opens 39069 and 39332 products only, .008 CPU-h 2 CPUs 5 GiB 60s, estimated 2.8 GiB mapped and 1.5 GiB anonymous vs 40170's 16.65 CPU-s for the shared openings plus incidence replay. No outcome access.

Parent also requested a phase-free family for exact normalized conditional terms. Produce local family and local bucket together as two uint16 coordinates in a single uint32, with shared int32 offsets. ~1.04 GiB additional for both. Projected FIT resident remains under 5 GiB by decoding directly from route and trajectory features, keeping the raw mark archive on host. Same issue budget.

### 2026-12-12 · 40253 fixture

The Python parity implementation of the compiled segment scatter exposed NumPy 2 narrow-scalar multiplication by 256. Widen the high byte to int32 before multiplication. Rerun both fixtures at the same budget. Measured 0.51 GiB anonymous.

### 2026-12-12 · Dense segments and original schedules

[40254](../../data/tmp/discovery_recurrence_batch_20261212/segments-test2.log) passed two fixture groups. [40259](../../data/tmp/discovery_recurrence_batch_20261212/segments.log) issued FIT 161,071,935 families and 168,378,278 buckets, history 507,413 and 530,436, prospective 2,847,937 and 2,982,831. At most 4.54% of FIT families have multiple displacements. Prefixing only one family mass before normalization avoids charging the observed peak for every compatible route. Files bound to exact signed row and phase axes via recurrence_batch_segments and recurrence_batch.PINS. 10.36 CPU-s, 3.30 GiB mapped RSS, .54 GiB anonymous; shared read-only pages push mapped RSS above anonymous cap.

[40272](../../data/tmp/discovery_recurrence_batch_20261212/cost.log) FIT physical B128 over four passes preserves capacities (165120, 232960, 270848, 1313536), maximum 192 virtual rows. New independent caps 657920 events, 388352 families and 409088 buckets, useful 70.27/74.87/74.29%. Actual maximum below forecast. 4.78 CPU-s and 1.19 GiB RSS / .58 GiB anonymous. [40275](../../data/tmp/discovery_recurrence_batch_20261212/raw-cost.log) original products schedules bound history at 103424/52224/54784, prospective 347904/184832/195840. Combined 6.92 CPU-s, 1.88 GiB RSS and 1.07 GiB anonymous.

[Conditional location experiment](2026-12-12_discovery_recurrence-contrast.md) needs dense observed and displaced evidence on exactly those schedules. Added adapter and independent CPU/reference fixtures. Estimate .003 CPU-h 2 GiB cap single CPU 42s against .5 GiB torch imports, forecast .8 GiB anonymous. Lead approves priority 2 authenticated GPU profile cap 35s, 3 CPUs 3 GiB host 6.5 GiB device. Predict 12–20 GPU-s, 2.1 GiB anonymous and 5 GiB device vs archive hashing and opening ~5s, ~1.35 GiB host for modules and geometry, 4.61 GiB FIT increment plus sparse addresses. Bandwidth minimum ~95 GB/s effective per four-pass second of static padded writes alone. Fit all schedules via original offset and signed placement axes, both exposed products via original EventTable. Check all fields against independent CPU order, capacity guard, padding and graph replay. No outcomes.

### 2026-12-12 · 40342 verified

[40340](../../data/tmp/discovery_recurrence_batch_20261212/check-test.log) passed all four fixtures. [40342](../../data/tmp/discovery_recurrence_batch_20261212/40342.log) issued no model scores. Every device field agreed bit-for-bit with the independent CPU decode on 180,653 FIT, 69,350 historical and 92,630 prospective events including the largest virtual row, scattered owners, duplicates and terminal padding. Explicit invalid ids triggered overflow and no live slot. The entire 2,216 FIT batch replay cost 156.78ms (70.75 µs/batch), with all count extrema verified. 4,941,487,393 additional resident bytes. 2.33s loading, 4.81 GiB device allocation peak including offsets and output. 13 historical and 20 prospective original EventTable replays passed in .446 and 1.200ms, 20.53 MB and 96.43 MB additional. 12.98 CPU-s, 2.41 GiB mapped peak, 1.40 GiB anonymous, MemoryHigh file-page reclaim at 2.86 GiB. Final stats namespace nested under recurrence to preserve original loader fields. No numerical changes.

Call scripts.discovery.recurrence_batch.attach on the original physical table. For FIT use the existing rows.ids and for products pass the original virtual ids. Reject .overflow. All phase, absolute component and segment fields are addressing only. The optional support counts at channels 30–31 see competing hypotheses in the same window. Keep training, score controls and inferences separate from these decoder measurements.
