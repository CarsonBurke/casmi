---
date: 2026-12-12
line: discovery
arm: recurrence-batch
status: running
result: unknown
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
