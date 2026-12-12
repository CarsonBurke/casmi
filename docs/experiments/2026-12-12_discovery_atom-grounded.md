---
date: 2026-12-12
line: discovery
arm: atom-grounded
status: completed
result: "41400 historical .38887 prospective .60323 W1 .14351. Over count +.03265/+ .02961/+ .01985, W1 addition −.00613 [−.01472,.00246]."
topics: inverse, architecture, instrument-shift, training-recipe
code: scripts/discovery/atom_grounded.py
scratch: data/tmp/discovery_atom_grounded_20261212/
---

## 2026-12-12: atom-grounded (discovery)

Records search atom-endpoint found [41394](2026-12-12_discovery_atom-endpoint.md), already .71114 internal with a measured improvement over [41348](2026-12-12_discovery_atom-crop.md). Transfer to [41356](2026-12-12_discovery_atom-supply.md) schedule holding augmentation, exact training sample, optimizer and selection fixed. No protected or internal judgement. Same 24 passes with no selection.

Predict .395 history and .635 prospective standalone, .50 W1 conditional among member truths vs member offers. At .25 joint expect +.012 historical +.015 prospective and −.001 W1. Expect count-only to give up .014 prospective vs intact, swapped .018. Check identical [41394 controls](2026-12-12_discovery_atom-endpoint.md) on all three complete tapes. Require robust historical, prospective and W1 gains for deployment effort. Descriptive production training only.

[41396](2026-12-12_discovery_atom-bridge-store.md) .44s combined table upload, 41392 warm overhead <.1ms. Profile covers every width including 128 at 4.1M potential site addresses per 32 atoms and very large lists on the new supply. Forecast 16 GPU-s .006 CPU-h, 3.2 GiB RSS and 2.2 GiB anon vs 7s fixed loading, 1.1 GiB supplementary physical GPU inputs + 12.44 reserved in 41356 + .3 GiB temporary masks. Request 5G host 18 GiB device 2 CPUs 42s allowing cold compile variance.

### 2026-12-12 · 41397 training decision

8.93s load, warm medians 7.03/7.99ms across 696/318 L24/32 batches. 2.99 GiB RSS, 2.24 anon. 14.02 GiB reserved. Full 25,632 steps expected 210 GPU-s .06 CPU-h, 3.1 GiB RSS vs 57s dense, 7s loading, 2.2 anon. Allocate two CPUs, 4G host 18 GiB device 265s. Same controls and release as 41398 (11s scored), 13 GPU-s .005 CPU-h host 4G device 7 GiB 36s estimated 2.7 GiB RSS vs 4s setup and 1.6 GiB anon. Both grades 4G 2 CPUs 37s each .006 CPU-h 2.5 GiB RSS vs .93 GiB anon plus labels, complete family projection.

### 2026-12-12 · 41400 fit, 41408 issuance, 41412/18 reads

24 passes 205.06s, 208.58 CPU-s, 3.01 GiB RSS, 2.23 anon, 13.45 device reserved. Fit dd16d50af9f316d1eb0085021dc74be4a0eafaa6df31569c4de14c85f8a98553. Primary fa6aef1f4b137aa8e0b35bfb4a8c8f94f1a32251452c903d51dbbb01c29db55f, controls 1ef77618f7adf485feb7c5da20155cacdebd1a3f6c9451fc445d4729d2a3e416.

Standalone history .388865 prospective .603227 W1 .143507, conditional W1 member against member .49863. Added at .25 to scalar or W1 with formula and source mass fixed, +.00415 [−.00767,.01596], +.00939 [.00068,.01811], −.00613 [−.01472,.00246]. Intact over count alone +.03265 [.01645,.04885], +.02961 [.01826,.04096], +.01985 [.00758,.03212]. Swapping endpoints costs .05614/.05960/.03914. In the additive W1 read intact even trails count by .00294 [.00019,.00568]. Simultaneous intervals within panel and comparison program. Controls 17s .99 GB anon. Standalone transfer is real in this comparison, but v13 already knows much of it or assigns different relative odds. No deployment. See [the difference-only test](2026-12-12_discovery_endpoint-residual.md).
