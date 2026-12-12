---
date: 2026-12-12
line: discovery
arm: atom-triad
status: planned
result: unknown
topics: inverse, neural-ranker, forward-model
code: src/casmi/inverse/atom_triad.py
scratch: data/tmp/discovery_atom_triad_20261212/
---

## 2026-12-12: atom-triad (discovery)

Search three boundary found [41580](2026-12-12_discovery_atom-three-store.md) complete native sorted K3 with full multiplicity including pathological tails. [41583](2026-12-12_discovery_atom-events.md) weighted K1/K2 vs count +.03415 internal, pairing +.00136. [41577](2026-12-12_discovery_atom-unprior.md) graph-only subtraction does not resolve transfer of 41535. Going to higher orders may explain rarer weak peaks that cannot be assigned with only two cuts. Use the same two reaction mechanisms as 41565, counts, weights and yields for each of 1, 2 or 3 expelled components. Exact sorted search on neutral product and loss mass and ±9 hydrogen shifts. No unbounded shift approximations or row caps. Compare in the same model to pure K3 counts, independent-side association, and complete removal of K3 evidence. Same 15 menus as 41565. Predict .870 validation, +.002 W1, +.006 prospective, −.001 history, +.002 H1, .000 NP500. Require consistent benefit on native exposures. All are exposed dev, no reserve.

Unit oracle on device synthetic high multiplicity, split carrier, charge, both endpoints, gradients and empty graphs. Estimate 9 GPU-s .003 CPU-h 1.2 GiB RSS vs 3s load .5 anon, 4G host 6 GiB device 2 CPUs 34s. Profile after correctness. 

### 2026-12-12 · 41585

Pass vs independent hydrogen and carrier enumeration, repeated endpoints and gradients at both sides. 1.36 CPU-s .42 anon .97 RSS. 41584 verifies K3 endpoints independently by deletion. Profile 96 steps plus high water and validation like 41560. ~25 GPU-s .008 CPU-h ~3 GiB RSS plus mapped staging at upload vs ~8s setup 2.1 GiB anon plus file cache. 7G 2 CPUs 16 GiB device 62s. Estimate 12.1 GiB reserved. Compare same intervention controls holding K1/K2 intact.

### 2026-12-12 · 41588

98 training updates with high lengths 5.74s, warm 7.99/9.23ms at widths 24/32 vs 7.67/8.84 Events. 24 passes 20,376 steps ~220 GPU-s .062 CPU-h vs 208s Events measured. 5G host 15 GiB device 2 CPUs 282s, ~3 GiB RSS vs 2.1 GiB anon, three-cut path and mass 2.66 GiB on device. Issuer uses canonical recipe import in __main__ for identical module names. No changes to training after profile.

41588 measured 12.20s 13.50 CPU-s 3.03 GiB RSS 2.24 anon 12.10 reserved. 41589 issue uses scripts.discovery.atom_triad FIT_SHA, all five roles with sealed prefixes and three paired K3 interventions. 41573 reference 9.51 CPU-s, predict 21 GPU-s .007 CPU-h 3 GiB RSS vs ~6s loading, 2.1 anon. 5G 2 CPUs 9 GiB device 51s. Grader atom_challenge_grade triad, 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs .98 anon 8.39s reference.
