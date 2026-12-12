---
date: 2026-12-12
line: discovery
arm: atom-triad
status: completed
result: 41589 .86780 held FIT, .25 update prospective +.00775 simultaneous [+.00071,+.01478], W1 −.00339 and NP500 −.01036. H1 +.00166 with no first-place changes.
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

### 2026-12-12 · 41589/91/92

Epoch 13 .867795 NLL .629302 vs [Events](2026-12-12_discovery_atom-events.md) .860357 NLL .669715. Train c4609626793ae9c0aa648d5350e2cf0b9e8c3d6a4fc5facb140e3b0b2edcc8f9 217.15s 218.08 CPU-s 2.91 GiB RSS 2.16 anon 12.10 reserved. Issue 44af01e598e56f7427014fba6519c8a8fa28886b6e6e760afc314c83850176f1 9.17 CPU-s 2.98 RSS 2.07 anon 2.25 reserved. Grade fe418a5569afae4f2bd9a94d66707d7428298d22867e3221c9d2da4e8aea153f 8.57 CPU-s 2.55 RSS .95 anon.

| panel | .25 update vs prior [95%] | lost/restored | vs K3 omitted | vs K3 count | vs K3 separate |
|---|---:|---:|---:|---:|---:|
| history |−.00345 [−.01003,+.00295]|14/7|+.00129|−.00229|−.00078|
| prospective |+.00775 [+.00311,+.01244]|11/26|+.00302|+.00217|−.00005|
| W1 |−.00339 [−.00826,+.00051]|7/3|−.00037|+.00013|−.00005|
| H1 |+.00166 [−.00570,+.00897]|0/0|+.01323|+.00370|+.00054|
| NP500 |−.01036 [−.01810,−.00365]|9/1|+.00329|+.00166|−.00169|

The prospective update exceeds zero under the simultaneous interval, yet the other four all cross zero there. A control on the same model is not equivalent to separately fitting without K3. The transfer of the yield weighting and interpretation of the newly supported peaks remain unresolved. No direct deployment.

### 2026-12-12 · Internal K3 evidence

Search K3 sensitivity found no direct internal difference beyond 41583 for K2. Before adapting to positional isomers check same-model K3 contribution on 3,531 internal held. Expect −.02 when omitting high-order and −.01 with count-only, less than .003 when separating. Compare erasing all physical charge opportunities and counter-rotating only assignments by 47. Require exact intact metrics within 1e−4. Fit load and six view-zero validations forecast 19 GPU-s .006 CPU-h 3 GiB RSS vs 6s setup and 8.4s replay 2.2 anon, 5G 9 GiB device 2 CPUs 44s.

### 2026-12-12 · 41642

scripts.discovery.atom_triad_validate exactly recovers .867795 NLL .629302. Same model separate K3 .867465/.631728, count .852339/.695268, omit .859894/.688942, erase physical .714372/1.33284, rotate ion associations .806906/.923693. 23.21 process CPU-s 2.48 RSS. Learned high-order weights appear useful. Counts alone can actively mislead after replacing learned terms. The large loss after erasing all support persists in part when preserving every assignment but changing which probe sees it.
