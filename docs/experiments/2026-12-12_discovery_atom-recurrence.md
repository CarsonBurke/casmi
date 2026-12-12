---
date: 2026-12-12
line: discovery
arm: atom-recurrence
status: completed
result: "41445 internal .75182 vs K1 .73480, raw .32265/.58167. Intact vs site average prospective +.06088 [.04464,.07712]. W1 addition −.00338 [−.01072,.00395]."
topics: inverse, architecture, forward-model
code: scripts/discovery/atom_recurrence.py
scratch: data/tmp/discovery_atom_recurrence_20261212/
---

## 2026-12-12: atom-recurrence (discovery)

Search shared endpoint and ion-site update found [40205](2026-12-12_discovery_cooperative-cleavage.md) physical exchange and [41401](2026-12-12_discovery_atom-endpoint.md) site attention. Current head sends each ion independently into a sum. Test whether considering the other provisional assignments conditional on this candidate improves its rank.

Use the same single-cut physical logits as 41394. Deposit a learned vector per ion under its site probabilities scaled by learned influence. Mix the four heads with site keys before recomputing ion preferences. Controls at frozen weights remove messages, average messages within the molecule, or shift the messages cyclically among live sites. Compare to the one-pass fit on all raw offers and 4,008 internal validation as in 41394. Predict .753 internal, .325 history, .575 prospective, .425 W1 member conditional, +.004/+ .005/−.003 at .25 added. Expect average-site intervention to cost .010 prospective, removing all .02. Require better full historical and prospective rankings plus nonnegative W1 addition to advance.

Unit fixture GPU 4G host 5 GiB device 2 CPUs 34s .003 CPU-h 8 GPU-s 1 GiB RSS vs 3s imports, .5 GiB anon. Compare gradients and empty rows to FP32. Profile the same 64 updates plus all widths as 41427. Expect 15 GPU-s .005 CPU-h 2.9 GiB RSS vs 6s upload and 2 GiB anon. 4G host 16 GiB device 2 CPUs 49s with cold compilation.

### 2026-12-12 · 41436 and 41439

Six device cases incl 128 and 93 ions, 24/96/112 sites, BF16 and float gradients pass, 3.05 CPU-s .684 GiB anon. 41439 warm 16.82/18.51ms with 41433 co-resident, ~1.15× 41434, 13.04s, 13.35 CPU-s, 2.66 GiB RSS 1.90 anon 9.61 reserved. 11616 updates projected 127 GPU-s alone and 235 GPU-s with contention .04–.07 CPU-h 2.9 GiB RSS vs 30 dense GPU-s, ~7s loading and 2.0 anon. 4G 2 CPUs 13 GiB device 268s. Issue primary and control sets on eight views, 18 GPU-s .006 CPU-h 2.7 GiB RSS vs ~4s staging 1.6 GiB anon, 4G 2 CPUs 8 GiB device 48s. Each 4G 2 CPUs 42s read .006 CPU-h 2.5 GiB RSS vs .95 GiB anon.

### 2026-12-12 · 41445, 41456 and 41462

[Fit](../../data/tmp/discovery_atom_recurrence_20261212/fit.json) d513847e8257892ac99fbf94e7ca6661928d47f6f66832bd881befb77c21f726 125.66s 123.19 CPU-s 1.94 GiB anon 9.69 device reserved. Fixed selection rule chose e24 .75182 NLL 1.20781. 41456 issued 791bacd759b6bec2cacce32871f415f4f113fa8974916cd24f3fadce128e0cd3 and 6196148ba144828c73ff8b47922e9fa60555857b182baf24a86593e530eaa3d1. [Standalone](../../data/tmp/discovery_atom_menu_20261212/recurrence/grade.json) .32265 history, .58167 prospective, .07860 W1, .42430 conditional among members. Source and formula mass fixed, .25 changes −.00047 [−.00935,.00841], +.00840 [.00059,.01622], −.00338 [−.01072,.00395]. No promotion.

[Controls](../../data/tmp/discovery_atom_menu_20261212/recurrence_controls/grade.json) 15s .82 GB anonymous. Intact over site mean +.05779 [.03430,.08128], +.06088 [.04464,.07712], +.02142 [.00866,.03418]. Removing the update cost .08239/.08136/.01266, shifting by one .07899/.10338/−.01862. Intervals simultaneous over the six within-panel tests. This establishes a dependence on assignment at fixed weights on both raw panels. It cannot distinguish sharing across ions from a nonlinear response to an ion's own message. W1 shift is opposite in sign and unresolved.
