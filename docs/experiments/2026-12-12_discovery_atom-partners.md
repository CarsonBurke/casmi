---
date: 2026-12-12
line: discovery
arm: atom-partners
status: completed
result: "41334, 41345, 41346. Selected e16 .62990 internal. Joint .21886 history, .45244 prospective vs .22536 and .48019 from scratch. W1 .25 −.00925 [−.01916,.00065]."
topics: inverse, architecture, neural-ranker
code: scripts/discovery/atom_partners.py
scratch: data/tmp/discovery_atom_partners_20261212/
---

## 2026-12-12: atom-partners (discovery)

Search masked-partners found [41303 and 41311](2026-12-12_discovery_masked-partners.md). Does predicting which bonds join three detached components confer structure sensitivity that generalizes across molecular sources? Transplant only the graph trunk chosen on masked held switches into [41306](2026-12-12_discovery_atom-race.md) before the first update. No changes to training or inference. The starting corpus sees catalogue drawings without indicating which are answer keys. The measurement of interest is held reader generalization under this transductive exposure.

Predict .67 internal, .25 history, .50 prospective, W1 .37 conditional among members. At .25 group-preserved historical +.005, prospective +.012 and W1 −.002. Use [identical grading](2026-12-12_discovery_atom-menu.md) and 41306 promotion rules. Training 106 GPU-s .031 CPU-h 2.7 GiB RSS vs 1.85 anon, 26s dense plus 5s loading, 4G host 11 GiB device two CPUs 145s alone, 240s with measured contention. Same release budget 9 GPU-s .003 CPU-h host 4G 2.5 GiB RSS vs 1.6 GiB anon + 4s staging, 5 GiB device 22s. Grade 2 CPUs 4G 36s .006 CPU-h 2 GiB RSS vs .93 GiB anon plus mapped data.

### 2026-12-12 · Early improvement and weaker calibration

[41334](../../data/tmp/discovery_atom_partners_20261212/fit.json) loaded 41316 digest 47efecd94193b2d42b23cec948f44911cfb66732badeaccb40e1b89bad02698e. Internal RR e12 .58353 vs .51666 scratch. Selected e16 NLL 2.09995 vs 1.97311 scratch minimum. e20 RR .65075, e24 .64945 and NLL 2.23267. Graph-only loss 4.589→5.025 from e12 to e24. 156.20s, 158.27 CPU-s 2.50 GiB RSS 1.79 anon, 8.24 GiB reserved under sharing. Transductive unlabeled internal graph exposure.

[41345/46](../../data/tmp/discovery_atom_menu_20261212/partners/grade.json) .31150 W1 restricted to reached members, .06387 all. At .25 historical −.00551 [−.01519,.00418], prospective +.00472 [−.00328,.01271], W1 as above. The trunk accelerates early learning and worsens late internal calibration under full-rate supervised fine tuning. No evidence here for promotion. The control does not separate learning-rate and optimization effects.
