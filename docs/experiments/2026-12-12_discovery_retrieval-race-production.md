---
date: 2026-12-12
line: discovery
arm: retrieval-race-production
status: running
result: unknown
topics: inverse, training-recipe, neural-ranker, eval-protocol
code: scripts/discovery/retrieval_race_deploy_bank.py, scripts/discovery/retrieval_race_production.py
scratch: data/tmp/discovery_retrieval_race_deploy_20261212/
---

## 2026-12-12: retrieval-race-production (discovery)

[41393](2026-12-12_discovery_retrieval-race.md) suggests distinct competition laws add coverage. Search deployment menu, deployment-inverse and retrieval-race found 39810, 39953, 40125, 40921 and 41224. Reuse signed 41351 FIT schedules (repair duplicated aliases only), add 39810 FIT-only proposal scores for the 70,662 supplementary donors using identical corrected rank and adaptive lotteries. Bind canonical targets and measured ownership to 40125. Keep direct-only, balanced 141,564-owner 41224 supervision including all 5,633 missing via the remaining losses. No protected roles or processed holdout outcomes enter production. Allow unlabelled catalogue decoy contact, log known source/target overlaps separately. Deployment only. No promotion.
Predict +.010 observed-product historical and +.015 prospective vs 41224 for equal Free, rank and adaptive, compared additionally to 40921. Primary diagnostics RR25 and recall128 on full exposed observed searches, paired comparisons including absent answers. Also measure NP500, H1 and historical on fixed v13 slates as transfer diagnostics only. Do not interpret as regenerated reader or public change.
Bank CPUjob 4 CPU 7 GiB 104s estimated .025 CPU-h and 4 GiB RSS/2.4 anonymous. Floor 336,427,339 prices read once for stable sorting, two shared rank/exponential races per donor ×24 passes, 54.36M compact choices and corrections, 90.45M logical reverse map. Reuse FIT and OOF with no fresh encodes. 41351 36.24 CPU-s 2.49 GiB RSS/.92 anonymous plus signed validation, reverse map and combined schedules. Profile first 2048 B4 rows. Two fit arms projected 175 GPU-s and ~.06 CPU-h based on 41375, detailed profile to follow.

### 2026-12-12: 41405 bank and profile plan

[Bank](../../data/tmp/discovery_retrieval_race_deploy_20261212/bank/receipt.json) ca23f84bd50db4d3d5f2fb64130030cbfe29c80af5cee0f81d53a334e4a27848. 69,112+66,819 indexed, two alias-affected FIT owners resampled without duplicates. 14,542,060 unique compressed rows across both designs. 44.57 CPU-s, 4.40 GiB RSS/2.85 anonymous, profile first 2048 B4 rows 1.11s. 41224 took 99.3s including 13.7s read. GPU profile both exact two-pass prefixes 556 steps, 5 CPU grant (4 ring workers), 5 GiB host, 27 GiB device, 70s cap, .023 CPU-h, 37 GPU-s. Floors 16.75 GB packed, 435 MB schedules, 3.7 GB weights and Adam buffers, 2 GB positive inputs, near 24.6 GiB reserved. Expected 3.3 GiB RSS/2.4 anonymous vs 41224 2.75/1.86 plus combined bank. No other model, no protected role.

### 2026-12-12: 41417 production profile

[Prefix](../../data/tmp/discovery_retrieval_race_deploy_20261212/profile.json) 1ba1abf41917de1525442c62e7b8056a63a6deb8b3c7784fad3b65b0ecfe6f74. 31.71s (13.24s upload, 7.73/6.42s replay), 54.76 CPU-s scoped, 2.31 GiB anonymous and 24.89 device. Full 6,672 deterministic steps expected 170 GPU-s, .060 CPU-h, 3.6 GiB RSS/2.9 anonymous (one extra 810 MB state dictionary serialization). 5 GiB host, 26 device, 5 CPU grant, 280s cap for storage contention and overlapping small work. Verify both prefixes and all pass counts.
