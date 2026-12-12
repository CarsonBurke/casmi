---
date: 2026-12-12
line: discovery
arm: retrieval-production
status: completed
result: 40921 Duplex production sampled NLL .02512, 40941 exact portable parity, 40944 247,143,324 native prices signed on 845 + 1,438 exposed queries. No held estimate.
topics: inverse, training-recipe, kaggle-serving, retrieval-recall
code: scripts/discovery/retrieval_production.py
scratch: data/tmp/discovery_retrieval_production_20261212/
---

## 2026-12-12 · Deploy full spectral amplitude separation with balanced supervision

[40887](2026-12-12_discovery_retrieval-amplitude.md) +.02517 on supplied-formula retrieval and +.00616 after physical reader repricing. Search for 40125 and balanced identified the [signed production projection](2026-12-12_discovery_deployment-inverse.md) and [40239/40](2026-12-12_discovery_deployment-regate.md). Use exactly that weighted 141,564-owner schedule, preserving 5,633 native misses, measured assignments, 3,336 updates, initialization policy and objective. Change the spectrum encoder to [Duplex](../ideas/inverse-query-rank.md) without compression of model capacity. Retain both 1,024-dimensional paths and full 9,216-bit evidence head. No new roles, no hidden information, no Kaggle access. This production fit cannot be used on the 18,038 development queries. Compare only exposed 845 and 1,438 raw production diagnostics after issuing predictions. Expect production native +.012 / +.015 against 40125, direct scalar reader repricing +.002 / +.004. Predeclare exact scope before opening scores. Final balanced loss .03 sampled, no outcome selection from the training trajectory.

Costs from 40112, 40125 and 40855. Training 14.48 GiB packed slots plus schedule, measurements, optimizer and activations ~21 GiB minimum. Plan via cpujob 1 CPU 3 GiB 23s, .0015 CPU-h .9 GiB RSS vs .4 GiB imports. Real production profile two complete passes, no retained weights, 8 CPUs 5 GiB host 28 GiB VRAM gpuscope 47s. Expected 25–36 GPU-s .025 CPU-h 3.2 GiB RSS vs 17.5s slot load plus 5.9s GPU work and setup, 1.9 GiB anonymous floor. Full projected 90–110 GPU-s, .041 CPU-h and 3.7 GiB RSS, 26 GiB device vs 17.5s load and ~68s replay, revise from profile.

### 2026-12-12 · 40908 plan and 40909 profile

Plan 34fe6ade3e9b203c30a38b4a1bc7855f283e298121b36a4d25015cb91ccffd92. Match the original 5-CPU grant to reproduce even the pinned ring size. [40909](../../data/tmp/discovery_retrieval_production_20261212/profile.json) 71177014201d99506c14c6f9bc8e3538f1b9e1eecd4883dcd7c2cab3257a96b8, 11.96s load, 22.18s worker 47.14 CPU-s 2.58 GiB process RSS and 1.85 GiB anonymous, 19.51/21.60 GiB allocated/reserved. 278 steps 3.466/2.738s. Project 65.7s steady replay plus 16s dataset setup, 2s model write and imports. Expect 88–105 GPU-s, .035 CPU-h 3 GiB RSS. 5 CPUs, 5 GiB host, 24 GiB VRAM and 129s allowing cold file reads and contention. Verify identical first two training losses before publication.

### 2026-12-12 · Serving and full raw issuance contract

Use the signed runtime source from [40321](2026-12-12_discovery_deployment-inverse-overlay.md) with only the model constructor and Duplex input projection changed. Require identical 33 weight tensors, all 32 query and 257 candidate coefficients and their three-channel scores on the signed FIT fixture against the production model. No target join. Cost gpuscope 2 CPUs 4 GiB host 5 GiB device, 28s, estimate 7–15 GPU-s .004 CPU-h 2.7 GiB RSS vs 1.51 GiB device weights, 1.6 GB of file hash and ~4s imports/fixture. Use reflink and signed manifests for isolated packaging.

Commission one full native price tape across both historical and prospective diagnostic roles exactly as [40174](2026-12-12_discovery_deployment-inverse-issue.md). Same union, same 247,143,324 raw positions and direct projected comparisons, only one model and one native price per compared pair. Avoid emitting unneeded channel scores. Sign before any judge opens labels. Downstream gate and 40469 scalar rerank by writer_grade. Historical .85/.15 and prospective all owner RR@25 gains expected +.003 and +.005 after the new gate. These production exposures permit contacts. No inference to unseen data.

Profile three windows plus terminal comparisons via gpuscope 4 CPUs 5 GiB host 7 GiB VRAM 39s, projected 14–25 GPU-s .01 CPU-h ~3 GiB RSS and 1.8 anonymous. Floor from 40174 ~8s authenticated schedule plus ~2s restore and projection. Full expect 80–105 GPU-s .045 CPU-h 3.2 GiB RSS and 2.3 anonymous vs 60s base projection + 11s fixed + 989 MB write. Revise from profile before submitting.

### 2026-12-12 · Query coefficient handoff

Supply matching signed FP32 [owners, 10,240] queries on both exposed axes in the same manifest, avoiding repeated encoding by the writer. 93.51 MB extra. Runtime source check and tile routing fixtures via cpujob 2 CPUs 3 GiB 29s, .002 CPU-h and 1 GiB RSS vs 2s/.45 GiB imports. No additional training or roles.

### 2026-12-12 · 40921 production model, 40933 fixtures, 40940 raw profile, 40941 parity

[40921 fit](../../data/tmp/discovery_retrieval_production_20261212/fit/receipt.json) ee3aa6a5294897c51b74cb4c816eca518c7ad5d42693435ec8abe81684f3eeeb. 809,705,369 bytes, 664a488f818504f1230f168f48887a5ecf33d408c17d67519b5d7cfbd6c14de8. All 3,336 balanced updates, 71.40s replay, 90.76s elapsed, 117.67 CPU-s, 2.99 GiB RSS and 1.83 anonymous. First two passes identical to profile. Final training sampled NLL .02512. 40933 two checks passed, .52 GiB anonymous. [40941 portable parity](../../data/tmp/discovery_retrieval_production_20261212/overlay.json) e749ffcf9045d4d6134e1edd23bcc08506f63776020fc64312cfd6d0f48904f0 exact 33 tensors and 24,672 scores. Scope 2.96 CPU-s, 1.27 GiB anonymous. [Overlay](../../scripts/discovery/retrieval_overlay.py) and [raw issue](../../scripts/discovery/retrieval_production_issue.py).

40940 passed terminal exact comparisons and profile coverage 788,079/1,924,457 positions. 5.08s schedule, .534/.293/.294s three 262,144-row regions. 8.43s total, 13.68 CPU-s, 3.67 GiB RSS and 2.99 anonymous, 4.26 GiB reserved. Runtime estimate 72.7s warm sweep, 85–101 GPU-s including setup and output versus projected base 72.7+8s, .04 CPU-h. 4 CPUs 5 GiB host 6 GiB device. 166s cap allowing contention from 40931 as observed with the 40874 twofold sweep duration.

### 2026-12-12 · 40944 full issuance

[Raw receipt](../../data/tmp/discovery_retrieval_production_20261212/issue/receipt.json) 60839d43654439236ecb0082c6e3dc82df77240ab5011e59ac176d8021ad6fd1. All 65,049,779 shared representatives, 80,988,167 historical and 166,155,157 prospective prices and their 10,240-coordinate queries. Bitwise direct price agreement across 7 and 8 sampled tiles. 87.02s sweep, 94.98s elapsed, 157.82 CPU-s, 4.26 GiB reserved, 3.39 GiB RSS and 2.76 GiB anonymous. File reclaim near 5 GiB cgroup high watermark, anonymous within forecast. Downstream joins commissioned separately, no direct promotion claim.

### 2026-12-12 · Contingency for private quota

Records find fp16 transport and lossless gave no matching Duplex method. In case a 474 MB ceiling applies, test FP16 transport of two-dimensional spectral parameters only, promote to FP32 before inference, require candidate states bitwise unchanged. Compare the mixed runtime against both signed 40944 exposed query tapes without labels. For each owner compute the sum of the norms of the two code differences, an upper bound on exact arithmetic score drift by Cauchy-Schwarz under unit-normalized candidate halves. Predict max below .04 and typical below .015, payload 432 MB. Report exact round-trip counts. No claim of identical ordering, prefer full FP32 if available. One job via gpuscope 2 CPUs 5 GiB host 4 GiB device 35s, ~12–21 GPU-s and .006 CPU-h, 3.5 GiB RSS vs ~2 GiB weights/maps, 2.3 GB read/write, 2x sparse layout authentication and imports. No additional inventory sweep.

### 2026-12-12 · [40984/83 product and physical transfer](2026-12-12_discovery_duplex-regate.md)

Product RR@25 historical .439675 → .450012 and prospective .597227 → .613864. Fixed joint .573834 → .573831 and .762887 → .767457, fresh −.001201 [−.01485,+.01245] and +.007500 [−.00220,+.01720] simultaneous. The two-scale encoder shows stronger native order on both diagnostics, uncertain gain downstream, no material historical effect. Quota contingency on hold for full precision private model, no reduced precision job issued.
