---
date: 2026-12-12
line: discovery
arm: join-proposals
status: completed
result: "38424 TRAIN supplied formula, one checkpoint per search. Structure 260/446 misses reached, 183 paid, 36 first. Both 239 reached, 154 paid, 44 first. Indexed displacement improved +.02902 [.00400,.05404] simultaneous, overall −.00316 [−.02253,.01621]."
topics: generation, writer, inverse, training-recipe
code: scripts/discovery/join_proposals.py, scripts/discovery/join_graphs.py, tests/test_discovery_join_proposals.py
scratch: data/tmp/discovery_join_proposals_20261212/
---

## 2026-12-12 · Search each model's own fragment space before comparing its decisions

Search for unified-writer, adaptive-grade and counterjoin recovered [38295](2026-12-12_discovery_unified-writer.md), [38298](2026-12-12_discovery_unified-grade.md), [38364](2026-12-12_discovery_adaptive-grade.md) and [joint training examples](2026-12-12_discovery_counterjoin.md). The original single checkpoint gained .13047 RR@25 on 446 known misses while losing .38143 on 1,024 represented cases. 318 of 334 displaced firsts favored the generated rival on the learned vector. The larger Structure model alone improved catalogue scoring to .576972 from .541350, leaving displacement under its own new proposals unresolved.

Freeze the two separate 1,024-latent models. Use 38350 Structure and the [both](2026-12-12_discovery_join-fit.md) treatment, retaining both sets of results. The same model must price the 392,689 methyl-capped pieces, each query's own best 1,024 valid decompositions, their deduplicated graphs and the original database competitors. No other query's projections, votes, scores, model averages, labels, exposure flags or availability features enter the proposer. Keep all 1,470 frozen queries, including empty menus, and the previously declared formula restrictions. Retain the binding to 38295 and the physical graph caches only. Reuse certified equal graph inputs whenever possible. Check one target-independent catalogue price per owner and never mix output scales. The separate judge owns label access and all paired intervals. Exposed TRAIN with supplied composition only. No reserve or submission.

**Before issuing either proposal set**, I predict Structure reaches 237/446 missing answers, pays 158, ranks 35 first, loses .36 on represented queries. Training on reciprocal swaps and transfer supervision should reduce the displacement loss to .24 without needing another checkpoint at decision time, at the cost of dropping to 222 reached, 141 paid and 32 first among missing. I predict 28% of distinct Structure drawings and 41% of the both drawings can reuse earlier physical bits. 1.35–1.45 million occupied slots in each release.

**Compute.** Reference measurements 38289/92/95. Fixture checks, cpujob 1 CPU 3G 30s per file, 2–7 CPU-s (.002 CPU-h), 1.1 GiB RSS vs 1.5s/.45 GiB import floor. Per arm use mlq priority 2 plus gpuscope for fragment projection and whole-graph scoring, each 2 CPUs 6 GiB host, 11 GiB device 34s to cover loading the expanded signed container, DB identity and provenance checks. Fragments forecast 7–14 GPU-s, .004 CPU-h, 2.5 GiB process RSS and 4.5 GiB VRAM vs 3.5s, 1.3 GiB RSS and 3 GiB device for the signed model, projections and 2.31 GB output. Graph scoring 6–15 GPU-s, .0042 CPU-h, 3.7 GiB RSS and 4 GiB VRAM vs 3s and 2.3 GiB process RSS, 2.6 GiB device for packed graph transfer, pricing and verification. CPU-only assembly via cpujob 4 CPUs 7 GiB 94s, 40–86 CPU-s (.024 CPU-h), 2.8 GiB process RSS and 1.1 GiB anonymous vs 17s and .7 GiB for signed support and approximately .9M distinct new graph projections. Retain authenticated graph rows, receipts and compact scores. Remove intermediate fragment prices after independent validation and confirmation no further consumers need them.

## 2026-12-12 · Structure fragment issue and fixed-menu comparison

38380 (2 fixtures) and 38387 (4 fixtures) checked model identity, provenance, bytewise cache matching, private choices, maps across three prior sources and absent menus. Both below .5 GiB sampled anonymous. 38381 fragment receipt `684d59d83a4c5b7c247f1625c882a0e28f233888fefa41f756a87cfb84a7cec3` binds fit `6ed8dcf35b437f6de67bf2b769c0bb437f5b52a4c98c7f8f612595ab7057f4c9`. 3.44s load, .552s model projection, 2.25s transfer and publication, 6.89 CPU-s, 3.67 GiB process RSS (the wider signed container accounted for the extra mapped memory), 1.13 GiB sampled anonymous, 6.34 GiB reserved on GPU. 38388 Structure menus `ebf8fbcd5ea96e66048653b2af0c6222cf837520de23c6d56e91e23885fe10b8` contain 1,378,003 query slots, 1,373,356 distinct physical graphs. 569,124 reused features (41.4%) including 527,465 in the 38295 release. Four empty owners. 19.35s assembly, 61.54 CPU-s, 1.37 GiB RSS, .65 GiB sampled anonymous.

### Before pricing either set

Include the same-model fixed 38295 probe requested by the lead, to isolate selection changes. Score each distinct query, graph pair exactly once by taking the union of physical lookup addresses across 38295 and fresh menus and recovering separate outputs in each menu's original order. No extra model combinations, offers or policy changes. Expect model-specific selection to increase both generated reach and displacement. The [swap](2026-12-12_discovery_unified-swap.md) analysis found 94.47% displacement recovery on mismatched owner swaps. The two models here see the original owners. Expect weaker effects. Keep fixed and regenerated decisions separate. Include DB parity against one arbitrary slot per query before sealing. Same 6 GiB host, 11 GiB device, 34s upper bound after sharing projection, forecast 8–18 GPU-s, .005 CPU-h and 4.1 GiB RSS (vs 3s and 2.3 GiB for identity checks and mandatory projections). CPU synthetic fixtures repeat the above test budget.

## 2026-12-12 · 38396 price release and integrity check plan

38395 passed all six fixtures (1.93 pytest seconds, .44 GiB sampled anonymous), including an empty query, an owner appearing with multiple graph choices, a shared graph requested by a different owner and rejection of noninjective cache maps. [38396](../../scripts/discovery/join_prices.py) signed Structure at `8e769294ececcdc78cdd900f9d658931abf90671be728d902399f80f0c227686`. It needed 2,238,325 graph projections and 2,246,642 distinct owner-graph comparisons to satisfy 2,775,209 orders, avoiding 528,567 repeated comparisons. Catalogue parity on 1,470 inputs max .00000716. 5.52s auth/load, 3.91s map/upload, 1.86s projection and scoring, 11.54 CPU-s, 3.70 GiB process RSS, 1.18 GiB sampled anonymous and 6.59 GiB device reserved.

Before looking at comparative prices, verify exactly equal 9,216-bit vectors on all cached physical rows against older signed inputs. Read rows in bounded chunks and require identical same-model FP32 prices for any repeated owner and physical graph. No label access. On 1,466 nonempty owners, expect the median same-model highest score to improve by 0–1.0 on self-generated vs fixed lists, even if decisions deteriorate. Expect higher overlap between comparably trained Structure and both sets than between either set and 38295. Verify both releases using cpujob 2 CPUs 6 GiB 46s each, budget 6–17 CPU-s (.0048 CPU-h), ~1.7 GiB peak RSS vs ≥4s and .9 GiB to authenticate each compressed and raw byte stream once, including cached row certificates. No additional GPU.

### 2026-12-12 · Structure integrity

38405 passed all seven fixtures including deliberate score and bit corruption. [38406](../../scripts/discovery/join_proposal_audit.py) signed `7b9987203a6ec5c5e748b7d7224f0926f5a23816b82f6632a2c044f8df23f0ca` after proving all 155,760 old and 527,465 38295 matches have identical packed features, including matches common to both sources. All 528,567 owner-graph prices common to the two policies were byte-identical. The median Jaccard overlap among 1,466 nonempty lists is .23915, 10th to 90th percentile .10960–.40084. Despite that churn the largest measured generated score was unchanged on 1,106, higher on 346 and lower on 14. The median movement was zero, 90th percentile +.64517. A higher best score is compatible with more false positives. 6.08 CPU-s, 1.59 GiB RSS and .48 GiB sampled anonymous.

### Reproduction

Use the published pins in the order below. Launch CPU stages via cpujob and GPU stages via mlq plus gpuscope within the declarations above. Use an empty output tree. No key or grade input is needed.

```sh
python -m scripts.discovery.join_proposals fragments structure "$STRUCTURE_FIT"
python -m scripts.discovery.join_proposals menus structure "$STRUCTURE_FRAGMENTS"
python -m scripts.discovery.join_proposals prices structure "$STRUCTURE_MENU" --database "$STRUCTURE_DB"
python -m scripts.discovery.join_proposal_audit structure "$STRUCTURE_PRICES"
python -m scripts.discovery.join_proposals fragments both "$JOIN_FIT"
python -m scripts.discovery.join_proposals menus both "$JOIN_FRAGMENTS" --reference "$STRUCTURE_MENU"
python -m scripts.discovery.join_proposals prices both "$JOIN_MENU" --database "$JOIN_DB"
python -m scripts.discovery.join_proposal_audit both "$JOIN_PRICES"
```

The database for Structure was [38360](2026-12-12_discovery_adaptive-issue.md), `56eed0a3dd367018b36f6cd1abf34e33af54471c61ac544373a79791e0211b51`. The [assembly adapter](../../scripts/discovery/join_graphs.py) intersects canonical graph addresses within formula after choosing proposals for each individual owner. Prices and answer flags from different policies never enter the chooser. Recompute receipt pins after generating a new release because code identity and measured scope are signed.

## 2026-12-12 · [38403](2026-12-12_discovery_join-fit.md) reciprocal training, fresh generation

Fit `2681d57b7c48750317bb0caf50e623b111eef60760c94417648795b7e5efb64e`, single treatment `both`. 38411 signed `b6aa3ea6d9a1de2cea2c1c6d6bb0904336cabbe343e749ca60802f550099fbce` after 2.56s load, .548s cap projection and 3.78s publication (6.28 CPU-s, 2.25 GiB RSS, 1.06 GiB sampled anonymous, 4.51 GiB device reserved). 38413 signed menu `ffc730999277a8d58dc38c8780a207aed7fb7a62384501ff49c0b3841f6adb49`, with 1,382,370 positions over 1,378,187 distinct graphs. Reused exact physical rows numbering 135,414 from 38265, 454,351 from 38295 and 601,090 from Structure. The overlap-aware union reused 741,593 rows, 53.8%. Kept all four empty owners. Authentication 1.15s, assembly 18.50s, publication 1.31s, 58.09 CPU-s, 1.49 GiB RSS, .67 GiB sampled anonymous. Only the independently generated menu is used for decisions.

## 2026-12-12 · Combined objective, single trained model

[38414](2026-12-12_discovery_join-issue.md) catalogue `bb78500379f4c445c09b716124133569ff59264e0003de06b51e1da6f22724d7`. 38419 sealed `c34541879ce3fd2b383df3cd14960debeafcb120ab15f6f3644772d7ec7e178e` using the same trained model for both lists. 2,316,270 distinct graphs, 2,324,484 unique owner-graph comparisons serving 2,779,576 requests. All 1,470 catalogue probes agreed within .00000597. 4.58s loading, 3.54s indexing and upload, 1.91s pricing. 10.44 CPU-s, 3.28 GiB process RSS, 1.21 GiB sampled anonymous, 4.94 GiB device reserved.

38423 signed `e139dca25307c0b941cd9ce0e44d5b2b2239a952c882023627c0ce64f96f8c0c` after checking every reused packed vector and every common slot price. 455,092 owner-qualified intersections against 38295 had bit-identical single-model prices. Across 1,466 nonempty menus the median Jaccard overlap was .19442 relative to 38295, .28118 relative to Structure (602,414 positions). Against 38295 the best score was higher on 388, equal on 1,055, and lower on 23. The 90th percentile increase was .81609. 6.60 CPU-s, 1.69 GiB process RSS and .52 GiB sampled anonymous. This measures the exposure of a score to its own search outputs. Only the [independent judge](2026-12-12_discovery_join-decisions.md) compares decisions against real answers.

### 2026-12-12 · Decision and retention

[38424](2026-12-12_discovery_join-decisions.md) confirmed Structure reached 260/446 indexed misses, 183 paid and 36 first at RR .15334, with .37713 loss from displacement on 1,024 represented owners. Reciprocal training reached 239, 154 paid and 44 first, .14897 RR with .34811 displacement loss. Indexed displacement improved .02902 simultaneous 95% [.00400,.05404], well short of the predicted recovery. The catalogue-only score also changed. At the observed TRAIN mixture the fresh raw union difference was −.00316 [−.02253,.01621]. These are development measurements conditional on the supplied formula and lists. The raw union remains costly.

Verified grade digest `bd7e499dce20b7f53c50d88c287b79340b01b137dcd0d5a54c291546a046280b` and both audit receipts bound to the same outputs. After checking file digests, identities and lack of active readers, retired the two temporary `fragments.f32` files totaling 4,618,022,640 bytes. Keep 20 files (4,688,345,896 bytes) in `data/tmp/discovery_join_proposals_20261212/{structure,both}/`. The [fresh judge](../../scripts/discovery/join_decisions.py) and [fixed-list comparison](../../scripts/discovery/join_fixed.py) consume these retained releases, independently readable without the two transient matrices. Reissuing fragment proposals from scratch requires regenerating those intermediate prices.
