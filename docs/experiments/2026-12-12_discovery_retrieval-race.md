---
date: 2026-12-12
line: discovery
arm: retrieval-race
status: running
result: unknown
topics: inverse, training-recipe, neural-ranker, eval-protocol
code: scripts/discovery/retrieval_race_bank.py, scripts/discovery/retrieval_race.py
scratch: data/tmp/discovery_retrieval_race_20261212/
---

## 2026-12-12: Exact conditional sampling over full supplied formula inventories

Search for atom-race and 39872 gave [41306](2026-12-12_discovery_atom-race.md) and [39872](2026-12-12_discovery_crossfit-mass.md). The latter retained a deterministic head with uniform residual mass. 39872 leaders scored .56558 vs uniform .57292. [41180](2026-12-12_discovery_ion-decoder.md) achieved .61326 native and .79355 with a frozen physical predictor, using the same uniform-denominator approximation as Duplex. The [conditional rival idea](../ideas/conditional-rival-sampling.md) instead trains conditional on the *observable result of sampling*. If the proposal probability depends on what was assumed to be the answer, the model must account for that dependence. A model trained on hard alternatives with no correction can learn a wrong conditional even with infinite data.

Use all 70,902 FIT measurements and 24 matched passes. On 69,112 indexed targets, retain the original indexed representative and race seven distinct rivals among every other same-formula catalogue position, **including** all other FIT measured molecules. No discrimination of candidates by known positive status, exposure or head membership. Use catalogue draw bits on all eight positions including the answer. The 1,790 unindexed training owners keep positive, measured competition, reconstruction and in-batch losses but get no catalogue choice term. Inference needs only the published energy. Keep [41180 Free](2026-12-12_discovery_ion-decoder.md) model, reconstruction, auxiliary losses, optimizer and owner schedule. No evaluation inputs during fitting. Model selection on TRAIN is already extensive. These are development comparisons on the full 18,038, including all 446 missing answers. Check families and the complement of known negative contacts.

For each of [39580](2026-12-12_discovery_fit-structure-issue.md)'s 360,990,403 prices, use the family-excluded teacher compatible with the receiver under the same ancestry as [39727](2026-12-12_discovery_crossfit-mass.md). Rate by (a) rank to power −.85 with ties by inventory order or (b) .95 times softmax of .8 times teacher price plus .05/N. The second design approaches the information-efficient sampling law if the teacher posterior is calibrated, while ensuring positive support everywhere. Conditional on an unordered selected set and the next excluded arrival time t, the first omitted arrival density depends only on the omitted set. Under each possible label j the other selected choices all arrived before t. Thus the training-only offset to score j is −log(1−exp(−rate_j t)), also for the answer. Exhaustive inventories have infinite t and offset zero. Use float64 CDF deletion and independent exponential spacings to draw only the first eight arrivals exactly, without 8.7 billion random clocks. Store only addresses and offsets. Common random variates across designs for variance reduction. Sampling-law exactness conditions on a fixed teacher and catalogue. It does not mean identical gradients to a full softmax or solve bias in the training chemistry distribution.

Three models, rank-corrected, naive on the identical rank draw, and adaptive-score-corrected. Primary contrasts both corrected vs 41180 and rank-corrected vs naive. Report native RR@25, top1, recall@128 and fixed physical repricing with simultaneous family bands as in 41180. Predict rank corrected .624, naive .580, score corrected .630. Expect +.003 fixed joint for best. A candidate for production should have a clear native gain and incremental joint transfer. Verify after issuance.

Bank and profile cpujob 4 CPUs 6 GiB 110s .025 CPU-h, ~3.8 GiB RSS and 1.9 anonymous. Minimum 1.44 GB tape and producer authentication, 361M prices in CDF plus rank sort ~20 CPU-s, two sets of 13M selected identities ~220MB maps and adjustments, ~130MB compact address index. Profile first 2,048 FIT rows and retain. Fixture cpujob 2 CPUs 3 GiB 42s .003 CPU-h 1 GiB RSS vs .6 GiB imports and Numba compilation. Use 39789 and 41180 to plan GPU work after measuring distinct union.
