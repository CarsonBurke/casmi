---
date: 2026-12-12
line: discovery
arm: retrieval-free
status: running
result: unknown
topics: inverse, forward-model, training-recipe, kaggle-serving
code: scripts/discovery/retrieval_free.py
scratch: data/tmp/discovery_retrieval_free_20261212/
---

## 2026-12-12: Transfer the independent ion decoder to full production and v13

[41180](2026-12-12_discovery_ion-decoder.md) +.01111 [.00612,.01610] native and +.00285 [.00009,.00561] frozen joint on 18,038 supplied TRAIN. Search for ion decoder and v13 found [inverse ion duality](../ideas/inverse-ion-duality.md), the [W1 decision](2026-12-12_discovery_retrieval-v13.md) and [41189/90 audit](2026-12-12_discovery_retrieval-agree.md). On the 478 NP500 member hits, median 84 hypotheses versus 6 listed competitors above the answer by Duplex raw score. All H1 and NP500 query and literal order checks passed. Hypotheses may exploit a prior rewarding generated chemistry. Preserve v13's calibrated sources.

Match all 3,336 [40921](2026-12-12_discovery_retrieval-production.md) balanced updates and all parameters of the shipped system. Free dictionary initialized from compressed half, untied. Add one unweighted auxiliary loss per live measured owner, just as in 41180, on 49,152 retained fine fragment and loss coordinates, no dropout on target. Compute exact clean mean L1-normalized distribution from all 141,564 approved training measurements with the same one-uniform-prior pseudocount. This learner sees both original and supplemental production roles. No external labels in training or issuance. Discard auxiliary dictionary for inference. Predict sampled NLL .029.

Reprice every W1, H1 and NP500 candidate from signed empty-grade feature packs, compare to independently issued Duplex and Agree. Primary within both formula and original source (listed vs hypothesis) at .25 additive slope preserving v13 ordered slots. Additional .125, .5, 1.0 and formula-only gate same as [41176–78](2026-12-12_discovery_retrieval-agree.md). Keep full panels and sparse subsets. Report native alone and within-source diagnostic, canonical v13 order with original ties, paired family intervals. Predict within-source .25 vs v13 +.001 W1 mixed, +.005 H1, −.001 NP500. Expect ≥.012 conditional listed-only native gain on at least one exposure. These panels have policy, data and model-selection exposure and cannot estimate public transfer.

Compute prior and source plan via cpujob 2 CPUs 4 GiB 31s .003 CPU-h 1.7 GiB RSS vs .45 imports + one role (~.4 GiB) and ~77M coordinate reductions. Real profile gpuscope 5 CPUs 5 GiB host 27 GiB device 53s .017 CPU-h, 25–37 GPU-s, 2.9 GiB RSS vs ~13s support load, 7s replay, ~19.55 GiB activation/base and .75 GiB decoder state with score traffic. Full forecast 109–132 GPU-s .041 CPU-h 3 GiB RSS vs 68.64s base replay + ~15s extra contraction and 13s upload. Revise from profile.
