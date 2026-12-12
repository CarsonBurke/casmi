---
date: 2026-12-12
line: discovery
arm: retrieval-free
status: completed
result: "41244–46 free ion .25 within source and formula vs v13 RR@25 W1 −.00358, H1 +.00066, NP500 −.00242. W1 571 listed-only hits gain +.01729 vs Duplex."
topics: inverse, forward-model, training-recipe, kaggle-serving
code: scripts/discovery/retrieval_free.py
scratch: data/tmp/discovery_retrieval_free_20261212/
---

## 2026-12-12: Transfer the independent ion decoder to full production and v13

[41180](2026-12-12_discovery_ion-decoder.md) +.01111 [.00612,.01610] native and +.00285 [.00009,.00561] frozen joint on 18,038 supplied TRAIN. Search for ion decoder and v13 found [inverse ion duality](../ideas/inverse-ion-duality.md), the [W1 decision](2026-12-12_discovery_retrieval-v13.md) and [41189/90 audit](2026-12-12_discovery_retrieval-agree.md). On the 478 NP500 member hits, median 84 hypotheses versus 6 listed competitors above the answer by Duplex raw score. All H1 and NP500 query and literal order checks passed. Hypotheses may exploit a prior rewarding generated chemistry. Preserve v13's calibrated sources.

Match all 3,336 [40921](2026-12-12_discovery_retrieval-production.md) balanced updates and all parameters of the shipped system. Free dictionary initialized from compressed half, untied. Add one unweighted auxiliary loss per live measured owner, just as in 41180, on 49,152 retained fine fragment and loss coordinates, no dropout on target. Compute exact clean mean L1-normalized distribution from all 141,564 approved training measurements with the same one-uniform-prior pseudocount. This learner sees both original and supplemental production roles. No external labels in training or issuance. Discard auxiliary dictionary for inference. Predict sampled NLL .029.

Reprice every W1, H1 and NP500 candidate from signed empty-grade feature packs, compare to independently issued Duplex and Agree. Primary within both formula and original source (listed vs hypothesis) at .25 additive slope preserving v13 ordered slots. Additional .125, .5, 1.0 and formula-only gate same as [41176–78](2026-12-12_discovery_retrieval-agree.md). Keep full panels and sparse subsets. Report native alone and within-source diagnostic, canonical v13 order with original ties, paired family intervals. Predict within-source .25 vs v13 +.001 W1 mixed, +.005 H1, −.001 NP500. Expect ≥.012 conditional listed-only native gain on at least one exposure. These panels have policy, data and model-selection exposure and cannot estimate public transfer.

Compute prior and source plan via cpujob 2 CPUs 4 GiB 31s .003 CPU-h 1.7 GiB RSS vs .45 imports + one role (~.4 GiB) and ~77M coordinate reductions. Real profile gpuscope 5 CPUs 5 GiB host 27 GiB device 53s .017 CPU-h, 25–37 GPU-s, 2.9 GiB RSS vs ~13s support load, 7s replay, ~19.55 GiB activation/base and .75 GiB decoder state with score traffic. Full forecast 109–132 GPU-s .041 CPU-h 3 GiB RSS vs 68.64s base replay + ~15s extra contraction and 13s upload. Revise from profile.

### 2026-12-12: 41196 prior and 41200 real profile

All 141,564 normalized training measurements, 4.25 CPU-s, 1.78 GiB RSS and 1.29 GiB anonymous. Source generation 04e484c9d735b52f39504b75970660181fe8d26d155071a915fb34c792ff57cb. Profile 25.20 s (16.92 s support load, replay 4.17 s cold then 3.33 s warm), 51.36 CPU-s 2.58 GiB RSS with 1.84 GiB sampled anonymous, device allocated 20.19 and reserved 23.10 GiB. Full minimum 16.92 + 3.33 × 24 = 96.84 s plus initial overhead and serialization. Forecast 105–124 GPU-s .041 CPU-h, RSS 3.1 GiB, gpuscope 5 CPUs 5 GiB 26 GiB device 157s allowing contention.

### 2026-12-12: Issuance and full-panel grade plan

[41174](2026-12-12_discovery_retrieval-agree.md) on two models took 11.24 CPU-s, 2.33 GiB mapped RSS. Reuse old scores for both controls. One model issue gpuscope 2 CPUs 4 GiB host 5 GiB device 35s .004 CPU-h, 9–17 GPU-s and 2.8 GiB RSS vs ~5s projection plus 1.66 GB weights and pack authentication and ~1.3 GiB anonymous. Fixed-source slope path, .25 formula-only reference, raw and listed-only native RR for all three networks. Require full equality of the v13 control with archived W1 and with the corrected per-owner canonical judge elsewhere. Listed-only metric deduplicates after filtering. Primary simultaneous bands across contrasts by family for each panel. CPUjob 2 CPUs 5 GiB 76s each .009 CPU-h ~2.9 GiB RSS, vs 41176–78 reads 9–14 CPU-s plus 12 extra sorts and .7 GiB imports. Fixture 2 CPUs 3 GiB 25s .002 CPU-h 1 GiB RSS vs .6 GiB imports.

### 2026-12-12: 41232 fixture and pre-issue review

Fixture passed source, formula, owner, ties and unknown formula rejection, .56 GiB peak anonymous. Independent read-only review found no training or mapping defect. W1 571 listed hits, including 524 C2 and 47 C1. Two other C2 hits are written. To resolve a possible ambiguity report every formula-only slope along with the four source-restricted slopes, keeping .25 primary. Nine extra sorts within the original CPU admission. Model size excludes the 50,331,648 training-only auxiliary parameters.

### 2026-12-12: 41224 full fit and 41243 issue

[Fit](../../data/tmp/discovery_retrieval_free_20261212/fit/receipt.json) 97f3a560df26ba15b09278af882428b112a69a7eab8eb900a2bad582ec00d787. .02772 sampled NLL, 5.94584 fine reconstruction. First two passes identical to profile, all 3,336 updates, 80.92 s replay, 99.28 s elapsed, 127.17 CPU-s, 2.75 GiB mapped RSS/1.86 anonymous. 809,705,369-byte served weights c5a34b062c0fac5f9c56012de2598b7824a43bbda9c170c8b8681b3c250015fb. [Issue](../../data/tmp/discovery_retrieval_free_20261212/issue/receipt.json) cf5a3a09ba5acca039c1df751d0436812e3a1b23c345eccb229a4a12c21f616e. W1 421,417 rows in 3.54s, H1 76,681 in .61s and NP500 253,845 in 1.07s. 8.52 CPU-s, 2.36 GiB mapped RSS/1.55 anonymous, 2.24 GiB reserved device.

### 2026-12-12: 41244–46 exposed historical transfer

| Full panel | v13 | Free source .25 | Simultaneous change 95% | Free formula .25 | Free source .125 | Native Duplex | Native free |
|---|---:|---:|---:|---:|---:|---:|---:|
| [W1 mixed](../../data/tmp/discovery_retrieval_free_20261212/w1.json) | .780506 | .776925 | −.00358 [−.01041,.00325] | .77706 | .77921 | .16614 | .17809 |
| [H1](../../data/tmp/discovery_retrieval_free_20261212/h1.json) | .554422 | .555079 | +.00066 [−.00243,.00374] | .55451 | .55446 | .04992 | .03880 |
| [NP500](../../data/tmp/discovery_retrieval_free_20261212/np500.json) | .834846 | .832424 | −.00242 [−.00769,.00285] | .82743 | .83519 | .05358 | .05530 |

W1 pool=np C2 (70) .97143→.96000, C3 (97) .76548→.76861. W1 C2 with truth in NP database (381) .76426→.75889. Sparse W1 232 .69261→.68535, H1 25 .52741→.52989, NP500 108 .72276→.72310. Larger coefficients .5 and 1 below v13 on each full panel.

| Listed hits, unweighted | v13 | Duplex | Agree | Free | Free minus Duplex nominal paired 95% |
|---|---:|---:|---:|---:|---:|
| W1 571 | .86855 | .38637 | .41179 | .40366 | +.01729 [.00208,.03454] |
| H1 145 | .66381 | .24415 | .23504 | .25071 | +.00656 [−.03192,.04626] |
| NP500 478 | .90057 | .30020 | .30325 | .30182 | +.00162 [−.02010,.02302] |

Per-panel grade W1/H1/NP500 11.48/10.07/16.56 CPU-s, 1.31/2.44/2.71 GiB peak RSS and .82/.92/1.39 GiB sampled anonymous. No transfer case for changing v13 at these slopes. A large deficit remains even restricting candidates to the listed source. These measurements cannot distinguish whether the native reader lacks useful features of the acquisition or the candidate distribution differs enough from the training proposals that scores require a separate correction. The panels have repeated development exposure.
