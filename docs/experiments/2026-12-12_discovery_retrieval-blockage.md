---
date: 2026-12-12
line: discovery
arm: retrieval-blockage
status: completed
result: "41296–98 W1, H1, NP500 same-formula opposite-source Shapley loss Duplex .405,.433,.462. Within answer formula and source RR@25 deficits vs v13 .428,.340,.472."
topics: inverse, eval-protocol, dev-panels
code: scripts/discovery/retrieval_blockage.py
scratch: data/tmp/discovery_retrieval_blockage_20261212/
---

## 2026-12-12: Attribution of observable and within-formula headroom

Search for Shapley found [21 Nov](2026-11-21_ranker_why-lightgbm-wins-by-feature-family-the-evidence.md) and [v34](2026-12-11_v34_activations.md). Formula displacement returned no matching early trajectory audit. [41284–89](2026-12-12_discovery_retrieval-early.md) early 6 versus late 24 trade-off on listed-only vs all proposals could be driven by source discrimination, or by cross-formula competitors. Compare score calibration opportunities on every historical owner independently using signed e1, e3, e6, e12, e24, Agree, Free and exact original v13 scores. W1/H1/NP500 definitions unchanged.

Canonical dedup after sorting with ik14 tie break. For each target literal that survives, count all higher-ranked canonical competitors in each of four categories by (same served formula, same listed/hypothesis source) versus that target. Decompose the gap between all-offer RR@25 and perfect rank on retained targets with the Shapley allocation over four categories (average marginal RR loss over 24 insertion orders). Record RR after allowing only same formula, only same source, or their intersection. Missing retained targets zero throughout. Measure matched-position native permuting within formula and source with the incumbent rank tie break. Compare each panel independently and compute paired family bands over v13 vs Duplex intersection-only and e6 vs e24 intersection-only contrasts. These are answer-conditioned diagnostics and cannot feed a serving feature, forecast or claim of unexposed performance. Record alias sensitivity. Predict at least half of raw shortfall on H1 and NP500 arises from different-formula competitors and a remaining ≥.10 RR v13 advantage on same source and formula. Expect e6 vs e24 sign ambiguous within that intersection.

CPUjob 2 CPUs 5 GiB 60s each .007 CPU-h, 1.4–3 GiB RSS, ~1.5 anonymous vs 41287–89 8–13.5 CPU-s for twice the sorting, .65 GiB imports and up to 3 GiB mapped release. Fixture 2 CPUs 3 GiB 27s .002 CPU-h for eight-order support and hand-computable contributions vs .6 GiB imports.

### 2026-12-12: 41294 fixture and 41296–98 exact loss decomposition

Two hand-computed checks passed including ties in contribution, truncation, missing and aliased answers. 0.57 GiB peak anonymous. Observed rankings have no (owner, canonical key) duplicates across 751,943 positions. All archived controls reproduced. Order is [W1](../../data/tmp/discovery_retrieval_blockage_20261212/w1.json) 4dd84e58befb1b209725d1936ff201cc87ee7a199f59f95179812fc0a9d0baad mixed, [H1](../../data/tmp/discovery_retrieval_blockage_20261212/h1.json) ad1afd7f08b9638260e711769ef1e4003e660c7f3dccc5e8f716c1d98747f06f, [NP500](../../data/tmp/discovery_retrieval_blockage_20261212/np500.json) dbe757358f0745d1c57b29ef217a6759f7c94cf5777c20efb1b623b410878932. 8.62/8.53/12.91 CPU-s and 1.36/2.45/2.84 GiB mapped RSS, mlq .83/.87/1.35 GiB anonymous.

| Model | Raw | Answer formula | Answer source | Intersection | Fixed original group positions | Retained |
|---|---:|---:|---:|---:|---:|---:|
| W1 v13 | .78051 | .78258 | .81609 | .81892 | .78051 | .94041 |
| W1 Duplex | .16614 | .16827 | .35475 | .39053 | .33280 | .94041 |
| H1 v13 | .55442 | .55795 | .62501 | .63487 | .55442 | .94156 |
| H1 Duplex | .04992 | .05069 | .22988 | .29454 | .20476 | .94156 |
| NP500 v13 | .83485 | .84984 | .86494 | .87728 | .83485 | .96400 |
| NP500 Duplex | .05358 | .05790 | .28712 | .40488 | .31947 | .96400 |

| RR lost | Same formula, same source | Same formula, opposite source | Different formula, same source | Different formula, opposite source |
|---|---:|---:|---:|---:|
| W1 v13 | .0827 | .0694 | .0051 | .0028 |
| W1 Duplex | .2607 | .4047 | .0643 | .0444 |
| H1 v13 | .1863 | .1853 | .0095 | .0060 |
| H1 Duplex | .2712 | .4332 | .1082 | .0790 |
| NP500 v13 | .0652 | .0443 | .0099 | .0097 |
| NP500 Duplex | .2133 | .4624 | .1254 | .1094 |

Prediction of mostly cross-formula losses was wrong. Same formula opposite source was largest for Duplex. Even after excluding everything outside the truth formula and source, Duplex minus v13 −.42839 [−.46876,−.38803], −.34033 [−.43271,−.24795], −.47240 [−.52315,−.42165]. Pass 6 minus 24 conditional on same source and formula −.00661 [−.02850,.01529], +.03556 [−.01281,.08394], −.00443 [−.03441,.02554]. All intervals simultaneous family 95% within panel, historical exposure. The three ranks under truth filters are diagnostic only.

### 2026-12-12: Independent review

The review verified category order, intervals, explicit zero credit on missing answers and that all allocations sum to retained minus raw RR within 6e−16. It also checked [41284](2026-12-12_discovery_retrieval-early.md) snapshot timing and all 60 original loss components.
