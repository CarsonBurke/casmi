---
date: 2026-12-12
line: discovery
arm: v13-source-impact
status: completed
result: "41156 W1 845. At .25 native, raw −.006426, channel-mass-preserved −.006273, channel mass only −.000036. Hypothesis-only rank permutation +.000544 simultaneous [−.000553,.001642]."
topics: decision-layer-2q, inverse, writer
code: scripts/discovery/v13_source_impact.py, tests/test_v13_source_impact.py
scratch: data/tmp/discovery_v13_source_impact_20261212/
---

## 2026-12-12: Separating the sign of within-source and channel-level likelihood corrections

Search for v13 within-source found [v13-weights](2026-12-11_discovery_v13-weights.md), [release features](2026-12-11_discovery_release-features.md) and [v13-ko-rank](2026-12-11_discovery_v13-ko-rank.md). [41123](2026-12-12_discovery_retrieval-v13.md) on 845 W1 owners and 421,417 paid rows found that .25 Duplex added directly loses .00643 mixed against public v13 on the historical release. Two mechanisms remain confounded. Native evidence could misprice the entire class of generated hypothesis relative to listed members or it could misorder candidates inside each source. Preserve the incoming mass of each of v13's two channels over its strongest 25, exactly v13's denominator. The log partition change added alone to each old row measures shifts of the source odds. The rest changes only the conditional likelihoods. Also freeze every channel position by assigning the old score order to the new ordering within it, separately to members or hypotheses. All transformations are read-only from source, literal tie key, incoming logits and frozen Duplex. Expect .25 normalizing improves the raw comparison by .003, conditional-only remains slightly negative, hypothesis-only permutation gains .001, member-only loses .003. Anchor values .125/.25/.5 and correct all primary comparisons by simultaneous intervals. Log any cross-source rank changes even under source permutation (exact old ties). Count full metric keys, not aliases. No fit. This overlapping historical panel has known v13 and Duplex exposure. No public inference.

One file fixtures 2 CPUs 2 GiB ~.0015 CPU-h .6 GiB RSS vs .3 GiB NumPy and fixture interpreter. Full paired ranking 2 CPU 3 GiB .005 CPU-h 1.6 GiB RSS/1.2 anonymous, comparable 41123 6.52 CPU-s 1.27 GiB RSS plus 3 x 421k segmented updates and 12 independent top-25 orders. Floor .0015 CPU-h for 421k signed reads, Tims ties and 8192 family draws. No GPU. Keep only aggregate receipts and hashes.

### 2026-12-12: Source mass and source order

41155 passed two fixtures. [41156](../../data/tmp/discovery_v13_source_impact_20261212/result.json) 300e51a5716681175d381c00a19d41716ddf09f0122641c950b51925230ab583, all 421,417 distinct owner-metric pairs retained. Historical 845/845 control RR exact, .85/.15 mix .780506. For the primary .25 slope the simultaneous intervals cover 21 contrasts.

| Intervention | Mixed change | Simultaneous interval | C1+C2 | C3 | Changed leaders | Channel changes at rank one |
|---|---:|---:|---:|---:|---:|---:|
| Full additive | −.006426 | [−.014510,.001657] | −.008132 | +.003237 | 35 | 16 |
| Preserve channel masses | −.006273 | [−.015209,.002662] | −.007874 | +.002794 | 24 | 3 |
| Change channel masses alone | −.000036 | [−.004349,.004277] | −.000545 | +.002850 | 15 | 15 |
| Preserve slots, rerank members | −.003977 | [−.012200,.004245] | −.004679 | .000000 | 19 | 0 |
| Preserve slots, rerank hypotheses | +.000544 | [−.000553,.001642] | .000000 | +.003630 | 2 | 0 |
| Preserve slots, rerank both | −.003433 | [−.011757,.004892] | −.004679 | +.003630 | 21 | 0 |

The .25 mass-preserving correction compared with full additive gives +.000153 [−.003852,.004158]. The historical damage remains when source odds are fixed. C1 score drops .01823 from member permutation alone. At .25 the conditional hypothesis permutation won one first and lost none, increasing NP C3 by .001742 and E180 C3 by .004929. That small gain is unstable, with mixed +.000052 at .125 and −.000495 at .5. The exact source positions survived all three .25 permutations. This exposure does not justify promoting Duplex as a raw additive correction. A calibrated signal specific to actual disagreements remains possible. 9.23 CPU-s 1.284 GiB process RSS and .790 anonymous, zero GPU. No further asset.
