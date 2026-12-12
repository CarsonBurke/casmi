---
date: 2026-12-12
line: discovery
arm: rel-live-swap
status: completed
result: "38597 exposed 845 mixed RR@25. Original .165455 vs donor .154916, Δ+.01054 [−.00193,+.02301] simultaneous. Only two moved owners preserve composition. Best uniform attenuation oracle .18922, owner-specific .25323."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/rel_live_swap*.py, tests/test_discovery_rel_live_swap.py
scratch: data/tmp/discovery_rel_live_swap_20261212/
---

## 2026-12-12 · Is spectral evidence useful to the conditional reader on its own?

[38571](2026-12-12_discovery_rel-live.md) saw joint .165455 against native .182112 and graph prior .183317 on the 845 exposed historical menus with 34,615 candidates. [38384](2026-12-12_discovery_unified-swap.md) swapped proposed candidates. Here freeze assignment, native scores, all graphs, fit, every owner and menu. Replace only the set of 96 input tuples and its mask with another owner's entire measured projection. Use the minimum sum of absolute log precursor differences over a derangement within strata having the same instrument, adduct and collision-energy count on each scan, preserving all scan counts, adducts and polarities. Singleton strata stay fixed. Before attaching labels verify exact, bitwise negative controls and rank outputs. Within a stratum donors are used exactly once. No chemistry labels in assignment. After scoring, use the original query inventory in the judge to measure what fraction could have been matched by exact composition with and without the same acquisition constraints. Report outcomes where mass matching actually preserves composition. Otherwise the loss can include sensitivity to the changed composition. Use connected components joining the historical family clusters to their donor families to account for dependence.

I predict at least 720 moved owners and fewer than 80 sharing true composition after the swap. Expect original minus donor +.016 mixed RR@25 and +.03 in pair win rate at fixed observed composition and count, even though the graph prior performs better on average. Expect the two rankings still to agree on at least 40% of firsts. Preserve all missing owners and historical mixed weights of .85 members and .15 masked. Never calibrate to these outcomes or claim a public score.

Second read. [38456](2026-12-12_discovery_structure-envelope.md) exhaustively counted the optimum achievable across ratios of the original two response channels. Bound every uniform attenuation of the new correction in one model by looking at all score crossings between its actual signed logits and its own uncorrected search prices. Use the exact FP32 input values and rational crossing positions, including lexical ties. Discard weights that maximize this answer-assisted bound. Compare the maximum over all common attenuations with the larger maximum achievable by choosing a separate weight per query. I predict joint can attain at most .195 with any common reduction and at least .23 per query. Measure the same upper bound after swapping the reader's ions and for CE and graph prior. Separately compare relative changes in adjacent candidates in native-price order. Agreement with the ion-free arm and the wrong-ion arm after centering is diagnostic of shared priors, which could arise through memorization or generalization. No score fusion or selection.

CPU fixtures through cpujob 1 CPU 3 GiB 31s, expected 3–7 CPU-s (.002 CPU-h), .98 GiB peak RSS vs 1.7s and .5 GiB for imports. GPU via mlq priority 2 and gpuscope 3 GiB host 4 GiB device 2 CPUs 29s, expected 3–7 worker GPU-s, 5–10 CPU-s (.0028 CPU-h) and 2.1 GiB RSS vs 1.9s, 1.1 GiB RSS for imports, hashes and CUDA initialization and <.5s model arithmetic, .6 GiB reserved. One full frozen score issue, no training. Grade through cpujob 2 CPUs 4 GiB 48s. Forecast 11–24 CPU-s (.0067 CPU-h), 2.4 GiB peak RSS vs 6s and .9 GiB for signature, rank, crossing and cohort checks. No reserve or competition inputs.

### 2026-12-12 · Physical pairing and sealed predictions

38587 passed two matching fixtures, .49 GiB anonymous. [38588](../../data/tmp/discovery_rel_live_swap_20261212/receipt.json) d12f538c exchanged 646 owners within 295 observable acquisition strata. The 199 singleton owners remain fixed. Median per-scan absolute log(m/z) gap on changed owners .03268, 10th/90th percentiles .00277/.37161, so this intervention cannot generally isolate same-composition inference. Worker 1.986s including .499s setup. 4.471 CPU-s, 2.050 GiB process RSS, 1.357 GiB anonymous, .322 GiB device allocated and .568 reserved. Test the linked-family and possible-composition functions at the original fixture limits before grading. Report conditional correction agreement from the query-centered issued logit minus learned-scale native score. Compute per-owner Pearson correlation and adjacent price-order sign concordance between joint and the other three corrections. Keep recipient-only intervals for comparison with 38571 and use the linked analysis for the paired swap inference.

### 2026-12-12 · Which differences survive exchanging the evidence?

38596 passed four fixtures in 3.47 pytest seconds with .48 GiB anonymous. [38597 grade](../../data/tmp/discovery_rel_live_swap_20261212/grade.json) 624289bd verified bitwise score and miss parity on the 199 controls. 646 moved versus ≥720 predicted. Only 54 owners have another with identical composition. Two have a partner after conditioning on acquisitions and both exchanged. Even dropping acquisition constraints, zero have a same-composition partner in a different family. The [receiver intervention](2026-12-12_discovery_rel-switch.md) can isolate composition better.

Mixed RR@25 .165455→.154916 with original minus donor +.01054 versus +.016 predicted. Linking donor and recipient families leaves 257 components, the largest with 307 owners. The linked percentile 95% interval [+.00080,+.02544] and simultaneous interval [−.00193,+.02301] disagree about the sign. Using 581 recipient families alone gives [−.00247,+.02373] percentile. Among 646 changed owners unweighted RR .18934→.17613. Members .15646→.14542, masked .21644→.20873. Across 845 owners, firsts 57→48, top 25 634→619, mean negative log likelihood 8.593→8.677 and mean miss probability .306→.299. The 3,841 fixed formula and count comparisons over 713 owners gave .65649→.63765, difference +.01885 versus +.03 predicted. The constraint concerns the two candidates in each comparison, while the two sets of ions generally had different source compositions.

The first choice changed on 431/646 exchanges, leaving 33.3% agreement versus ≥40% expected. Joint multiplies the native price by 1.01181. After subtracting this term and centering by menu, the joint correction correlates .60443 with the donor correction and agrees on .70087 of adjacent signs. Correlation and sign concordance with the graph prior were .30816 and .57838, with CE .47450 and .64340. The correction can depend on shared native prices, graph chemistry and acquisition, so these results alone cannot diagnose chemical memorization.

| Reader | Correction RMS / scaled price RMS, 10th / 50th / 90th percentiles | Crossings | Uniform bound | Per-owner bound | Answers dominated at both ends / 792 |
|---|---|---:|---:|---:|---:|
| Joint | .502 / 1.418 / 3.105 | 8,701 | .189217 | .253228 | 657 |
| CE | .943 / 2.041 / 4.581 | 9,264 | .190643 | .258264 | 635 |
| Graph prior | .656 / 1.743 / 3.848 | 8,280 | .199682 | .263663 | 654 |
| Donor | .496 / 1.421 / 3.158 | 8,712 | .185992 | .246288 | 667 |

Both joint bounds satisfied the prediction. Answers determined the maximizing attenuation, so neither bound is an evaluation of a deployable policy. Within [0,1] even the best common correction gains just .00710 over .182112, short of the .220 target. The gap to the owner-specific bound motivates training corrections for incremental evidence conditioned on native confidence. 38597 used 9.199 CPU-s, 2.365 GiB process RSS and .941 GiB anonymous. Retained receipt, tape and grade total 210,686 bytes.
