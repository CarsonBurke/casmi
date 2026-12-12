---
date: 2026-12-11
line: v33
arm: response-edit-read
status: completed
topics: eval-protocol, forward-model, shortlist, shortcut-leakage
result: "190 strict cross-channel duels. Physical swaps −.02650 RR25, edit-corroborated −.01958 [−.03137,−.00966]. Only 1 of 2,882 predicted moved-bond peaks exclusive. 461 within-channel corroborated −.01965."
---

## 2026-12-11: response-edit-read (v33)

### 2026-12-11 · Frozen physical attribution on Direct decisions

The [response edits](2026-12-11_v33_response-edit.md) differ across 58.23% of transfer peaks. Just 13.31% carry any contrast in group-supported loss series, down from 25.86% on paired data. [Physical correction](2026-12-11_v33_physical-correction.md) found raw FoldA scores reach .84004 on 261 balanced near pairs, with gains from shared intensity terms. [Transfer](2026-12-11_v33_response-transfer.md) separately identified substantial exposure and damage from the older local direction read. Test whether a source-blind physical preference can safely overrule Direct when supported by changed chemistry. This is mechanism analysis on previously used development questions. No training or tuning, no new acquisitions, reserved input or candidate additions.

Bound inputs are [3,499 transfer duels](../../data/tmp/v34_transfer_20261211/receipt.json) 0165946e, [32 edit channels](../../data/tmp/v34_edit_transfer_20261211/receipt.json) c30f3551 and [16 observed plus 4 global physical channels](../../data/tmp/v34_physics_transfer_20261211/receipt.json) 8e8652b2. Use the signed response_transfer strict gate with Forward closure. Analyze all 190 admitted cross-channel formula leaders and all 461 within-channel pairs separately. Include every direct owner in the .85/.15 exact RR25 mixture. Show the cross subset where the current rank-1 catalogue candidate could be overtaken by a lower generated one. Also report the reverse source ordering and same-channel catalogue and generated contests. Abstain on ties. Positive score means incumbent after unflipping the canonical rows. Preserve the full Forward score even on a vote with no selected ion.

Exact additive decomposition is mean over scans of the difference in global ll_fwd. Measured peak contribution is w_safe times peak_ll, summed within scan. Keep unselected ll_obs and absent mass separate. A predicted intensity needs a match, positive p_pred and observed weight. Separate support on both candidate columns from exclusive support on one, and report the residual neither group. Flag cases where shared-ion physical preference favors a poorer absolute log-intensity fit, and exclusive-ion matches with measured weight at least 8× the predicted intensity. These are predicted supports in a single query. No second spectrum.

Reconstruct exact moved attachment alternatives on the stored graphs with the [marked bridge certificates](2026-12-11_discovery_frontier-ions.md). Use the matching ion lanes to identify measured witnesses severing the changed bond, distinguishing retained substituent versus original core and one versus multiple cuts. Keep all symmetric alternatives and separately count peaks where every witness requires a changed bond. Also analyze changed local bond neighborhoods by cut depth, short transfer contacts, and hydroxyl, NHx, carbonyl, carboxyl-like, heteroatom methyl and methoxy loss series. A structural witness does not prove the decoder used that fragmentation. Altered classes and series can overlap. For each channel quantify directional AUROC among contested pairs, the number of correct and wrong physical decisions reversed when its whole measured-peak term is subtracted at fixed weights, and the resulting RR change. No independence claim for overlapping deletions.

Compare the full frozen score with Direct and one fixed corroboration rule. Promote only if the global physical preference and net physical contribution from corroborating peaks both prefer the challenger. Require the physically favored side of such a peak to have an altered-bond or measured loss-series witness absent on the other side (1e−6 threshold), with positive predicted support. Include local altered bonds, exact moved bonds and either direction of the six observed loss series. Give cuts-only and loss-only gate diagnostics separately. Use 4,096 common family bootstrap draws for the full and combined corroborated contrasts. Do not select a rule using these grades. Predict shared peaks are more often decision-changing than exclusive ones, and that corroboration reduces absolute damage but still loses to Direct on the cross-primary policy.

Scripts scripts/v33/response_edit_read*.py. Aggregate-only temporary data/tmp/v34_edit_read_20261211/report.json. Synthetic private graph and ranking fixtures via cpujob 2 CPUs, 2G, 51s limit. Budget 4–22 CPU-s (.0061 CPU-h) against ~2 CPU-s import plus JIT, ~.8 GiB RSS against .45 GiB floor. Single diagnostic via cpujob two CPUs, 4G cap and 73s limit. Expect 7–34 CPU-s (.0094 CPU-h) and ~1.7 GiB RSS (.9 GiB anonymous). Minimum ~3 CPU-s and .6 GiB for array authentication, cached graph reads, aggregations and the common family resampling. Zero GPU.

### 2026-12-11 · Frozen controls before transfer

36815 passed all five fixture tests, .50 GB anonymous and .51 GB resident. They include a symmetric dihydroxybenzene move, ambiguous competitor path, high atom mask, reversed candidate and physically informative empty selected scan. Also require aggregate global preference agreement with the signed forward array in the frozen final predictions dbe1d2cb. Reuse the above single-read budget.

### 2026-12-11 · Transfer outcome

36818 ran [the diagnostic](../../scripts/v33/response_edit_read.py) and [exact movement reconstruction](../../scripts/v33/response_edit_read_sites.py). [Aggregate read](../../data/tmp/v34_edit_read_20261211/report.json) SHA-256 6786b240421fab6a109c3001eb87dd4561cb1e23330b246fd9a4a52d6df15fd4. All 3,499 global preferences matched the frozen array including override signs. Full physical equals selected shared, exclusive, neither, other observed and absence contributions to 1e−11. 4.17 CPU-s process including imports, 1.83 CPU-s measured scope, 1.17 GiB peak RSS and .55 GiB anonymous. The warm certificate and physical joins only needed the strict union of 651 pairs for localization. One pass on cached arrays. No GPU.

#### Actual score swaps

Across all 845 Direct questions and 581 resampling families, the primary cross-channel mask admits 190 scored duels. Among these the correct answer leads 130 duels and trails in 22. Within channel 461 duels include 172 correct leaders and ten recoveries available. Uncontested pairs remain in the score replay. Benefit and cost are fixed-population .85/.15 RR25. Each row is a separate intervention against Direct. The corroboration arm requires net supporting evidence from the edit-conditioned peaks before accepting a physical override. No ordering change on ties.

| Intervention | Flips | Recover | Harm | Benefit | Cost | Δ vs Direct [95% family interval] |
|---|---:|---:|---:|---:|---:|---:|
| Cross, raw physical | 72 | 16 | 37 | .00605 | .03255 | −.02650 [−.04255,−.01340] |
| Cross, corroborated | 49 | 9 | 26 | .00363 | .02321 | −.01958 [−.03137,−.00966] |
| Within, raw physical | 195 | 6 | 52 | .00268 | .04310 | −.04042 [−.05753,−.02675] |
| Within, corroborated | 105 | 4 | 26 | .00233 | .02198 | −.01965 [−.03116,−.01072] |

Corroborating changed cross RR by +.00692 [.00080,.01546] vs raw, simultaneous interval [−.00088,.01873] across the six registered contrasts. Within, +.02078 [.01213,.03169], simultaneous [.00990,.03563]. Both remained below Direct. Diagnostic cut-only gates lost .01846 cross and .01778 within. Loss-only gates flipped 17 and 40, losing .00486 in each policy. Fewer changes reduce absolute cost even with poor discrimination.

In 138 cross duels the catalogue incumbent was the overall #1 and faced a generated challenger. The 100 correct incumbents put .09018 at risk and the 20 true challengers offered .00768. Physical promoted 16 true generated structures and displaced 34 correct catalogue leaders, losing .02555 net. Corroboration rescued nine, harmed 23 and lost .01863. With generated leaders (46 cross duels), both rules harmed three and helped zero. Within catalogue pairs (279), raw helped four and harmed 46. Corroboration helped four and harmed 23. Within generated pairs (182), raw helped two and harmed six. Corroboration helped zero and harmed three. Incumbent-priority error rates and weighted costs both matter to a promotion decision.

#### Localized evidence

AUC compares the signed physical contribution on correct Direct leaders versus recoverable challengers. All contested duels in that policy enter, with absent terms tied at zero. Fix/break counts describe omitting the entire contribution of peaks with that witness from the full physical margin while preserving absence scores and every other peak. They describe pair decisions, not independent training examples. Rows overlap. One measured ion can admit several fragmentation paths. No physical posterior attribution to the individual path is assumed.

| Measured peak subset | Cross peaks | Cross AUC | Cross fix / break | Within peaks | Within AUC | Within fix / break |
|---|---:|---:|---:|---:|---:|---:|
| Altered local bond, shared predictions | 8,667 | .836 | 10 / 26 | 18,516 | .690 | 9 / 22 |
| Altered local bond, exclusive | 378 | .513 | 1 / 1 | 1,097 | .447 | 4 / 3 |
| Exact moved bond, shared | 2,881 | .577 | 7 / 10 | 4,654 | .610 | 6 / 12 |
| Exact moved bond, exclusive | 1 | .504 | 0 / 0 | 0 | .500 | 0 / 0 |
| Group-supported series, shared | 2,753 | .770 | 2 / 8 | 5,283 | .672 | 3 / 4 |
| Group-supported series, exclusive | 58 | .485 | 0 / 1 | 143 | .452 | 0 / 0 |

Overall cross AUC was .815 for the global physical margin, .829 on shared contributions and .517 on exclusive contributions. Within, .651, .665 and .444. Removing shared peaks fixed 14 cross decisions and broke 36 (within 16/27). Removing exclusive predictions changed just two (1/1), within eight (5/3). The ≥8× underprediction subset changed zero cross and three within (1/2). Removing shared peaks where physical favored the poorer absolute log-intensity fit fixed two and broke three cross decisions (within 1/6). Presence of such peaks alone does not identify the failure.

[Marked bridge certificates](../../scripts/discovery/frontier_ions.py) identified 63 cross and 134 within exact one-end pairs, 41 and 88 with unique directed assignments. No clipped labels. Among 60 contested cross one-end moves the physical score erred 26 times, including 24 harmful promotions. Shared moved-bond contributions here attain .680 incumbent AUC. An exclusive marked peak occurs on one contested pair. Among 73 contested within one-end moves the physical score erred 21 times and shared marked peaks attain .732 AUC. No exclusive marked peak. The high physical error rate concentrates among exact one-end moves in the catalogue #1 cross subset, 22/46 contested with marked peaks against 16/74 others. This is a conditional association in selected pairs.

| Exact witness | Cross fix / break | Within fix / break |
|---|---:|---:|
| One cut retains moved group | 0 / 2 | 0 / 2 |
| One cut retains original core | 2 / 2 | 0 / 4 |
| Multiple cuts retain moved group | 1 / 3 | 3 / 4 |
| Multiple cuts retain original core | 6 / 6 | 5 / 14 |
| Every feasible path cuts a marked bridge | 2 / 0 | 0 / 1 |

The last row means every matched 64-lane path on at least one candidate requires such a cut. Its two cross corrections represent +.00140 RR and its one within loss −.00032. Sparse, overlapping post-hoc effects are uncertain. In the broader local neighborhood read, dropping one-, two- and three-cut contrasts fixed/broke 2/9, 6/15 and 11/23 cross decisions. Within the same deletions gave 5/4, 3/9 and 14/21. No single depth explains the gap.

| Shared intensity with site-specific loss | Cross contested / physically wrong | Cross fix / break | Within contested / physically wrong | Within fix / break |
|---|---:|---:|---:|---:|
| OH → water | 57 / 14 | 0 / 2 | 63 / 21 | 1 / 2 |
| NHx → ammonia | 20 / 8 | 1 / 0 | 22 / 5 | 0 / 2 |
| Carbonyl → CO | 61 / 11 | 2 / 6 | 69 / 23 | 3 / 0 |
| O=C–O → CO₂ | 30 / 6 | 0 / 1 | 37 / 10 | 0 / 0 |
| Heteroatom methyl → CH₃ | 37 / 5 | 0 / 2 | 35 / 10 | 0 / 2 |
| Methoxy → methanol | 22 / 3 | 0 / 0 | 21 / 3 | 1 / 2 |

The carbonyl deletion changes direction between the two tasks (−.00238 cross, +.00321 within). In the catalogue #1 cross subset OH series appear on 47 contested pairs, 12 physically wrong. NHx appears on 13 with seven wrong, but deleting those peaks fixes just one. A group-supported difference often coexists with error while contributing too little to change it. The data favor modeling relative intensities on shared products and the cost of displacing a selected incumbent. They provide little evidence for using the presence of a moved-bond or loss-series witness as permission to promote. These analyses use selected development decisions, with no exposure to the separate reserved questions.
