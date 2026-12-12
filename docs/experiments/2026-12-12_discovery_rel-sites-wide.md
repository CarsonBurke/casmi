---
date: 2026-12-12
line: discovery
arm: rel-sites-wide
status: completed
result: "38575 exposed 845. Expanding 48 to 63 restored 47,700 atom slots and changed 100 of 128 affected leaders. Mixed RR .166473 vs .165455, Δ+.001018 simultaneous [−.004287,+.006323]."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/rel_sites_wide*.py
scratch: data/tmp/discovery_rel_sites_wide_20261212/
---

## 2026-12-12 · Test the historical loss of attachment neighborhoods

Records searches for rel-sites and rel-live found [38525](2026-12-12_discovery_rel-sites.md) with 127 of 1,966,449 distinct receiver graphs over 48 sites and [38518](2026-12-12_discovery_rel-live.md) with 4,739 of the 34,387 historical drawings over 48. This is a sharp distribution shift. The latter lost 62,801 individual atom slots through merging, and 64,594 bond edges through internal contractions and adjacency limits. There are no unmatched historical drawings. Which loss reaches the reader's output?

Freeze the original score tapes before this intervention. Retain the 845 historical development acquisition groups and the 34,615 owner-key slots, including all 53 uncovered owners. Load the signed 48-site history. Use the same joint checkpoint and increase only the graph budget to 63 sites, the maximum supported by its six-bit local atom indices. Recover oversized drawings from the same source and overlay. Supply the signed unchanged bytes, with extra zero padding, for all original graphs at or below 48 sites. Account for every oversized drawing and any residual losses. The normalized site partitions, radius codes, architecture, costs, masks, scan inputs, price, physical positions and stable ordering are unchanged. The trained model has seen very few large graphs. The test mixes a recovery of detail with a changed size and site distribution. It cannot estimate a retrained large-graph effect.

Forecast at most 1,800 of 4,739 graphs still above the new cap, recovering at least 55% of the 62,801 merged atom slots. I predict +.002 mixed RR@25 and +.013 mean reciprocal rank on affected menus. Evidence over 581 historical families with the existing paired judge, preserving its 85% member and 15% masked weights. Include exact versus contracted cohorts, multiple scans, no known contacts, other standard cells and changes in top-25 offers and top one on the same frozen outputs. No model changes, exposed-history calibration or leaderboard inference.

Before runs. CPU fixtures via cpujob 2 CPUs 3 GiB 35s, forecast .002 CPU-h, .85 GiB RSS vs 1.8 CPU-s and .4 GiB import minimum. Historical input release 2 CPUs 4 GiB 57s, forecast .004 CPU-h, 2.6 GiB RSS incl mapped CSR and 1.1 GiB anonymous vs 3s and .8 GiB from verifying physical support and signed graph sources. Grade with 2 CPUs 4 GiB 42s, .004 CPU-h, 2.6 GiB RSS vs 5s and .8 GiB to verify keys, cells and compute paired intervals. One GPU scoring projection through mlq and gpuscope, 2 CPUs 3 GiB host and 4 GiB VRAM 29s, forecast 5–10 GPU-s, .0034 CPU-h, 1.9 GiB RSS and 1.6 GiB VRAM vs loading the verified graph payloads, checkpoint and CUDA at 2s and .85 GiB. The normal 48-site kernel already runs a 64-site block. Projection uses exactly the frozen comparison path at 63 sites. No training or approximation.

### 2026-12-12 · 38569 and 38573–38575

38569 passed nine fixtures at .46 GiB peak anonymous. [38573](../../data/tmp/discovery_rel_sites_wide_20261212/inputs/receipt.json) input `dd4018e9` used the same [38568](2026-12-12_discovery_rel-live.md) signed 48-site release `d3fc1a19` for [38560](2026-12-12_discovery_rel-reader.md) checkpoint family `14db3750` without changing any weights. All 4,739 affected drawings were resolved, 4,695 from the shared store and 44 from the signed overlay. They contribute 4,833 physical entries across 128 menus. The 63-site projection restores 47,700 of 62,801 merged atom slots and 49,174 of 64,594 missing edges. 1,561 graphs still need contraction. The untouched three smaller graphs with more than four neighbors retain their original approximation. Process CPU 4.805s, RSS 1.777 GiB, .980 GiB sampled anonymous.

[38574](../../data/tmp/discovery_rel_sites_wide_20261212/issue/receipt.json) issued `d688d066` in 2.166s including .505s setup, 4.647 CPU-s, 2.068 GiB RSS and 1.350 GiB anonymous. Device peak .357 GiB allocated, .633 GiB reserved and 1.3 GiB including the CUDA process. gpulog did not sample the job directly. Its enclosing ten-second device window averaged 32.8 W. One CPU with 2 GiB each of host and device capacity would suffice for this projection. [38575](../../data/tmp/discovery_rel_sites_wide_20261212/grade.json) verified the two frozen tapes, `ccda142d`. Process CPU 7.210s, RSS 2.454 GiB and 1.010 GiB anonymous. Total 2,623,395 bytes across all outputs.

All 717 unmodified menus retained identical molecular and outside logits. All 128 affected menus changed order, 100 changed first choice and 120 changed top-25 membership, displacing 800 positions. Mean absolute logit change was 2.3795 over slots of affected menus. Yet the number of correct firsts stayed 57, paid answers went from 634 to 636, and mean reciprocal rank on the affected 128 only moved +.00673. The broader contracted cell includes two extra menus with degree overflow only. Family-clustered 95% intervals below use the original judge. The primary mixture uses simultaneous intervals for three contrasts. Other cells are marginal and overlap.

| Historical cell | N | 48 sites | 63 sites | Δ RR | 95% interval |
|---|---:|---:|---:|---:|---:|
| 85/15 mixture | 845 | 0.16545 | 0.16647 | +0.00102 | [-0.00429, +0.00632] |
| v13_C1C2 | 607 | 0.15646 | 0.15747 | +0.00102 | [-0.00428, +0.00655] |
| c3 | 238 | 0.21644 | 0.21747 | +0.00103 | [+0.00021, +0.00219] |
| contracted_menu | 130 | 0.08828 | 0.09491 | +0.00663 | [-0.02128, +0.03820] |
| contracted_available_answer | 117 | 0.08819 | 0.09558 | +0.00739 | [-0.02372, +0.04288] |
| exact_menu | 715 | 0.18882 | 0.18882 | +0.00000 | [-0.00000, -0.00000] |
| np250 | 99 | 0.12228 | 0.12419 | +0.00191 | [-0.00174, +0.00734] |
| np_lowlit | 79 | 0.13020 | 0.14293 | +0.01273 | [-0.00436, +0.04403] |
| np_highlit | 349 | 0.09170 | 0.09071 | -0.00099 | [-0.00924, +0.00642] |
| heavy550_notwin | 79 | 0.07458 | 0.06971 | -0.00486 | [-0.03883, +0.03091] |
| pub | 234 | 0.07507 | 0.08107 | +0.00600 | [-0.00322, +0.01881] |
| e180 | 300 | 0.31527 | 0.31527 | +0.00000 | [-0.00000, -0.00000] |

The no-known-contact sensitivity changed +.00094 [−.00601,+.00788] simultaneous. Mean NLL decreased 8.593 to 8.410 and average probability of a miss .30644 to .29762, against .06272 observed. Both remain poorly calibrated. The topology intervention changes decisions substantially and moves average rank very little. The larger historical shortfall is on the fully represented menus, where the unchanged joint score is .18882 against Structure .21859. This intervention has no evidence about end-to-end retrieval, raw acquisitions, new training from longer graphs or public scores.
