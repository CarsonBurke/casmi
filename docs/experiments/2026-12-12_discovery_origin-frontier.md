---
date: 2026-12-12
line: discovery
arm: origin-frontier
status: completed
result: "41848 v13 listed +1 W1 +.00102 [−.00640,+.00844] H1 +.03360 NP500 +.01736. Global W1 hindsight +.00351 vs correct route +.03491."
topics: eval-protocol, catalogue-prior, c3-absent-truth
code: scripts/discovery/origin_frontier.py
scratch: data/tmp/discovery_origin_frontier_20261212/
---

## 2026-12-12: origin-frontier (discovery)

[36399](2026-12-11_board_channel-limit.md) measured a global listing preference on Direct. [41489](2026-12-12_discovery_challenger-stress.md) H1 and NP500 gained .062 and .028 on control refitting v13 prices, apparently because paid truths are almost all listed. Search known-first found [A1](2026-11-20_legacy_macro-a1-known-first-simulated-like-for-like.md) with old W1 .484 vs .474 listed-first. V13 changes both proposal and ordering. Test the cost and upside of moving listing preference in the real v13 decision. Match all signed 25 representatives per owner, stable initial tie order. Count a listed key only if marked member and not written. Unknowns fall with generated. Compare a global nat shift +1 primary, ±.5, ±1, ±2, ±4, ±8, either source first. Cluster families 4096 draws with max bands. Compute an exact hindsight bound over all possible thresholds by accumulating each opposite-route truth crossing once, including ties. Also conditionally force the correct route per owner for a second upper bound. Stress historical masked weights .05 .15 .25 .35 .45. No claim about true absent share. H1 and NP500 measure only displacement. Predict +1 gains .003 W1, .015 H1 and .009 NP500. Forced listed first gains .027 member at cost .55 masked. Hindsight W1 gain <.009 fixed mix, >.025 at one extreme.
CPU fixture 3G 2 CPUs 35s .002 CPU-h ~.9 GiB RSS vs import .5. Three shared archive reads in sequence CPUjob 6G 2 CPUs 96s .013 CPU-h ~3.5 GiB RSS vs ~8–16 CPU-s and .8–1.4 anon each 41430–32. Threshold scan ≤36k changes. No GPU.

### 2026-12-12 · 41847/48

Stable tie, retained choices and no-truth fixture passes. Exact incumbent replay across all three. Shifts below in native score units. Each panel gets a simultaneous family interval over the displayed and preregistered contrasts. H1/NP500 have 131/131 and 478/480 listed paid truths respectively. These comparisons cannot predict transfer to a mixture with unknown catalogue coverage.

| Move | 607 listed-panel | 238 masked | W1 | H1 | NP500 |
|---|---:|---:|---:|---:|---:|
| -8 | -0.73141 | +0.11556 | -0.60436 [-0.64649, -0.56223] | -0.50116 [-0.60144, -0.40089] | -0.77024 [-0.80882, -0.73165] |
| -4 | -0.54324 | +0.11461 | -0.44456 [-0.47240, -0.41671] | -0.36890 [-0.44383, -0.29397] | -0.57258 [-0.60266, -0.54249] |
| -2 | -0.17337 | +0.09887 | -0.13254 [-0.15481, -0.11026] | -0.13645 [-0.17985, -0.09306] | -0.20587 [-0.23406, -0.17768] |
| -1 | -0.02868 | +0.05400 | -0.01628 [-0.02644, -0.00612] | -0.04029 [-0.06461, -0.01597] | -0.04425 [-0.05922, -0.02928] |
| -0.5 | -0.01153 | +0.01820 | -0.00707 [-0.01291, -0.00123] | -0.02129 [-0.03663, -0.00594] | -0.01265 [-0.02025, -0.00505] |
| 0.5 | +0.00703 | -0.02570 | +0.00212 [-0.00305, +0.00730] | +0.01480 [+0.00083, +0.02877] | +0.01034 [+0.00333, +0.01736] |
| 1 | +0.01199 | -0.06116 | +0.00102 [-0.00640, +0.00844] | +0.03360 [+0.01094, +0.05625] | +0.01736 [+0.00814, +0.02659] |
| 2 | +0.01840 | -0.19741 | -0.01397 [-0.02398, -0.00396] | +0.05674 [+0.02465, +0.08883] | +0.02579 [+0.01388, +0.03770] |
| 4 | +0.01892 | -0.42970 | -0.04837 [-0.06028, -0.03647] | +0.06408 [+0.03066, +0.09750] | +0.02791 [+0.01411, +0.04172] |
| 8 | +0.01893 | -0.52564 | -0.06275 [-0.07593, -0.04958] | +0.06550 [+0.03164, +0.09937] | +0.02685 [+0.01221, +0.04148] |
| listed_first | +0.01893 | -0.52739 | -0.06302 [-0.07624, -0.04980] | +0.06550 [+0.03164, +0.09937] | +0.02685 [+0.01221, +0.04148] |
| other_first | -0.73376 | +0.11556 | -0.60636 [-0.64888, -0.56384] | -0.50464 [-0.60567, -0.40361] | -0.77249 [-0.81123, -0.73375] |
| oracle | +0.02067 | +0.11556 | +0.03491 [+0.02532, +0.04449] | +0.06550 [+0.03164, +0.09937] | +0.03010 [+0.01679, +0.04341] |

W1 hindsight over 10,571 crossings at masked weights .05 .15 .25 .35 .45 yields +.00976 +.00351 +.00149 +.00287 +.00961 respectively. Under the fixed .15, the best interval starts above +.38103. Forced listing displaces .52739 on masked cases, compared with .01893 gained on members. The +1 move breaks even at a masked weight near .164 assuming both group means transfer. Do not infer the hidden rate from this experiment.

41848 11.64 CPU-s, 2.80 GiB RSS 1.35 anon. Grade d90b46e9. No Kaggle change.
