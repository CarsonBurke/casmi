---
date: 2026-12-12
line: discovery
arm: atom-race
status: completed
result: "41336 corrected vs naive RR@25 history +.03637 [.00974,.06299], prospective +.07454 [.05382,.09526], W1 +.01129 [−.00423,.02682]. Corrected .25 vs v13 −.00585 [−.01543,.00373]."
topics: inverse, architecture, neural-ranker
code: scripts/discovery/atom_race.py
scratch: data/tmp/discovery_atom_race_20261212/ and discovery_atom_naive_20261212/
---

## 2026-12-12: atom-race (discovery)

Records searches threshold sampling, inclusion probability and sampled softmax located [39469](2026-12-12_discovery_fit-prior-exposure.md), [39872](2026-12-12_discovery_crossfit-mass.md) and no previous threshold correction of the following form. [41290](2026-12-12_discovery_atom-uniform.md) costs 104s and improved .51068→.61329 internal vs forced leaders. Is that because of inclusion bias or because hard alternatives harm optimization?

[Conditional rival sampling](../ideas/conditional-rival-sampling.md). Give each candidate independent exponential clock rate w = rank^−.85 based only on the OOF menu's native teacher. Include the truth, draw the first seven other arrivals, observe t the eighth other arrival. For candidate y among these eight, the joint density of this unordered subset and t given y equals

    product over included i except y of (1−exp(−t w_i))
    × exp(−t sum of excluded rates) × sum of excluded rates.

The outside factor is independent of y. In the training softmax subtract log(1−exp(−t w_y)) from each candidate score. If no arrivals excluded, use t infinite. Exact conditional likelihood given the menu and fixed rates, even though the gradient differs from full-list CE. No score correction at inference. Slot order is immaterial. Use unchanged positive-pair and ion reconstruction objectives. Naive intervention on identical samples drops the subtraction. Keep [validation, metric and issue rules](2026-12-12_discovery_atom-menu.md), 24 epochs, joint minimum NLL. Predict corrected .625 and naive .582 internal, corrected history .226, prospective .46 and W1 member-only conditional .34. Predict historical .25 group-mass effect +.002, prospective +.006 and W1 −.003. Require positive on all for deployment.

Run fixtures first, .002 CPU-h and .6 GiB RSS vs imports ~.4 GiB, 2G two CPU 22s. Existing warm profiles from 41290 with added once-per-epoch draws on ~8M random numbers and gather per step. Estimate 106 GPU-s each arm .031 CPU-h, 2.7 GiB RSS vs 1.8 GiB anon + mapped pages and 26s dense compute +5s loading. 4G host 11 GiB device 2 CPUs 139s. Per arm same release and grading as 41293/95, 9 GPU-s .003 CPU-h 2.5 GiB RSS vs 4s staging 1.6 GiB anon, host 4G device 5 GiB 19s. Grade 2 CPUs 4G 32s .006 CPU-h 2 GiB RSS vs .93 GiB anon and loading.

### 2026-12-12 · Runtime accounting

41305 two fixtures passed. 41306 selected e24 .65065 at 105.11s 2.60 GiB RSS 1.83 anon 8.24 reserved. 41313 e7 7.66s under concurrent 41316 compared with 3.55s in isolation, 14.14/17.38ms on the two dominant widths, consistent with GPU sharing. With 17 remaining passes and five remaining validation checks at similar contention, expect 193s wall instead of 106s. Set the guard to 221s. No training change.

### 2026-12-12 · Paired family read

41314/15 and 41326/28 individual list grades sealed. Follow up the standalone and group-preserving .25 contrasts vs 41313 and 41290, using historical, prospective and W1 8,192 draws, max-t within each. Selected after seeing individual aggregates. Compute paired differences of global and joint, and difference of local effects to distinguish improvements in the shared trunk from additional value of local terms. Expect +.036 historical, +.075 prospective, +.011 W1 raw over uncorrected. 2 CPUs 4G 42s .006 CPU-h, RSS ~2.0 GiB vs .9 anon and label loading floor (~8s). Require full replay of the six signed logit arrays per pair before grading.

### 2026-12-12 · 41306, 41313 and 41336

The rate uses the joint OOF menu score (menu.price), not its separate native-only field. Identical draw code and randomness schedule, all 24 width censuses equal. No per-draw digest, so exact identities are not independently proven. With correction, joint e24 internal RR@25 .65065 vs uncorrected .55420, global .57364 vs .55794. 41313 186.58s, 1.77 GiB anon, 8.24 reserved. [41314/15](../../data/tmp/discovery_atom_menu_20261212/race/grade.json) and [41326/28](../../data/tmp/discovery_atom_menu_20261212/naive/grade.json) selected epoch 24. Raw scores below. The last column is the change over the original 40569/70 or W1 when adding the corrected score with weight .25 at fixed formula and source mass.

| Panel | Naive | Uniform | Corrected | Added .25 |
|---|---:|---:|---:|---:|
| History 845 | .18900 | .21261 | .22536 | +.00010 [−.01207,.01227] |
| Prospective 1,438 | .40565 | .44566 | .48019 | +.01122 [.00261,.01984] |
| W1 845 | .05076 | .05287 | .06205 | −.00585 [−.01543,.00373] |

Corrected among 571 reached member answers against member offers alone .32662. The correction helps ranking and worsens retained NLL versus naive in all three panels, respectively 4.897→5.427, 2.908→2.969, 6.325→7.250. In particular the graph-only submodel does not condition on the measurements behind selection, and shortlists are themselves selected. Exact sampling math does not imply calibration.

41332 rejected a signed increment outside the permitted [0,1] range. [41336](../../data/tmp/discovery_atom_menu_20261212/race/paired_naive_uniform.json) recovered the difference in local effects via a linear change of coordinates, undoing the scale on contrasts and intervals. 17.95 CPU-s, 2.48 GiB mapped RSS and .97 anon. Paired post hoc comparisons use simultaneous intervals over ten contrasts per panel. Joint vs naive as in headline. Change in local contribution (joint minus global) +.04389 [.01635,.07143] historical, +.06547 [.04465,.08630] prospective, +.00540 [−.00717,.01798] W1. Corrected joint over uniform +.01275 [−.01062,.03613], +.03453 [.01443,.05463] and +.00919 [−.00596,.02433]. None of the between-run changes of .25 additions resolves. Keep corrected sampling for reader study. No deployment.
