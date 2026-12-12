---
date: 2026-12-12
line: discovery
arm: atom-race
status: running
result: unknown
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
