---
date: 2026-12-12
line: discovery
arm: atom-mixedtriad
status: completed
result: "41759/71/72/73 internal intact .84568 withdrawn recovered .46016. At .25 prospective +.00836 [+.00405,+.01300] W1 −.00608 [−.01268,−.00064] NP500 −.00827"
topics: inverse, neural-ranker, generation, training-recipe
code: scripts/discovery/atom_mixedtriad.py
scratch: data/tmp/discovery_atom_mixedtriad_20261212/
---

## 2026-12-12: atom-mixedtriad (discovery)

[41736/44](2026-12-12_discovery_rival-three.md) added 332,748,644 K3 products and checked all 25.34M mixed positions. [41712](2026-12-12_discovery_atom-intervene.md) .641 intact, .661 recovered but incorrect generated proposals frequently lead. [41740](2026-12-12_discovery_atom-repriced.md) compares a conditional correction using the visible provenance of every candidate. Does the extra physical support of 41589 help against generated candidates that can share all lower-order cuts? Keep same calibrated 23-way problem as 41740 on all 72,152 examples. Use full event chemistry K3 as 41589. Predict internal intact .85, recovered .48, +.006 aggregate RR vs 41740. Secondarily .25 on existing history +.002 prospective +.008 W1 +.001 H1 +.002 NP500 −.003. Test omitting K3, decoupling endpoint identity, and role interventions as 41738. This comparison uses held families of the last learner only, with upstream nomination contacts possible across receiving folds.
Actual profile 96 + widest as 41705 6G host 23 GiB device 2 CPUs 78s 35 GPU-s .010 CPU-h 3.3 GiB RSS vs 7s+2.83s streaming + ~1.3s warmed training, 2.3 anon plus temporary merge. New widths 23 in K3 may compile like 41705.

### 2026-12-12 · 41754 profile

98 updates 6.03s with cold calls and captures, 17.38 CPU-s 2.98 GiB RSS 2.19 anon 18.78 device. L24/32 10.45/12.64 ms ×678/358. 25,416 updates expect 366 GPU-s .103 CPU-h 3.1 GiB RSS vs 294s replay plus 47s validation 9s startup. 7G host 22 GiB device 2 CPUs 507s. 5G host 9 GiB device 2 CPUs 55s issue ~18 GPU-s .006 CPU-h 3 GiB RSS vs 41659 12 CPU-s 2.1 anon. Held assay 6G 16 GiB device 2 CPUs 62s ~21 GPU-s .006 CPU-h 3.1 GiB RSS vs 41738 10 CPU-s plus 3s load 2.2 anon. Grade 5G 2 CPUs 51s .005 CPU-h ~2.6 GiB RSS vs 10s 1 anon.

### 2026-12-12 · Issued measurements

K2 41740 intact .84147 recovered .44498. Within the K3 fit joint minus omit is +.00807 historical, +.00226 prospective, −.00120 W1, +.00830 H1 and +.00498 NP500. Removing this evidence at inference changes the fitted input distribution. 25 restored first on prospective vs 7 on W1.

Fit 343.94s epoch 10 selected NLL 0.969905. Assay reruns view zero with batch 32 vs 8. Internal held families at the final learner. Pooled upstream receiving folds can share supervision. Oversampled withdrawals and held intact rows must be read separately.

Held RR in order prior, graph, global, joint, empty, rotated and before competition. Then paired joint minus prior and family SE, joint first and share selecting edits.

- all 4411 0.60694 0.61256 0.66740 0.80538 0.63868 0.74563 0.74073 | +0.19845 ±0.00605 | 0.69168 0.04557
- intact 3537 0.64441 0.65064 0.70722 0.84568 0.67447 0.78489 0.78236 | +0.20127 ±0.00635 | 0.75148 0.02516
- retained 3531 0.64519 0.65141 0.70804 0.84667 0.67521 0.78575 0.78323 | +0.20148 ±0.00636 | 0.75276 0.02521
- recovered 456 0.27062 0.27479 0.31889 0.46016 0.30665 0.40030 0.37571 | +0.18954 ±0.01317 | 0.17325 0.21053
- control 418 0.65673 0.65881 0.71067 0.84096 0.69804 0.79015 0.78666 | +0.18423 ±0.01719 | 0.75120 0.03828
- natural 5 0.20988 0.21742 0.24635 0.29524 0.24333 0.30427 0.30152 | +0.08535 ±0.03784 | 0.00000 0.00000

Held 14.22 CPU-s 2.69 GiB RSS 1.96 anon 12.04 device reserved.


**mixedtriad** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.006078 [+0.000071, +0.013089] 7/11
- prospective +0.008364 [+0.004051, +0.013000] 8/25
- w1 -0.006082 [-0.012675, -0.000635] 12/7
- h1 -0.000558 [-0.006958, +0.007863] 0/1
- np500 -0.008268 [-0.015742, -0.001708] 6/1

fit 346.11 CPU-s 2.98 GiB RSS 2.20 anon 18.78 device reserved.
issue 10.52 CPU-s 2.94 GiB RSS 2.07 anon 2.25 device reserved.
grade 9.45 CPU-s 2.56 GiB RSS 1.08 anon.

