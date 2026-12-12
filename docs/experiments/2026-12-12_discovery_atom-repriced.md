---
date: 2026-12-12
line: discovery
arm: atom-repriced
status: completed
result: "41740/56 .64441→.84147 intact, .27062→.44498 withdrawn. 41755/57 W1 −.00272, prospective +.00503, H1 −.00658, NP500 −.00705."
topics: inverse, neural-ranker, training-recipe, generation
code: scripts/discovery/atom_repriced.py
scratch: data/tmp/discovery_atom_repriced_20261212/
---

## 2026-12-12: atom-repriced (discovery)

Search rival-offset found [37863](2026-12-11_discovery_rival-offset.md) held libraries +.0005 for nested offsets, [41716](2026-12-12_discovery_rival-mask.md) common native prices bias first choices toward generated structures. A constant intercept removes all but one held generated first on withdrawn questions. Use [conditional offsets](2026-12-12_discovery_mask-offset.md) fitted without validation or the recipient family fold, reproducing 39785 DB logit gaps, in the complete paired [41712](2026-12-12_discovery_atom-intervene.md) network. No other change to held masks, exposure, training selection, costs or deployment. Can this model decide when measured evidence should displace a good DB answer? Predict intact RR .83 recovered .36 raw, gains over conditional offset .17 and .15. Predict better intact and worse recovered than uncalibrated training. .25 native anchor update history +.002 prospective +.004 W1 +.002 H1 .000 NP500 −.002. Same five exposures, no new independent panel. Also measure physical lookup cancellation. Assay 'native' now means the actual starting price used in the model, here conditional.
Fit path identical to 41712 (L24/32 ~10/12ms) plus reading ~6 MiB and verifying addresses. Expect 344 GPU-s .097 CPU-h 3.1 GiB RSS vs 280s training, 42s validation, 7s setup 2.1 anon. 6G host 17 GiB device 2 CPUs 501s allowing overlapping jobs and transient page cache at load. Issuer 5G 8 GiB device 2 CPUs 54s 17 GPU-s .005 CPU-h 3 GiB RSS vs 12s CPU 2 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs ~10s 1 anon. Held assay 5G 10 GiB device 2 CPUs 59s 21 GPU-s .006 CPU-h 3.1 GiB RSS vs 7s setup plus 3 inference paths.

### 2026-12-12 · Issued measurements

[41712](2026-12-12_discovery_atom-intervene.md) trained with raw prices has an advantage of .21588 on recovered and disadvantage of .20093 on intact.

Fit 327.96s epoch 9 selected NLL 0.980080. Assay reruns view zero with batch 32 vs 8. Internal held families at the final learner. Pooled upstream receiving folds can share supervision. Oversampled withdrawals and held intact rows must be read separately.

Held RR in order prior, graph, global, joint, empty, rotated and before competition. Then paired joint minus prior and family SE, joint first and share selecting edits.

- all 4411 0.60694 0.61575 0.66814 0.80006 0.66356 0.74876 0.73938 | +0.19312 ±0.00602 | 0.68556 0.04398
- intact 3537 0.64441 0.65282 0.70662 0.84147 0.70254 0.78872 0.78117 | +0.19706 ±0.00619 | 0.74781 0.02516
- retained 3531 0.64519 0.65361 0.70747 0.84251 0.70338 0.78965 0.78208 | +0.19733 ±0.00620 | 0.74908 0.02521
- recovered 456 0.27062 0.27715 0.32790 0.44498 0.31949 0.40593 0.37974 | +0.17436 ±0.01250 | 0.15351 0.19518
- control 418 0.65673 0.67145 0.71375 0.83704 0.70905 0.78462 0.77805 | +0.18031 ±0.01685 | 0.73923 0.03828
- natural 5 0.20988 0.20909 0.21889 0.24833 0.21984 0.25707 0.26524 | +0.03845 ±0.06511 | 0.00000 0.00000

Held 9.41 CPU-s 2.64 GiB RSS 1.91 anon 6.92 device reserved.


**repriced** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.001973 [-0.004021, +0.007442] 7/7 | -0.00009 +0.00005 +0.00197 -0.00155 +0.00181 +0.00138
- prospective +0.005032 [+0.001263, +0.008932] 8/17 | -0.00120 +0.00080 +0.00503 +0.00187 +0.00609 +0.00391
- w1 -0.002720 [-0.007570, +0.001458] 8/5 | -0.00013 -0.00289 -0.00272 -0.00162 -0.00283 -0.00277
- h1 -0.006579 [-0.014821, +0.000226] 1/0 | -0.00093 -0.00518 -0.00658 -0.00983 -0.00621 -0.00709
- np500 -0.007051 [-0.013583, -0.001447] 6/1 | -0.00098 -0.00485 -0.00705 -0.00607 -0.00705 -0.00970

fit 327.45 CPU-s 2.81 GiB RSS 2.03 anon 13.44 device reserved.
issue 5.90 CPU-s 2.80 GiB RSS 1.94 anon 2.26 device reserved.
grade 8.78 CPU-s 2.54 GiB RSS 1.05 anon.

