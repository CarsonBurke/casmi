---
date: 2026-12-12
line: discovery
arm: fragment-transfer
status: completed
result: "42041/44/47 held 4008 nominal 4.82586 fine 6.69372 mean 5.75979 (−.04107). Prospective RR +.00369 [.00163,.00600], W1 −.00097 NP500 −.00599."
topics: neural-ranker, forward-model, architecture
code: src/casmi/inverse/poly_transfer.py
scratch: data/tmp/discovery_atom_isotope_20261212/
---

## 2026-12-12: fragment-transfer (discovery)

[42035](2026-12-12_discovery_fragment-polynomial.md) learned detector NLL ~5.8. A seven-point hydrogen shift distribution after fragmentation cannot distinguish two outcomes differing by atoms that require different hydrogen adjustments. Prior [38955](2026-12-12_discovery_cleavage-audit.md) removal of all hydrogen changes caused .70374→.59040 in another classifier. Search transfer per cut, hydrogen exchange, connected subtree found no equivalent all-boundary law.
Whenever a bond is severed, the two halves may exchange an H atom. Condition the distribution over −1,0,+1 H on both terminal environments. Require reversal to mirror the law, and exactly opposite shifts on complementary components. Maintain carrier law and common shifts separately, as in 42035. Full sum-product instead of sampling the transfers. For phase Z of hydrogen, a,b probabilities of a positive and negative transfer to parent, M=1−a−b+aZ+b conjugate(Z). Child branch (1−k)M+kF. Its disconnected charged contribution (1−k) conjugate(M)G. A tree schedule change alone must preserve predictions for identical undirected edges and directed shifts. Does not enforce local atom valence or consistency of independent exchanges across adjacent cuts.
Predict −.03 held detector NLL over 42035, specifically .02 on fine, +.002 historical and +.001 W1 at coefficient .25 vs 42035. Fixed 32 epochs, same FIT and validation. Compare no boundary transfer, mirrored transfer, direction-neutral, learned shift, nominal alone, fine alone, equal bond transmission. Capture held-out detector contrasts as well as deployed challenges.
CPU exhaustive law, gradient and root tests 3G 2 threads 38s .003 CPU-h .9 GiB RSS vs .55 imports. GPU fixtures 4G host 4 GiB device 2 CPUs 49s .004 CPU-h ~12 GPU-s 1.6 GiB RSS vs 42028 and additional NVRTC kernel. Accuracy target 1e−4 values 5e−4 VJP on synthetic fixtures. Profile after tests.

### 2026-12-12 · Operator

Nine independent CPU oracle tests pass. 42039 four VJP tests pass in 2.36s through L128, two detector grids and singular factors. Phase table is fixed and addressed in registers. Profile as 42025 5G host, 7 GiB device, 2 CPUs, 65s. Predict 16 GPU-s .006 CPU-h 3.1 GiB RSS vs 42025 initialization and 32 full gradient steps. Main savings from not copying atom phase table, extra work in open and closed hydrogen-dependent product and four adjoints. Internal tag isotope refers to H transfer, no isotope fitting.

42040 profile 6.13s, 10.71 CPU-s, 3.04 GiB RSS 2.17 anon 2.64 device. Train 32 epochs via scripts.discovery.atom_lab isotope, 5G 2 CPUs 6 GiB device 131s. Predict 76 GPU-s .024 CPU-h 3.1 GiB RSS vs 42035 62.44s, lower bound remains 18 TB adjoints plus two additional scalar derivatives per warp per edge. Profile issue with same cap and device, 60s, 16 GPU-s .006 CPU-h 2.9 GiB RSS vs 42036 4.89 CPU-s. Comparison after training uses first acquisition first tree for held 4008 and all four trees integrated per acquisition for exposed rankings.

42041 55.20s, selected pass 32. Held 4008 NLL 5.75979 vs 5.80086. 42042 filename collision in import resolved by renaming new issuers hydrogen_issue and hydrogen_grade, original transfer files restored before 42043. 42043 all shape profile 13.24 process CPU-s 2.97 GiB RSS 2.06 anon 1.51 device. Issue full on 5G host, 6 GiB device, 2 CPUs, 125s .016 CPU-h ~42 GPU-s 3.1 GiB RSS vs 42037 17.54 CPU-s with 3 rather than 5 controls plus fixed validation staging. Grade 5G 2 CPUs 54s .004 CPU-h 2.55 GiB RSS vs 42038 8.86 CPU-s. Order fine, nominal, joint, none, reverse, neutral, uniform transmission.

### 2026-12-12 · Issued measurements

[Receipt](../../data/tmp/discovery_atom_isotope_20261212/grade.json) a2c32e556f5e02ee232d87e0456618caa51785e12b8404bd6fb26979ffea8e19. Fixed model held NLLs nominal/fine, no transfer 5.05630/6.88297, reverse 5.12024/6.91831, neutral 4.89406/6.74851, uniform transmission 5.28583/6.95082. A refitted model with zero transfer 42035 was much closer at 4.86908/6.73265. Counterfactual reversal within one fit measures reliance, and does not tell how well other parameters can compensate for its absence during optimization. Historical change vs 42035 −.00078, W1 +.00021, both short of target. Prospective ranks actually improve with transfer disabled. Detector improvements do not settle conditional molecular discrimination. No deployment. After bar as registered.

**isotope** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.003691 [-0.001478, +0.008854] 5/6 | +0.00138 +0.00222 +0.00369 +0.00192 +0.00418 +0.00353 -0.00028
- prospective +0.003693 [+0.001628, +0.006000] 1/7 | +0.00283 +0.00389 +0.00369 +0.00544 +0.00472 +0.00442 +0.00250
- w1 -0.000974 [-0.004695, +0.001674] 2/2 | -0.00121 -0.00261 -0.00097 -0.00074 +0.00029 -0.00051 -0.00206
- h1 -0.000763 [-0.007618, +0.007947] 0/1 | +0.00301 +0.00267 -0.00076 +0.00229 -0.00162 +0.00178 +0.00019
- np500 -0.005992 [-0.012563, -0.000004] 6/2 | -0.00736 -0.00549 -0.00599 -0.00386 -0.00275 -0.00436 -0.00405

fit 55.04 CPU-s 3.03 GiB RSS 2.17 anon 2.77 device reserved.
issue 16.66 CPU-s 3.07 GiB RSS 2.08 anon 1.65 device reserved.
grade 10.80 CPU-s 2.49 GiB RSS 1.04 anon.

