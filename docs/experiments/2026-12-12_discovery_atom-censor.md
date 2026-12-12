---
date: 2026-12-12
line: discovery
arm: atom-censor
status: completed
result: "41677/86/89 .85849 internal. Conditional .25 update +.00365 prospective, +.00087 W1, +.00007 NP500, +.00326 H1, +.00135 history."
topics: inverse, neural-ranker, forward-model, training-recipe
code: scripts/discovery/atom_censor.py
scratch: data/tmp/discovery_atom_censor_20261212/
---

## 2026-12-12: atom-censor (discovery)

[Omnirow](2026-11-22_omnirow_isomer-discriminator.md) found benefit from weak peaks in the cap. [41652](2026-12-12_discovery_atom-weak.md) and [41662/67/68](2026-12-12_discovery_atom-trace.md) found the 1% conditional contribution adds .0031 to .0050 prospective, W1 ±.0004. But strong-only is an unseen intervention at training. Train the same K3 listwise model on both information sets by censoring physical lookup of all peaks below 1% sampled maximum for a random half of training examples per update. No extra forward. This should calibrate the strong-only baseline while retaining global measurement, context and candidate priors. Select on full internal NLL as 41589. Test .25 conditional update on all fixed challenge panels. Controls graph/global/joint/independent/uniform/isolated = full, censored, difference, .3%, 3%, 10%. Predict full .86 internal, .25 conditional +.005 prospective +.001 W1 +.001 history +.003 H1 ≥0 NP500. A loss versus frozen perturbation can mean the strong baseline already recovered much of the weak signal from global embeddings.
Unit 3G 2 CPUs 32s .003 CPU-h ~1 GiB RSS vs .55 imports. 41589 identical path plus one mask predicts 220 GPU-s .062 CPU-h 3 GiB RSS vs ~210s 2.16 anon. 5G 15 GiB device 2 CPUs 343s allowing concurrent work. Issue 5G 9 GiB device 2 CPUs 55s 20 GPU-s .006 CPU-h 3 GiB RSS vs 41657 14.3 CPU-s 2.07 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs 10s ~1 anon.

### 2026-12-12 · Issued measurements

41676 mask test passed. Epoch 12 of 24 selected NLL .65717. Fit 219.90s. Auxiliary columns as preregistered.

**censor** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.001347 [-0.001568, +0.005335] 1/3 | -0.00258 -0.00226 +0.00135 -0.00004 +0.00220 +0.00176
- prospective +0.003650 [+0.001086, +0.006427] 2/11 | +0.00766 +0.00623 +0.00365 +0.00309 +0.00219 +0.00392
- w1 +0.000866 [-0.000166, +0.002052] 0/1 | -0.00087 +0.00029 +0.00087 +0.00057 +0.00122 +0.00277
- h1 +0.003260 [-0.000119, +0.010155] 0/1 | +0.00389 +0.00086 +0.00326 +0.00007 +0.00200 +0.00244
- np500 +0.000066 [+0.000000, +0.000187] 0/0 | -0.01225 -0.01111 +0.00007 +0.00005 +0.00022 -0.00089

fit 219.62 CPU-s 3.05 GiB RSS 2.26 anon 12.09 device reserved.
issue 12.38 CPU-s 2.98 GiB RSS 2.13 anon 2.24 device reserved.
grade 10.15 CPU-s 2.51 GiB RSS 1.00 anon.

