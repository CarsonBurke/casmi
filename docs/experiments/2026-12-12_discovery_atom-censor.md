---
date: 2026-12-12
line: discovery
arm: atom-censor
status: planned
result: unknown
topics: inverse, neural-ranker, forward-model, training-recipe
code: scripts/discovery/atom_censor.py
scratch: data/tmp/discovery_atom_censor_20261212/
---

## 2026-12-12: atom-censor (discovery)

[Omnirow](2026-11-22_omnirow_isomer-discriminator.md) found benefit from weak peaks in the cap. [41652](2026-12-12_discovery_atom-weak.md) and [41662/67/68](2026-12-12_discovery_atom-trace.md) found the 1% conditional contribution adds .0031 to .0050 prospective, W1 ±.0004. But strong-only is an unseen intervention at training. Train the same K3 listwise model on both information sets by censoring physical lookup of all peaks below 1% sampled maximum for a random half of training examples per update. No extra forward. This should calibrate the strong-only baseline while retaining global measurement, context and candidate priors. Select on full internal NLL as 41589. Test .25 conditional update on all fixed challenge panels. Controls graph/global/joint/independent/uniform/isolated = full, censored, difference, .3%, 3%, 10%. Predict full .86 internal, .25 conditional +.005 prospective +.001 W1 +.001 history +.003 H1 ≥0 NP500. A loss versus frozen perturbation can mean the strong baseline already recovered much of the weak signal from global embeddings.
Unit 3G 2 CPUs 32s .003 CPU-h ~1 GiB RSS vs .55 imports. 41589 identical path plus one mask predicts 220 GPU-s .062 CPU-h 3 GiB RSS vs ~210s 2.16 anon. 5G 15 GiB device 2 CPUs 343s allowing concurrent work. Issue 5G 9 GiB device 2 CPUs 55s 20 GPU-s .006 CPU-h 3 GiB RSS vs 41657 14.3 CPU-s 2.07 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs 10s ~1 anon.
