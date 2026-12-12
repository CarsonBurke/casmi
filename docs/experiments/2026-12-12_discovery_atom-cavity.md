---
date: 2026-12-12
line: discovery
arm: atom-cavity
status: completed
result: "41691/41708/10 K3 with ion-specific posteriors .85902 internal vs .86780. W1 −.00079, NP500 −.00595, prospective +.00492."
topics: inverse, neural-ranker, forward-model, training-recipe
code: scripts/discovery/atom_cavity.py
scratch: data/tmp/discovery_atom_cavity_20261212/
---

## 2026-12-12: atom-cavity (discovery)

[Rival ion field](../ideas/rival-ion-field.md) recovered +.11166 prospective vs isolation but only .00159 vs uniform. Search leave-one-peak found [41259](2026-12-12_discovery_predictive-ion-exclusion.md) +.00022 prospective for predictive vs list alone. K3 [41589](2026-12-12_discovery_atom-triad.md) has local ion-site assignments, yet the prior passed to each ion is identical and has seen the whole spectrum. Can conditioning on all other ions' *bids* allow the model to better distinguish disjoint explanations? Keep global context and other features intact. Two passes of one shared network, first using initial posterior and second comparing each peak against rivals weighted by other peaks' evidence. Score using second bids only to avoid doubling information. Repeated peaks, assignment updates and global encodings remain dependent. This tests learned inference in the new architecture, not a strict leave-out likelihood. First pass, uniform and isolated controls. Predict .872 RR internal, .25 additions +.010 prospective −.001 W1 +.001 H1 −.005 NP500 +.001 history and a ≥.002 internal RR gain vs 41589. Compare same-state single step to isolate effect.
Test 3G 2 CPUs 31s .003 CPU-h ~1 GiB RSS vs .55 imports. 96+ profile 5G 17 GiB device 2 CPUs 48s 16 GPU-s .005 CPU-h 3 GiB RSS vs 6s setup and 2.2 anon. Shared read twice adds ~1.5 MB bf16 features plus hidden states per batch, no extra graph pass.

### 2026-12-12 · 41687/90

Both fixtures pass. 98 updates 2.65s including captures, 11.07 CPU-s 2.89 GiB RSS 2.14 anon 12.16 device. Warm 8.29/9.53 ms lengths 24/32. Full 20,376 updates and validation predict 224 GPU-s .063 CPU-h ~3 GiB RSS vs ~180s training 35s validation 6s setup, 2.2 anon. 5G host 15 GiB device 2 CPUs 350s. 5G host 9 GiB device 2 CPUs 52s issue, 17 GPU-s .005 CPU-h 3 GiB RSS vs 41686 12.4 CPU-s 2.13 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs 41689 10.15 CPU-s 1 anon.

### 2026-12-12 · Issued measurements

Epoch 10, .65410 NLL, 232.09s. Fourth column repeats first pass. Second minus first +.00249 history, +.00068 prospective, +.00067 W1, −.00028 H1, zero NP500.

**cavity** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.002428 [-0.003555, +0.008950] 9/9 | -0.00105 -0.00166 +0.00243 -0.00006 -0.00011 -0.00087
- prospective +0.004919 [+0.000991, +0.008977] 10/19 | -0.00053 +0.00145 +0.00492 +0.00424 +0.00351 +0.00339
- w1 -0.000790 [-0.004806, +0.002494] 5/4 | +0.00022 +0.00017 -0.00079 -0.00146 -0.00181 +0.00100
- h1 +0.003384 [-0.005859, +0.014973] 0/2 | +0.00012 -0.00174 +0.00338 +0.00366 +0.00371 +0.00101
- np500 -0.005949 [-0.011730, -0.001578] 4/0 | +0.00035 -0.00247 -0.00595 -0.00595 -0.00738 -0.00383

fit 228.41 CPU-s 2.85 GiB RSS 2.19 anon 12.16 device reserved.
issue 8.10 CPU-s 2.97 GiB RSS 2.07 anon 2.25 device reserved.
grade 10.20 CPU-s 2.55 GiB RSS 1.08 anon.

