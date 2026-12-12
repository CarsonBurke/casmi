---
date: 2026-12-12
line: discovery
arm: atom-cavity
status: planned
result: unknown
topics: inverse, neural-ranker, forward-model, training-recipe
code: scripts/discovery/atom_cavity.py
scratch: data/tmp/discovery_atom_cavity_20261212/
---

## 2026-12-12: atom-cavity (discovery)

[Rival ion field](../ideas/rival-ion-field.md) recovered +.11166 prospective vs isolation but only .00159 vs uniform. Search leave-one-peak found [41259](2026-12-12_discovery_predictive-ion-exclusion.md) +.00022 prospective for predictive vs list alone. K3 [41589](2026-12-12_discovery_atom-triad.md) has local ion-site assignments, yet the prior passed to each ion is identical and has seen the whole spectrum. Can conditioning on all other ions' *bids* allow the model to better distinguish disjoint explanations? Keep global context and other features intact. Two passes of one shared network, first using initial posterior and second comparing each peak against rivals weighted by other peaks' evidence. Score using second bids only to avoid doubling information. Repeated peaks, assignment updates and global encodings remain dependent. This tests learned inference in the new architecture, not a strict leave-out likelihood. First pass, uniform and isolated controls. Predict .872 RR internal, .25 additions +.010 prospective −.001 W1 +.001 H1 −.005 NP500 +.001 history and a ≥.002 internal RR gain vs 41589. Compare same-state single step to isolate effect.
Test 3G 2 CPUs 31s .003 CPU-h ~1 GiB RSS vs .55 imports. 96+ profile 5G 17 GiB device 2 CPUs 48s 16 GPU-s .005 CPU-h 3 GiB RSS vs 6s setup and 2.2 anon. Shared read twice adds ~1.5 MB bf16 features plus hidden states per batch, no extra graph pass.

### 2026-12-12 · 41687/90

Both fixtures pass. 98 updates 2.65s including captures, 11.07 CPU-s 2.89 GiB RSS 2.14 anon 12.16 device. Warm 8.29/9.53 ms lengths 24/32. Full 20,376 updates and validation predict 224 GPU-s .063 CPU-h ~3 GiB RSS vs ~180s training 35s validation 6s setup, 2.2 anon. 5G host 15 GiB device 2 CPUs 350s. 5G host 9 GiB device 2 CPUs 52s issue, 17 GPU-s .005 CPU-h 3 GiB RSS vs 41686 12.4 CPU-s 2.13 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs 41689 10.15 CPU-s 1 anon.
