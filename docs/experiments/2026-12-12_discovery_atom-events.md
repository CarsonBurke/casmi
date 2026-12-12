---
date: 2026-12-12
line: discovery
arm: atom-events
status: completed
result: 41565 held FIT .86036 vs .85899 separate and .82621 count, W1 update +.00021 [−.00308,+.00289], H1 −.00818, NP500 −.00924. Pairing contribution below .001 on all five deployed slates.
topics: architecture, inverse, forward-model, neural-ranker
code: src/casmi/inverse/atom_events.py
scratch: data/tmp/discovery_atom_events_20261212/
---

## 2026-12-12: atom-events (discovery)

Search joint endpoint path intensity found [synthetic evidence](2026-12-11_discovery_bridge-supervision.md) for differing joint assignments with identical marginal labels. [41538–40](2026-12-12_discovery_head-contest.md) 64/86 close W1 misses have a shared ion with a different endpoint signature, yet 41/86 indistinguishable on strong peaks. [41458](2026-12-12_discovery_atom-segment.md) gives evidence of site identity sensitivity, without resolving distinct reactions. [41535](2026-12-12_discovery_atom-contest.md) defines the leading menus and offsets.

Learn ion-specific propensities to retain or expel an endpoint, with separate heads for alternative reaction mechanisms. Accumulate intensities from all physical assignments, preserving the pairing and multiplicity of reaction paths across bonds and atoms. Use measured product and loss mass errors, signed transfer and availability, charge reach and complexity to price the resulting evidence against background, and then against each rival. Start with all exact K1/K2 topologies, testing K3 separately using the new drawing index if supported. Compare the exact joint statistic to the analytic result of separating the two sides over the same mass-compatible assignments and to pure counts. Before training verify against a dense CPU oracle, gradient through both sides and an adversarial fixture with the same endpoint marginals. No prior-only answer decisions in the network, controls or input path. No reserve, all panels as in 41535.

Device fixture 4G host 6 GiB device 2 CPUs 55s cold variance, predicted 16 GPU-s .005 CPU-h 1.2 GiB RSS vs ~3s imports .6 GiB anon. CPU fixture 3G 2 CPUs 32s .003 CPU-h .9 GiB RSS vs .5 imports. Performance profile of the real 41535 path before fitting. Predict .865 retained internal, .25 update +.005 W1, +.010 H1, +.003 NP500, +.003 history DB +.006 prospective. Expect joint vs separate at equal assignments to capture >.002 incremental W1 and >.005 internal. Need strongest comparison on the same 15 alternative policies, stable head spoil below 2%, positive evidence beyond strong controls.

### 2026-12-12 · 41555/56

Dense subset oracle and gradients pass 41555 3.70 CPU-s .50 GiB anon 1.03 RSS, cold under 5s. 41556 two fixtures pass .39 GB anon. 96 real training updates plus high-water widths with 64-owner validation as in 41533. Predict 16 GPU-s .005 CPU-h ~2.9 GiB RSS 2 GiB anon vs 6s transfers, 4G 2 CPUs 14 GiB device 49s. Challenge fixture via cpujob 3G 2 CPUs 31s .003 CPU-h ~1 GiB RSS vs .55 imports.

First arm replaces the old four count channels in the full comparison with an embedding of twelve log intensities (raw count, weighted count, and two joint yields per topology). Keep all four corrected atom log partitions as in 41535. Weight product and loss separately by 1/(1+absolute H shift), adding two votes for agreement within tight tolerance at same shift. Keep the stronger carrier interpretation. Charge and sign information via the original contextual query and carrier mass. No explicit site-specific charge constraints in this arm.

### 2026-12-12 · 41560

Profile 98 steps 25.14s, 25.61 CPU-s, 2.82 GiB RSS 2.06 anon 9.39 device reserved. Cold specialization ∼17s across five shapes, now cached. 7.67/8.84ms median at widths 24/32 for 829/849 updates. Predict 20,376 steps + validation ∼185 GPU-s .052 CPU-h 2.9 GiB RSS vs ~6s setup, 50s dense and ~145s isolated measured K2 field. 4G host, 12 GiB device, 2 CPUs, 250s. Select best by internal held NLL, all passes as in 41535.

### 2026-12-12 · 41565 issuance

41564/67 five CPU checks for scripts.discovery.atom_challenge_issue and atom_challenge_grade passed, .57 GB anon. Four calls per view to obtain all interventions with matched prior, full score, unpriced rival control, marginal product and pure weighted count. 41548 8.63 CPU-s, doubling measured view compute with additional K2 throughput. Expect 18 GPU-s .006 CPU-h 2.8 GiB RSS vs 5s setup 2 GiB anon. 4G host 8 GiB device 2 CPUs 47s. 5G 2 CPUs 51s grade ~.006 CPU-h 2.5 GiB RSS vs 10s comparison .9 anon. Verify internal interventions separately before attribution.

### 2026-12-12 · 41565, 41573/74

Fit 1806d4756d577377a9a92e4ee202bc56cbb26af63cf0021cd5ef9c18bff8d6e2. Epoch 13 NLL .669715 RR .860357 vs 41535 .849867. 207.89s, 207.93 CPU-s, 2.85 GiB RSS 2.07 anon 9.39 reserved. Issue d7aaca501cda5c2f41a570c1c735395c095897c49ad35011166c12843bec31a2 9.51 CPU-s 2.81 RSS 2.01 anon 2.32 reserved. Grade 3b08ba6a21a7bb3e0cf4578d0cd101a9d51546a4126468322d3e90d68f128934 8.39 CPU-s 2.55 RSS .98 anon.

| Panel | .25 vs control [95%] | lost/restored firsts | joint minus separate | joint minus count |
|---|---:|---:|---:|---:|
| history |−.00093 [−.00772,+.00566]|12/8|−.00007|+.00106|
| prospective |+.00275 [−.00170,+.00717]|14/18|−.00004|+.00178|
| W1 |+.00021 [−.00308,+.00289]|3/4|−.00024|+.00118|
| H1 |−.00818 [−.01692,−.00047]|1/0|−.00091|−.00039|
| NP500 |−.00924 [−.01675,−.00305]|8/0|−.00062|+.00028|

Same model internal view-0 validation replay, marginal product and count-only replacements, no new fitting. Estimate 13 GPU-s .005 CPU-h 2.9 GiB RSS vs 6s upload, ~4s replay, 2.1 GiB anon. 4G 8 GiB device 2 CPUs 44s. Require RR and NLL replay within 1e−4.

### 2026-12-12 · 41583

scripts.discovery.atom_events_validate exactly reproduces the held NLL and RR. Separate .858995 NLL .673260, count .826207 NLL .834712. Removing learned chemical weighting matters in FIT even with the old atom partitions and yield multiplicity intact. Pairing itself +.00136, below the forecast and not reflected in the v13 effect. 11.97 CPU-s 2.40 GiB RSS. No submission.
