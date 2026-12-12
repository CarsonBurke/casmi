---
date: 2026-12-12
line: discovery
arm: atom-endpoint
status: completed
result: "41394 internal .73480 vs .64953 strict. 41401 intact over count history +.02651 [.01203,.04099], prospective +.02676 [.01441,.03911], W1 +.01594 [.00499,.02689]. No W1 addition gain."
topics: inverse, architecture, forward-model
code: src/casmi/inverse/atom_endpoint.py
scratch: data/tmp/discovery_atom_endpoint_20261212/
---

## 2026-12-12: atom-endpoint (discovery)

Records find endpoint attention and bridge attention found no direct test. [39793](2026-12-12_discovery_fit-routes-bridge.md) supplies physical bridges but uses 96 pooled anchors. [41348](2026-12-12_discovery_atom-crop.md) sees 128 measured ions including scans and the full graph, with no formula constraint on site attention. [41336](2026-12-12_discovery_atom-race.md) showed the local term becomes useful after conditional training.

[Endpoint](../ideas/ion-endpoint-attention.md). For each oriented bridge, compare its side mass against the measured ion and opposite mass against the neutral loss. Permit the reported carrier and a proton of the reported polarity, with integer H shifts from −3 through +3. Use singly charged input only. Mass agreement is a hint, not chemical validation. Keep one free head. Give three other heads additive advantages for plausible product endpoints, complementary loss endpoints and tight dual agreement. Accumulate by presence rather than route count. Train the same sampling and augmentation as 41348. Test a frozen intervention that exchanges the two atom addresses of every bridge without changing mass agreement or the global terms. Separate no-bias and shuffled effects. No protected roles.

Predict internal joint .708 vs .64953 strict, historical .32, prospective .56 and W1 .42 conditional on 571 reached members. Expect a drop of .015 or more on raw prospective when exchanging endpoints if the mechanism depends on localization. Expect .25 historical +.006, prospective +.013, W1 −.001. Require historical and prospective base gains and no W1 regression before serving consideration. Same [grade](2026-12-12_discovery_atom-menu.md) with complete denominators, plus paired intervals by arm. Fixed first profile and fixture budget. CPU 2G 2 CPUs 24s .002 CPU-h .6 GiB versus .45 imports. GPU K8 L24 fixture plus forward parity, gradients and isolation profile .004 CPU-h 13 GPU-s 3G host 5 GiB device 32s vs 3s import, compilation, .5 GiB anon and a 12 MiB mask. Price full run from real draws once store ready.

### 2026-12-12 · Kernel oracle and real profile

41373 compared the directed endpoint bitsets in both directions against enumeration with shared anchors, both charge signs and a zero graph. Checked analytical gradient through the additive potential and all four heads. Synthetic L24 1024 graphs update 64.5 μs with sparse witnesses. 41374 CPU passed, GPU-only fixture run separately. Before training, fix +4 for product witness on retained endpoint and +4 in separate loss head on detached endpoint at max(.020 Da,50 ppm), +7 for a same-transfer dual witness within max(.003 Da,10 ppm) at retained endpoint. No contribution at loss ≤.55 or unsupported charge. Multiple supporting cuts at an atom do not multiply this bonus. The exchange control preserves every directed mass match but can change how many concentrate on the same endpoint. Compare erased and swapped controls jointly with intact on each panel.

First 64 real steps plus any missing widths, internal 80-owner high-water view. 17 GPU-s .006 CPU-h, 2.8 GiB RSS vs 6s loading and ~1.9 anon. Allow cold signatures. 4G host, 13 GiB device, two CPUs 43s.

### 2026-12-12 · Control for witness multiplicity before fit

Independent review proposed a sharper comparison. If m of n atoms have bonus β for a peak and head, under uniform permutation the expected site partition equals the unmodified partition times (1 + (exp(β)−1) m/n). Compute its log as the sum of two ordinary reductions, one on the unmodified dot products and one on the bias alone, at normal activation precision. This preserves multiplicity without aligning the supported atoms to the learned features. It is a log of an expectation, not a mean log. Compare this count intervention in addition to swap and erasure. Expect intact over count +.010 prospective. Joint maximum-t intervals for six effects per menu, before and after adding at .25.

### 2026-12-12 · 41392 real profile

Warm L24/32 7.01/7.96ms, 303/169 batches, L48/96 11/1. 10.26s, 11.28 CPU-s and 2.74 GiB RSS, 1.96 anon, 8.90 GiB device reserved. The final loader adds a device, sentinel and drawing axis check before capture. Full fit 24 passes, predict 108 GPU-s .032 CPU-h and 2.8 GiB RSS vs 26s dense + ~6s loading and 2 anon. Allocate 4G host, 12 GiB GPU, 2 CPUs 143s alone. Real issuance with three additional controls at all eight views and two sealed outputs, predict 13 GPU-s .005 CPU-h 2.7 GiB RSS vs ~4s staging and 1.6 GiB anon. 4G host 7 GiB device 2 CPUs 36s including new width signatures. Both grades 4G two CPUs 37s each, .006 CPU-h each 2.5 GiB RSS vs .93 GiB anon plus mapped label inputs and signed projections.

### 2026-12-12 · 41394, 41398/99 and 41401

[41394](../../data/tmp/discovery_atom_endpoint_20261212/fit.json) selected e24 .73480, NLL 1.28814, vs .64953 and 1.81952 [strict](2026-12-12_discovery_atom-crop.md). Elapsed 112.34s, CPU 107.57s, 2.79 GiB RSS, 2.02 anon, 8.86 reserved. [41399](../../data/tmp/discovery_atom_menu_20261212/endpoint/grade.json) joint .30789/.55732/.08292 on historical, prospective and W1, .40910 W1 member-only conditional. At .25 fixed source and formula log mass −.00429 [−.01467,.00610], +.00534 [−.00252,.01321] and −.00460 [−.01240,.00319]. No promotion.

[41401 interventions](../../data/tmp/discovery_atom_menu_20261212/endpoint_controls/grade.json). Family draws, simultaneous over six contrasts per panel. Intact minus count in headline. Intact minus swapped +.04760 [.02723,.06798], +.06352 [.04828,.07876] and +.02621 [.01246,.03996]. Intact minus erased +.12870 [.10043,.15696], +.21683 [.19321,.24045] and +.04133 [.02478,.05789]. No effect reliably positive after .25 addition. The reader uses the association of learned atom logits and physical witnesses, while much of the standalone advantage survives without it. A counterfactual on fixed weights cannot identify the best reader obtainable without site-specific supervision. The global term is weaker than the matched ungrounded learner. Interventions and retraining answer different questions.
