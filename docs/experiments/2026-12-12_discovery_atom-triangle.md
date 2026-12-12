---
date: 2026-12-12
line: discovery
arm: atom-triangle
status: planned
result: unknown
topics: inverse, architecture, forward-model, neural-ranker
code: scripts/discovery/atom_triangle.py
scratch: data/tmp/discovery_atom_triangle_20261212/
---

## 2026-12-12: atom-triangle (discovery)


Search nested fragment, triangular update and atom pair states found [29851 and followup](2026-11-28_ideate-reach_nested-fragment-localization.md) with only 13/131 qualified pairs on small origin links, and [Protenix review](../protenix-review-2026-12-11.md) asks which joint evidence survives marginalization. [41583](2026-12-12_discovery_atom-events.md) changing co-assignment within one reaction costs only .00136, [41589](2026-12-12_discovery_atom-triad.md) K3 .86780 internal. [41502](2026-12-12_discovery_atom-council.md) full competitive field matters for standalone. Exchange messages between assignments of different heads at the same peak and pairs of sites. Each site pair accumulates products of conditional probabilities over all observed peaks with learned normalized observation weights. Fuse this relation with a chemical relation including covalent edges and directed queries. Form two-step products of transition probabilities through the other sites. Then return to each peak with expected compatibility along paths of one and two steps and update site assignment logits before physical re-evaluation. Compare to replacing every joint by its independent product at the same marginals and removing pair updates completely.

Same native donor 15 as 41589, all five exposed axes, no protected. First implementation uses K1–K3. Predict .876 internal, +.010 prospective, +.002 history, +.002 W1, +.004 H1, −.002 NP500. Need positive paired evidence on real challengers before broadening. CPU tests 3G 2 CPUs 32s .003 CPU-h .9 GiB RSS vs .5 imports. GPU real profile 96 steps with high lengths ~20s .006 CPU-h 3.1 GiB RSS vs 6s transfer 2.12 anon. 7G 2 CPUs 24 GiB device 56s. Check sustained cost before training. 

### 2026-12-12 · 41613/15

Independent marginals, site permutation, empty and gradients pass. 41615 29.85s 30.87 CPU-s 2.99 GiB RSS 2.27 anon 14.20 device reserved, ~22s cold compiler cost amortized. 9.67ms L24, 11.80ms L32. 20,376 updates and full validation predict 260 GPU-s .073 CPU-h ~3 GiB RSS vs measured 217s for K3 graph and ~35s new relation updates. 5G host 17 GiB device 2 CPUs 336s. Score with atom_triangle FIT_SHA, native controls with posterior blind, independent marginal and no triangle evidence. 5G 9 GiB device 2 CPUs 51s predict 16 GPU-s .006 CPU-h 3 GiB RSS vs 6s setup ~2.1 anon. Grader atom_challenge_grade triangle, 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs .98 anon 8.57s.
