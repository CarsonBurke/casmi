---
date: 2026-12-12
line: discovery
arm: atom-triangle
status: completed
result: 41618 internal .86103, prospective +.00425 [+.00021,+.00832], W1 −.00214. Breaking joint assignments changes all panel scores by at most .000058.
topics: inverse, architecture, forward-model, neural-ranker
code: scripts/discovery/atom_triangle.py
scratch: data/tmp/discovery_atom_triangle_20261212/
---

## 2026-12-12: atom-triangle (discovery)


Search nested fragment, triangular update and atom pair states found [29851 and followup](2026-11-28_ideate-reach_nested-fragment-localization.md) with only 13/131 qualified pairs on small origin links, and [Protenix review](../protenix-review-2026-12-11.md) asks which joint evidence survives marginalization. [41583](2026-12-12_discovery_atom-events.md) changing co-assignment within one reaction costs only .00136, [41589](2026-12-12_discovery_atom-triad.md) K3 .86780 internal. [41502](2026-12-12_discovery_atom-council.md) full competitive field matters for standalone. Exchange messages between assignments of different heads at the same peak and pairs of sites. Each site pair accumulates products of conditional probabilities over all observed peaks with learned normalized observation weights. Fuse this relation with a chemical relation including covalent edges and directed queries. Form two-step products of transition probabilities through the other sites. Then return to each peak with expected compatibility along paths of one and two steps and update site assignment logits before physical re-evaluation. Compare to replacing every joint by its independent product at the same marginals and removing pair updates completely.

Same native donor 15 as 41589, all five exposed axes, no protected. First implementation uses K1–K3. Predict .876 internal, +.010 prospective, +.002 history, +.002 W1, +.004 H1, −.002 NP500. Need positive paired evidence on real challengers before broadening. CPU tests 3G 2 CPUs 32s .003 CPU-h .9 GiB RSS vs .5 imports. GPU real profile 96 steps with high lengths ~20s .006 CPU-h 3.1 GiB RSS vs 6s transfer 2.12 anon. 7G 2 CPUs 24 GiB device 56s. Check sustained cost before training. 

### 2026-12-12 · 41613/15

Independent marginals, site permutation, empty and gradients pass. 41615 29.85s 30.87 CPU-s 2.99 GiB RSS 2.27 anon 14.20 device reserved, ~22s cold compiler cost amortized. 9.67ms L24, 11.80ms L32. 20,376 updates and full validation predict 260 GPU-s .073 CPU-h ~3 GiB RSS vs measured 217s for K3 graph and ~35s new relation updates. 5G host 17 GiB device 2 CPUs 336s. Score with atom_triangle FIT_SHA, native controls with posterior blind, independent marginal and no triangle evidence. 5G 9 GiB device 2 CPUs 51s predict 16 GPU-s .006 CPU-h 3 GiB RSS vs 6s setup ~2.1 anon. Grader atom_challenge_grade triangle, 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs .98 anon 8.57s.

### 2026-12-12 · 41618/24/28

Fit 2b2e3080e54650433b097d5d5527ae612a7d083e2d599ae479afe224a4f9f023 pass 10 .861035 NLL .638708 vs .867795/.629302 independently trained Triad. Issue e52f582aebac90c9b93e27a420c6aad99b97543230f7926784f05652d8b2d632. Training 270.10s 262.72 CPU-s 3.02 GiB RSS 2.27 anon 14.21 reserved. Issue 14.51 CPU-s 2.91 RSS 2.02 anon 2.73 reserved. Grade 9.27 CPU-s 2.53 RSS 1.03 anon.

| panel | .25 vs prior [95%] | lost/restored | vs marginal | vs removal |
|---|---:|---:|---:|---:|
| history |−.00122 [−.00809,+.00522]|12/9|0|−.00012|
| prospective |+.00425 [+.00021,+.00832]|10/19|−.000058|+.00029|
| W1 |−.00214 [−.00652,+.00167]|7/6|0|−.00018|
| H1 |−.00017 [−.00632,+.00841]|0/1|0|+.00004|
| NP500 |−.00569 [−.01275,+.00047]|6/2|0|+.00067|

This one-step message is a correction to site logits and has little downstream influence. The model can bypass it through its original site / yield channels. The prospective movement cannot be attributed to joint assignment through these triangles. No release.
