---
date: 2026-11-24
line: analog-ctx
arm: held-out-gate
status: planned
topics: analogs, eval-protocol, dev-panels, shortcut-leakage
result: unknown
code: scripts/analog_ctx/score.py
scratch: data/tmp/analog_ctx_20261124
---

## 2026-11-24 · Neural analog ranking gate

`casmi.records find 'scorer-failure'` gives the unfitted kin2 and S1-P reference (.6366 on np500), and `find 'anb_wmean'` gives the H1 historical same-formula scalar (.0967, historical keying). The [physical audit](2026-11-24_analog-ctx_mapped-fragments.md) showed low conditional isomer separation, so an improvement of the requested size requires the learned scorer to exploit evidence beyond that binary support. Evaluate the final fixed listwise checkpoint without choosing weights or a fusion coefficient on these panels.

**Comparisons.** Read expected metric-key RR@25 on the frozen candidate rosters. On np500, compare to the guarded top-25 neighbor weighted mean and to z(kin2) + .5 z(S1-P xe), with a fixed +.5 z(AnalogCtx) arm. Include the cosine ≥.60 / six-ion supported queries and the registered DB nearest-rival Tanimoto ≥.60/.80 groups. On H1 compare to the archived and guarded neighbor weighted means on the exact same formula group, plus full shortlist numbers. Read the archived np500 spectrum permutation with fresh guarded retrieval and a fixed-donor peak-association shuffle. Report the change in availability of formula-shift evidence and compute median within-query Spearman on groups of ≥10 candidates with nonconstant vectors. On W1 add .5 z(AnalogCtx) inside each formula to the frozen e-m1-noprov:mk-s1p@300 OOF score. Preserve each formula's original issuance slots and report np and pub non-member cells. The fusion uses no W1 fit or labels.

**Predictions and gate.** Predict an all-query np500 gain between −.025 and +.015; +.03 is the promotion gate. Predict standalone H1 gain over the guarded scalar between −.025 and +.055, against the requested +.10. The strict covered np500 and H1 standalone gains must each reach +.10, spectrum-permutation rho <.25, near-isomer np500 fusion positive with +.03 over all np500, and W1 np and pub non-member cells positive. The archived acquisition permutation changes physical compatibility and cannot by itself establish attribution. The fixed-context shuffle tests peak attribution separately.

**Compute.** Three first-panel tables total 682,924 candidate reads, plus 303,162 fixed-donor controls. Read W1's 1,371,319 separately. Forecast 25–65 and 30–80 GPU-s of inference, respectively, including one graph encode per staged shard. Work floor ~8 and 12 GPU-s for BF16 cross-attention, staging traffic and graph encoding. Estimated peak 2.6 GiB CUDA reserved, 2.1 GiB anonymous, with payload floors 0.8/0.46 GiB. Initial declarations 4 GiB VRAM and 4 GiB host, priority 2, 10-minute limits including cold compile. The CPU report uses OOF table joins and group scoring, under .02 CPU-h and 1.3 GiB anon with zero GPU.
