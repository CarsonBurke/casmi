---
date: 2026-12-12
line: discovery
arm: retrieval-subspaces
status: completed
result: "40817. Supplied 18,038. Shared structural dropout .56618 vs .57697, −.01079 [−.01566,−.00591] simultaneous. Independent .56493, −.01204 [−.01679,−.00728]."
topics: inverse, training-recipe, shortcut-leakage, neural-ranker
code: scripts/discovery/retrieval_subspaces.py
scratch: data/tmp/discovery_retrieval_subspaces_20261212/
---

## 2026-12-12 · Does catalogue identity shortcut the dot product?

Records search for candidate dropout, fingerprint dropout, coordinate dropout and feature masking found no matching trial. [38364](2026-12-12_discovery_adaptive-grade.md) measured .576972 held supplied TRAIN RR@25 from [38350](2026-12-12_discovery_adaptive-fit.md), with final training sampled NLL .02699. Training NLL and catalogue RR are different tasks. [40584](2026-12-12_discovery_rival-gradient.md) documents a risk when repeated negatives later become answers. [40239/40](2026-12-12_discovery_deployment-regate.md) show stronger inverse prices also help after a reader. Test [structural subspaces](../ideas/retrieval-subspaces.md).

Keep 38350 Structure schedule, 70,902 physically isolated FIT owners, 1,680 updates across 24 passes with 32 rotating unmeasured draws per formula when available. Use the unchanged 9,216 fixed coordinates, odds targets and full labels. The learned candidate tower alone gets Bernoulli .7 inverted masks, shared by all measured and unmeasured candidates each update, or independently per drawing. Inference is unchanged. Predict shared .593 and independent .581 against .576972, with better transfer from common corruption because identical substructures remain comparable. Distinctive bits are also evidence so stronger regularization could hurt. No new fitting roles or reserve.

Lock one independent catalogue tape per treatment before joining answers, using 38360 Structure as control. Grade all 18,038 development queries at supplied formula with 446 absent scored zero, native drawing and tolerance, RR@25, first and recall at 128. Report family-clustered paired 95% max-|t| intervals across both control contrasts within each metric. Retain 5,003 training-negative exposures and report their complement. Then measure opportunity under actual reader prices separately. This panel cannot estimate public performance.

Costs from 38347/50. Fixture and plan each cpujob 2 CPUs 3 GiB 29s, .002 CPU-h, 1.2 GiB RSS versus imports ~2 CPU-s/.45 GiB. Real two-pass profile both arms no weights, floor 5.7s upload + 4.2s base replay, device ~16 GiB, 2.6 GiB RSS. Expect 15–23 GPU-s, .007 CPU-h, 3 GiB RSS and 21 GiB reserved. mlq priority 2 gpuscope 2 CPUs 5 GiB host 24 GiB VRAM 36s. Full fits floor 50.7 GPU-s replay plus upload and 797 MB serialization, estimate 66–84 GPU-s, .024 CPU-h and 3.7 GiB peak RSS. Revise from profile.

### 2026-12-12 · 40790 profile

40785 plan ee355d08ad129026b85eaddee3ce4d4e84e8e4abe55b6107cc48d21d19480023 and source 28262777007d883d159fae78c33ab28941c34f522ee8d7cf17e0f02baba5379d. 40788 failed test collection via console script, 40791 passed both with python -m pytest, .41 GiB anonymous. [40790 profile](../../data/tmp/discovery_retrieval_subspaces_20261212/profile.json) replay 1.073/1.079s per 70 steps, 14.53 GiB allocated and 20.65 reserved, 12.46s worker total, 11.77 CPU-s and 1.34 GiB anonymous. Full two trajectories 51.64s required replay plus ~7s upload and ~3s controller serialization. Expect 64–75s GPU and .021 CPU-h, 3.5 GiB RSS, 2.7 GiB anonymous, 21 GiB reserved. Use 2 CPUs 5 GiB host and 23 GiB device 92s limit.

Independent release via catalogue_trial 38358 protocol, 2 CPUs 5 GiB host 10 GiB device. Profile three 262,144-row regions only, expect 6–12 GPU-s .004 CPU-h, 2.8 GiB RSS and 1.3 GiB anonymous vs ~5s and 1.2 GiB for controls, 22s limit. Full forecast ~29 GPU-s .011 CPU-h at 3.1 GiB RSS vs ~18 GPU-s + 6s setup floor. Judge via cpujob 2 CPUs 5 GiB, 45s, 6–15 CPU-s .0042 CPU-h 2.3 GiB RSS vs 4s/.55 GiB for fixed tapes, answer alignment and bootstraps plus exposure lookup.

### 2026-12-12 · Frozen models

40793 [fit](../../data/tmp/discovery_retrieval_subspaces_20261212/fit/fit.json) 8427847172090e74ffea9bb4f00357c2d340e01ff24049d5420c087feb445fc9. 65.41s worker, 69.16 CPU-s, 2.44 GiB anonymous and 4.75 GiB with file cache. Shared and independent sampled training losses .03608 and .04521. 40805 real issuer profile 0.436/0.419/0.382s over three 262,144-row intervals, 1.856 GiB process RSS and 5.211 GiB reserved. Full two-model sweep forecast 37–47 GPU-s and .013 CPU-h versus ~33s projected sweep and ~5s fixed overhead. 2 GiB process RSS plus score publication, use 2 CPUs, 4 GiB host, 7 GiB device and 59s.

### 2026-12-12 · 40817 fixed catalogue result

40809 [prices](../../data/tmp/discovery_retrieval_subspaces_20261212/issue/scores.json) a372b8371e6ec467abce4c4cfe33b08161c91a8128d90852cf70ca4e2b987cfe from [issuer](../../scripts/discovery/retrieval_subspaces_issue.py). 20,785,817 rows in 2,540 tiles, 29.95s including reads 5.31s, 34.02 CPU-s, 1.79 GiB RSS. 40817 [grade](../../data/tmp/discovery_retrieval_subspaces_20261212/grade.json) e211870dfa2834d47a1b1a4e76ab794909507127d8168c5d6ed08a197f27c1a4 via [judge](../../scripts/discovery/retrieval_subspaces_grade.py). 4.83 CPU-s, 1.20 GiB RSS/.59 anonymous.

| Model | RR@25 | Simultaneous change | First | Recall@128 | Change 5,003 exposed | Change 13,035 complement |
|---|---:|---:|---:|---:|---:|---:|
| Structure | .576972 | control | .456204 | .934139 | | |
| Shared | .566184 | −.01079 [−.01566,−.00591] | .442843 | .933418 | −.01203 | −.01031 |
| Independent | .564934 | −.01204 [−.01679,−.00728] | .441845 | .934139 | −.01292 | −.01170 |

The forecast missed on both. Loss concentrated at top positions, with essentially unchanged gate recall. A model that corrected repeated-negative pressure should have improved, or at least lost less, on the exposed group. Instead both point estimates there were more negative than on the complement. Masking rare cues may impair discrimination without eliminating identity. No claim about the exact cause.

### 2026-12-12 · Fixed reader diagnostic before joining its prices

Apply both price changes on the unchanged 38360 selected 128 slots of the [39981 physical reader](2026-12-12_discovery_trajectory-site-context.md). Swap only the native energy term of its fitted joint-offset linear predictor (.9092803001 times raw price change), keeping every other term including the native-dependent memory fixed. This isolates direct transfer and cannot predict a new gate. Expect residual RR@25 decrease of .002–.005 under geodesic_joint. Same paired intervals, with all supplied owners. Work via cpujob 2 CPUs 3 GiB 26s, forecast 4–10 CPU-s, .0028 CPU-h, 1.75 GiB RSS vs 2s imports and memory-mapped gather .6 GiB anonymous. No GPU.

### 2026-12-12 · 40821 physical transfer

[Fixed-menu read](../../data/tmp/discovery_retrieval_subspaces_20261212/transfer.json) 5538d728e8360ec1629562ffbde912da60f59c218fd4cc1ee5ca52be910ae3b7. Native substitution alone after geodesic_joint moved .784539 to .783624 shared (−.00092 [−.00364,+.00181]) or .782008 independent (−.00253 [−.00541,+.00035]). Paired 95% simultaneous across arms, 18,038 supplied owners. Both changes are smaller than the corresponding standalone losses, consistent with the reader replacing some of the corrupted evidence. No regate warranted on these results. 4.40 CPU-s, 1.52 GiB RSS and .71 GiB sampled anonymous.
