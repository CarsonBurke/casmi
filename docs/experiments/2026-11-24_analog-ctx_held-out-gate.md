---
date: 2026-11-24
line: analog-ctx
arm: held-out-gate
status: completed
topics: analogs, eval-protocol, dev-panels, shortcut-leakage
result: "Gate failed. Covered np500 standalone +.0103 [−.0260,+.0459], covered H1 −.0212 [−.0726,+.0277]; np500 fusion .6366→.6187, W1 np/pub non-member −.0062/−.0173. Right/perm rho .376, fixed-roster shuffle rho .981."
code: scripts/analog_ctx/score.py
scratch: data/tmp/analog_ctx_20261124
---

## 2026-11-24 · Neural analog ranking gate

`casmi.records find 'scorer-failure'` gives the unfitted kin2 and S1-P reference (.6366 on np500), and `find 'anb_wmean'` gives the H1 historical same-formula scalar (.0967, historical keying). The [physical audit](2026-11-24_analog-ctx_mapped-fragments.md) showed low conditional isomer separation, so an improvement of the requested size requires the learned scorer to exploit evidence beyond that binary support. Evaluate the final fixed listwise checkpoint without choosing weights or a fusion coefficient on these panels.

**Comparisons.** Read expected metric-key RR@25 on the frozen candidate rosters. On np500, compare to the guarded top-25 neighbor weighted mean and to z(kin2) + .5 z(S1-P xe), with a fixed +.5 z(AnalogCtx) arm. Include the cosine ≥.60 / six-ion supported queries and the registered DB nearest-rival Tanimoto ≥.60/.80 groups. On H1 compare to the archived and guarded neighbor weighted means on the exact same formula group, plus full shortlist numbers. Read the archived np500 spectrum permutation with fresh guarded retrieval and a fixed-donor peak-association shuffle. Report the change in availability of formula-shift evidence and compute median within-query Spearman on groups of ≥10 candidates with nonconstant vectors. On W1 add .5 z(AnalogCtx) inside each formula to the frozen e-m1-noprov:mk-s1p@300 OOF score. Preserve each formula's original issuance slots and report np and pub non-member cells. The fusion uses no W1 fit or labels.

**Predictions and gate.** Predict an all-query np500 gain between −.025 and +.015; +.03 is the promotion gate. Predict standalone H1 gain over the guarded scalar between −.025 and +.055, against the requested +.10. The strict covered np500 and H1 standalone gains must each reach +.10, spectrum-permutation rho <.25, near-isomer np500 fusion positive with +.03 over all np500, and W1 np and pub non-member cells positive. The archived acquisition permutation changes physical compatibility and cannot by itself establish attribution. The fixed-context shuffle tests peak attribution separately.

**Compute.** Three first-panel tables total 682,924 candidate reads, plus 303,162 fixed-donor controls. Read W1's 1,371,319 separately. Forecast 25–65 and 30–80 GPU-s of inference, respectively, including one graph encode per staged shard. Work floor ~8 and 12 GPU-s for BF16 cross-attention, staging traffic and graph encoding. Estimated peak 2.6 GiB CUDA reserved, 2.1 GiB anonymous, with payload floors 0.8/0.46 GiB. Initial declarations 4 GiB VRAM and 4 GiB host, priority 2, 10-minute limits including cold compile. The CPU report uses OOF table joins and group scoring, under .02 CPU-h and 1.3 GiB anon with zero GPU.

### 2026-11-24 · Consolidate CUDA replay

The W1 CPU pack is complete while the fit waits for admission. Read all four physical packs in one scoring process to share the reader's compiled graph code and CUDA context. Cancel the unstarted split readers 24972 and 24979. The combined run has the same checkpoint, score batch, formula alignment and gate definitions. Forecast 55–145 GPU-s plus one set of compiler and setup costs, 12-minute cap, and the same 4 GiB host and VRAM declarations since one shard is resident at a time.

### 2026-11-24 · Refine the scoring reservation

The fit measured 1.50 GiB total VRAM, of which 0.81 GiB was reserved by PyTorch, and 1.53 GiB host anonymous. Add an allowance for the scorer's per-shard graph latents (up to .39 GiB) and wider forward batches, with no backward or captured optimizer graph. Update the expected device peak to 2.0–2.2 GiB, then declare 2.75 GiB VRAM and 3 GiB host including compilation. Cancel unstarted 24990 and keep all four packs in one lease.

The measured fit compiled in 16.95 s and ran 2,045 captured updates in 4.99 s. The score forecast already allowed 145 GPU-s and disk input moves less than 9 GiB. Revise 24991's queue attempt limit to five minutes, covering the forecast, a separate inference compilation, and load variance. The read and thresholds stay identical.

### 2026-11-24 · Result

| Panel | n | AnalogCtx | Guarded analog weighted mean | Fused reader | Fusion baseline |
|---|---:|---:|---:|---:|---:|
| np500 | 500 | .3246 | .3169 | .6187 | .6366 |
| np500, cosine ≥.60 and ≥6 ions | 316 | .3613 | .3510 | .6263 | .6485 |
| np500, nearest rival Tanimoto ≥.80 | 96 | .2474 | .1903 | .4937 | .4956 |
| H1, same formula on covered queries | 101 | .0845 | .1057 | | |
| W1 noprov np non-member | 97 | | | .5320 | .5381 |
| W1 noprov pub non-member | 603 | | | .3813 | .3986 |

On covered np500, the standalone gain was +.0103 [−.0260, +.0459]. On covered H1, the standalone difference was −.0212 [−.0726, +.0277] against the guarded references and −.0284 [−.0883, +.0257] against the frozen historical scalar. AnalogCtx gave .0722 across the full H1 shortlist. The full H1 archived scalar was .0934 and Omni .1645. On the 96 closest-rival np500 queries, standalone improved by +.0572 [+.0070, +.1111], while fusion changed by −.0019 [−.0402, +.0370]. On all np500, fixed fusion lost .0180 [−.0354, −.0004]. W1 same-formula fusion lost .0062 [−.0444, +.0327] on np non-members and .0173 [−.0329, −.0015] on pub non-members. Intervals are paired 95% query bootstraps on np500 and H1 and paired family bootstraps for W1.

Median right/permuted within-query Spearman was .376 (433 queries with both vectors varying). At least one formula-shift alignment appeared on 372 right queries and 33 permuted queries. The fixed-reference peak shuffle preserved median rank correlation .981 (445 queries), so the archived acquisition mismatch cannot explain all of the failure to use individual peak associations. The [peak attribution read](2026-11-24_analog-ctx_peak-attribution.md) compares the held scores after that shuffle. The promotion gate failed.

Jobs 24991 and the CPU report read all 2,054,243 candidate scores across four packs. The CUDA lease was 46.7 s at 8% GPU busy and 1.50 GiB device peak. The process spent 23.3 s including cold compilation on the first np500 pack and 15.5 s reading and scoring W1; observed memory stalls consumed 19% of lease wall. Compile and packed-file reads dominated the lease despite separating spectral retrieval and geometry preparation. Compute efficiency falls short of the requested 80%. [Measurements](../../data/tmp/analog_ctx_20261124/gate.json) · [Score receipt](../../data/tmp/analog_ctx_20261124/scores/scores.json)
