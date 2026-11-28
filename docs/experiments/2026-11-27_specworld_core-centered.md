---
date: 2026-11-27
line: specworld
arm: core-centered
status: stopped
result: Initialization r² .78254 → .51720 with fit-only centering. Final signed K17 medians CE 2.83519, right SD .09198, r² .65290 miss all gates.
topics: architecture, training-recipe, shortcut-leakage, neural-ranker, retrieval-recall
code: src/casmi/specworld/retrieve.py, scripts/specworld/core_v2.py, scripts/specworld/train_stage1.py, scripts/specworld/evaluate_stage1.py
scratch: data/tmp/specworld_core_centered_20261127/
---

## 2026-11-27 · Remove the mean query direction from the retrieval score

[Core v2c](2026-11-27_specworld_core-v2c.md) logged squared right/swap correlation .64360 before its first update and .69217 in the first-100 median. [Joint retrieval](2026-11-27_specworld_core-joint-read.md) had median matched Spearman .67875. A shared mean query feature adds a candidate-specific dot product to every spectrum's score. Centering before a peakwise slot log-sum-exp removes only its linear mean term. Slot dispersion can still produce a shared offset through the nonlinear reduction.

Route each normalized peak to the eight named slot channels via a bias-free query projection. Weight by measured intensity and pool into eight query blocks. Normalize the concatenated query, then subtract a fit-only reference with no subsequent normalization. Compare to the eight cached normalized structure slots via a bilinear dot product. For the empirical reference distribution, the expected score is zero for each structure by linearity, up to floating-point rounding. Mass/adduct-dependent shared directions can survive a global mean subtraction. Peak routing becomes query-dependent and candidate-independent, replacing the candidate-dependent log-sum-exp. Train and serve use the same score map.

Initialize the baseline from 32 frozen B12 signed fit batches. Audit the next 32 batches without updates and compare paired logits before and after centering. Use median per-batch mean r² ≤ .15 as the initialization gate, with an independent K17 chance expectation near .0625. The fit then replays the same signed role schedule as Core v2c. Update the baseline from earlier fit features with mixing .125. Use rank loss alone through update 100, then ramp the covariance weight linearly to .50 at update 300. Keep the signed K17 lists, copy-disjoint matched swaps, analog inputs, batch size, cosine temperature initialization and 50-update learning-rate warmup. Check the final-100 medians from the same 500-step prefix and full 20,034-update learning-rate horizon. Require CE < 1.80, right SD ≥ .50, and mean-square Pearson r² ≤ .15. Prediction: initial r² drops, but residual conditional priors and the weak early ranking signal may still block the final gate. H2 stays sealed.

Only if both gates pass, fit the full signed pass and recalibrate the stored reference over 256 batches using the frozen EMA weights. Read the same 8,261,601 held drawings and K64 slates as Core v1. Require better true-formula R@128 and archive and fixed-right NP500 permutation MRR ≤ .095 with median matched Spearman ≤ .15. Probe produces no EMA.

The v2c prefix measured 59.1 wall-s, 74.2 CPU-s, 2.29 GiB anon and 1.78 GiB VRAM. The centered probe adds 64 frozen forward-only batches and replaces peak-slot scoring with a much smaller dot product. The signed prefix remains about 75 TFLOP of trunk work plus about 3 TFLOP of initialization forwards, a dense math floor near .8 GPU-s at 100 effective BF16 TFLOP/s. Forecast under 3 GiB anon and 2 GiB VRAM; declare 4G and 2.5 GiB with 5 minutes including compile variance.

## 2026-11-27 · Results

GPU job 28137 completed 500 signed updates at snapshot `f43815644617`, commit `583662bb`. At initialization, the fixed reference used 384 signed fit queries and the audit used the next 384. The median per-batch mean squared right/swap correlation fell from .78254 to .51720 on the same routed features and candidate slots. Initialization CE was 2.83331, right SD .09795. This confirms that the global mean contributed to the shared ranking on the routed readout, and the remaining correlation is too large to meet the .15 gate. The routing change means the paired subtraction cannot quantify the same effect on Core v2c's log-sum-exp.

| Update window | Median rank CE | Median right SD | Median null SD | Median r² | Median uncentered r² |
|---|---:|---:|---:|---:|---:|
| 1–100, rank loss alone | 2.81551 | .15085 | .17448 | .87273 | .79131 |
| 101–300, covariance ramp | 2.80986 | .14422 | .15795 | .72289 | .88061 |
| 401–500, full covariance weight | 2.83519 | .09198 | .08839 | .65290 | .83495 |

The first 100 updates remained near the K17 uniform CE of 2.83321 even with zero covariance weight. This run does not establish whether weak candidate discrimination, a conditional common direction shared by mass/adduct-matched views, or a lagging moving reference accounts for the residual. Exact centering on the reference locks the global empirical mean to zero while leaving conditional similarities and cross-query alignment on the candidate span unconstrained. The final medians missed CE < 1.80, right SD ≥ .50 and r² ≤ .15. The one-pass fit and whole-slice held read were withheld. H2 remained sealed.

The probe took 66.8 s wall and 85.3 CPU-s, with 2.53 GiB peak anon, 2.03 GiB peak VRAM, and 3.6% GPU busy. Board power had no exclusive job samples. Twenty focused tests passed, including empirical score centering, query/peak order invariance, empty-acquisition masking, gradient flow, and checkpoint reference restoration. [Probe receipt](../../data/tmp/specworld_core_centered_20261127/probe/train.json) · [Usage](../../data/tmp/specworld_core_centered_20261127/usage.jsonl)
