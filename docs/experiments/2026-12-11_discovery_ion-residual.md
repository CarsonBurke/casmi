---
date: 2026-12-11
line: discovery
arm: ion-residual
status: completed
result: "On 536 frozen challenges linear fusion oracle +.000053 and monotone +.000753. Library-held signed residual ties confidence-only RR, −.00074 vs direct on all 845 [−.00250,0], conditional NLL .21214 vs .20939."
topics: forward-model, neural-ranker, eval-protocol, shortcut-leakage
---

## 2026-12-11: ion-residual (discovery)

[Direction](2026-12-11_v33_ion-direction.md) improved identification on matched isomer components. Unconditionally trusting [direction on direct finalists](2026-12-11_discovery_ion-transfer.md) harmed 83 correct incumbents while fixing five errors. How much pair evidence survives conditioning on direct confidence? [Choice](2026-12-11_discovery_choice.md) and [leader channel](2026-12-11_discovery_leader-channel.md) showed that panel-fit deltas and library transfer may differ.

### 2026-12-11 · Before replay

Use only the same 536 pairs and 1,326 scan votes. Reconstruct the previously issued margins once because the old receipt retained aggregates. Require the exact support receipt, code pins, score report, 536 decisions in aggregate and all published breakdown statistics. Keep the direct 34,615 offers, all other scores, all ineligible and missed questions and the .85/.15 exact 845 denominator. Hold the externally screened pair list fixed through every read. No extra query, ion inference on new cases, training of ion heads or access to confirmations.

**Retrospective frontier.** For incumbent logit gap g > 0 and signed raw ion margin z, swap the two original slots only when g + b z < 0. Sweep every distinct decision boundary for b ≥ 0 by sorting g / (−z) for z < 0. A second upper bound allows the required opposing strength to rise arbitrarily but monotonically in g. Dynamic programming maximizes empirical weighted RR across these ordered boundaries. These label-selected maxima are explicitly oracles. For a negative stress, permute the signed ion scores within candidate channel × direct gap quartile, without using labels, on 1,024 draws and report the distribution of the linear oracle. This asks how much a search on paired outcomes can recover by chance. It does not give a confirmatory p-value.

**Held calibration.** On each outer library fit regularized logistic incumbent odds a + b g + c asinh(z / s) conditional on the answer occupying one of the two slots. s is the median absolute nonzero vote on all training pairs. Natural frequency, unit ridge centered at (0,1,0), b ≥ .001, c ≥ 0. Compare pure direct, an intercept/temperature-only control (c = 0) and a reverse-sign control (−z instead). Reconstruct the registered outer direct coefficients on both training and receiving pairs. Purge all families containing any receiving owner before training. Reorient the same two drawings to each outer model's preferred order, retain tied slots, predict every recipient pair without truth, and propagate sign decisions on the full issued list. Report the same comparison on the original panel folds. Score all 845, with 4,096 joint family bootstrap draws, plus log loss and Brier score on truth-containing pairs only. Primary contrast signed minus margin control on whole-library recipients. No oracle coefficient or boundary enters any cross-fit.

This holds out the receiving library and relatives from the residual fit and uses library-held direct weights. Original challenge selection came from fixed panel-crossfit direct weights, so it cannot demonstrate an end-to-end unseen library result. Some eligible tests use truth-linked external exclusion solely for judging the pre-issued roster. No labels, screening reasons, identities or libraries as inference features, no production update.

Predict best linear lift ≤ .001, monotone upper bound below .0024 (the five recoveries), and held signed vs margin control exact within .002 of zero, with no compelling evidence against the reverse-sign control. Repeatable development stress only. Output a compact aggregate receipt at `data/tmp/ion_residual_20261211/report.json`. The primary replay measured 12.95 process CPU-s, 3.39 GiB RSS and .91 GiB anonymous. That is the approximate lower bound for source verification. Predict 14–28 CPU-s (.008 CPU-h), no GPU, ~4 GiB RSS, ~1.3 GiB anonymous, four CPUs, 6G cap, 78s. The additional work is two fixed split axes over 210 truth pairs and a sorted prefix pass for each permutation. Synthetic fixtures 3–6 CPU-s (~2 s import floor), .55 GiB anonymous (~.4 GiB import floor), two CPUs and 2G cap, 26s.

### 2026-12-11 · Signed fusion and ceiling

36483 passed five [synthetic tests](../../tests/test_discovery_ion_residual.py), including a brute-force check of the monotone bound and a label perturbation that leaves all held predictions unchanged after modifying the receiving owners and their relatives. 36484 ran `python -m scripts.discovery.ion_residual` via the declared CPU job, 13.90 process CPU-s, 3.41 GiB mapped RSS, 1.03 GiB peak anonymous, no GPU. [Replay](../../scripts/discovery/ion_residual.py) matched the support receipt and every aggregate in the original breakdown. The original receipt did not retain individual margins. This reconstruction pins the little-endian float64 margin coordinates with SHA-256 c03ec6c5a275f529d3aa147da4eddd766d139323e112e0b0c916870ccd457beb. [Report](../../data/tmp/ion_residual_20261211/report.json) SHA-256 a4826b7f8ec4e8c4f6b1cbfe097c1f3a89d1b4a2e8ee2ffc9bab00421079926a.

**Oracle only.** Across 251 distinct [linear thresholds](../../scripts/discovery/ion_residual_oracle.py), the best empirical lift was .00005252, 28 swaps, one recovery without harm. The same search on permuted margins met or exceeded this in 449/1,024 draws (median 0, 95th percentile .00140033). The unrestricted monotone threshold oracle gained at most .00075269, 31.5% of .00238640 gross recoveries when always trusting an opposing sign. The other 68.5% cannot be retained as net gain by even a label-selected rule in that class. No oracle setting enters a fit.

**[Conditional fit](../../scripts/discovery/ion_residual_fit.py).** All 536 frozen pairs remain untied under both recipient systems. Whole-library reorientation changed the preferred drawing in 19 pairs, yielding 15 errors among 210 truth-containing pairs versus 12 on the original order. Eight libraries enter the overall grade. Seven have at least one eligible pair. Outer residual fits see 7–13 incumbent errors each. The signed coefficient sits at the zero boundary for five of eight library fits, including the one with no held pairs. The cross-fits use direct's training-fold weights on both roles, hence training residuals condition on in-sample direct confidence.

| Recipient | Arm | Full RR | Swaps | Fixed | Harmed | Conditional NLL | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Libraries | Direct | .778125 | 0 | 0 | 0 | .18372 | .05423 |
| Libraries | Confidence | .777388 | 39 | 0 | 2 | .20939 | .05932 |
| Libraries | Signed | .777388 | 40 | 0 | 2 | .21214 | .06037 |
| Libraries | Reversed | .777388 | 45 | 0 | 2 | .21053 | .05939 |
| Panel | Direct | .787209 | 0 | 0 | 0 | .16621 | .04624 |
| Panel | Confidence | .787209 | 0 | 0 | 0 | .17416 | .04893 |
| Panel | Signed | .787209 | 2 | 0 | 0 | .17459 | .04922 |
| Panel | Reversed | .786509 | 5 | 0 | 1 | .17545 | .04912 |

The primary signed-minus-confidence contrast has zero RR change in every receiving question. A zero-width bootstrap interval follows by construction and does not imply absence of future variation. Signed minus direct on the library comparison is −.000736 [−.002499,0], or [−.003215,0] simultaneous across four contrasts. The signed model slightly worsens conditional log loss versus the confidence control on both axes. The held-library result covers only calibration under fixed panel nominations.

Retain direct. This quantifies a failure of residual discrimination on the issued finalists. Trading a stronger adverse ion signal against a weaker incumbent gap cannot capture appreciable utility here, even using labels for the upper bound. Better supervision or independent fragment evidence against the actual remaining rivals has more room than tuning this scalar. The study cannot assess other candidates, broader acquisition support or new ion representations.
