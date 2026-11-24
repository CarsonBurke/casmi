---
date: 2026-11-20
line: omni-full
arm: the-regime-aware-decision-layer-and-the-redundancy
status: legacy
result: regime-aware layer not ship-worthy: Ge mix +.001 [-.005,+.005] on S2o-lm, +.004 [-.001,+.009] on stage2_q (C1 -.028 to -.034); shuffle control +.028/+.032, class +.059/+.063, oracle +.073/+.076; gate confident where readout right, overconfident where wrong
topics: decision-layer-2q, omni, prior-shift
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25494 at b2b89c7b
---
### 2026-11-20 · omni-full: the regime-aware decision layer and the redundancy probe · results

Regime: strict HELD_EXCLUDE, bench v3 dev (2,750 queries; e180 1,000, np 250, pub 1,500). Deltas are RR against the base at the board's mix with the C3 share at .198, with paired 95% intervals (stratified bootstrap). Population: the stand-in beta (mean .198, sd .07; central 90% .09-.32). Kaggle's joint posterior can replace it through `--posterior` once it lands. Code: `scripts/omni/regime.py`. Probe: `data/tmp/omnifull_20261120/gate_probe.py`, `failed_ident.py`. Outputs: `data/tmp/omnifull_20261120/readout/regime/`.

**Layer reads** (Ge = v2-int):

| base | variant | mix | C1 | C2 | C3 | np | e180 | pub | worst regret (all / central 90%) |
|---|---|---|---|---|---|---|---|---|---|
| S2o-lm | v1-point | -.001 [-.007, +.004] | -.033 | +.007 | +.011 | -.008 | +.002 | +.004 | .007 / .003 |
| S2o-lm | v2-point | +.001 [-.005, +.005] | -.034 | +.008 | +.019 | +.001 | +.003 | +.005 | .003 / .001 |
| S2o-lm | Ge | +.001 [-.005, +.005] | -.034 | +.008 | +.018 | +.001 | +.003 | +.005 | .003 / .001 |
| stage2_q | v1-point | +.002 [-.002, +.006] | -.019 | +.008 | +.009 | +.002 | +.003 | +.005 | .004 / .003 |
| stage2_q | v2-point | +.004 [-.002, +.009] | -.032 | +.012 | +.022 | +.012 [+.000, +.026] | +.006 [+.001, +.011] | +.007 | .001 / .001 |
| stage2_q | Ge | +.004 [-.001, +.009] | -.028 | +.011 | +.021 | +.011 | +.006 [+.001, +.011] | +.007 [+.001, +.014] | .000 / .000 |

Across C3 shares .10-.40, Ge reads -.002 to +.005 on S2o-lm and +.002 to +.008 on stage2_q.

**Controls and ceilings** (mix at .198):

| base | shuffle (cell) | class | oracle |
|---|---|---|---|
| S2o-lm | +.028 [+.019, +.038] | +.059 [+.053, +.066] | +.073 [+.065, +.081] |
| stage2_q | +.032 [+.023, +.041] | +.063 [+.057, +.070] | +.076 [+.068, +.084] |

Per pool:
- S2o-lm shuffle: np +.043, e180 +.029, pub +.034.
- stage2_q oracle: np +.112, e180 +.038, pub +.095.

**Gate, per pool** (v2 on S2o-lm; stage2_q within .02):
- Log loss at the natural prior: all .52, np .63, e180 .16, pub .67.
- R-vs-F AUC on C1 + C2: np .953 [.914, .980], pub .946 [.928, .961].
- Balanced argmax places C1 on R for 31/40 on np and 88/136 on pub.
- C1/C2 confusion is not worse on NP. The layer's C1 cost there is larger (-.040 vs -.032) because NP's C1 base RR is already .958: little to gain, room to lose.

**Probe** (refit gates, same code; mix at .198, and Spearman rho of the posterior on the truth's kind against base RR within class C1 / C2 / C3):

| base | gate | gate log loss | Ge | rho | its own cell shuffle |
|---|---|---|---|---|---|
| S2o-lm | v2 | .525 | +.001 [-.004, +.006] | .46 / .51 / .69 | +.028 [+.019, +.038] |
| S2o-lm | nz | .677 | -.001 [-.003, +.001] | .40 / .35 / .47 | +.014 [+.007, +.021] |
| S2o-lm | w | 1.018 | -.002 [-.006, +.001] | .02 / .12 / .15 | +.002 [-.005, +.009] |
| stage2_q | v2 | .524 | +.004 [-.002, +.008] | .45 / .48 / .70 | +.032 [+.023, +.041] |
| stage2_q | nz | .677 | +.002 [-.002, +.006] | .35 / .32 / .46 | +.021 [+.013, +.028] |
| stage2_q | w | 1.037 | -.003 [-.008, +.003] | .01 / .04 / .30 | +.010 [+.003, +.016] |

**On the queries the base gets wrong** (truth among the rows, RR < 1; S2o-lm 745, stage2_q 782):
- Every gate's label-shifted posterior is worse than the kind rate in log loss: v2 -.25 / -.19, nz -.20 / -.15, w -.17 / -.12.
- The information is there; the calibration is not. Argmax accuracy is .61-.66 against a rate of .49-.50, R-vs-F AUC is .72-.75, and a 5-fold logistic recalibration of log p on this subset beats the rate (S2o-lm .79 / .80 / .75 against .88; independent review).
- The subset's labels fit that recalibration, so it shows information, not a servable gain. The prior shift assumes P(x | k) is unchanged, which selecting on base failure breaks.
- On solved queries, v2 beats the rate by +.60 with AUC .998.
- On failed C1 queries, v2's mean P(R) is .16.
- w's effective sample for R is 34 of 147 C1 queries (C2 268-279, C3 287-314).

**Against the pre-registrations.**
- Gv2:
  - log loss .52 against .47-.50: miss;
  - C1 P(R) .43-.46 against .56-.65: miss;
  - C3 P(U) .67 / .65 against .66-.72: hit / just under;
  - np+pub within .03 of all: miss, because e180 is easy (.16).
- Ge:
  - on stage2_q +.004, inside +.004 to +.010, but the interval is not above 0: miss;
  - on S2o-lm +.0007 against +.001 to +.008: just under;
  - per class: C1 -.028 to -.034 against -.02 to +.005: miss; C2 and C3 in band;
  - no share below -.002: hit on both.
- Ge vs Ge-pt: equal on S2o-lm. On stage2_q, integration cuts worst regret from .0007 to .0002 and lifts the low shares (+.002 vs +.001 at .10). Hit.
- Ge vs Ge-v1: +.002 on both: hit.
- Go: +.073 / +.076: hit.
- Gn: mis-specified; its construction is a class oracle (`class`, +.059 / +.063). No verdict.
- Redundancy probe:
  - nz log loss .677 against .53-.58: miss (worse);
  - nz Ge -.001 / +.002 against -.002 to +.005: hit;
  - w log loss worse than v2's by .49-.51 against .01-.05: miss;
  - w Ge -.002 / -.003 against +.000 to +.008: miss;
  - "neither reaches +.015": hit.

**Decision.** Not ship-worthy. Ge on S2o-lm is within ±.003 of zero, and neither probe gate moves Ge by more than .003.

**Diagnosis.**
- The gate is confident where the readout is right and overconfident where it is wrong.
  - Within class, its posterior on the truth's kind tracks the base's RR: rho .45-.70, and .44-.66 within cells.
  - That is mostly solved vs failed: about 75% of C1/C2 queries are tied at RR 1, and among failed queries alone rho is .13-.31.
  - Part of it holds by construction: when the truth ranks first, v2's top-row-kind feature is the truth's kind.
- Here "redundancy" and "accuracy" are one fact: the gate's accuracy is low on exactly the queries where it would pay.
  - v2's P(truth kind) on failed vs solved queries is .31 / .72 (C1), .60 / .94 (C2), .53 / .95 (C3).
  - The shuffle flattens that to about .61 / .62, .83 / .86, .74 / .68.
  - At the same per-cell distribution, a gate whose confidence did not fall on the readout's failures is worth +.028 to +.032.
  - The class control (the same mean, no spread) is worth +.059 / +.063, so the confidently-wrong tail costs about as much again.
- nz drops the score-derived features but keeps the readout's inputs (omni_total, fwd_readout, c2_q, lm_llr). Its own gap (+.014 / +.021 against about 0) says the same queries are hard for both, not that the gate copies z. w removes the correlation but starves R (effective sample 34) and keeps none of the accuracy.
- So on dev, this gate family can't supply calibrated kind evidence on the readout's failures. The information it has there (AUC .72-.75) is consumed overconfidently.
- Next levers, in order:
  1. A servable calibration of the gate's confidence on the base's own certainty: a low-capacity, cross-fitted log P x base margin term in the evidence. The tree stacker with gate and z features failed by overfitting C1; this is the one- or two-coefficient version.
  2. New evidence that is informative on failures: reference agreement for C1, catalogued-vs-generated spectral fit for C2/C3.
  3. More C1 training queries.
- The layer stays wired, with `--posterior` for kaggle's population.

**Code notes** (independent review):
- `auc`'s tie mask was misaligned. No ties occur in these inputs, so the values are unchanged.
- v2's per-kind margin used polars' unordered `top_k`, so its sign was sometimes wrong.
- Both are fixed in the committed regime.py; these reads predate the fixes and were not rerun.
- The probe's refit v2 differs from the main run's v2: gate balancing moved to per training fold between the runs. That is why v2 reads +.0014 vs +.0007 on S2o-lm.

**Host cost.**
- Probe: read mid-run (during its S2o-lm half): memory.peak .86 GB, 116 CPU-s, 159 MB read. The final totals and the minimum input size were not measured.
- Main run: peak not captured (the scope ended before it was read), same code path, cap 6 GB.
- GPU: 0.

