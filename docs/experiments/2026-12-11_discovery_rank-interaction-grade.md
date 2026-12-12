---
date: 2026-12-11
line: discovery
arm: rank-interaction-grade
status: completed
result: "38022, 839 held libraries. Isomers .783186 vs conditional .786987, Δ−.003801 simultaneous 95% [−.011555,+.003954]. C2 firsts +2/−12, masked +6/−1. Single interaction +.000095 with no changed firsts."
topics: neural-ranker, eval-protocol, decision-layer-2q
code: scripts/discovery/rank_interaction_grade.py
scratch: data/tmp/discovery_rank_interaction_grade_20261211
---

## 2026-12-11 · Independent test of interactions on the 29 original measurements

### Before the model, grading or new oracle outputs

Records find identified [37994](2026-12-11_discovery_rank-objective-grade.md) at −.000850 vs conditional with new observations and .141591 weighted ordering loss even within formulas, [37958](2026-12-11_discovery_common-choice-grade.md) at .786987 conditional and the [capacity diagnostic](2026-12-11_discovery_rank-capacity.md). The lead reports a single scored interaction breaks many previously exact linear contradictions. This does not imply a learned ordering improvement. No previous rank-interaction grade found.

Use the 839 exposed development owners after the six known contacts are removed by family, 52 misses scoring zero. The lead owns model design and prediction. The judgment uses the identical 37958 numerical inputs and verifies both physical vintages solely for the preimage. The model receives the original v8 measurements only. No neutral or ion input. Freeze the numerical design before outcomes. Whole held libraries are primary. Ordinary five folds are secondary. Exclude every family touching the receiving split. Fit only training outcomes. Restore the Direct and Direct + N controls with their archived coefficients. Refit conditional as a parity witness and require all its original slopes and outside parameters, all three issued hashes and every shared prior score. No other old fits. No effect of the [separate privileged oracle](2026-12-11_discovery_rank-interaction-oracle.md) on fitting or assessment.

**Registered contrasts.** isomers minus conditional on whole libraries for the primary .85 members plus .15 masked canonical expected RR@25. Within each split, one_product, all_products, reliability and isomers vs conditional, then isomers vs reliability, isomers vs all_products and reliability vs all_products. Seven per split, fourteen simultaneous 95% exact comparisons over 8,192 paired whole-family draws. Pointwise diagnostics on slices with at least 20 families. The uncertainty conditions on learned predictions and does not include prior development choices. Preserve weighted reach and gross accounting, compare within-composition ordering as a label-assisted read, and separate member costs from masked, writer-only and shared NP savings. No protected data, alternative candidate lists, submission or promotion.

**Independent predictions.** Expect isomers .789 exact, .635 masked, 3 of 31 exclusive firsts. I expect the global quadratic expansion to lose at least .003 relative to conditional from instability, and one_product to change exact by less than .003. A held-library gain recurring on ordinary folds and same-formula contests without major member losses would favor the proposed mechanism.

**Budget.** Synthetic checks one CPU 2G 29s, .8–4 CPU-s / .45 GiB RSS vs .6 CPU-s/.2 GiB imports and fixtures. Production-width synthetic integration after lead design one CPU 3G 48s, 2–17 CPU-s and 1.2 GiB RSS vs ~1.5 CPU-s / .4 GiB. Tentative single judge CPUjob 2 CPUs 3G 85s, one BLAS thread, 8–43 CPU-s (.012 CPU-h) and 1.45 GiB RSS against floor ~5 CPU-s / .8 GiB for authentication, matrix products, 13 fold fits and shared draws. Recost against the final representation before launch. Zero GPU. Require explicit GO and model digest first. One correction for a mechanical pre-outcome error under the same budget.

### 2026-12-11 · Integration and cost lock

38021 passed all [three fixtures](../../tests/test_discovery_rank_interaction_grade.py) in one CPUjob. The two-axis fixture checks the exact projection, 14 contrasts and gross ledger, .806 process CPU-s / .290 GiB peak RSS at its check. The production-width integration fixture passed bitwise equality of all conditional scores and parameters to the prior implementation. Cumulative 3.91 process CPU-s / .534 GiB RSS. The 720 synthetic lists took 1.35s to design and 1.20s to fit all five arms on 620 questions. The 464-column arm is the dominant matrix. Estimate 16–41 CPU-s (.0114 CPU-h), 1.20 GiB RSS / .94 GiB anonymous vs about 10 CPU-s and .85 GiB for the 13 matrix fits and control reconstructions. Keep the two CPU / 3G / 85s declaration. Frozen [model](../../scripts/discovery/rank_interaction.py) eeb5c555 and [judge](../../scripts/discovery/rank_interaction_grade.py) a538d883. No data or code dependency on the separate selection audit.

### 2026-12-11 · 38022 results

All registered checks passed on the single grade. Both historical axes reproduced every control hash, conditional parameter, fold support count and shared RR. No literal versus tie-expected discrepancy on libraries. One Direct + N ordinary-fold discrepancy. The original reach .939894 and all 52 misses remain fixed.

**Primary.** Isomers minus conditional −.003801 on libraries, paired 95% [−.008799,+.001567], simultaneous [−.011555,+.003954]. Ordinary −.003872, paired [−.009686,+.002384], simultaneous [−.013029,+.005286]. All fourteen simultaneous intervals include zero. The same family draws condition on the fitted outputs. The following cells describe the held-library read unless indicated.

| Model | Exact | Members | Masked | Masked NP | Shared NP | Writer-only | Writer-only first / paid | Member first | Same formula exact | Ordinary exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | .781177 | .812230 | .605206 | .506508 | .574730 | .128873 | 0 / 20 | 455 | .794189 | .787857 |
| Direct + N | .785819 | .816486 | .612039 | .512878 | .574730 | .146571 | 0 / 21 | 459 | .797763 | .791518 |
| Conditional | .786987 | .814689 | .630009 | .528851 | .591801 | .239284 | 2 / 27 | 458 | .798335 | .795592 |
| One product | .787082 | .814845 | .629755 | .527965 | .591801 | .240052 | 2 / 27 | 458 | .798430 | .795145 |
| All products | .780279 | .805544 | .637113 | .552646 | .624499 | .226810 | 2 / 28 | 450 | .792388 | .793247 |
| Reliability | .786225 | .811589 | .642495 | .538638 | .611557 | .277734 | 4 / 29 | 454 | .798399 | .794525 |
| Isomers | .783186 | .807263 | .646753 | .532616 | .610870 | .295282 | 4 / 29 | 448 | .794939 | .791721 |

**Loss accounting.** Isomers improved 52 held RR values and hurt 39. Gross exact gain .006356, cost .010157, with +.001108 from writer-only, +.000840 from shared NP, +.000564 from remaining masked and −.006312 on members. Masked Δ+.016745 pointwise [.004757,.030682] with +6/−1 firsts. Writer-only Δ+.055998 [.006778,.124886], +2/−0 firsts. All ten net member first losses were C2, +2/−12, Δ−.008067 [−.014033,−.001741]. Its same-composition Δ−.007912 is very close. On the ordinary axis member firsts also fell (+2/−9). Loss to retained answers outside 25 improved .010997 → .008313 on the library axis, while loss inside the top 25 rose .141910 → .148395. The read missed the .789 forecast.

**Mechanism.** The retrieval × E slope was negative across all eight library fits (−.546 to −.197). Both inputs are gaps to the best measured option, so the direct product is zero on either head's leader. It penalizes rows rejected by both heads. A change in how the two leaders order against each other must come through changes to other fitted coefficients. One product changed only five owner RR values (+4/−1) and no first or paid status. Its exact Δ+.000095 had simultaneous [−.000293,+.000482]. Removing an algebraic obstruction to fitting a labeled comparison does not guarantee a useful fitted decision.

The 435 additional scaled products lost .006708 against conditional. Reliability gained .005945 vs all products and lost .000762 vs conditional. Isomers added same-formula terms to reliability with Δ−.003038, simultaneous [−.010381,+.004304]. They cost six more C2 firsts and recovered no additional exclusive first. Isomers versus all products gained .002907, simultaneous [−.006875,+.012689]. The stronger masked ranking on these specific policies comes with measurable member costs in the sample. No held-source evidence here for the proposed large, broadly shared interaction gain. The target-derived composition diagnostic and the [old-policy oracle](2026-12-11_discovery_rank-interaction-oracle.md) do not enter a ranking. All results use exposed development observations, with no protected grade or promotion.

**Cost.** 38022 consumed 9.90 process CPU-s (.00275 CPU-h), .882 GiB peak RSS and 9.31 scoped CPU-s with .708 GiB anonymous. Zero GPU. The complete read ran near the matrix-work floor and below the conservative extrapolation of the synthetic fit. The [aggregate receipt](../../data/tmp/discovery_rank_interaction_grade_20261211/receipt.json) is 1,159,231 bytes, SHA-256 `f5421c4a937e9456676fdae60574df3b6e7483a9bfb4282a8adaaf1e2f471216`.
