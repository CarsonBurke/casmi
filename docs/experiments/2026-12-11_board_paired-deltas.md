---
date: 2026-12-11
line: board
arm: paired-deltas
status: completed
result: "Among 40 within-lineage comparisons 3/5 calls wrong, regret .01479 vs .01253 at matched coverage. Four releases with paired prior removal give exploratory delta MAE .01080, 5/6 signs. No common prior weight recovers all six."
topics: board-probes, dev-panels, eval-protocol, prior-shift, c3-absent-truth
code: src/casmi/eval/deltas.py
scratch: data/tmp/paired_deltas_20261211/report.json
---

## 2026-12-11: paired-deltas (board)

### 2026-12-11 · Registered design

The [transport bounds](2026-12-11_board_transport-envelope.md) find a .034 worst-case contrast discrepancy even with arbitrary family offsets and four monotone cells. The [prior stress](2026-12-11_board_blind-replay.md) observes all-candidate prior removal on four modern releases, where it reverses four of six C2 contrasts. [The near-arm test](2026-11-28_ideate-system_transfer-regret.md) penalizes abstentions by half regret. The [.074 mask probe](2026-11-29_board-anatomy_channel-split.md) estimates generated credit under a particular issuer. [The exposure audit](2026-11-29_board-anatomy_covariate-support.md) precludes estimating the scored population from the visible 400 placeholders. This tests a different [paired estimand](../ideas/mechanism-robust-deltas.md) on public outcomes already seen. No precision or promotion claim.

Reconstruct all 22 releases on the same exact 845-key, 611-family roster. Read only the pinned W1 RR sources and four OOF score tapes cited by [t235](2026-12-11_board_transfer-table.md). Require agreement on the reported cells to the archive's rounding precision. The 167 legacy-support discrepancies do not enter any arm. Retain every zero, including unsupported queries. Legacy tie and exposure conditions are historical and uncertain. Use grouped expected RR at 25 on modern rows. Historical results have no matched raw replay.

For every unordered pair compare four scenarios, holding the .85/.15 member/masked mix and C1 share fixed. Either retain all C2, or replace the NP C2 mean by the no-literature NP C2 mean at the original NP share. This is a stress on publicity within catalogue members. Either count all masked C3 changes, or keep only paired rank movement where both have positive issued credit, leaving all other queries at zero gain in the denominator. The latter removes single-sided top-25 changes. It is an issuance diagnostic because deeper proposal presence is unavailable across all releases. For the six pairs of modern systems also cross both C3 settings with measured all-candidate prior-free C2 substituted for full C2. Never impute the knockout for earlier releases or replace it by truth-only prior deletion.

Point forecast is .25 times the nearest point to zero in the interval spanned by these scenarios, returning zero on sign conflict. The multiplier comes from earlier W1 comparisons. Decision rule requires strict agreement across the paired 95% family bootstrap limits of the four full-prior scenarios and, if supported, both prior-free point directions. Apply the same 4,096 cluster draws to every arm, retaining each component's original share. Aggregate prior intervention measurements have no bootstrap support here. Keep full-prior-only and intervention-enhanced results separate. No board outcomes enter decisions or molecular fitting. Report all cell intervals, including the seven required diagnostic slices intersected with the 845-key population.

Controls are zero, .25 times exact, .25 times C2, .25 times the legacy aggregate, the exact-only bootstrap sign, and a matched-coverage control taking the largest absolute exact point deltas. Also show analogous matched coverage by paired nominal uncertainty. For retrospective calibration only, fit a nonnegative through-origin slope to the other family blocks separately for within- and between-lineage pairs. Withhold both endpoint families together, give equal mass to each remaining lineage pair and compare all held predictions with their unfitted analogues. No outcome-selected arm or cutoff. On the six complete interventions compare with the earlier cleared-C2 direct forecast. Every release enters. Orientation of pairs has no meaning. A tie or abstention pays half the observed gap, equivalent to retaining an incumbent chosen uniformly between the two orderings. Include mean absolute and squared-error loss, worst error, coverage, wrong calls, regret and opportunity lost to abstention. Primary is all 40 within-family differences. Report all 231, the latest 28 and every lineage block. Pairs share releases and public outcomes. No IID intervals for these pair means.

Predict 5–20 primary calls with at most two wrong, mean regret below zero change but comparable to largest nominal gains at equal coverage. Expect no reliable support for .01 improvements and large abstention among modern controls. The rule would merit further testing if it reduces regret against both equal-coverage controls on primary and frontier while retaining material coverage. Keep predictions for unsuccessful and ambiguous cases.

All data paths and digests recorded in the code. Budget 0 GPU, cpujob 2 CPUs, cap 3 GiB. Floor one projection of about 25 MiB compressed archive scores, grouped ranks and shared sums on roughly 2.5 million bootstrap multiplicities, ~1 CPU-s and ~100 MiB arrays. Predict 3–10 CPU-s and <1.2 GiB RSS including imports. Limit 30s including startup and shared I/O variance. Fixtures <5 CPU-s beyond import and <1 GiB. Keep the JSON containing every pair and digest under data/tmp/paired_deltas_20261211.
### 2026-12-11 · Paired stress read

[All 231 pairs](../../data/tmp/paired_deltas_20261211/report.json) in job 36030, 2.22 CPU-s, .444 GiB peak RSS. Job 36023 checked schemas. All 132 replayed cells match t235 to its six-place rounding. There are 74 low-literature NP C2 queries among 381 NP C2, 178 other C2, 48 C1 and 238 masked C3. The diagnostic slices on this restricted roster contain 99 np250, 79 np_lowlit, 349 np_highlit, 79 heavy550 without twins, 234 pub, 300 e180. Of all comparisons only six have true paired all-candidate C2 interventions.

| Comparison | Persistent calls / wrong | Regret | Exact magnitude matched | Exact standardized matched | Exact 95% sign | Abstain all |
|---|---:|---:|---:|---:|---:|---:|
| Within lineages, 40 | 5 / 3 | .01479 | .01253 | .01310 | .01053 | .01375 |
| Frontier, 28 | 12 / 3 | .01870 | .01613 | .01754 | .01020 | .02548 |
| All 231 | 62 / 5 | .02609 | .02163 | .02170 | .00575 | .03745 |

The three local errors all favor v15.9, including a confident offline win over v13 with public −.034. Both correct local calls concern differences of only .002–.003. On 40 within-family pairs, MAE .02690 vs .02637 for quarter-exact, .02562 for quarter-C2 and .02750 for zero. The held persistent slope worsens this to .02935. Among six modern pairs, all-candidate knockout vetoes one wrong v30 call and leaves zero decisions. Direct cleared C2, the stronger [previous sensitivity](2026-12-11_board_blind-replay.md), orders five of six with MAE .02047 and regret .001. Losing selection quality even at matched coverage argues against gating on the intersection of component gains alone. The stress asks how a change wins, and the receipt-level implementation returns diagnostic flags only.

### 2026-12-11 · Exploratory direct intervention before computation

A low-literature truth still has a catalogue prior, and legacy systems lack measured knockouts. Restrict this next comparison to the six fully paired interventions. Report all missing releases. Outcomes have been inspected already and informed the choice of mechanism. This is a sensitivity analysis. With three independent version labels, no new estimate here constitutes prospective evidence.

Use the already recorded member-to-public C2 scale from the [blind replay](2026-12-11_board_blind-replay.md), unchanged. Compare the two direct C2 endpoints with an interpolation using the fraction of reference C2 RR retained in the reference physical-only view, q = v13 physical-only DB C2 / v13 full C2. Price q of a gain at the all-prior knockout and the remainder at full C2. This models prior exposure as a common fraction of transferable credit. It assumes a proxy role for the DB-only reference score and cannot identify the actual population. Include q=.5 as a competing agnostic interpolation and an evaluation over the entire unit interval to disclose dependence on q. Also show .25 times cleared C2 and the corresponding prior-free exact mix. No calibration on v28, v30 or either v31. Compute each public pair alongside method estimates, withholding any directional call when the two endpoints disagree. Show the narrower reference-to-knockout sign sensitivity separately. Do not use public scores or this reference coefficient as a ranking feature. Predict MAE .008–.018 under the reference fraction and likely reversal of v31 tunings. Compare win counts against the simpler cleared C2 and quarter-cleared alternatives. Use the pinned table, CPU only <1 CPU-s, .15 GiB incl imports versus one read and KiB of arrays. Cap 3 GiB, 2 CPUs, limit 20s. Same directory, interventions.json.

### 2026-12-11 · Exploratory direct intervention read

[Measured pairs and unsupported releases](../../data/tmp/paired_deltas_20261211/interventions.json) from 36042, .457 CPU-s and .173 GiB peak RSS. The .023 GiB excess over prediction includes importing the shared tape grader and Polars for this small-table calculation. Four modern releases supply both endpoints. The other 18 lack this matched intervention.

| C2 change used for prediction | MAE | RMSE | Worst absolute error | Ordered |
|---|---:|---:|---:|---:|
| Full prior | .05716 | .06624 | .09878 | 3/6 |
| Equal mixture | .02137 | .02466 | .04084 | 4/6 |
| Cleared | .02047 | .02380 | .03525 | 5/6 |
| Reference mixture q=.81636 | .01080 | .01214 | .02021 | 5/6 |
| Quarter of cleared C2 | .01989 | .02179 | — | 5/6 |
| Quarter of cleared exact mix | .02172 | .02458 | — | 5/6 |

The reference mixture predicts v28 above v30 by .01564 against .025 observed, v30 below v31_f010 by .08381 against .088 observed, and v31_f010 below v31_f035 by .00904 while it led .006. The public order of v28 versus v30 requires q above .50882 and the order of the two v31 settings needs q below .28044. No common q gives both signs. Across the whole unit interval only two comparisons have stable signs, both correct. Four abstentions cost .01675 mean regret. Across q from the reference to one, all six directions persist, including the v31 error. Regret .001 equals the simple cleared score. Only the magnitude fit improved over that control.

The physical DB-only v13 reference differs from v13's shipped slate, and its scale uses an older public measurement. The six comparisons share four known public outcomes and were inspected before this second design. Their small MAE gives no prospective resolution guarantee. For a future paired test, log full and all-candidate-cleared C2 on the same slate and report the q where interpolation reverses. Test the whole system separately on raw queries. Do not promote on this interpolation.

Reproduce with `python -m casmi.eval.deltas` and `python -m casmi.eval.deltas --interventions`. For validated fixed-slate development receipts use `python -m casmi.eval.deltas --pair CONTROL TRIAL` under cpujob. This third command reports trial minus control, full and cleared C2, a sign-change threshold if present, and paired scenario checks. It reads no public scores during scoring. New receipts have synthetic test coverage only. Job 36053 passed 51 replay, screen, transport and delta tests. In 36046 a synthetic test perturbed two distinct lineages while asking for invariance with just one held out. Corrected it to vary one lineage at a time and check every pair involving it.

Verify that sharing the sign-change helper with the paired command preserves every intervention value except process usage. One table read and JSON comparison. Expect <1 CPU-s and .18 GiB peak with imports, 0 GPU, two CPUs and 3 GiB cap, limit 20s.

### 2026-12-11 · Verification

Job 36062 reproduced the entire intervention report excluding process usage, .495 CPU-s and .167 GiB peak RSS. The two quarter-scale controls have worst absolute errors .03600 on cleared C2 and .04041 on the cleared exact mixture.
