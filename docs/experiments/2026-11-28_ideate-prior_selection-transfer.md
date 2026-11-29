---
date: 2026-11-28
line: ideate-prior
arm: selection-transfer
status: completed
result: "In 15 acquisition-matched W1 C2 pairs, saturation Δ Enveda-180 −.03333 [−.10714,.00000], NP examples +.05241 [−.00185,.13475]. NP500 original Enveda-180 timsTOF +.00065, QTOF −.00376; no lower interval supports +.01."
topics: catalogue-prior, popularity, dev-panels, prior-shift
---

## 2026-11-28 · Does named-standard popularity transfer after acquisition matching?

The [moderate popularity test](2026-11-28_ideate-prior_moderate-popularity.md) shows the H1 gain survives simple saturation, without measurable advantage from a falling popularity tail. The raw effects do not identify whether procurement creates the signal or whether H1 differs in instrument, chemistry or the way its correct standards were selected. [Historical selection tests](2026-11-23_ideate_selection-and-ionisation-falsifiers.md) rejected depositor and adduct proxies. An independent exploratory check found only 11 W1 C2 NP examples and 258 Enveda-180 examples in the same timsTOF positive-only cell. The matching target is therefore exploratory and likely underpowered. It is useful for testing direction and for documenting the absence of independent support.

Use the already frozen saturating P/4 cue's per-owner RR changes, with zero outcome for all evaluated misses as before. Compare W1 C2 Enveda-180 to W1 C2 NP examples on exact shared timsTOF, ion bin and capped scan-count tier (1, 2, 3+). Pair distinct families without replacement by nearest median recorded precursor m/z within 35 Da; predeclare globally smallest distance greedy matching with numeric qid tie-break. Report cohort counts before and after matching and, using the same paired qids, each cohort's MRR change and their difference. Pair bootstrap over connected receiving/donor families when feasible. The controls can reject a general purchase or instrument story. W1 NP examples have their own measured collection mechanism, and Enveda's purchased but scaffold-diverse screening cohort differs from H1's named standards.

Read NP500 as a complementary stage-specific assay comparison, using exact issued saturated-cue deltas, official blinded right molecule IDs and their mapping back to the original series queries before reading native library/domain cells. Bind physical spectrum lists to the exact archive and avoid the made-uniform serving copy's library labels. Keep all attempted owners, with paired family estimates by original timsTOF versus QTOF and only sufficiently supported dominant source cells. Do not assign missing H1 vendor labels or infer hidden test chemistry from sample names.

**Before scoring.** I expect the common support to contain fewer than 25 W1 C2 NP examples (P=.75), and the matched Enveda-180 saturated point below +.01 (P=.8). I expect neither NP500 domain's lower interval to establish +.01 (P=.8). The exploration already sets the likely support, so these calls test data quality and transfer rather than provide independent forecasts on W1. For a broad standards story, require positive matched Enveda saturation and consistent candidate chemistry on both measured domains. With sparse support leave the source hypothesis unresolved and retain the no-release decision.

Estimated 2–15 scoped CPU-s, floor about 2, under 0.8 GB anon, no new chemistry parses. Use priority 2 if a full source/guard read requires more resources. No fits, GPU or H2 data.

### 2026-11-28 · Read

Matching retains 15 distinct-family pairs from 39 W1 C2 NP examples and 433 Enveda-180 queries on timsTOF. These 15 pairs form 14 connected family clusters and have median mass gap 2.06 Da. Saturation gives −.03333 [−.10714,.00000] on matched Enveda-180 and +.05241 [−.00185,+.13475] on matched NP examples. The paired Enveda-minus-NP delta is −.08574 [−.22574,+.00185]. Direction supports a difference within the measurement domain. Wide intervals and sparse source overlap prevent separating source selection from residual chemistry. The matched NP point and wide interval cannot be extrapolated to the full board.

All 70 NP500 timsTOF queries trace to Enveda-180. Their exact issued saturation delta is +.00065 [−.01921,+.02143]. Removing the highest single gain of .5 to price sensitivity gives −.00659. The 430 remaining QTOF queries give −.00376 [−.01113,+.00255]. Neither lower interval supports +.01. Original source metadata identifies GNPS 133 queries at −.00393 [−.00896,−.00038] and 55 RIKEN-only at +.00157 [.00000,+.00453]. NP500 source labels in the serving copy were consolidated and would not have supported this check. The predictions hold, with common support deliberately scoped as exploratory after the independent red-team read.

Failure locus: data. The current public standards proxies have different selection protocols and chemistry. The H1 gain cannot be transported by acquisition matching alone. It does not recur in the two Enveda-180 views under the fixed cue.

The reduction takes under one wall second. It uses no model fit, GPU or H2.

[Code](../../data/tmp/ideate_prior_20261128/selection_transfer.py) · [Signed source reduction](../../data/tmp/ideate_prior_20261128/selection-transfer.json)
