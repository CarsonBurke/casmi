---
date: 2026-12-11
line: board
arm: odds-transfer
status: completed
result: "Adaptive held-family RMSE .03431 vs legacy .05286 on 22. Local regret .00513 vs .00987, frontier .01164 vs .01011. Removing v30 alone erases the local regret advantage."
topics: board-probes, eval-protocol, dev-panels, catalogue-prior, prior-shift
code: src/casmi/eval/forecast_odds.py
scratch: data/tmp/paired_forecast_20261211/odds.json
---

## 2026-12-11: odds-transfer (board)

### 2026-12-11 · Adaptive follow-up before arithmetic

The [response covariance test](2026-12-11_board_paired-forecast.md) particularly overpredicts early systems by shrinking the level slope, yet local error prefers much *smaller* price per unit gain. The [matched intervention](2026-12-11_board_paired-deltas.md) found 5/6 modern directions for a v13-relative prior adjustment using the DB-only control. Search found no release-level Rasch or odds transfer comparison. This [difficulty shift](../ideas/public-odds-shift.md) is an adaptive follow-up. C2, the intervention, benchmark, failures and historical scores are already known. Selection bias applies even when the new algorithm never reads its own public outcome.

Use the previous 22-system input contract and the same 845 questions. Price absolute performance from p = C2 RR over 559 catalogue queries. This is an intentionally limited proxy for the complete public task. Treat the change in effective competition (1−p)/p as a common multiplier estimated by the median training-release difference in log odds between p and public credit. Forecast on this shifted scale. Choose C2 because of its shared support and its measured performance in the preceding search. Freeze local, within-lineage forecasts at the historical .25 multiplier times the C2 change. Between lineages use the difference in level forecasts with both endpoints jointly held out.

Primary adds the following prior intervention only when it is measured. Estimate q as one minus mean W1 NP-first rank credit on C2. This independent marker prices what the simple catalogue sort leaves unresolved. When v13 is in the training lineages and a held release has the all-candidate prior intervention, forecast relative to v13 by changing C2 credit at .66 × .85 × 559/607. Give q of this change to prior-free C2 and 1−q to full C2. The v13 prior-free measurement is DB-only. The four newer measurements use suppressed priors on their own slates. For a pair with two measured knockouts use the same blend directly for local changes at .25. If there is no measured intervention, retain the primary odds level or C2 change. Never import v13 public credit while comparing to v13. Record all support. Public labels enter only the training fold.

Controls cover the same odds rule without any intervention, full joint versus local pricing, odds shift applied to exact or legacy instead of C2, and paired log odds. For the latter, treat each RR as fractional success. Against each training release b, sum r_a(1−r_b) and r_b(1−r_a) on the same C2 owners. Smooth each by .5. Add the log ratio to b's public log odds and use the median across training references. This conditions the contrast on discordant ownership. Also report direct anchor forecasts with q=0, .5 and 1. These are competing mechanisms, not additional choices for the primary. Keep the seven declared historical calibrations and their failure cases as comparators.

Use identical family splits, local and frontier subsets, small observed and small exact thresholds, anchor comparisons and both-endpoint exclusion as in the paired forecast. Repeat the independent nested versus post-selection comparison over the expanded menu using the same loss. The nested procedure must discard even a reference intervention when the reference family is the *inner* holdout. Inspect primary local decision sensitivity at all q ∈ [0,1]. Challenge aggregate local regret via the same 4,096 public permutations within lineages, retaining on each permutation the lowest regret among all local rules in both prespecified menus. This addresses the measured menu only. Also check deletion of each additional training lineage and correctly retained signs when using the primary rule before versus after that removal. No formal p-values. All active comparisons retain at least one calibration lineage.

Predict lower level RMSE than .05286, at least 26 correct local signs, a remaining v15.9 reversal and worse generalization than the apparent best calibration when expanding the selector. A promising result needs all original criteria, with actual support on the affected decisions, stable direction on small changes, and a defensible mechanism outside the known four. No submission decision.

Budget once through the same checks (1.04 CPU-s and .48 GiB RSS in 36298) plus batched 4,096 × 22 shifts per fold, using the same public permutations throughout. Estimate 2–8 CPU-s and <.85 GiB RSS including imports vs minimum ~1.1 CPU-s and ~.48 GiB. CPU only, 0 GPU, 2 CPUs, 3 GiB cap, 25s with I/O variance. Synthetic fixtures <5 CPU-s beyond imports and <1 GiB. Store all forecasts, controls and diagnostics alongside the initial report.

### 2026-12-11 · Retrospective read

Job 36352 wrote [all release predictions](../../data/tmp/paired_forecast_20261211/odds.json), SHA-256 0934b4a73126d602547639a71457e44c28df617fb133f6654a5bc4c1f0c04325. It used 1.95 CPU-s, .456 GiB RSS, 0 GPU. Job 36351 passed 17 synthetic tests including replacing every held label in the writer and modern families separately. The archive script reproduces each of seven original calibrations on 22 held levels and 231 jointly held differences within 1e−12. Reproduce first with `python -m casmi.eval.forecast`, then `python -m casmi.eval.forecast_odds`, under cpujob.

| Method | Held RMSE | Local MAE | Local signs | Local regret | Frontier regret |
|---|---:|---:|---:|---:|---:|
| Affine legacy, quarter changes | .05286 | .02628 | 25/40 | .00987 | .01011 |
| Exact odds | .05037 | .02637 | 23/40 | .01238 | .01604 |
| Legacy odds | .04546 | .02628 | 25/40 | .00987 | .01011 |
| Discordant ownership | .05505 | .04459 | 25/40 | .00995 | .01411 |
| C2 odds, no intervention | .04060 | .02562 | 26/40 | .00985 | .01839 |
| C2 odds and intervention, primary | .03431 | .02221 | 28/40 | .00513 | .01164 |
| Same using joint levels for local prices | .03431 | .01912 | 28/40 | .00513 | .01164 |
| Full prior, q = 0 | .04467 | .02562 | 26/40 | .00985 | .01839 |
| Equal mixture, q = .5 | .03587 | .02296 | 27/40 | .00575 | .01254 |
| Cleared, q = 1 | .03289 | .02031 | 28/40 | .00513 | .01164 |
| Expanded nested choice | .03431 | .02221 | 28/40 | .00513 | .00336 |

The empirical q is .64152, anchor price .51664. Local MAE is *lower* when using the level price for differences, contrary to the initial diagnosis. Primary RMSE when additionally removing each other lineage is .03336–.04162. Local orders are fixed by C2 and paired knockouts independently of fitted historical levels, so their stability under calibration deletions is automatic. The modern levels .4540, .4471, .5121 and .5183 all overshoot the public .431, .406, .494 and .488. Only these four levels, six jointly measured local comparisons and 56 contrasts versus non-writer earlier releases support intervention arithmetic. It changes no other pair. The terms “cleared” and “q = 1” describe this limited support.

| Decision cohort | Primary signs | Legacy signs | Primary regret | Legacy regret |
|---|---:|---:|---:|---:|
| Local observed gap ≤.010 | 9/13 | 8/13 | .00138 | .00192 |
| Local exact offline gap ≤.010 | 8/11 | 7/11 | .00191 | .00964 |
| Local observed gap ≥.010 | 20/28 | 17/28 | .00668 | .01357 |
| Latest eight | 22/28 | 22/28 | .01164 | .01011 |
| All | 197/231 | 203/231 | .00435 | .00398 |

The public-small MAE is .00547 vs .00477 on quarter-legacy or no change. The offline-small MAE is .01968 vs .02480. All local regret reduction versus plain C2 comes from the six comparisons among four modern releases. Among those, v28 ahead of v30 needs q above .509 while the two v31 tunings need q below .280. Their observed winner is forecast behind by .00301 vs an actual lead of .006. Against v13, only v15.9 has positive forecast sign (+.00645 vs observed −.034). v30 is nearly tied (−.00008 vs −.123). Withholding all eight latest releases at once prevents any v13 anchor use, yielding RMSE .04649 and worst error .10794. The latest-eight regret criterion fails.

When choosing among 16 methods with inner folds, the outer loss .05820 exceeds the fully inspected optimum .05289 for q = 1. Many inner predictions tie when the intervention is absent, including choosing q in a fold without the only fully measured family. Nested frontier regret .00336 uses different prediction rules across pairs. With all eight withheld jointly, it chooses legacy for all, giving .01011 regret. Among 4,096 within-family outcome shuffles 1.20% of primary local regrets and 5.00% of best fixed-rule regrets are as low as observed. These fractions are descriptive. Prior experimentation, the choice to look at C2 and the measured intervention and historical development all predate this stress. Failure on cross-family updates, limited power on the small regimes and adaptive selection preclude a deployment forecast guarantee.

### 2026-12-11 · Development integration before testing

Expose paired C2 movement under the existing two-receipt reader. Always include the cumulative exact-mix history binding and check the full and cleared 845 contrasts. Neither public outcomes nor a fitted release name enter the new pair's C2 calculation. Separate the historical v13 anchor as an explicitly adaptive sensitivity. Give the q at a directional reversal and a paired sampling interval over the same transitive chemistry families, recomputing the C2 denominator. The cumulative comparison covers the registered original exact-mix contrasts only. This new diagnostic gets no cumulative or external precision claim. Exercise the path on small fixtures only, <5 CPU-s beyond imports, .5 GiB RSS, no real scores or GPU.

### 2026-12-11 · Receipt verification

Run `python -m casmi.eval.forecast_odds --pair CONTROL.receipt.json TRIAL.receipt.json` under cpujob with the same registered panel receipts used by [the common grader](2026-12-11_board_blind-replay.md). The [reader](../../src/casmi/eval/forecast_pair.py) calls the common grader with its cumulative registration intact. It checks the receipt order, roster, both exact-mix contrasts, frozen prior probe and resampling sequence. `development_c2` reports trial minus control under each prior condition and the .25-scaled mixture at q=.64152. Its 95% resampling interval concerns those 559 C2 questions, using the original shared chemistry draws and a fresh C2 denominator. `historical_anchor_only` uses the already known v13 public score, and its levels do not carry a new-release precision claim. Full fixed-slate movement, including generated changes, remains in the cumulative exact-mix entries. Nothing issues a promotion.

Synthetic integration coverage only. The first fixture in 36379 supported just one masked chemistry family and correctly failed the existing empty-class bootstrap check. Put one masked and one C2 owner in each synthetic family. Job 36382 passed 23 checks in .76s, including score reversals, changed public reference, tampered registrations and frozen draw order. No real development receipt, reserved cohort or new outcome was read.

### 2026-12-11 · Release influence stress before arithmetic

The modern thresholds above show the three corrected local C2 signs all involve v30. Test concentration by excluding every comparison involving one endpoint at a time in the fixed ledger. Compare shifted, unadjusted C2 and quarter-legacy directional loss on remaining local comparisons. The latter two have no dependence on historical public labels. Also hold out the two v31 tunings together and the entire modern block together. This is an influence calculation on fixed local recommendations, with every release retained in the primary record. No refitting or authorization to exclude a failed release. Predict removing v30 alone will erase the regret advantage over both simple controls. One existing 285 kB JSON projection and 40 fixed contrasts, <1 CPU-s, <.2 GiB RSS with imports and zero GPU.

### 2026-12-11 · Concentration in a single release

`python -m casmi.eval.forecast_odds --influence` over the fixed ledger used 1.19 CPU-s and .166 GiB RSS. This was .19 CPU-s above prediction including numerical library imports. Job 36392 passed 24 fixture tests. No fits or score reloads.

| Removed comparisons | Remaining | Shift signs / regret | C2 signs / regret | Legacy signs / regret |
|---|---:|---:|---:|---:|
| None | 40 | 28 / .005125 | 26 / .009850 | 25 / .009875 |
| Touching v30 | 37 | 25 / .005541 | 26 / .005378 | 25 / .005405 |
| Touching either v31 | 35 | 24 / .005686 | 23 / .006400 | 22 / .006429 |
| All modern | 34 | 23 / .005853 | 23 / .005853 | 22 / .005882 |

Removing v30 alone erases the local regret improvement against both controls. None of the other 21 single deletions does. Compared with full C2, correcting the three v30 comparisons saves a summed .195 in decision loss while missing the v31 tuning costs .006. A diagnostic for a large prior-related failure is consistent with this behavior. It cannot establish resolution on a new small gain.

Verify the frozen historical read once after sharing the rank projection with the adaptive script. Expect bitwise agreement on the first report apart from usage, and the same 231 contrasts in the second. Floor the two previous passes with the archive scan shared, ~2 CPU-s and .48 GiB RSS. Predict <4 CPU-s and <.7 GiB, two CPUs with 3 GiB cap, 20s including import and I/O allowance. No new scores.

### 2026-12-11 · Independent readback

Job 36397 shared the verified archive read between the original covariance and adaptive odds implementations. All eight original output sections and thirteen follow-up sections matched their saved JSON values exactly, including all 231 pair estimates. CPU 1.66s, .434 GiB RSS, 0 GPU. This checks reproducibility of the arithmetic on the same archive.
