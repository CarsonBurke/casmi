---
date: 2026-11-28
line: ideate-system
arm: shortlist-context-invariance
status: completed
result: '.518 H1 native prewriter score parity 2.7e-15 over 3,850 frozen keys; Stage1 K128 context changes 18 first keys and loses −.01343 [−.03949,.00887], spectral subset −.00763. Hindsight context choice +.02752 [.01194,.04619]; best fixed control +.00474 [−.01079,.02226].'
topics: ranker-gbdt, dev-panels, eval-protocol
---

## 2026-11-28 · Prediction before changing the frozen feature context

The .518 ranker scores literal structures with some absolute evidence and many relative features. A width or alias change can alter the score of a finalist without changing any evidence from that key. Previous %-rank repair improved H1 by .0346 for the older Stage2-v5.2 feature mismatch. The current question is which decisions depend on unrelated rows in an exact incumbent replay. [Older feature defect](2026-11-27_lead_h1-autopsy-and-h2-freeze.md) · [Serving geometry mismatch](2026-11-28_kaggle_active-v7-board-autopsy.md) · [Exact-input popularity perturbation](2026-11-28_ideate-prior_fixed-counterfactual-cap.md)

Use the same archived exact H1 native prewriter stage and five .518 booster folds, and require pristine score parity within 2e-6. Freeze every row representing the native first 25 distinct keys, but score only the original highest-scored literal drawing of each key to remove alias selection. Recalculate the original feature expressions against four contexts: all finalists plus the best native Stage-1 ranks up to a minimum of 128 literal rows; all finalists plus a deterministic half of the nonfinalist rows selected by (qid, ik14); its disjoint mirror; and keeping one native representative per nonfinalist metric key while preserving all finalists. Also read a separate treatment changing just the spectral-context block on the first context, preserving other features. In each case hold raw inputs fixed. Rotate no thresholds after seeing truth. Rescore those same first 25 keys and keep all remaining positions unchanged. Equal-score truth ranks use expected ties. Record exact first-winner change, paired net RR, and hindsight best of frozen contexts and baseline. The deterministic half masks are a matched nuisance-motion control, not candidate evidence.

Predict a hindsight native H1 ceiling over +.015 (P=.65), no single predetermined treatment yields +.010 point gain (P=.70), and at least one treatment changes the first key on 10 of the 154 owners (P=.55). Kill the fixed policies if all effects are inside ±.01 or worse than baseline and no positive interval. Continue to a W1 test if meaningful ceiling survives or controlled harmless-context motion is large enough to audit. These are prewriter changes, not a direct final board estimate, and stable-reference reasoning applies only to alternatives that do not carry useful shared evidence.

Analytic floor is one signed 76,619-row H1 feature reconstruction, a small frozen-matrix read and frozen scores for 154 × 25 keys in five contexts and baseline. Estimate 5–35 CPU-s and .6–1.4 GiB anon (floor .4), two threads under a 2.5 GiB priority-2 CPU cap. No fit, GPU or H2.

## 2026-11-28 · Frozen H1 native prewriter replay

| Context | Rows used by relative features | First keys changed | Native prewriter Δ MRR [95% family interval] |
| --- | ---: | ---: | ---: |
| Native | 76,619 | 0 | .00000 |
| Best Stage-1 128 plus frozen finalists | 21,044 | 18 | −.01343 [−.03949,+.00887] |
| Same Stage-1 context, 115 spectral-relative columns only | 21,044 | 16 | −.00763 [−.02662,+.01012] |
| Deterministic first half-tail | 40,379 | 7 | +.00474 [−.01079,+.02226] |
| Deterministic complementary half-tail | 40,496 | 8 | +.00026 [−.01028,+.01167] |
| Coalesce cached nonfinalist aliases | 75,807 | 1 | +.00032 [−.00185,+.00309] |
| Hindsight including native | — | — | +.02752 [+.01194,+.04619] |

The measured layer is the .518 model's archived prewriter H1 issue, MRR .52724 on 154. Every one of its 3,850 emitted drawings has a cached key. The booster scores reproduce to max absolute difference 2.7e-15 on those drawings. All variants compare the same scored drawings and reorder only those positions. The native cache gives keys on 29,591 of 76,619 literal rows. The context protects all cached aliases of finalists and leaves unkeyed rows intact in the alias-coalescing arm. The width and hash arms can remove unkeyed tail rows. This substituted an exact archive read for the fully keyed context initially planned. No new keys were computed for the accepted replay.

All three predictions held. Brier .138 on three calls. The spectral block alone moves 16 winners when only the comparison population changes. The deterministic one-context policies all fail the release gate. The hindsight rescue is spread across 27 owners and uses the truth to select the context, including positive motion from arbitrary thinning. Hindsight therefore demonstrates sensitivity to nuisance rows and an in-principle source of error, with no warranted conversion fraction. Price the same frozen perturbations on W1 and test context averaging separately against both half-tail controls to see if label-blind stabilisation reduces harm.

The successful mlq job 29961 used 3.02 scoped CPU-s, about 7.25 with imports, and .855 GiB peak anon. Two attempts were cancelled after the sibling helper fell back to expensive uncached whole-shelf keying. Narrowing to archived emitted drawings and certified cached keys removed that step. Two short retries exposed the sparse cache and corrected the result-writer variable. [Code](../../data/tmp/ideate_system_20261128/shortlist_context.py) · [Input bindings and replay](../../data/tmp/ideate_system_20261128/shortlist_context.json)

Failure locus: objective. A fixed context cut alters the score without providing a label-free way to decide which alterations improve the finalist order. The comparison population affects the result, but choosing from the tested shifts remains a truth oracle.
