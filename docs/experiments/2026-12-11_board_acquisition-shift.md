---
date: 2026-12-11
line: board
arm: acquisition-shift
status: completed
result: "Host acquisition weights yield .05858 held-family RMSE and 20/40 local errors vs legacy .05286 and 15/40. No pair direction is identified among 231 without an acquisition-density cap. All 1,213 visible scans are training copies."
topics: dev-panels, eval-protocol, instrument-shift, board-probes, shortcut-leakage
code: src/casmi/eval/acquisition.py
scratch: data/tmp/acquisition_shift_20261211
---

## 2026-12-11: acquisition-shift (board)

### 2026-12-11 · Input inventory before response access

The [covariate audit](2026-11-29_board-anatomy_covariate-support.md) and [T244](2026-12-11_v32_full-5fold-eval-and-anchor.md) identify all 400 official downloadable questions as training copies from Enveda-180. [The host protocol analysis](2026-11-28_kaggle_board-protocol-cell-panel.md) measured zero heavy questions there and 33/250 in the timsTOF NP examples. The host reports 1–16 scans, median three, approximately 1,500 scans for 400 queries, timsTOF and median neutral mass 348 Da across the full scoring population. Public membership and joint features are unknown. [Held domains](2026-12-11_board_domain-replay.md) and [paired scores](2026-12-11_board_paired-deltas.md) show why repeated measurement of one panel is insufficient.

Test [acquisition overlap](../ideas/acquisition-overlap.md) on the official raw test.parquet as a **training-copy negative control** and on host acquisition constraints as an input-only scenario. First compare schemas and metadata with the [raw 845 export](2026-12-11_v33_masked-policy.md). Audit common fields, instrument names, preprocessing, shared scans, chemistry families and mass/scan support. Use the existing 400-copy provenance. Do not construct labels for the official file. No public scores, candidate predictions or hidden data in this stage. Expect about half the development set on timsTOF and much stronger mismatch to NP than Enveda-180 within that instrument. Before joining the previously inspected historical public outcomes, specify scoring, folds and controls.

CPU only under cpujob. Minimum two raw projections and one source grouping, .3 CPU-s plus ~50 MiB projected metadata. Estimate 1–5 CPU-s, .6 GiB peak with imports, cap 3 GiB, 2 CPUs, 22s limit. No 992 or other sealed cohort. No writes beyond the two new records, isolated modules, tests and the designated scratch.

### 2026-12-11 · Frozen design before constructing weights and reading responses

Input audit 36147 (.753 CPU-s, .36 GiB) found 400 visible owners and 1,213 scans, 845 archived owners and 2,053 scans. The timsTOF subset is 300 Enveda-180 and 196 NP example owners. Visible maximum multiplicity nine exceeds development seven and reported scoring maximum sixteen exceeds both. Base-peak metadata is constant in the archived export. Job 36150 (.399 CPU-s, .19 GiB) found four shared scan indices on two W1 owners. Verify index provenance from the existing copy table. Purge all overlapping connected families from visible-source contrasts. Never estimate a scored test distribution from visible molecules.

* Freeze inputs and weights separately before joining releases. Measured-neutral mass uses the [protocol script](../../scripts/kaggle/protocol_panel.py). Condition on timsTOF. Report missing support in joint scan count, mass band, polarity and multipeak-precursor cells, counting independent connected families. For both directions of held-library replay purge related families, then estimate a source-to-target density ratio with five held-family folds, independently assigned on either side. Visible targets are grouped only by owner. Logistic regression C=1, balanced classes, fold-trained standardization. Features log neutral mass, log count, count one, presence of positive and negative polarity, sodium, CE, multiple precursor m/z differing by >.01. Exclude peaks from primary due to preprocessing risk. Include log1p median peak count as a sensitivity. Never expose identifiers, library, chemistry group, truth or model outputs. Clip at 10 before normalization, also show 5 and 20. Report OOF AUC, query and connected-family ESS, standardized imbalance, library shares and support failures. A high AUC from sampling protocol or metadata can defeat transport even on a single instrument.
* Primary host scenario uses **only** acquisition margins known for the full hidden set. Restrict development to timsTOF, neutral mass 157–1159 Da, 1–16 scans. Minimum relative entropy from uniform with half ≤348 Da, median count three, mean count 3.75. Controls uniform 845, uniform sensor, no mean constraint, means 3, 3.5, 4. Disclose infeasibility or concentration. Bound paired signs when only these margins are known by allowing cell mass up to 10× its eligible empirical fraction, uniform within each count × band × polarity × multi-precursor cell. Compute both extrema on development RR alone. This is conditional sensitivity, no extrapolation to missing support.
* Primary response is weighted mean issued RR at 25 on [the exact shared 845](2026-12-11_board_paired-deltas.md), every zero retained. Secondary normalizes weights separately for member and masked classes to .85/.15 at scoring only. Include every archived release with the earlier registration of legacy conditions. No truth-dependent reweighting in the primary. Primary decision loss is within-lineage regret at half loss for ties or sign-ambiguous bounds. Also show quarter-delta MAE, all 231, frontier 28, historical class mix and zero controls, retrospective held-lineage slope and one-dimensional held absolute RMSE as previously registered. Neither paired calibration endpoint can train its own prediction. Do not treat pairs as independent. Leave each library out in turn and test unscaled source contrasts against that actual label tape, comparing identical purged sources before and after weighting. No official outcomes enter weights.
* Prediction before fitting: host mean 3.75 costs over half of sensor family ESS. Visible ratio tilts toward E180 and fails to reduce public regret versus the sensor baseline. Host weights may improve the benchmark .053 held-family absolute RMSE slightly but fail to reduce local regret across both library shifts. No promotion on these already-seen public outcomes. A credible acquisition signal should improve local and frontier regret over unweighted and sensor controls, reduce held absolute RMSE, and reduce local regret on both held libraries.

CPU only, 2 CPUs, 3 GiB cap, 25s limit each. Inputs require once-through pinned metadata, roughly 60 small convex fits and ~0.5 MiB matrix work, floor .6 CPU-s and .18 GiB incl imports. Predict 2–7 CPU-s and <1 GiB. Replay requires same archive projection as 36030 (~2 CPU-s, .44 GiB), ~462 small LPs sharing constraints, expected total 3–10 CPU-s and <1 GiB. Fixture suite <5 CPU-s beyond imports and <1 GiB. Keep frozen weights, diagnostics and all replay contrasts in the declared scratch.

### 2026-12-11 · Frozen inputs

Job 36161 rejected mixed-instrument bags before fitting. W1 reports mixed acquisition domains as “other”. Apply that convention to the integrity check only. Job 36162 then produced [weights](../../data/tmp/acquisition_shift_20261211/weights.parquet), SHA-256 550fa25ace10ff933793d4e2d9a01abbf5d5653e5ff2b23ce31314e571ce5bfe, and [input diagnostics](../../data/tmp/acquisition_shift_20261211/diagnostics.json), 1.238 CPU-s, .447 GiB RSS. Every visible scan maps to an Enveda-180 copy. The four W1 overlaps are outside all connected families of this 845. Visible raw peak counts differ from the preprocessed archive in 503/1,213 scans, so use matching post-clean counts for peak sensitivity.

| Ratio target from source | OOF AUC | With peaks | No support | <5 families | Source family ESS before → after |
|---|---:|---:|---:|---:|---:|
| Visible from tims | .621 | .619 | 5/400 | 47/400 | 178 → 151 |
| Visible from E180 | .591 | .588 | 10/400 | 77/400 | 177 → 158 |
| Visible from NP | .717 | .724 | 21/400 | 80/400 | 69 → 44 |
| E180 from purged NP | .727 | .729 | 16/300 | 80/300 | 80 → 43 |
| NP from purged E180 | .713 | .717 | 44/196 | 81/196 | 193 → 104 |

The visible control increases E180 weight .605 → .658. It brings the largest absolute standardized difference among eight acquisition covariates and peak count from .252 to .096, leaving .371 when transporting from NP alone. Host mean 3.75 yields ESS 162 owners / 119 connected families from 496 / 178 for the tims subset. I overpredicted the family ESS loss. Three rows outside host range were excluded. Mean 3.0 or 4.0 gives ESS 193 or 73 families. The equality constraints do not identify weight on unseen 8–16 scan bags. **Public and historical responses have not been joined to these weights yet.**

### 2026-12-11 · Acquisition and historical replay

Job 36174 reproduced all source cells for 22 releases, 1.957 CPU-s, .522 GiB. [Replay](../../data/tmp/acquisition_shift_20261211/replay.json), SHA-256 1163819b339d2554783577d3722fdf65f65b8b28d14deac85992c7319000493d, preserves release scores and pair orientation, held predictions, aggregate losses and LP bounds.

| Primary raw RR weights | Held absolute RMSE | Within-lineage wrong / 40 | Regret | Quarter-delta MAE | Frontier regret / 28 | All-pair regret / 231 |
|---|---:|---:|---:|---:|---:|---:|
| Legacy aggregate | .05286 | 15 | .00987 | .02628 | .01011 | .00398 |
| All 845 | .05885 | 16 | .01050 | .02813 | .00996 | .00539 |
| timsTOF | .06121 | 21 | .01490 | .03153 | .00996 | .00638 |
| Host margins | .05858 | 20 | .01343 | .03052 | .00996 | .00613 |
| Visible copies | .06363 | 21 | .01490 | .03129 | .00996 | .00626 |
| No change | — | 40 ties | .01375 | .02750 | .02548 | .03745 |

Host-margin local MAE became .03084 with held slopes. For v15.9 minus v13 the host quarter-delta forecast was +.0088 against −.034. For v28 minus v30 it was −.0304 against +.025. The LP over all supported cell masses with 10× cap and specified margins ordered 90/231, with one error. It called 7/40 local, with one error, regret .01185 after charging half for 33 abstentions. The error was v28 minus v30. Its feasible development delta was [−.20765, −.01218] even though [paired all-prior removal](2026-12-11_board_paired-deltas.md) changes the direction. Median local support interval width .20758. The fitted host tilt includes one weight 18.04× uniform. Treat the 10× cap as a separate stress.

Held-library source odds improve unscaled local NP→E180 regret .00781 → .00749 and worsen E180→NP .01111 → .01950. Corresponding all-pair changes .02729 → .01458 and .01827 → .02113. The weaker target has 44/196 queries without joint-cell support. Capping at 5 or 20 or adding peak count did not rescue it. Acquisition overlap alone cannot address changes in chemistry or catalogue exposure within supported cells.

A material design issue emerges at the response stage. All 238 masked cases are timsTOF. Their share moves from .282 overall to .480 on the sensor and .452 after host weighting. The registered .85/.15 scoring sensitivity gives held RMSE .05496 overall, .05538 sensor, .04940 host, .05735 visible. Host local regret .00795, MAE .02549, frontier regret .00996. The .85/.15 assumption depends on unobserved hidden membership. One member gets 6.68% of within-member mass. Report this as secondary and inspect leverage.

### 2026-12-11 · Sensitivity registration after observing historical results

No new point estimator. Remove each positive-weight connected family in turn with frozen weights, recompute the two class means and raw RR, and measure the fraction of within-lineage signs that can flip and range of retrospective losses. Report the host margins after class re-normalization. Compare the LP policy with equal coverage controls by absolute development difference, with all ties deterministic in archive order. Repeat the LP without any density cap. This permits extreme weights on rare cells and is intended to falsify unqualified robustness to acquisition mix. Expect several local signs to flip with just one family, fewer LP calls and loss of robustness on v28 vs v30. CPU scope repeats one validated archive read and LP block, additional grouped sums over ~500 × 22 and held absolute fits by vectorized leave-family-out least squares. Minimum as in 36174, predict 2–7 CPU-s and <1 GiB including imports. 2 CPUs under cpujob, 3 GiB cap, 25s.

### 2026-12-11 · What the margins identify

[Stress read](../../data/tmp/acquisition_shift_20261211/stress.json), SHA-256 65622de430377c1d307e573a3d469fc3da352a748b0c4d35852bc117cdebe713, job 36187, 2.252 CPU-s, .549 GiB. With the 10× cap the LP's local regret .01185 slightly improves on .01229 for each of the three largest-magnitude controls at seven decisions. Across all 231 it gives .01696 at 90 calls, versus .01829 for the largest unweighted differences. Restricting to frontier yields .01280 versus .01334 for the magnitude of the host shift. Much of the historical separation comes from older lineages. The correctly ordered local calls include v7-fix vs v8 and vs v13, plus v28 vs both v31s.

**Without the density cap none of the 231 directions is identified.** Each pair gets its own feasible extremes, retaining observed conditional means and the imposed mass and scan constraints on the 493 supported bags. For example v28 minus v30 spans [−.29444, +.08333]. This does not establish a single distribution reversing all contrasts. Unknown support beyond the archive, unknown chemistry within cells, uncertainty about approximate margins and the unavailable public fraction are additional uncertainties. The strongest assumptions in the seven local decisions are empirical conditional transfer and the 10× cell density ceiling.

Deleting one of 367 positive-weight families with weights fixed can reverse 2/40 local signs on the host scenario, with held absolute RMSE .05769–.05945 and local regret .01225–.01490. Restoring the .85/.15 class shares changes 5/40 local signs under family deletion, with RMSE .04832–.05138 and regret .00635–.00873. This normalization gives effective 104 owners and 89.5 families. It also moves mean scans to 3.828, fraction ≤348 to .518 and fraction above three scans to .513, **violating the median scan constraint**. Neither evaluation identified a transferable score at the size of intended improvements. The primary failed the predeclared comparison on local decisions, frontier improvement, absolute calibration and NP transfer. Do not replace the evaluation default on this basis.

Reproduce under cpujob from the project root with `python -m casmi.eval.acquisition`, then `python -m casmi.eval.acquisition_replay` and the latter with `--stress`. The two stages reject changed input digests and a new source roster. Run `python -m casmi.eval.acquisition_replay --pair CONTROL TRIAL` on two validated development receipts for diagnostic full and prior-cleared shifts. It reports trial minus control, both supported-cell bounds and the separate class-mix sensitivity. There are no hidden-score estimates in that path. Job 36195 passed 17 fixture tests in 1.07s, .15 GB peak anonymous memory. Pair receipt wiring was exercised synthetically. These experiments used the development archive only and pre-existing historical public scores. They do not include the sealed cohort.
