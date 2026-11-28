---
date: 2026-11-27
line: stage2-v6
arm: consensus-tcv8b
status: completed
result: "Both v8b Stage 2 arms fail NP500 SwapGuard: v7b/A/B right .661609/.655473/.660012, perm .097606/.102256/.107893, rho .086699/.051712/.097705. A W1 disjoint capped shelf .636376, delta −.001543 [−.004815,+.001760] vs v7b. B W1 disjoint swap-clean K128 .451871, +.009298 [+.002114,+.016507] vs A. Best NP500 hybrid .669797 also fails perm .104604. Gate stop leaves strict shelf and B capped shelf unfinished."
topics: ranker-gbdt, prior-shift, eval-protocol, shortcut-leakage
---

## 2026-11-27 · Centered structural consensus with TreeCross-v8b

The [v5.3 control](2026-11-27_gemini_stage2-v5-refit.md) reached .63792 on W1 disjoint shelf
and .66161 on NP500 with perm .09761 and rho .08670. Its H1 transfer was H1-informed through
feature selection. The [v8b promote record](2026-11-27_treecross-v8_v8-comp-warmstart.md) shows
engine-level gains on every held panel. The closest match from `casmi.records find 'structural consensus'`
is the [archived set oracle](2026-11-24_setrank_archived-oracle.md): NP500 top-64 fusion .6366 to
.6445 with fixed uncentered structural consensus. It did not test density-centered propagation
or a paired W1/SwapGuard refit.

### Before the runs

Compare a fresh v7b control with A (only TreeCross score replacement on identical rows), then B
(A plus Morgan binary r3 neighborhood evidence on the already-issued native bags). Shelf rows
outside K128 retain the same pointwise features and no graph features. W1 uses the original
5 family folds, 300 rounds, learning rate .04, .45 non-NP copies and .50 Writer dropout
where specified by the corresponding v5.3 comparisons. NP500 uses the W1-disjoint swap-clean
noprov ensemble. Keep incumbent engine normalization in that transfer and fit graph spread floors
on W1 training folds. H1 uses the original W1-disjoint K128 track and inherits H1-informed feature
selection. Use family-paired bootstrap and report W1 disjoint/strict, pool/np, pool/pub, >=550 Da,
NP500 right/heavy and perm with median rho, and H1.

Prediction: A improves W1 disjoint shelf by .002–.012 and NP500 right by .005–.020 over the
fresh v7b control. B improves W1 by .000–.008 and NP500 by .000–.010 over A if nearby
independently supported structures carry information beyond the existing pointwise scores.
Centering removes the conditional uniform-density baseline exactly. Correlated shifted engine
scores can still reveal geometry, so perm <= .100 and rho <= .25 are both required.

For the label-free diagnostic compare average engine posterior with the same score plus one unit
of mean centered neighborhood contrast, full versus same-formula, on fixed native bags.
The alternate scorer is a ridge-regularized query-softmax over the four within-query z-scored
engines and structural contrasts, trained only on W1 folds. Compare it and a fixed 50:50
query-standardized mixture with B to matched pure GBDT. Predict standalone +.000–.008 and
hybrid within .01 of B. NP500 is external to these fits and uses no label tuning.

Compute: CPU only, zero GPU-s. The incumbent spent ~1,382 wall-s on 4 CPUs for additional
disjoint fits. A/control/B retain only requested shelf modes and necessary K128 fits, plus strict
shelf. Predict 1.5–2.5 CPU-h per model family and 6–9 GiB peak anon (cap 13G, 4 CPUs each).
The training minimum is the LightGBM histogram work for 6 shelf and 4 K128 fits across five
folds, with 300 rounds, shared panel scans and augmentation; estimated ~1.2 CPU-h per family.
For B the additional K128 graph work is ~10 CPU-s given <1 ms/query and reused across folds.
Minimum resident memory is ~1.7 GiB for the largest dense feature and augmented training
matrices and ~2 GiB for histogram/binned data and the loaded tapes. The independent diagnostic
expects ~.025 CPU-h and 1–2.5 GiB anon, including ~6 CPU-s for graph/lookup, ~8 for listwise
fit passes, and ~20 for joining and paired/rho reporting. No candidate widening, banned
popularity input, disallowed spectral libraries, or new pretrained weights.

### 2026-11-27 · Writer input correction before the complete B run

The archive loader leaves W1 Writer PMI absent; both existing W1 Writer tapes contain
only canonical q. The exact v4 formula-only tape in the [frozen PMI replay](2026-11-26_codex-writer-pmi_np-switch.md)
matches the v4 canonical q tape used here and covers 218,267 of 218,896 disjoint rows.
Resolve graph-only v4 PMI as unchanged q minus that registered, spectrum-blind reference.
Use canonical v4 consistently on the other arms, which already permit it as a pointwise feature.
Use PMI alone for the swap-clean graph. Keep all pointwise A/B inputs byte-for-byte compatible with the incumbent
recipe. The early diagnostic without the W1 null tape was a three-engine W1 check. Retain a
separately labeled canonical four-engine W1 sensitivity and rerun the primary standalone
and linear checks with the fixed v4 PMI binding. No result from the superseded B job was used.

### 2026-11-27 · Fixed posterior and listwise diagnostics

All scores below are MRR@25 on the original query denominators with family-paired 95% intervals.
The frozen null tape has 218,267 finite W1 roles, and the guarded conditional Writer scores leave
118,071 usable PMI roles. The other three engines cover all 218,896 roles. Writer PMI covers
22,479 NP500 right rows and 19,904 perm rows out of 24,787 on each. Missing engine scores
stay absent. Every NP500 query has a single candidate formula, so its two graph variants are
identical. On W1, full-bag fixed consensus beats same-formula by .000378
[.000104, .000726] across 1,460 families.

| Treatment versus control | W1 disjoint K128 | NP500 right | NP500 heavy | NP500 perm | Median rho |
| --- | --- | --- | --- | --- | --- |
| Raw mean posterior | .421441 | .637445 | .630740 | .103845 | .185779 |
| Fixed full-bag graph versus raw posterior | .423196, +.001755 [.000161, .003414] | .638524, +.001079 [−.003391, .005468] | .630581 | .104553 | .161087 |
| Fixed same-formula graph versus raw posterior | .422818, +.001377 [−.000252, .003003] | .638524, +.001079 [−.003391, .005468] | .630581 | .104553 | .161087 |
| Pointwise-only listwise fit | .434377 | .647346 | .653897 | .100073 | .129495 |
| Graph listwise versus pointwise listwise | .443195, +.008819 [.004405, .013347] | .651511, +.004166 [−.004826, .013191] | .661310 | .102966 | .135934 |
| B GBDT plus graph listwise, versus B GBDT | .453648, +.001777 [−.003224, .006848] | .669797, +.009784 [−.002208, .022081] | .664681 | .104604 | .107424 |

The pointwise listwise score exceeds the raw perm cap by .000072865. The A-plus-listwise
mixture misses it at .101850. The graph lift on W1 reproduces under two contracts,
but none of these variants pass both gates. The graph's uniform-density subtraction
cancels exactly on flat posteriors with fixed valid support. A swap can still leave
nonuniform, geometry-dependent scores or missingness. Nonlinear combinations can exploit this
variation, so the centering identity cannot replace the empirical guard.

The warmed K128 kernel read 256 real W1 slates in .154 ms/query full and .126 ms/query
formula-only on one local CPU. The final diagnostic's exact W1 sidecar gather plus both
projections ran in .659 s across 1,713 queries (.385 ms/query). Per-query full-bag gather
plus kernel p95 was .696 ms and p99 was 2.87 ms under load. No GPU timing was taken.

[Standalone receipt](../../data/tmp/stage2_v6_20261127/diagnostics/standalone.json) (27970,
26.52 CPU-s, 2.41 GiB peak anon) and [hybrid receipt](../../data/tmp/stage2_v6_20261127/diagnostics/hybrid.json)
(27973, .92 CPU-s, .70 GiB peak anon). Both used zero GPU-s.

### 2026-11-27 · Stage 2 refit and decision

Keep the signed v7b Stage2-v5.3 recipe. The clean v8b swap missed the NP500 perm cap
at .102256. The centered refit missed at .107893, compared with v7b at .097606.
Median rho was .086699/.051712/.097705 for v7b/A/B, respectively, across the same
428 eligible queries (415 families). Paired median-rho changes were A−v7b −.034987
[−.071089, +.023805] and B−A +.045992 [−.023018, +.097298].
The label-free pointwise NP500 normalization follows the incumbent replay.
The graph spread floors use each W1 training fold exclusively.

The lead stopped all three jobs when both treatments missed the hard gate.
W1 strict shelf was unfinished in every arm. B's completed disjoint shelf aggregates
were .55502 noprov and .62393 nopop. Cancellation preceded its capped-prior headline
and the disjoint shelf per-query write, so B's shelf results do not have paired
intervals. The early W1 canonical-posterior sensitivity was superseded by the exact
PMI replay.

| Panel / cohort / arm | n | v7b | A v8b | B centered | Δ A−v7b [95% CI] | Δ B−A [95% CI] | Δ B−v7b [95% CI] |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| W1 disjoint shelf / capped_prior | 1713 | 0.637919 | 0.636376 | — | -0.001543 [-0.004815, +0.001760] | — | — |
| W1 disjoint shelf / nopop | 1713 | 0.624413 | 0.625097 | — | +0.000684 [-0.002654, +0.003969] | — | — |
| W1 disjoint shelf / noprov | 1713 | 0.551255 | 0.554309 | — | +0.003053 [-0.000860, +0.007458] | — | — |
| W1 disjoint shelf / capped / pool/np | 71 | 0.912852 | 0.911539 | — | -0.001313 [-0.019753, +0.010678] | — | — |
| W1 disjoint shelf / capped / pool/pub | 832 | 0.693704 | 0.692206 | — | -0.001499 [-0.007194, +0.004052] | — | — |
| W1 disjoint shelf / capped / heavy_550 | 228 | 0.757569 | 0.757861 | — | +0.000293 [-0.008999, +0.009767] | — | — |
| W1 disjoint swap-clean K128 | 1713 | 0.438683 | 0.442572 | 0.451871 | +0.003890 [-0.003402, +0.011011] | +0.009298 [+0.002114, +0.016507] | +0.013188 [+0.005420, +0.020902] |
| NP500 right | 500 | 0.661609 | 0.655473 | 0.660012 | -0.006136 [-0.017933, +0.004215] | +0.004539 [-0.005956, +0.015534] | -0.001597 [-0.015609, +0.011381] |
| NP500 right / heavy | 166 | 0.653440 | 0.648115 | 0.645290 | -0.005325 [-0.030940, +0.019126] | -0.002825 [-0.024032, +0.018590] | -0.008150 [-0.038442, +0.021574] |
| NP500 perm | 500 | 0.097606 | 0.102256 | 0.107893 | +0.004650 [-0.003324, +0.011973] | +0.005637 [-0.002520, +0.014318] | +0.010288 [+0.000115, +0.020353] |
| H1 / capped_prior | 154 | 0.526744 | 0.521170 | 0.528337 | -0.005574 [-0.023707, +0.012890] | +0.007167 [-0.001880, +0.018410] | +0.001593 [-0.015297, +0.019916] |
| H1 / nopop | 154 | 0.440231 | 0.428872 | 0.457650 | -0.011359 [-0.028991, +0.005785] | +0.028778 [+0.009389, +0.051566] | +0.017419 [-0.003488, +0.040233] |
| H1 / noprov | 154 | 0.318878 | 0.297175 | 0.323020 | -0.021702 [-0.040096, -0.007434] | +0.025845 [+0.002456, +0.049608] | +0.004142 [-0.021997, +0.030234] |
| H1 / capped / heavy | 49 | 0.585649 | 0.572190 | 0.572676 | -0.013460 [-0.036879, +0.001086] | +0.000486 [-0.008180, +0.007731] | -0.012974 [-0.036834, +0.002686] |

Control reproduced the archived W1 shelf, NP500 and H1 headlines. H1 transfer
uses W1-trained folds and inherits H1-informed feature selection. The B−A
swap-clean K128 change measures the full graph block, which includes graph
projections of the archived v4 PMI. The fixed-posterior and listwise contrasts
above isolate adding geometry while holding the input logits constant.

The reusable kernel and serving seam passed all 11 focused tests, including
exact shuffled scores from a serialized graph fixture, candidate padding
and missing fingerprints, and Writer dropout that recomputes its graph
channels. The live path can pass the existing packed sidecar into a bundle
that requests graph features. The failing gates leave active-v8 with the
existing Stage 2 model. H2 stayed sealed, and all candidate widths and
existing engine score tapes were fixed.

Jobs 27946/27945/27967 were stopped after 988/988/737 wall-s with peak anon
6.62/6.49/7.70 GiB (13 GiB cap each), with zero GPU-s.
[Per-query and score ledgers](../../data/tmp/stage2_v6_20261127/),
[A−v7b](../../data/tmp/stage2_v6_20261127/a_vs_control.json),
[B−A](../../data/tmp/stage2_v6_20261127/b_vs_a.json),
[B−v7b](../../data/tmp/stage2_v6_20261127/b_vs_control.json),
[paired rho](../../data/tmp/stage2_v6_20261127/rho_pairs.json).
