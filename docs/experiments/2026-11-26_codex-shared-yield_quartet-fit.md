---
date: 2026-11-26
line: codex-shared-yield
arm: quartet-fit
status: completed
result: Yield fit passed standalone swap .09545/rho .20178; W1 full LL 64.24% to 63.34%, broad conditional 59.98% to 59.22%. Four-engine swap .10485 fails and full-shelf W1 full_2q is unchanged.
topics: forward-model, training-recipe, shortcut-leakage, architecture, eval-protocol
code: scripts/shared_yield/train.py
scratch: data/tmp/codex_shared_yield_20261126
---

## 2026-11-26 · Train relative yield against measured isomer swaps

The CPU frozen diagnostic found 59.98% native-common-product conditional wins across 1,518 supported W1 exact clean pairs. The archived native score wins 64.24% over the complete 1,548. Conditioning rescues selected severe W1, NP500 and H1 isomers but still wins less than half in each same-formula cell. Common support therefore carries structure-dependent yield information and the frozen emission leaves headroom on these severe cases. This passes the preregistered rationale for a measured-isomer training falsifier. No holdout scores, labels or candidate pairs enter training.

Use the native-peak v3.1 EMA parent and exact signed full-corpus fit guard. Restrict both measured scan owners and their original physical drawings to that same guarded positive epoch. Use the signed V4 joint-donor archive as an index of equal-formula pairs from different metric identities and acquisition copy components. Public measured spectra only. Match instrument/domain/library, polarity and ion. Admit both unknown CE or identical finite CE cardinality with maximum corresponding difference at most two CE units. Preserve 8,699 count-backed quartets indicated by the census, 685 heavy/minor public and 8,014 other public. Reuse the native positive and cross geometry counts, packed rows, scans and fit-noise features. Seal every physical identity and all four cross assignments. The older Omni same-ion arm trained a quartet rank term on its readout and lost NP500 despite improved permutation MRR. Here the new signal is direct common-peak conditional intensity and candidate-conditioned emission logits. [Prior quartet arm](2026-11-25_omni-np_v3-same-ion.md)

Each quartet has two structures A/B and their measured spectra a/b. Compare the two candidate emissions on the identical observed positive product peaks to which both have native support. Normalize the two predicted log-density vectors on this common support and supervise the owner’s linear measured relative intensity. Use a per-spectrum correct-owner pair loss and a symmetric swap contrast. The candidate-only contribution cancels in the cross-spectrum difference of differences. Retain the original observed-peak positive LL anchor. Freeze observation-only noise and mass-resolution parameters. Predeclare the exact weights, optimizer and fixed epoch count before launch. All four cells are training-only. Groups with fewer than two shared product peaks contribute only to the original positive anchor. Use deterministic pooling and report eligible strata and component gradients or observed loss magnitudes.

At held inference emit one unchanged native LL per candidate, with the fitted yield head replacing its frozen ancestor. Common-support comparisons are pair diagnostics and never change nomination, shortlist information or held score input. Qualify exact 1,548 native W1 clean comparisons, the 29/57/34 frontier pairs with equal-formula and archived tight-shared-only cells, NP500 native right and independent swaps with .100 MRR and .25 overlap-rho limits, W1 disjoint_1713 fixed full_2q / v7, NP500 K128 and no-CE H1 K128 all/heavy/Na/Cl. Compare against original v3.1 and ledger no new training folds. Require W1 wins over 65.3%, a material paired severe gain and positive disjoint full_2q, NP500 and H1 transfer for promotion. No held-based epoch or coefficient tuning.

Work floor for each exact pass is a deduplicable 31,014 candidate-scan cells, 24.54M fragment applications, 1.319M retained peak observations and 7.344M signed upper-bound match edges. With quartet indivisibility, 34,796 instances, 27.89M fragment applications, 1.493M observed occurrences and 8.543M signed match-edge capacity per pass. CPU compact stage bound 4.5 GiB/four slots, 40–160 CPU-s forecast, 15 CPU-s floor. Fit GPU forecast remains bounded by fixed pass count and a <=720 GPU-s lease with <=16 GiB device. Specify real-shape ceiling, CPU memory and optimizer before the GPU run. Held native five-panel score has a known 183-s warm baseline and 3.22 GiB peak Torch reserve. Report a fixed epoch endpoint and any failure to complete it without substituting a warm checkpoint.

[Frozen conditional diagnosis](2026-11-26_codex-shared-yield_frozen-conditional.md)

### Stage admission

The physical cohort uses V4 joint-donor public routes and the original kgroups row, not the archived list drawing alias. Positive counts come from the signed kgroups count tape. Cross counts come from the V3 fit and V4 joint-coverage archives. The expected accepted union agrees on overlapping counts. Stage requests 5 GiB host/three slots and a 240 s limit, forecasting 30–95 CPU-s and 1.7–2.6 GiB anonymous. The physical minimum remains 15 CPU-s. Fixed layouts allow 64 indivisible quartets, 256 instances and 450k fragment applications per tile, up to signed capacity.

CPU 27286 sealed all 8,699 quartets as 151 tiles with three static shapes, 34,796 physical candidate–scan terms and exact counts totaling 8,542,682 signed capacity edges. Archive edge counts agree on 78,915 overlapping V3 and 78,872 overlapping V4 occurrences. CPU staging used 8.05 CPU-s, below the estimated floor because paired geometry and sealed indexed records were already resident. It peaked at .87 GiB anonymous and wrote 52.1 MB compressed tiles. There are 2,869 both-unknown CE quartets.

### Registered treatment

Run 16 complete passes (2,416 updates, 139,184 quartets including repeats), fused AdamW and EMA .99. Warm to 6e-5 over 24 updates, cosine to one-quarter. Loss in nats is native positive LL cost at unit weight, common-positive linear relative log-density cost at .4, right-direction pair logistic at .5 and symmetric both-side swap logistic at .25. Fit fragment projection/set, FiLM, item hidden and output parameters. Freeze graph, acquisition encoder, native observation-only gate and learned mass-resolution parameters. Sealed inference requires bitwise frozen parameters and complete registered counts. Train no dataset-specific adjustment.

Signed largest shape has 449,216 fragment applications and 393,216 capacity edges. Each update evaluates about half the active parent training shape while retaining grouped peak log-density gradients. The native full-capacity parent's warm minimum was ~40 ms per step. Here estimate 30–85 ms for the steady step, with a 72.5 GPU-s aggregate steady minimum over 2,416 updates. Expected fit wall with first builds and capture 175–610 s. Use 7.75 GiB declared GPU and 6 GiB host at four CPUs, forecast 4.5–6.9 GiB Torch reserve and 2–4 GiB anonymous, and a fixed 720 s cap. The held likelihood uses existing scores infrastructure and strict independent NP500 permutation controls. Use 6 GiB host, 5.25 GiB GPU and 850 s cap on that job. CPU reductions forecast 12–25 CPU-s and 1.3–1.9 GiB anonymous, with 3 GiB cap at two slots.

CPU admission verified the exact quartet grouping and fixed shapes. The loss and role fixtures passed. The independent review confirmed positive/swap role alignment, autograd on peak signals, validity before the common normalizer, and capture/EMA freeze checks. Fit uses retained observed slots in its fast objective. Only 2 of 13,616 distinct fit scans have one duplicate retained m/z slot each. The frozen diagnostic treats duplicate coordinates as one peak.

Use a slightly wider initial 9 GiB GPU declaration to accommodate the new differentiable peak-signal path, compact transpose and first-time graph capture. The host and time limits stay 6 GiB and 720 s. Unknown CE is kept in the signed spectra without stochastic augmentation. The first captured windows are the representative cost check for the full preregistered fit.

CPU 27288 verified the completed training tape and all targeted shared-yield fixtures. GPU 27290 is the fit, GPU 27291 scores the five signed held lanes, and CPU 27292 reduces the official ranks and all 120 severe pair replays. Each is success-gated on its predecessor.

The intervention changes the training distribution and three auxiliary losses together. This decision read measures the full treatment. Its result cannot isolate which auxiliary term caused any change. A subsequent mechanism test would compare an exact quartet native-anchor-only continuation at the same update and acquisition budget.

### Fit receipt

GPU 27290 completed all 16 signed passes, 139,184 quartet draws and 2,416 AdamW and EMA steps. Ten emission parameter tensors moved. The endpoint checks the other tensors against the parent bitwise. The captured median update took 10.79 ms. Fit application wall was 104.88 s including first builds and capture, with 1.65 GiB Torch reserve and 2.86 GiB peak anonymous. The 61,441,184 native edges across the 16 passes had zero edge/hit overflows and zero nonfinite gradient windows. The slower pre-run resource forecast was conservative. Each pass had 16,673 covered acquisition sides and 8,154 quartets with common support on both sides.

Across the first and final complete passes, common-support owner cross-entropy fell 3.27366 → 3.18509 nats, own/rival win fraction rose .85144 → .87525, and swap win fraction rose .90042 → .91967. Native positive NLL fell −.57717 → −.58799. These are fit-tape statistics. Terminal EMA checkpoint `runs/forward/v4-yield-quartet/ema_fixed.pt`, SHA256 `beabdbed093efc197027beae8f72284bace7532fd32aac58835517e1237ee164`. Job 27291 started the signed held native likelihood evaluation.

### Held result

GPU 27291 scored 1,750,180 fixed physical instances and 254,921,876 monoisotopic edges with zero overflows, 211.91 summed panel seconds and 3.22 GiB peak Torch reserve. CPU 27292 sealed all five panel rank results and the exact frontier pairs. All MRR below uses expected reciprocal rank, cutoff 25.

| Held endpoint | v3.1 peak | v4 relative-yield fit |
| --- | ---: | ---: |
| W1 clean fixed-pair wins, 1,548 pairs | 64.24% | 63.34% |
| W1 disjoint_1713 native LL | .28339 | .27507 |
| W1 disjoint fixed full_2q fusion | .58100 | .58087 |
| W1 disjoint fixed no-library v7 fusion | .33057 | .33005 |
| NP500 K128 native LL | .57800 | .56522 |
| NP500 K128 fixed no-library v7 fusion | .63082 | .62936 |
| NP500 K128 fixed RAG-v7 fusion | .64205 | .64067 |
| NP500 K64 permutation MRR | .09436 | .09545 |
| NP500 K64 right-vs-perm overlap Spearman | .20706 | .20178 |
| H1 K128 native LL overall | .20295 | .18843 |
| H1 heavy | .09971 | .06064 |
| H1 sodium | .12205 | .15251 |
| H1 chloride | .06000 | .06667 |
| H1 K128 fixed v7 fusion | .22059 | .21978 |

W1 clean fixed pairs lose .90 pp [−2.22, +.37], with 41 better pair decisions and 55 worse. W1 disjoint standalone loss −.00832 [−.01357, −.00291]; full_2q fusion −.00013 [−.00112, +.00094] versus v3.1 fusion and −.00433 versus unblended .58520. NP500 K128 standalone loss −.01278 [−.02409, −.00089]. H1 native overall change −.01452 [−.04411, +.01225]. H1 sodium +.03046 [−.00264, +.08334] and chloride +.00667 [0, +.02000] remain small-cohort diagnostics. The NP500 permutation gate passes with or without its frozen tail and with 416 usable overlap queries.

| Frozen severe comparison | v3.1 native wins | v4 native wins |
| --- | ---: | ---: |
| W1 same formula | 6/55 | 5/55 |
| NP500 same formula | 1/29 | 2/29 |
| H1 same formula | 2/33 | 3/33 |
| W1 archival tight shared-only | 3/28 | 2/28 |
| NP500 archival tight shared-only | 0/11 | 1/11 |
| H1 archival tight shared-only | 2/14 | 2/14 |

The combined training treatment passes both NP500 shortcut gates and fails the W1, slate transfer and material severe-improvement gates. The selected frozen conditional rescues define a real error mode. The supervised quartet treatment improves its own train losses and does not recover those rescues under the native held likelihood. Conditional peak densities from the treatment checkpoint were outside the registered held inference comparison, so the result does not locate the failure between conditional generalization and native reduction. The incumbent is unchanged.

[Held treatment report](../../data/tmp/codex_shared_yield_20261126/treatment-report/report.json) · [Training admission](../../data/tmp/codex_shared_yield_20261126/train-stage/receipt.json) · [Checkpoint receipt](../../runs/forward/v4-yield-quartet/result.json)

### Follow-up protocol

Replay the sealed treatment on the same compact 9,453 candidate–scan instances as the frozen CPU diagnostic. Reuse the native treatment GPU scores for parity and require unchanged candidate, scan, retained peak and common-support identity. Compare parent and treatment on identical eligible scans using both the native and tight common-support density. Family-paired intervals and the 1,548 fixed W1 control roster distinguish generalization from selected severe rescue. Prediction is a small conditional change, with any absence of improvement on W1 and severe cohorts favoring a generalization limitation for this recipe. A generalizable conditional gain alongside the native loss would instead implicate reduction or offset. Forecast 550–850 CPU-s, 1.2–2 GiB anonymous, with useful floor 450 CPU-s based on the one previous identical replay. Use four slots, 4 GiB and 480 s cap. The comparison forecasts 4–12 CPU-s, floor 3, with 2.5 GiB cap and two slots.

The separate frozen frontier substitution keeps E2E-v7, TreeCross-v4 and writer evidence fixed, including original writer quarantine and exact family folds. Compare a fixed-weight substitution and refit OOF where supported. Preserve strict NP500 shortcut gates on every candidate score and every ensemble score form for which both signed acquisition roles exist. Compare the full-shelf W1 disjoint incumbent overlay at matched doses.

The frontier CPU read predicts flat or negative changes under frozen and OOF weights given the standalone losses. Preserve the parent's .10439 held-swap failure as a contextual comparison. Estimate 30–75 CPU-s, floor 25, 1.2–2 GiB anonymous, with 6.5 GiB cgroup cap for reclaimable pages, three slots and 260 s limit. Reuse cached score, rank and geometry data. CPU 27312 is the treatment replay.

CPU 27313 chains on the per-peak treatment replay, checks exact native and tight masks and compares the held conditional margins against the frozen CPU tape. CPU 27314 is the frozen four-engine substitution and OOF refit. The panel-wide ranks retain independent native LL. A pairwise conditional score uses the observed common support of two named drawings and so is reported on the fixed pairs.

### Four-engine substitution

CPU 27314 replayed the copy-qualified archived parent, then replaced only its forward channel. Both original weights and refitted family-held-out weights use the same engine eligibility, pooled candidate identities and frozen acquisition roles. Measured 34.56 CPU-s and 1.44 GiB anonymous, with 4.87 GiB cgroup peak including reclaimable file pages.

| Fixed panel and score | Four engine with v3.1 | With v4, inherited weights | With v4, refitted OOF |
| --- | ---: | ---: | ---: |
| NP500 right K64 | .63954 | .64204 | .64143 |
| NP500 swap K64 | .10439 | .10424 | .10485 |
| NP500 median overlap Spearman | .13918 | .12136 | .14160 |
| W1 disjoint_1713 neural four | .44617 | .44539 | .44559 |
| W1 disjoint_1713 full-shelf full_2q overlay | .6106624069 | .6106624069 | .6106624069 |
| H1 K128 neural four | .22750 | .22224 | .21203 |
| H1 K128 raw stage2 plus four | .51453 | .51439 | .51400 |

Both v4 blends fail the .100 held NP500 swap gate. The standalone v4 K64 score passes with right MRR .56686, perm .09545 and rho .20178 on 416 usable queries. The blends have 428 usable queries over 9,629 common candidate drawings. Refitted NP500 right gain +.00189 [−.00742, +.01041] is inconclusive. W1 four-engine substitution is −.00057 [−.00186, +.00069]. Every W1 full-shelf full_2q increment remained zero in all folds. These full-shelf numbers use the frozen frontier replay and differ in denominator and score application from the fixed native shortlist fusion. H1 refitted neural blend loses −.01547 [−.02868, −.00128]. Four-way strict Top-5 misses after substitution are 60 W1, 29 NP500 and 33 H1, compared with 57/29/34 in the original frontier.

[Sealed frontier comparison](../../data/tmp/codex_shared_yield_20261126/quartet-frontier/report.json)

### Exact conditional yield after fit

CPU 27312 replayed the same 9,453 candidate–scan instances with the sealed treatment. It used 633.61 CPU-s and 1.42 GiB peak anonymous, with summed panel clocks of 210.04 s. The final 27313 reduction and exact follow-up comparison verify unchanged coordinates, measured weights, native and tight support on all 634,354 retained candidate peak rows, plus bitwise-identical frozen observation-gate logits. Bag LL CPU/GPU p95 absolute differences are .00889 W1, .05939 NP500 and .06020 H1. Each comparison uses the same exact pair and eligible-scan denominator across checkpoints.

| Cohort | Common support | Parent conditional wins | Treatment conditional wins |
| --- | --- | ---: | ---: |
| W1 fixed clean | native | 59.98% (1,518) | 59.22% (1,518) |
| W1 fixed clean | tight | 58.49% (1,484) | 59.57% (1,484) |
| W1 severe same formula | native | 17/54 | 17/54 |
| NP500 severe same formula | native | 10/26 | 11/26 |
| H1 severe same formula | native | 13/31 | 11/31 |
| W1 severe same formula | tight | 17/50 | 15/50 |
| NP500 severe same formula | tight | 8/19 | 7/19 |
| H1 severe same formula | tight | 13/28 | 13/28 |

W1 fixed native-window conditional change −.76 pp [−2.06,+.50], 48 better and 60 worse pair decisions. Tight-window change +1.08 pp [−.40,+2.53], 70 better and 54 worse. On the archived tight-shared-only severe subgroup, the actual tight density comparison is W1 8/26 → 7/26, NP500 2/5 → 2/5, H1 6/13 → 7/13. The broader exact shared-peak result remains flat or mixed under the selected-severe comparison.

Average absolute conditional KL fell by .04851 nats on W1 truths and by .05149 on their rivals. The same pattern appeared on all three same-formula severe panels. The fit brought both predicted distributions closer to the observation, with no average improvement in the truth–rival KL gap. The broad conditional loss already appears before the native ranking reduction. The tight W1 gain is uncertain and did not carry into the severe W1 tight comparisons. This resolves the prior treatment-result ambiguity for the tested checkpoint and common-support definitions.

[Exact conditional comparison](../../data/tmp/codex_shared_yield_20261126/conditional-comparison-exact.json) · [Treatment conditional replay](../../data/tmp/codex_shared_yield_20261126/treatment-conditional-replay/replay.json)
