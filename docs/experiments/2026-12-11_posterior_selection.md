---
date: 2026-12-11
line: posterior
arm: selection
status: completed
topics: eval-protocol, dev-panels, neural-ranker, shortcut-leakage
result: "On 845 exact development keys, best of 16 Δ+.00345 [−.01486,+.02176] vs source_open, held-fold choice Δ−.00107. Centered equal-means replay found ≥.01 in 45.37% of draws."
---

## 2026-12-11: selection (posterior)

How much apparent progress can search alone manufacture on this development roster? The [two posterior experiments](2026-12-11_posterior_rival-attention.md) gave .75821 for no_mass and .75476 for the repeated source_open control. Both outcomes are already known. The [calibration audit](2026-12-11_board_blind-replay.md) found .05286 public RMSE on whole held-out model families. The [inverse selection record](2026-11-22_inverse2_s1-p-through-stage-2-pre-registration.md) and [v12 trust](2026-12-03_v12_regime-engine-trust.md) motivated preserving dependence. Records search found no sequential testing protocol. This retrospective [family replay](../ideas/family-selection-replay.md) measures the extra model-choice step for this particular menu, conditional on all the prior adaptation used to create it. It cannot certify the panel or transfer to hidden conditions.

Freeze both checked canonical releases, 35950 and 35972, and score all 16 distinct standard arms. Exclude cleared and evidence-only diagnostics from the menu. Require the repeated control's scores, including diagnostics and missing-answer probabilities, to be identical. Recompute key-deduplicated expected-tie RR@25 on all 1,012 views with misses at zero, declared precursors only. Choose by the fixed .85 member / .15 masked-C3 mix of 845 distinct truths, using registration order to resolve ties. Score v32, v13 oracle and v13 raw-window emulation as external controls only. Assess every pair on all declared slices. Bind prepare.json a1c863e5…, fit/train.json 2d419960… and shift/train.json 911c0a52… in scripts/posterior/selection.py.

For each family, choose using all the other families and issue its selected ranks. Repeat leaving whole archived folds out, then pool once by the same exact mix. These hold out the selector only. With 16,384 paired family bootstrap draws, renormalize the two cells separately. Record the winner share per arm and in-bag gain over source_open versus gain on unused families. The latter has fewer unique families and is a stability diagnostic. In the same draws center each arm's paired gain at zero before maximizing, measuring how often equal means give apparent gains ≥.005, .010 or .020 with this covariance. Report the simultaneous 95% envelope using the .95 quantile of the largest absolute centered contrast divided by its own bootstrap SD across all 171 pairs of 19 systems on exact. Report marginal family intervals for each supporting cell. Approximate 80% power for an upward shift as the simultaneous half-width less the .20 quantile of centered paired gain, holding the covariance fixed. These intervals condition on a fixed menu and fixed fits. They do not cover the evolution of the menu, repeated searches, proposal regeneration or the leaderboard.

Expect no_mass to win <60% of the draws, in-bag minus unused-family advantage .002–.010, ≥.005 artificial gain in at least 25% of draws, and pairwise simultaneous resolution >.010 for no_mass vs source_open. Predict neither family-wise selection nor fold-wise selection closes the gap to v32. Output data/tmp/rival_attention_20261211/canonical/selection.json. CPU only. One pass through projected scores and hash inputs plus family counts, ~1 CPU-s and ~150 MiB of projected data and arrays minimum. Expected 3–10 CPU-s and .6–1.1 GiB RSS, cap 3G / 2 CPUs. Unit fixtures <5 CPU-s beyond imports and <1 GiB. Zero GPU-s.

### 2026-12-11 · Selector replay

Job 35984 [results](../../data/tmp/rival_attention_20261211/canonical/selection.json) via `python -m scripts.posterior.selection`, 2.63 CPU-s and .54 GiB RSS, .36 GB peak anon. Job 35982 passed all seven fixture tests including the independent family resampling and maximum-statistic checks. Both earlier reports reproduce exactly on exact, v13cond, masked C3 and all. The 1,012 views span 660 families. The exact mix spans 611 families, with 16/607 member and 45/238 masked C3 retrieval misses. The np250 label in this archived roster covers 157 questions. All declared slice intervals are in the artifact.

| Choice | Exact | vs source_open | vs v32 | vs v13 raw window | vs v13 oracle |
|---|---:|---:|---:|---:|---:|
| Maximize on the full panel | .75821 | +.00345 | −.01210 | −.02229 | −.04660 |
| Hold each family out | .75821 | +.00345 | −.01210 | −.02229 | −.04660 |
| Hold each of five folds out | .75369 | −.00107 | −.01662 | −.02681 | −.05112 |

No_mass won all 611 leave-one-family-out choices, four of five leave-one-fold-out choices, and only 8,802/16,384 bootstrap draws (53.72%). Deleting one family tests the influence of that family. It says little about how a new mix of families would move the ordering. The gain of each resampled winner over source_open averaged +.00536 in the selection sample and −.00312 on the unused families, a .00848 gap. Only 31.13% beat the control on the unused families. This gap is conditional on two overlapping searches and the empirical family distribution. Do not subtract a universal .00848 from new scores.

After centering the paired gains at equal means, best apparent gain over the common control averaged .01165 (95th percentile .03063). Search found ≥.005 in 67.89%, ≥.010 in 45.37% and ≥.020 in 22.17% of draws. These frequencies express this menu's measured covariance under an equal-means stress. The real menu includes several inferior arms. Its observed win frequency and this stress have different interpretations.

| No_mass minus | Δ exact | Simultaneous 95% | Approximate positive effect for 80% power |
|---|---:|---:|---:|
| source_open | +.00345 | [−.01486,+.02176] | .02282 |
| local | +.03071 | [+.00495,+.05647] | .03226 |
| v32 | −.01210 | [−.04110,+.01689] | .03626 |
| v13 raw window | −.02229 | [−.05861,+.01402] | .04518 |
| v13 oracle | −.04660 | [−.08315,−.01004] | .04551 |

The 171-pair critical value was 3.384 paired standard errors. The no_mass gain over source_open comes from C1 (+.10272 on 48 questions) alongside C2 −.00114 and masked C3 −.01710. Against v32 the no_mass shortfall is concentrated on np250 (−.12413, marginal 95% [−.16804,−.08426]) and masked C3 (−.08276 [−.11686,−.04940]), with v13_C2 +.01032 [−.00670,+.02746]. v32 is an archived cross-fit on the development distribution. The v13 raw window reuses an original slate. Neither comparator provides independently served predictions. Preserve a fresh, predeclared comparison for a claim beyond this development exercise.
