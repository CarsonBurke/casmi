# Historical inverse readers and the TRAIN catalogue test

**There is no clean head-to-head with an archived inverse in the sources
checked.** The [38015 comparison](../experiments/2026-12-11_discovery_refit-model-catalogue.md)
measures expected RR@25 with the true formula supplied. On TRAIN family fold
0, the joint model scored **.50233** against **.37385** for a fresh bit
predictor using the same 9,216-bit dictionary. The paired difference was
+.12848 [.12220, .13477] over 10,668 family clusters, conditional on these
fits. Recall@25 was .83077 versus .70656.

Both arms used 88,171,434 owner–candidate pairs from the [same native
representatives](../experiments/2026-12-11_discovery_refit-catalogue.md)
across 8,352 formulas, median 2,948 identities per owner. Both gave zero
credit for 446 missing answers out of 18,038. On the 17,592 present
answers, joint scored **.51507**, bits .38333. Restricting to the 12,750
owners in [37947](../experiments/2026-12-11_discovery_refit-model.md)
gives .50565 versus .36403 here. The earlier .95938 versus .92407 used a
guaranteed-answer bank with median five keys.

## Published comparisons on other populations

| Historical inverse | Input and denominator | RR@25 |
|---|---|---|
| [Guarded W1, f844f216](../bench.md) | Supplied formula, one representative, 1,488 present NP-series truths, median 205 identities | .50795 |
| [Same weights and rule](../experiments/2026-11-21_bench_np-series-to-bench-v3-np-gap-decomposition.md) | 113 bench NP C2 queries, median 767 identities | .21382 |
| [S1-P](../experiments/2026-11-24_npneg_served-rivals.md) | [500 NP queries](../experiments/2026-11-22_omnirow_verifier-information.md), supplied formula, sampled up to 2,048 rivals, median 176 | .51768 joint, .53833 cross, .43720 retrieval |
| [Spec2FP-v4, Morgan-2](../north_star.md) | ±20 ppm retrieval, timsTOF DB, its NP subset, writer-unexposed DB and deduplicated C2 cohorts of 798, 153, 378 and 461 | .5916, .4037, .2476, .5999 |

The .50795 historical score moved to .47393 after reweighting for width
and .31847 after additionally matching truth database membership and
formula exposure. The old score offers no dependable calibration for this
receiver or the leaderboard. The inverse-yardstick measured recall at 1%
of a pool. Job 37571 checked implementation parity on a synthetic fixture.

## Scope of the lineage count

Records searches for inverse-yardstick, live-inverse, refit-model-catalogue,
truth-formula, Spec2FP-v4 and S1-P found the [old positive-set audit](../experiments/2026-11-23_inverse2_inverse-yardstick.md),
[training-only roster](../experiments/2026-12-11_board_panel-targets.md),
[live fixture](../experiments/2026-12-11_discovery_live-inverse.md) and
[38015](../experiments/2026-12-11_discovery_refit-model-catalogue.md).
Before checking overlap, expect substantial direct contact with old inverse
training owners and incomplete family exclusion under historical skeleton folds.
Count positive-role and family contact using only approved TRAIN keys and
training metadata. No models run, no grades, protected identifiers or private
panels opened. For the source inventory and overlap projections use one CPU
per job with 2–5 GiB caps. Predict 1–12 CPU-s (.0034 CPU-h) per pass,
.35–3.2 GiB process RSS including mapped indexes, floor .5–4 CPU-s and
.2 GiB resident plus touched cache pages for authentication and exact joins.
Combined limit .04 CPU-h, zero GPU-s.

## Eligibility findings on 2026-12-11

* **38033 and 38037.** The archived `train-structures.parquet` projections
  under `data/tmp/inverse_yardstick_20261123/runs/{f844f216,s1p,s1a}`
  match checkpoint hashes f844f216, 7f5e9409 and a706b2b2. All 88,940
  signed TRAIN owners matched by physical ID, standard key and metric key.
  Each admitted all 18,038 receiver owners as positives, with 108,927
  eligible historical scans. Admission alone does not establish every
  gradient contribution.
* **38037.** Full Spec2FP-v4 a602b816 has all TRAIN keys in its real
  positive pool. Applying [its historical split](../../src/casmi/oof_folds.py)
  to those keys places 9,054 receiver owners in fold 2 (62b7ce61, step
  20,000) and 8,984 in fold 3 (72d70a79, final). Requiring every approved
  TRAIN member of each family in the same old fold leaves 5,077 and 5,026
  respectively. Folds 0 and 1 exclude neither cohort. The cached OOF03
  top-64/128 slates lack fold 2 and the full catalogue score axis.
* **38048.** Even the 10,103 remaining owners fail teacher exclusion.
  All four archived OOF configurations set `real_frac=.50` and
  `gems_weight=.15`, implying 42.5% nominal [distilled positives](../experiments/2026-12-03_distill_fwd5-coconut-and-isorefine-v1.md).
  The historical `scripts/casmi_one/train_spec2fp_v4.py` in
  `.worktrees/spec2fp-v4-jointcov` loads one [distillation store](../../scripts/distill/build_coconut_lotus_fwd5.py)
  across folds at lines 1154–1156 and samples it at lines 1213–1244.
  Verified both distilled array hashes and [Forward-v5](../experiments/2026-12-03_ortho-v2_forward-v5-10x-zeroce.md)
  checkpoint 186ad0f2. Its epoch manifest 64e74bcd binds `roster.npy`
  d9ddb7e0. Joining its [physical scan column](../../scripts/path_ion_full/pack.py)
  to the TRAIN allowlist found **530,024/530,024 scans**, including every
  one of the 106,004 receiver scans. This establishes upstream exposure.
  It cannot measure the magnitude or direction of score bias.

Jobs 38033, 38037 and 38048 took .90, 3.27 and 2.27 CPU-s with .32,
2.09 and .30 GiB peak process RSS respectively. Combined .00179 CPU-h.

The [registered comparison](../experiments/2026-12-11_discovery_refit-model-history.md)
fits the historical scoring head and loss from scratch on the 70,902-owner
complement, crossing retrieval method with fingerprint width. Retain the
same score axis, misses, expected ties and family intervals as release
2d499ee4. That comparison can isolate components on a common encoder.
A claim about the entire old reader also requires a clean fit of its
original encoder, acquisition processing and eligible supervision.

## The comparison we can make

[38073](../experiments/2026-12-11_discovery_refit-model-history.md) retrained the historical Stage A head and its losses on the same spectrum encoder, fitting owners, schedule and grading protocol as the new joint model. It does not reproduce the complete old transformer, auxiliary targets, distillation, training weights or later stages. The negative sets and scoring rule are part of each recipe. [38066](../experiments/2026-12-11_discovery_isomer-grade.md) then added real catalogue alternatives to the joint recipe. All inputs use the correct formula at evaluation. All 446 missing answers count as zero.

| Recipe | RR@25 | First | In top 25 | Direct win against nearest at ≥.80 |
|---|---:|---:|---:|---:|
| Spec2FP-v4 Stage A, original 2,048 bits | .42077 | .30605 | .74609 | .58140 |
| Spec2FP-v4 Stage A, 9,216 bits | .35309 | .23658 | .71238 | .58624 |
| Joint, 2,048 bits | .45367 | .33307 | .78531 | .56589 |
| Joint, 9,216 bits | .50233 | .37770 | .83077 | .57703 |
| Joint, 9,216 bits and catalogue rivals | .52845 | .40204 | .84671 | .58866 |

Paired family bootstrap 95% intervals give +.03290 [.02762,.03810] at the original width, +.14924 [.14297,.15555] at the wider width and +.08156 [.07595,.08721] for wide joint over the original head. Catalogue alternatives then add +.02612 [.02164,.03062]. This is a stronger result than a comparison against the simple .37385 control alone. The improvements do not establish better nearest-rival discrimination. [Measured exchanges](../experiments/2026-12-11_discovery_isomer-exchange.md) and [ranking implications](rank-bottleneck-2026-12-11.md#what-the-ranker-should-retain).

The [component audit](../experiments/2026-12-11_discovery_refit-model-density.md) also explains why dropping apparently weak terms can fail. In the old 2,048-bit recipe, the naive Bayes term scored .27890 alone, cosine .00369 alone, and the combination .42077. Their median within-list correlation was −.8292. Removing the active-count contribution dropped the complete score to .27146. Learned terms can compensate for each other. This observation does not isolate why wider features hurt the old head.
