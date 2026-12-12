---
date: 2026-12-12
line: discovery
arm: fit-prior-exposure
status: completed
result: "39469 FIT. Excluding only direct positives would sample 15,885/53,426 same-composition answers vs 0 originally. Best wrong exposure .987 of matched expectation (SE .007). No causal score estimate."
topics: training-recipe, inverse, eval-protocol
code: scripts/discovery/fit_prior_exposure.py, tests/test_discovery_fit_prior_exposure.py
---

## 2026-12-12 · Does excluding every FIT positive change the competitors of each half-data model?

Search for 38539 and rotation found [the training receipt](2026-12-12_discovery_rel-oof.md), [the issued menus](2026-12-12_discovery_rel-issue.md), [the sampler](2026-12-11_discovery_rotation-support.md) and [a different experiment on independently sampled negatives](2026-12-11_discovery_rotation-exposure.md). Each Structure producer omitted the scoring families from direct training, but both shared a catalogue from which **all FIT identities** were removed. The [new calibrators](2026-12-12_discovery_fit-prior.md) inherit that choice. Measure the dependency without retraining or touching other populations.

Use only authenticated FIT rosters, witnesses, issued top 128 and assignment bytes for 70,902 owners. Verify the two training role digests and shared 24-pass draw identity. Reconstruct the same draws and then repeat the same deterministic sampler removing only the direct training role's positives per route. Use native physical identities and no chemistry recomputation. Each formula shares one draw across training owners, with a candidate contributing to its formula only. If Q representatives remain after removing the direct training positives, H of those represent scoring owners. The global exclusions drop H/Q of a uniform draw's probability, and remove min(768,Q)/Q cumulative inclusion probability for each such owner where at least one direct training owner has the formula. Sum expectations with and without training-owner multiplicity. Count actual deterministic contact and changes in the log importance correction. Distinguish omission of an entire support from a finite log shift.

Measure negatives at all catalogue positions by group arithmetic, on retained menus, on the best wrong candidate and on the issued leader. Count which contenders are direct training positives, globally omitted held positives, actual sampled negatives, and sampled under the new draw. As a diagnostic only, delete all sampled negatives from the fixed retained list and compare tie-aware RR@25 and lost truths under the two masks, leaving misses and empty menus at zero. This uses knowledge unavailable in production. It measures information in the sampling pattern, not what a learned scorer has extracted. No predictors, optimized cutoffs, board estimates or saved outputs.

Predict 45–55k represented held answers with opposite-route training owners sharing their composition, zero actual contacts in their producers' sampled negatives, 13–20k deterministic contacts under the training-only rule, and a training-owner-weighted omitted single-draw probability below 1%. The global-exclusion diagnostic should mechanically raise FIT RR@25 by .02–.08, whereas removing strict draws can remove genuine answers. No prediction about the direction of a retrained model from this calculation.

CPU only via cpujob, 2 CPUs and 3 GiB. Fixtures 18s limit, forecast 1–4 CPU-s, .65 GiB peak RSS against .45 GiB imports. Full audit 39s limit, forecast 10–23 CPU-s, 1.3 GiB peak RSS and .9 GiB anonymous, entire exercise below .03 CPU-h. Minimum one import and three signed menu columns (~73 MB), ~10 million sampled ordinals and the changed formula draws, 31.84 million bytes per catalogue-wide contact vector, ~4 CPU-s and .7 GiB including imports. Reuse existing physical representatives and the signed training and menu releases. No replay of the 361 million scores, packed bits or 24 full training matrices.

### 2026-12-12 · Additional pre-read test for suppression

For the best wrong candidate and all retained negatives eligible for the actual draw, compare exposure frequency against the uniform rate min(768,P)/P matched to that exact formula's eligible population P. Restrict the informative contrast to P > 768 with training support. Predict an actual / expected ratio below .95 for the best wrong candidate if Structure has learned to suppress sampled rivals. Aggregate by formula before estimating uncertainty because all owners in a formula share one draw. The uniform comparison treats current rankings as fixed under a no-effect reference. Features learned across formulas, deterministic draws and the lack of a refit limit interpretation.

## 2026-12-12 · A real training dependency, with limited measured suppression

39463 passed all five [fixtures](../../tests/test_discovery_fit_prior_exposure.py), including a literal 24-pass schedule with partial wraps, saturated groups, unsupported compositions, misses, ties and padding. 39469 [replayed](../../scripts/discovery/fit_prior_exposure.py) the two 38515 roles against the [38539 FIT menu](2026-12-12_discovery_rel-issue.md). Four digests matched the original draws exactly, covering the omitted identities, first draw, subsequent order and physical addresses. The route bytes, positive owner and group digests, published draw-map hashes and comparison counts matched both producers. All numbers below count physical representatives in FIT. Nothing read receiver, reserve or test outcomes.

Of 70,902 scored owners, 69,112 had an indexed answer and 54,833 had a direct training owner of the same formula. Both conditions held for 53,426. Global exclusion removed every such answer from its producer's negatives. Replaying the same algorithm with direct training exclusions only would have sampled 15,885 (29.73% of 53,426 and 22.40% of all owners). Route 0 accounts for 7,958/26,650 and route 1 for 7,927/26,776. This includes 15,154/64,325 retained truths and 6,259/24,613 correct leaders under the original order. Of the 15,885 contacts, 13,105 occurred in just one pass and 23 in all 24. The uniform expectation was 925.24 distinct answers on the first pass, 15,975.95 across the rotation.

Reinstating held answers changes the proposal for 54,612 of 70,902 training owners across 12,222 route–formula combinations. Mean omitted probability was .1961% per training owner, or .1966% weighting each draw slot equally, counting zero for groups without a possible omission. The counterfactual gives 104,348 training-owner/held-answer comparisons across epochs, 94,691 unique pairs, against uniform expectations 106,145.92 and 96,469.87. Total sampled comparisons rise only from 54,002,784 to 54,003,408 because most groups already supply 32 per pass. No previously empty support becomes nonempty. The log importance correction increases for 54,589 training owners, mean +.001942 across all owners, maximum +.051293. The random ranks also change other sampled identities. Contact status differs on 1,174,438 retained negatives.

| Wrong candidates on the scored role | Total positions | Same-formula training support | Eligible in shared sampler | Sampled in shared sampler | Sampled in direct-only replay |
|---|---:|---:|---:|---:|---:|
| Entire inventory | 360,921,291 | 343,560,131 | 342,169,868 | 40,625,877 | 40,622,697 |
| Retained 128 | 8,784,482 | 6,959,700 | 6,855,689 | 2,047,076 | 2,059,456 |
| First 25 | 1,704,407 | 1,326,376 | 1,290,161 | 383,598 | 389,600 |
| Best wrong per menu | 70,879 | 54,833 | 49,461 | 14,643 | 15,286 |
| Wrong leader | 46,289 | 35,853 | 31,977 | 8,782 | 9,118 |

Each position counts once if ever sampled for that producer. A direct training positive can contribute separately to the measured denominator. Among supported retained negatives, 60,720 were direct positives and 43,291 answers of other held owners. Removing only direct positives would make 342,864,217 full-inventory negatives eligible. First positions and best wrong use the signed stable order.

The suppression prediction below .95 missed. In non-saturated formulas the strongest wrong candidates had 10,295 actual contacts vs 10,432.12 expected at matched population sizes. Ratio .9869 (formula-cluster SE .0074, 4,713 formulas and 45,113 eligible positions). Wrong leaders gave .9782 (.0095, 4,567), top-25 negatives .9888 (.0016, 4,744), all retained negatives .9964 (.0008, 4,744). These descriptive standard errors cluster the ratio residuals over formulas, pooling both routes. They do not test suppression on fully sampled inventories, which have no unexposed controls, or distinguish memorization of a candidate from changes in related candidates' scores.

The sample membership itself carries information. Removing every sampled contact from fixed menus changes tie-aware FIT RR@25 from .471986 to .518067 under global omission, and to .367173 under direct-only draws. Excluding the 15,885 answers sampled in the latter replay leaves 55,017 owners with .456069, .472508 and .473186 respectively. These diagnostic deletions give the scorer a private list and leave prices fixed. They cannot measure how much a retrained model would change. Use a new per-producer sampler before claiming fully independent ancestry. Keep the old menus identified as conditional training inputs.

39463 used 1.92 pytest seconds and .46 GB peak sampled anonymous. 39469 used 7.28 process CPU-s, 1.275 GiB peak RSS and .821 GiB sampled anonymous, below forecast. The compact contact count matched the literal schedule on fixtures. It stores one byte per unique catalogue slot per active role, replays only affected formulas for the counterfactual and reads no full score tape. Zero GPU and no artifact written.
