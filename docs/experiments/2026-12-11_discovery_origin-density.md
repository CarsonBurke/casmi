---
date: 2026-12-11
line: discovery
arm: origin-density
status: completed
result: "839 held-library Direct .78118, fixed catalogue/generated N−P Δ−.00028 [−.00274,+.00219]. Raw N control masked +.01705 [+.00446,+.03154], writer-only +.06213 with 20 wins / 0 harms, members −.00170."
topics: writer, neural-ranker, generation, eval-protocol, prior-shift
code: scripts/discovery/origin_density.py
scratch: data/tmp/discovery_origin_density_20261211
---

## 2026-12-11 · Conditional density at fixed origin mass

[37753](2026-12-11_discovery_density-grade.md) found whole-library native given prior about −.015 exact jointly fit with Direct. [37708 and 37722](2026-12-11_discovery_free-pricing.md) found three training positives where Enveda accounts for 28/31 writer-exclusive hits. [37759](2026-12-11_discovery_origin-tilt.md) demonstrated that a joint model can change the sign of a within-group contrast when origin prevalence shifts. [36301](2026-12-11_discovery_leader-channel.md) studied between-origin odds. Here freeze those odds to Direct's current posterior on all retained alternatives. Ask whether V5 likelihood can identify the better structure within each origin. This tests [conditional evidence](../ideas/origin-conditional-tilt.md) on exposed development, with no deployment or validation authority.

**Inputs and arms.** Require [37744](2026-12-11_discovery_density.md) SHA-256 `26ac702d98adb0474d953ea8f2e906ec199273a9e0742df03211f688d0014d5c` and 37753 aggregate `edd9c5683cae1cd5c57272232f2ca7f39c6dde5459cf59beca39b76b42b9156a`. Authenticate every token length and all support, slots, owner axes and original Direct weights. No raw, latent, new proposal, spelling or grade data. Preserve 34,615 retained canonical owner-keys including every unsupported key. Only labels needed for ordinary fitting and external diagnostics enter after the design is frozen. No role, fold, source library, identity, answer or output rank in features. Primary binary partition per [36301](2026-12-11_discovery_leader-channel.md) assigns catalogue to any key with any catalogue primary drawing and generated otherwise. Project only the signed archived primary route metadata needed to bind that rule. Count any difference from the winning spelling's provenance. Secondary three-way partition is original search-only, shared or writer-only, authenticated against [36918](2026-12-11_v34_slate-prior.md).

Fit the [frozen update](../../scripts/discovery/origin_tilt.py) with unit shared and fourfold local penalties. Primary pair is N−P alone (native minus formula-only spelling log likelihood) within catalogue/generated vs unchanged Direct. Controls are P alone and raw N alone. Duplicate all three on nomination partitions, each vs Direct. Also compare N−P to both controls within partition and contrast the two N−P partition choices. Two features per arm. For each z and its per-predicted-token z/L, compute .5 asinh(value minus the maximum eligible value in that owner and origin). Center independently so even a nonlinear transform cannot transmit strength from a different origin. Keep fallback owners, unsupported spellings, all noninformative groups, and origins with zero training comparisons at their incoming logits. No top-k truncation before the update. Every origin's total unnormalized mass must be unchanged to 1e−10 log units. A fixed outside logit is consequently unchanged in probability. Different candidates can still win across origins.

**Nested fits.** Primary 839 owners after the three known V5 contact families are removed from all roles. Outer whole-library held predictions with every relative of receiving owners purged among training owners. Compare the ordinary outer five family folds as well and run both on all 845 including historical contacts. Within each outer training set, fit Direct using the five original inner folds, excluding the full merged family closure of each inner receiving set in addition to every outer exclusion. Cache repeated training masks within this run only. Each outer training owner's Direct logits must be from an inner fit that has never seen that owner, its family or any outer receiving relative. Use these logits as offsets when training the six conditional updates. The outer held baseline is the original separate Direct fit under exactly these outer training masks. Verify its coefficient and count parity, all common scores and both full released top-25 orders. No holdout label in upstream tuning. Historical v32 search, spellings, V5, provenance and numeric evidence are fixed exposures. This nesting addresses the new rankers only.

**Evaluation.** Primary expected canonical RR@25, .85 members and .15 masked, 839 held libraries. Include all missing answers as zero. Use 8,192 shared merged-family draws, paired pointwise 95% intervals, simultaneous exact bands across planned policy contrasts in both split types per roster. Fewer than 20 contributing families receive points only. Show all original cells, 97 NP, 141 Enveda, 32 V5-only masked, 71 NP shared, published historical groups, active counts, individual libraries, and covered/unsupported spellings. Report gross wins and harms, first and top-25 promotions and demotions. Verify conditional order separately by restricting competition to the answer's origin after scoring and keeping zeros for misses. Include paired within-origin effects, diagnostic represented-answer log-loss movement and conservation bounds. These comparisons condition on trained scores and upstream choices. A change in spellings' likelihood is not a measured change in all equivalent structures' probabilities. Predict primary −.005 to +.003 exact, with less damage on masked NP than the joint −.12558 and smaller within-origin movement than joint pricing. Expect some members to be harmed. No adaptation to subgroup outcomes, newly queried historical release, protected data, GPU or promotion.

**Resources and review.** One grade via cpujob 2 CPUs 4G 57s after independent governance review. Up to 120 inner fits before deduplication, 26 outer controls, 156 tiny updates on the same signed slots. [37708](2026-12-11_discovery_free-pricing.md) required 5.64 CPU-s on 104 larger Direct fits. Project 7–25 CPU-s (.007 CPU-h), .9–1.6 GiB process RSS and .85 GiB anonymous vs floor 4 CPU-s and .65 GiB for authenticated roster and matrix operations. Synthetic fixtures and independent audit each via cpujob 1 CPU 2G 29s, forecast 1–5 CPU-s and .50 GiB RSS vs .65 CPU-s and .18 GiB import minimum. Retain one aggregate with coefficients, support and control checks only.

### 2026-12-11 · Independent review and fixtures

37783 passed three [independent fixtures](../../tests/test_discovery_origin_density_governance.py) against fresh inner fits, held-label and family poisoning and explicit per-group normalization on all six forecasts. The .01 GB sampled peak was too brief to characterize RSS. 37787 passed five [judge tests](../../tests/test_discovery_origin_density.py) including alias disjunction, unsupported changes at constant mass, absent truths, external historical controls and altered coefficient refusal. .719 CPU-s and .296 GiB RSS. The independent reviewer cleared the [judge](../../scripts/discovery/origin_density_grade.py) after static verification of masking, pins, historical orders and intervals. The spelling-only all-supported view follows 37753, while all-eligible additionally excludes no-writer fallback. The two interval families contain 22 full-ranking and 12 within-origin policy contrasts per roster across splits.

### 2026-12-11 · Nested results 37789

[Aggregate and fits](../../data/tmp/discovery_origin_density_20261211/receipt.json) SHA-256 `f8f9848d622c3a95f24fc31eae00a92ca5fe8a2326b79e4582ed35bd20be063f`, 1,197,206 bytes. [Nested fitting](../../scripts/discovery/origin_density.py) authenticated all 26 Direct controls against their published training and receiving sizes and coefficients. Both full issued top-25 orders reproduced exactly. Alternative spellings changed one canonical key's source compared with using only the winning drawing. By the any-primary-catalogue rule there were 14,929 catalogue and 19,686 generated positions. The other split had 21,125 search-only, 3,105 shared and 10,385 writer-only positions. Of 34,454 supported spellings, 34,452 were eligible after the historical fallback. Across all splits and policies the largest drift in a full owner-origin log partition was 4.44e−15. All unsupported and fallback scores were unchanged. CPU 6.82s process and 6.18s scoped, .829 GiB process RSS and .658 GiB sampled anonymous. No GPU.

**Primary result.** On 839 owners in 578 merged families, holding out libraries, catalogue/generated N−P moved Direct .781177 to .780900, Δ−.00028 [−.00274,+.00219], simultaneous [−.00411,+.00356]. Masked NP fell .00603 [−.01160,−.00121]. Its within-origin RR fell .02378 [−.04543,−.00702]. Restricting the intervention to fixed masses did not make the spelling likelihood ratio clearly useful. The smaller loss than [37753](2026-12-11_discovery_density-grade.md) is descriptive. The models differ in evidence, normalization, base refitting and shrinkage.

| 839 policy versus Direct | Five-fold exact Δ | Library exact Δ [95%] | Library within-origin Δ [95%] | Members Δ | Masked Δ |
|---|---:|---:|---:|---:|---:|
| Catalogue/generated N−P | −.00031 | −.00028 [−.00274,+.00219] | −.00146 [−.00420,+.00115] | −.00020 | −.00073 |
| Catalogue/generated P | −.00057 | +.00185 [−.00103,+.00483] | +.00189 [−.00008,+.00420] | +.00157 | +.00343 |
| Catalogue/generated N | −.00005 | +.00111 [−.00170,+.00386] | +.00228 [−.00047,+.00532] | −.00170 | +.01705 |
| Nomination N−P | +.00227 | −.00065 [−.00634,+.00468] | −.00311 [−.00929,+.00276] | +.00165 | −.01363 |
| Nomination P | −.00129 | −.02100 [−.03158,−.01215] | −.02066 [−.03197,−.01103] | −.02365 | −.00599 |
| Nomination N | −.00506 | −.02520 [−.03492,−.01644] | −.02358 [−.03371,−.01467] | −.03084 | +.00679 |

Each within-origin row grades only the answer's own competitors under that partition, using the same exact mixture including absent answers as zeros. The denominators and uncertainty draws are shared with Direct. These are distinct conditional tasks across the two partitions. Ordinary folds and complete-library fits share upstream data. The tables show pointwise intervals on paired frozen predictions. Simultaneous bands, all reference cells and coefficients are retained in the receipt. Exact N−P against raw N is −.00139 [−.00473,+.00205] under catalogue/generated. Selecting the best of these fitted policies would reuse development outcomes.

**Secondary signal in native likelihood.** Under held libraries the raw N control retaining catalogue/generated prices gained .01705 [+.00446,+.03154] on 235 masked owners. Of their 5.399 total RR gains and 1.393 losses, the 31 writer-only owners supplied 1.926 gains and zero losses. These subset intervals are exploratory. In the 604 members .612 gross RR points gained are outweighed by 1.641 lost. Generated probability is fixed, yet concentrating it on a better generated candidate can move that candidate above catalogue competitors.

| Raw N, 839 library holdout | n | RR Δ [95%] | Within-origin Δ [95%] | Mean NLL Δ on hits | RR wins / harms | First saved / lost | 25 saved / lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Members | 604 | −.00170 [−.00435,+.00029] | −.00002 [−.00105,+.00098] | +.0030 | 17 / 16 | 0 / 1 | 1 / 1 |
| Masked | 235 | +.01705 [+.00446,+.03154] | +.01529 [−.00234,+.03487] | −.1559 | 37 / 8 | 5 / 2 | 6 / 0 |
| Masked NP | 94 | +.01858 [−.00410,+.04487] | +.02118 [−.01493,+.06108] | −.1721 | 16 / 6 | 2 / 1 | 2 / 0 |
| Shared NP | 69 | +.03256 [+.00872,+.06689] | +.04469 [+.00238,+.09473] | −.2311 | 13 / 2 | 2 / 0 | 2 / 0 |
| Enveda masked | 141 | +.01602 [+.00148,+.03197] | +.01137 [−.00568,+.02996] | −.1455 | 21 / 2 | 3 / 1 | 4 / 0 |
| V5 writer-only | 31 | +.06213 [+.03326,+.10016] | +.03826 [−.01756,+.09271] | −.4592 | 20 / 0 | 1 / 0 | 4 / 0 |
| Historical v13 writer-only | 88 | +.02120 [+.00695,+.04047] | +.01419 [−.00746,+.03796] | −.1262 | 13 / 0 | 2 / 0 | 2 / 0 |

Mean NLL changes use represented answers, with zero change where a spelling is unavailable. Since every origin mass is conserved, a change in full negative log probability equals the conditional change inside the answer's origin. The 220 generated hits gained .01821 RR and .1547 nats on average, while 567 catalogue hits lost .00181 RR and .0031 nats. Catalogue conditional RR itself shifted only −.00002. A possible mechanism for the member loss is competition from a more concentrated generated distribution. These aggregates alone cannot separate own-origin changes from competitor changes.

**Partition and support.** In the Enveda-180 held fit, 66 generated and 295 catalogue answers offered informative contrasts, compared with just three writer-only answers under the nomination partition. The two slopes on generated raw N were +1.166 and +.099. Across all eight held libraries the generated total-log-probability slope ranged from +1.146 to +1.447 and the catalogue slope from −.121 to +.144. For N−P the generated total slope switched between −.423 in the Enveda-held fit and +.849 in the NP-held fit. Under nomination groups, shared and search-only sets can each mix catalogue and generated answers. Raw N there lost 31 firsts and saved one on members. Any claim about a specific coefficient is limited by collinearity with per-token evidence and the computationally selected traversal.

| Population and split | Primary N−P exact Δ | Raw N exact Δ | Raw N members Δ | Raw N masked Δ | Raw N writer-only Δ [95%] | Writer-only first | Writer-only paid |
|---|---:|---:|---:|---:|---:|---:|---:|
| 839, libraries | −.00028 | +.00111 | −.00170 | +.01705 | +.06213 [+.03326,+.10016] | 0→1 | 20→24 |
| 839, family | −.00031 | −.00005 | −.00261 | +.01450 | +.05925 [+.01769,+.12392] | 1→2 | 28→28 |
| 845, libraries | −.00003 | −.00021 | −.00362 | +.01909 | +.06261 [+.03249,+.10151] | 0→1 | 24→25 |
| 845, family | −.00049 | −.00094 | −.00418 | +.01744 | +.07488 [+.02444,+.14584] | 0→2 | 28→28 |

The last table uses catalogue/generated partitions throughout. The primary result is null. The repeated raw N pattern motivates separating how generated probability is distributed from how it challenges a leading catalogue answer. There is no promotion or evidence here for a calibrated leaderboard delta.

### 2026-12-11 · Frozen decomposition registered after 37789 and before its read

One follow-up on raw N under the binary catalogue/generated partition only. The trigger is the masked gain and member loss observed above. The prior records search for catalogue-only and generated-only found earlier availability and attribution work but no corresponding split of these fixed scores. No model changes, fitting, calibration, threshold, new tape, origin choice or candidate. Read the signed 37789 aggregate and 37744 inputs only with their existing historical controls. Reconstruct the four already defined fold sets and verify both active order hashes and every common baseline and raw N score against 37789.

Use D for Direct, G for replacing only generated positions by their frozen raw N scores, C for replacing only catalogue positions and B for replacing both as in 37789. Include all six paired comparisons G−D, C−D, B−D, B−C, B−G and G−C on both splits and both populations. First diagnostic is G−D whole-library 839. Every origin mass, unavailable row, receiving set and outside score stays fixed. Use 8,192 merged-family draws as before. Report pointwise intervals and simultaneous exact intervals covering twelve comparisons across splits within each population. Repeated adaptive use of development after seeing B, overlapping inputs, upstream exposure and fixed-fit uncertainty remain. Treat results as explanatory only. Include literal first saves and losses by competing origin and the top-25 tradeoff. Report interaction B−G−C+D and symmetric two-order attribution G−D plus half the interaction, C−D plus half the interaction, as descriptive arithmetic only.

**Lead's pre-read point forecasts**, distinct from interval evidence on the subsequent read, for 839 held libraries. G−D +.0023 exact, +.015 masked and −.0001 members. C−D −.0011 exact. The lead assigns 80% to G avoiding more than half B's member loss. A remaining member loss over .002 would raise the likelihood that generated challengers displace catalogue answers. The reader's separate forecast places G−D around −.0015 on members and C−D around zero there because the within-origin catalogue metric barely moved. These are conditional guesses after 37789, without any effect on the comparisons.

[37789](../../data/tmp/discovery_origin_density_20261211/receipt.json) took 6.82 CPU-s including nested fits. Reuse only frozen coefficients. Forecast 2.5–8 CPU-s and .9 GiB RSS vs ~1.8 CPU-s and .65 GiB for authenticated controls, ranks and resampling, under cpujob 2 CPUs 3G 27s. New synthetic fixture file 1 CPU 2G 23s, .8–4 CPU-s and .4 GiB vs .6 CPU-s and .20 GiB for imports. Zero GPU. Persist one sibling aggregate only under this study.

### 2026-12-11 · 37803 frozen attribution

37802 passed all three synthetic checks (.653 CPU-s, .255 GiB RSS). [37803](../../scripts/discovery/origin_density_parts.py) verified all declared program hashes, receiving counts, active order hashes, common controls and the unchanged origin masses without fitting. [Frozen decomposition](../../data/tmp/discovery_origin_density_20261211/frozen_parts.json) SHA-256 `684b2be439a66338b09ff88b7223f5562f17b36f48150b8279a4746be020ab48`, 681,795 bytes. 3.64 process CPU-s, 2.98s in scope, .812 GiB peak RSS and .559 GiB sampled anonymous.

| 839 held libraries | Exact Δ | Paired 95% | Simultaneous exact 95% | Members Δ | Masked Δ |
|---|---:|---:|---:|---:|---:|
| G−D | +.001082 | [−.001524,+.003632] | [−.002525,+.004689] | −.001666 | +.016655 |
| C−D | +.000103 | [−.000770,+.000970] | [−.001094,+.001300] | −.000029 | +.000853 |
| B−D | +.001109 | [−.001703,+.003865] | [−.002788,+.005007] | −.001704 | +.017048 |
| B−C | +.001006 | [−.001593,+.003529] | [−.002594,+.004607] | −.001674 | +.016195 |
| B−G | +.000027 | [−.000838,+.000880] | [−.001150,+.001204] | −.000037 | +.000393 |
| G−C | +.000979 | [−.001760,+.003542] | [−.002702,+.004660] | −.001637 | +.015802 |

**Mechanism.** G alone retained 97.8% of B's net member loss, exceeding the forecast probability's expected outcome in the adverse direction. Its member change of −.001666 [−.003975,−.000086] remained smaller in magnitude than the .002 trigger. Direct observation distinguishes the mechanism here. All 10 member wins and 11 harms were catalogue answers whose scores were frozen. Their 0.2321 RR saved and 1.2385 RR lost arose entirely from changes in opposing generated scores. One catalogue first was lost to a generated challenger. C alone changed no first or paid inclusion. The interaction on exact RR was −.000076. Averaging the two possible orders of applying the changes attributes +.001044 to generated and +.000065 to catalogue. On members those contributions are −.001670 and −.000033, on masked +.016425 and +.000623. Those decompositions are arithmetic, with no claim of a transferable effect.

G alone improved 35 masked answers and harmed nine for +.016655 [+.004108,+.031148], a 5.3107 / 1.3968 gross RR split. It admitted six additional answers into the first 25 and lost none. Of five newly correct firsts, four replaced another generated winner and one replaced a catalogue winner. Both newly incorrect firsts changed from generated truth to another generated answer. G−D on 69 shared NP answers was +.032559 [+.008719,+.066889]. On 31 V5-only it was +.059153 [+.030550,+.097429], 18 improved, one harmed, one new first and four additional paid hits. The latter subgroup and member intervals are pointwise after development exploration.

| G−D sensitivity | Exact Δ [95%] | Members Δ | Masked Δ | Writer-only Δ |
|---|---:|---:|---:|---:|
| 839 held libraries | +.001082 [−.001524,+.003632] | −.001666 | +.016655 | +.059153 |
| 839 five-fold | +.000113 [−.003091,+.002970] | −.002451 | +.014637 | +.060712 |
| 845 held libraries | +.000421 [−.002471,+.003104] | −.002719 | +.018214 | +.056102 |
| 845 five-fold | −.000309 [−.004472,+.003191] | −.003435 | +.017401 | +.074874 |

The exact comparisons do not establish an improvement. Catalogue scores and total generated probability can both stay fixed while the strongest generated challengers take more probability, changing which catalogue keys fit into high ranks. A different intervention would be necessary to preserve those positions.
