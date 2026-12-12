---
date: 2026-12-11
line: discovery
arm: density-grade
status: completed
result: "37753. Native V5 given prior vs Direct, 839 contact-closed whole-library Δ−.01529 [−.02188,−.00935], ordinary +.00403. Masked NP 0 wins and 52 harms. Enveda writer-only 28 standalone .56220 vs fitted .08360."
topics: writer, generation, neural-ranker, metric-key, eval-protocol
scratch: data/tmp/discovery_density_20261211
code: scripts/discovery/density_grade.py
---

## 2026-12-11: density-grade (discovery)

### Before seeing the score tape

Does a writer score competing spellings better than their original nomination order? [Choice](2026-12-11_discovery_choice.md) found a .78721 Direct development RR and weaker library transfer. [36335–36342](2026-12-11_discovery_leader-channel.md) scored 34,577 of 34,615 spellings with a donor language model. The joint price lost .01512 vs Direct across held libraries and did little better than the spelling prior. [C3 survival](2026-12-11_discovery_c3-survival.md) found 32 writer-exclusive masked answers with zero Direct firsts. In [free-grade](2026-12-11_discovery_free-grade.md) the analog-conditioned writer scored .49707 vs Direct .19378 on those 32, with the key absent in many other menus. [Free pricing](2026-12-11_discovery_free-pricing.md) studies truncated nominations. This study prices every representable existing candidate independently of either new nomination set. Records search found no prior all-slot V5 density grade.

**Primary.** On the exposure-closed 839 owners, exact .85 members plus .15 masked C3 mean expected RR at 25, leave-acquisition-library-out native conditional given prior minus Direct. Restore the historical signed Direct design, key order, unit penalty, constrained multinomial objective, outside features, search fallback and splits. Remove all three V5 contact families from fit and grading. Purge every merged family represented in the receiving fold from its training fold. Secondary ordinary family folds, and both protocols on the original 845. No changed proposal, selection, test, reserved split, new labels, leaderboard, serving or promotion. Unsupported keys stay on the slate. Missing answers score zero. Any change in historical support or control results stops the grade.

**Freeze.** Require signed candidate-spelling log probabilities on the same 34,615 owner-key slots. Use formula-only prior P, spectrum without donors F, native spectrum plus donors N, and repaired context R. All include EOS and exclude BOS. Same predicted length L and slot mask for all four. Before accessing answers, form a two-column block for any score z using z and z/L, each transformed as .5 asinh(value minus the highest supported value on its own slate). No market, role, label or aggregate-fitted scale enters this operation. Unsupported slots receive zero appended evidence and a separate .5 missing indicator, identical in every augmentation. Compare unchanged Direct, Direct plus P, then P and one of F−P, N−P, R−P. Also separate spectral and contextual evidence by appending P, F−P and either N−F or R−F to Direct. Native and repaired use exactly matched dimensions and transformations. No arm is chosen on a grade.

**Checks and secondary reads.** Evaluate each raw and per-token P, F, N, R, conditional lift vs P and context lift vs F without Direct. Unsupported truths score zero in these spelling-only reads. Show score coverage, numeric ranges, all-supported sensitivity, first and top-25 rescues and harms, gross RR and paired family effects including 97 masked NP, 141 masked Enveda, 32 writer-exclusive masked, common NP, C1/C2, PUB and library cells. Use 8,192 common family draws per roster, pointwise percentile intervals where at least 20 families, exact simultaneous intervals across predeclared fitted comparisons. Effects are conditional on fitted parameters and fixed spelling, without correction for repeated historical research. A ratio against P controls only this one traversal's spelling probability. It cannot sum over all serializations of a molecular graph.

Predict native given prior Δ−.005 to +.008 exact across libraries, at least one of the 32 writer-only answers moves to first, and masked Δ+.01 to +.04 at some cost to members. Expect less improvement from F than N, uncertain sign for repaired minus native and poorer absolute standalone performance on members. Unsupported spelling rate likely below 2%. Predict some native advantage over the prior on ordinary folds and less on whole libraries.

CPU only. Synthetic fixtures via cpujob, 1 CPU 2G 29s, floor .6 CPU-s and .2 GiB import cost, forecast 1–5 CPU-s and .55 GiB RSS. One authorized signed grade via 2 CPUs 4G 58s, authenticated projections, 34,615 fixed slots, 156 augmented fits across four protocols plus archived Direct controls. [Choice](2026-12-11_discovery_choice.md) and [36342](2026-12-11_discovery_leader-channel.md) suggest a floor ~4 CPU-s and .65 GiB for inputs, sufficient statistics and fits. Predict 8–28 CPU-s (.0078 CPU-h upper estimate), .9–1.6 GiB mapped RSS and ~1 GiB anonymous. Keep aggregate results and fit coefficients under the signed study path. No read before immutable input and lead authorization.

### 2026-12-11 · Mechanism contrasts before issue

R keeps the same donor inputs and geometry as N while filling previously zero raw responses in existing `p_sw` slots. [37657](2026-12-11_discovery_writer-breakdown.md) changed 11,217 response entries on 298 owners, preserving all other fields. Report N→R changes with frozen N prices as well as after fitting the same terms on R, plus the subgroup where any supported spelling's score changes. Prediction |Δ| <.003 exact, with most owners receiving no change under frozen prices. Also measure RR with only rivals at the true retained slot's formula identifier from the signed slate prior. Unknowns have distinct identifiers. Preserve zero for absent answers. This is a post-score attribution with the answer known. A larger effect after removing cross-formula rivals would indicate a problem comparing candidate formula conditions.

Compare each of six augmented arms with Direct, N and F against P, N against F, R against N, and R against N with separate context terms. Also compare frozen-price R with N and refitted R with frozen-price R. Report paired intervals on these contrasts and point estimates for spelling-only and same-formula reads. Use the same historical Direct weights on each exact receiving partition, checking the archived splits, scores and issued orders. Reuse the 839/845 masks from [the paired evidence grader](2026-12-11_discovery_free-pricing.md) only after all teacher-forced features are built.

### 2026-12-11 · Independent test budget

37726 passed 15 synthetic tests in .571 process CPU-s and .250 GiB process RSS. Before any outcomes, an independent audit found that the 36169 control emits a secondary `v13cond` row omitted by the newer resampler. Reconstruct that control from the same active member and historical C3 cells. Additional independent fixture run via cpujob 2 CPUs 3G 32s, floor .5 CPU-s and .14 GiB for imports and small arrays, forecast 1–6 CPU-s (<.002 CPU-h) and .6 GiB RSS, zero GPU.

### 2026-12-11 · Reader checks

37731 passed all four [independent contracts](../../tests/test_discovery_density_governance.py), including a distinct historical mixture, explicit family replication, the rank-25 tie boundary and reduction to Direct under silent evidence. .59 pytest seconds, one scoped second, .01 GB coarse anonymous sample too brief to estimate peak RSS. 37733 passed the added [support digest fixture](../../tests/test_discovery_density_grade.py) at .541 CPU-s and .245 GiB process RSS. Match the signed [37707 spelling counts](2026-12-11_discovery_density-input.md) at every slot after restoring the one unpredicted start token on 34,454 supported spellings. [37722](2026-12-11_discovery_free-pricing.md) found 31 masked writer-only positives after removing the contact families and 32 on the full roster. The library shift for Enveda leaves only three such positives in training. Report this limitation alongside gains or losses on that group.

### 2026-12-11 · 37753, signed development comparison

**The primary forecast failed.** Holding out complete acquisition libraries on the 839-owner refit, native conditional given prior moved .78118 to .76589, Δ−.01529, paired 95% [−.02188,−.00935], simultaneous [−.02583,−.00475]. Five ordinary folds moved .78786 to .79189, Δ+.00403 [+.00008,+.00852], simultaneous [−.00299,+.01105]. On all 845 the shifts were −.01471 [−.02157,−.00864] across libraries and +.00226 [−.00180,+.00695] on ordinary folds. Inclusion of the three contact families does not explain the reversal. Keep Direct unchanged.

| Fitted contrast, 839 | Ordinary exact Δ | Held-library exact Δ [pointwise 95%] | Masked Δ | NP Δ | Enveda Δ |
|---|---:|---:|---:|---:|---:|
| Prior vs Direct | +.00473 | −.01278 [−.01923,−.00682] | −.04112 | −.10244 | −.00025 |
| Free given prior vs Direct | +.00495 | −.01597 [−.02268,−.00998] | −.05029 | −.12533 | −.00026 |
| Native given prior vs Direct | +.00403 | −.01529 [−.02188,−.00935] | −.05039 | −.12558 | −.00027 |
| Native vs prior | −.00070 | −.00251 [−.00551,+.00014] | −.00927 | −.02314 | −.00002 |
| Native vs free | −.00092 | +.00068 [−.00006,+.00240] | −.00010 | −.00025 | −.00002 |
| Native with split context vs Direct | +.00429 | −.01486 [−.02191,−.00851] | −.04737 | −.11935 | +.00062 |
| Repaired vs native | +.00002 | −.00068 [−.00239,+.00007] | +.00024 | +.00061 | 0 |

The paired intervals use 8,192 draws of merged families, conditional on fixed fitted coefficients and candidate emissions. Simultaneous intervals use the exact-mixture maximum standardized error across both partition schemes and 13 contrasts per scheme. Ordinary-fold and held-library controls independently reproduced the archived scores. All unsupported rows remain in the fitted menus.

| Native given prior vs Direct, held libraries | n | Direct | Native | RR improved / harmed | First saved / lost | Top 25 saved / lost |
|---|---:|---:|---:|---:|---:|---:|
| Members | 604 | .81223 | .80314 | 20 / 33 | 3 / 13 | 2 / 2 |
| Masked C3 | 235 | .60521 | .55481 | 8 / 66 | 2 / 11 | 0 / 4 |
| Masked NP | 94 | .50651 | .38093 | 0 / 52 | 0 / 10 | 0 / 4 |
| Masked Enveda | 141 | .67101 | .67074 | 8 / 14 | 2 / 1 | 0 / 0 |
| Shared NP | 69 | .57473 | .43460 | 0 / 41 | 0 / 9 | 0 / 3 |
| Writer-only masked | 31 | .12887 | .08546 | 4 / 15 | 0 / 0 | 0 / 0 |
| Writer-only Enveda | 28 | .11590 | .08360 | 4 / 12 | 0 / 0 | 0 / 0 |

The 604 members gained 2.829 summed reciprocal-rank credits and lost 8.321. Masked owners gained 1.647 and lost 13.489. NP accounts for 11.805 of those gross losses. When retaining only rivals with the answer slot's reported formula, NP still falls .51917 to .39604. Different formula conditions cannot account for most of this loss. The hoped-for writer-only first rescue did not materialize in the primary fit. On all 32 original writer-only cases, held-library RR falls .13301 to .08418 while ordinary folds improve .19378 to .20430.

### 2026-12-11 · What the writer reads

Standalone RR@25 on the same 839, higher spelling probability first, unsupported truths and absent answers pay zero. The scores are of fixed representative strings conditioned on their reported composition. A true molecular posterior would also have to account for different valid traversals, formula uncertainty and upstream selection.

| Spelling score | Exact | Members | Masked | Masked NP | Masked Enveda | Writer-only 31 | Writer-only Enveda 28 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior | .08622 | .02465 | .43507 | .72552 | .24144 | .23753 | .18262 |
| Free | .12337 | .02646 | .67253 | .62896 | .70158 | .57707 | .54962 |
| Native | .12523 | .02409 | .69831 | .65581 | .72665 | .60457 | .56220 |
| Repaired | .12508 | .02405 | .69759 | .65581 | .72544 | .60705 | .56495 |
| Native per token | .12569 | .02449 | .69915 | .65192 | .73064 | .61997 | .57925 |
| Native minus prior | .14959 | .15181 | .13702 | .02051 | .21469 | .16022 | .17515 |
| Native minus free | .13125 | .14710 | .04143 | .03313 | .04697 | .07008 | .07214 |

**Transfer mechanism.** The formula-only prior scores .87258 on the 69 masked NP answers shared by search and writer. Native scores .82896. Members show the opposite problem, with only 2 native firsts among 604. The fit holding out the NP library is the sole native fit with both prior coefficients negative (sum −.508 and per-token −1.035, versus sum +.69 to +1.47 in the other held libraries). This pushes down spellings favored by the prior there. The prior alone accounts for most of the exact regression. Source-dependent nomination and traversal can produce this pattern even if a score contains useful chemical or spectral information. This test cannot identify their causal shares.

**Where the signal survives.** Native gives 14 firsts among 31 writer-only masked answers, including 11 of 28 on Enveda against one prior-only first. On that 28, native same-formula RR is .62361 vs .34234 prior-only. Direct and its native-augmented fit both give zero firsts. The Enveda-held split has only three previous writer-only positives available to its fit. An informative follow-up would test whether within-origin score differences transfer while holding total mass by origin fixed. The current pooled logit must learn both effects together.

**Repair.** 12,169 scores changed on 298 owners. With frozen native coefficients two masked NP ranks improve, no other RR changes and no first or top-25 changes, exact Δ+.000036 [0,+.000098]. After refitting, both additional harms come from unchanged inputs and cost .508 summed RR credits, including one first. This small repair effect matches the forecast. It measures a model trained on its earlier observation process.

**Reproduce.** [37744 receipt](../../data/tmp/discovery_density_20261211/receipt.json), [37753 aggregate results and fits](../../data/tmp/discovery_density_20261211/grade_26ac702d98adb0474d953ea8f2e906ec199273a9e0742df03211f688d0014d5c.json) SHA-256 `edd9c5683cae1cd5c57272232f2ca7f39c6dde5459cf59beca39b76b42b9156a`. [Judge](../../scripts/discovery/density_grade.py) `4a2874c2`, invoked under cpujob as `python -m scripts.discovery.density_grade --sha 26ac702d98adb0474d953ea8f2e906ec199273a9e0742df03211f688d0014d5c`. Original 845 slates include 25 with at least one unsupported spelling, eight unsupported answers, 161 unsupported slots, zero empty spelling menus. Process 6.431 CPU-s, .870 GiB peak RSS, 6.109 scoped CPU-s and .559 GiB sampled anonymous peak. No GPU in grading.
