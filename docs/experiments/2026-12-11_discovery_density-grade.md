---
date: 2026-12-11
line: discovery
arm: density-grade
status: running
result: unknown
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
