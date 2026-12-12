---
date: 2026-12-11
line: discovery
arm: rival-field
status: completed
result: "37838 on 839 held libraries, Δ+.000732 [−.003289,+.004437], 20-contrast [−.005092,+.006556]. Ordinary folds +.005537. 15 of 31 exclusive answers improved, zero firsts."
topics: neural-ranker, prior-shift, training-recipe, likelihood-q
code: scripts/discovery/rival_field.py
scratch: data/tmp/discovery_rival_field_20261211/
---

## 2026-12-11 · Compete against the likely same-formula structures

[37820](2026-12-11_discovery_canonical-grade.md) recovered the standalone writer but the combined fit added .00072 on 839, with zero writer-only firsts. [37807](2026-12-11_discovery_reciprocal-grade.md) found high spectrum swap accuracy versus much lower dual decisions. [37789](2026-12-11_discovery_origin-density.md) preserved probability by origin and [37810](2026-12-11_discovery_generated-order.md) preserved catalogue positions. Records search for formula, normalized, tilt and competitor choice found no [conditional rival update](../ideas/spectrum-rival-update.md) using the full Direct posterior over isomer alternatives. [The generated competition study](2026-12-11_discovery_generated-competition.md) used inserted answers for a different diagnostic. The old contrastive physics fit on [2026-12-01](2026-12-01_forward-v5_contrastive-v1.md) also warns against unconstrained margin sharpening.

### Decision and predictions before training

Fix Direct proposals, exact drawn compositions from 37736 on the 34,452 matched 37818 slots, canonical N/F/P, no origin or outcome inputs to the update. No label-derived formula clusters. The previous formula_id groups can isolate candidates with missing textual formula even if their signed atom vector is present. Use slot-owner × count vector identity without any inferred merges by tautomer. Within each supported formula, compare each candidate against every other by signed asinh gaps of full writer log probability, without-donor log probability, and formula-only log probability, both summed and per target. Average with Direct's conditional probabilities for those rivals. Self gaps contribute zero. These are contrasts before compression. Learn a pooled conditional logit correction to a fixed Direct offset. Normalize within the original formula, preserving mass, outside logit, unsupported slots, fallback owners and all singletons. Fit training offsets in inner purged folds after excluding every receiving family, as in 37789. Test against Direct and 37820's Direct plus N, including measures of harsh regressions.

Primary is full N/F/P evidence, Direct attention within formula on the 839 leave-library split. Ablate to N alone, P alone, uniform rival weights and an unrestricted all-supported update across formulas. No architecture tuning. Run both library and panel splits, 839 primary and 845 sensitivity. Grade expected RR@25, same .85/.15 weights with missing answers at zero, gross changes at rank one and in the first 25, same-formula diagnosis, 8,192 merged-family paired draws and a simultaneous exact interval over all registered comparisons in each population. Report all primary groups, no promotion. A fallback sees no update. Unsupported or absent truths contribute only to Direct fitting and grading. The offset and relative odds update cannot change their outside or local mass in training.

My primary point forecast **.7850** (+.00382, 67% above Direct, 27% above +.006), **.621 masked**, **.532 masked NP**, **two writer-only firsts** (60% at least one). Predict the N-only ablation .784, P alone .780, uniform .783, unrestricted .781. Expect full vs uniform +.002 at 58% positive. A loss ≥.004 against Direct or a loss against N-only by .003 will reduce my confidence in the compressed contrast interpretation. If RR fails to rise despite improved conditional log loss, measure specific changes in the leading conflicts before inferring lack of information.

CPU synthetic validation via cpujob 3G two CPUs 35s, 1–7 CPU-s and .55 GiB vs ~.7s/.2 GiB import floor. Real calculation two CPUs 4G 63s, 8–28 CPU-s (.008 CPU-h) and 1.45 GiB RSS versus ~4 CPU-s and .75 GiB for input validation, nested Direct fits, conditional logits and family draws. Reuse a single edge table across folds and all fits sharing a training set. No GPU, private inputs, reissuance of sealed scores or re-evaluation on the reserve.

### 2026-12-11 · Before the measured test

37827 passed four fixtures. 37837 passed all six in .78s including the end-to-end grade and 20 contrast controls, .05 GB anonymous at the coarse sampler. Independent reviewer predicts .7820 overall, .608 masked, zero or one writer-only first and +.0002 over uniform. For a channel with only two distinct values the posterior-weighted pairwise difference agrees with uniform up to an additive constant, tested directly. Inference is sensitive only to the sum of shared and single-group slopes. The two penalties reduce to one L2 penalty .8. Measure the intervention as registered without adjusting these decisions. 9cbf3ace model, ab6b545e grader. The source audit confirmed that all old role masks stay outside the design.

### 2026-12-11 · 37838 result

[Signed output](../../data/tmp/discovery_rival_field_20261211/receipt.json) 93f37a467566975bbb2574e0896d71949e46fa35388ef06265498f1c14e52da7, [model](../../scripts/discovery/rival_field.py), [judge](../../scripts/discovery/rival_field_grade.py). Reconstructed 124 distinct Direct training fits under four combinations of exclusion population and receiving partition. The formula plan covers 33,672 competing slots in 2,118 groups, 952,602 directed entries including self, compared with 1,409,044 in the unrestricted plan. Peak mass drift in the primary arm 2.22e−15 in log units. Process 6.34 CPU-s, .896 GiB peak RSS, .691 GiB scoped anonymous, 5.74 scoped CPU-s. Observations enter from a signed development slate. Direct offsets contain nomination features indirectly. The pair residual itself never sees the role or a nomination indicator.

| 839 held libraries | Expected RR | Δ vs Direct | Simultaneous 95% | Member | Masked | NP masked | Writer only |
|---|---:|---:|---|---:|---:|---:|---:|
| Direct | .781177 | — | — | .81223 | .60521 | .50651 | .12887 |
| All signals, within formula | .781909 | +.000732 | [−.005092,+.006556] | .81279 | .60691 | .50317 | .14976 |
| N only | .784497 | +.003320 | [−.002153,+.008793] | .81512 | .61098 | .50947 | .14513 |
| P only | .777574 | −.003603 | [−.007801,+.000595] | .80871 | .60112 | .48933 | .12291 |
| Uniform rivals | .781205 | +.000028 | [−.004035,+.004091] | .81201 | .60666 | .50405 | .15165 |
| Unrestricted | .782151 | +.000974 | [−.003833,+.005780] | .81310 | .60678 | .50371 | .15033 |

Primary pointwise 95% [−.003289,+.004437]. Relative to the earlier canonical N fit, −.003910 simultaneous [−.010336,+.002516]. Relative to own N-only update −.002588 and to uniform +.000704. Ordinary folds on 839 gave +.005537, simultaneous [−.002149,+.013224]. On all 845, +.003974 [−.004435,+.012384] held libraries and +.003162 [−.003453,+.009777] ordinary. The receipt contains the full paired and gross results for every registered population, including zero credit for all misses.

**Where the prediction failed.** I overpredicted exact by .00309, masked by .01409, NP by .02883, and exclusive firsts by two. The independent .782/.608 guess was closer. The original two triggers missed by construction on the primary contrast. The rival attention advantage over uniform is weaker than expected, and N-only ordering reverses between ordinary and library transfer. Full held member negative log likelihood increased .01184 per owner and masked decreased .00498. The masked improvement in ordinary folds was .05265. Five member firsts rescued, four lost, and three member answers left the paid list. For masked owners one first gained and one lost, four new paid and one lost. The 31 exclusive answers gained 15 ranks with no harms, three paid, zero firsts. There were seven wins and 12 harms on 94 NP masked. Effective N per-token slopes were .350 when Enveda was held out and 1.609 for NP. Coefficients are not causal effects.

The concentrated damage and the structural inability to distinguish any two-value weighted contrast from uniform up to centering motivate the separate [frozen margin audit](2026-12-11_discovery_rival-pressure.md). [37849](2026-12-11_discovery_rival-ceiling.md) measured a much larger hindsight opportunity by inspecting writer rankings directly. Source selection on a known answer is unavailable at inference. No independent win, no promotion.
