---
date: 2026-12-11
line: discovery
arm: v13-weights
status: completed
result: On 845 v13 Arm2 adds .04994 mixed RR25 [.03081,.06856] over equal odds but NP97 −.03982 and Enveda141 +.15406. Rank advantage gets +.03115 and leader level +.02273 across all 128 subsets.
topics: dev-panels, eval-protocol, decision-layer-2q, c3-absent-truth
code: scripts/discovery/v13_weights.py
scratch: data/tmp/v13_weights_20261211/
---

## 2026-12-11 · Isolate deployed cross-channel decisions

[Decision refit](2026-12-11_discovery_decision-refit.md) lost .05520 on masked cases. [Previous term swaps](2026-12-11_discovery_incumbent-transfer.md) operated on modern offers. The [v13 champion](2026-12-04_v13_v8contract-cleanlib.md) set Arm2 equal to v8 and the [exposure audit](2026-12-11_discovery_historical-exposure.md) verified that the deployed parameters average W1 fits whose training sets cover this evaluation. Investigate the [actual contribution of each weight](../ideas/v13-weight-paths.md) with no new fitting. Work only on those 845 archived W1 owners with fixed raw-window offers, source labels, released Stage A, original held stage-2 score and stored physics. Hold engine outputs fixed including writer and inverse. Every judgment is explanatory and conditional on this archive.

Verify that the archived row scores on 421,417 offers and the original 845 canonical-key RR values can be reconstructed. Use the deployed logistic coefficients for Arm2's bias and six query features. Keep both conditional key distributions fixed and compute the exact Shapley allocation of the difference in RR25 from equal source mass over all 128 subsets. Also include one-term deletions, the two original-release terms together, and interaction with the top hypothesis score at full context. Record each term's contribution to the hypothesis-versus-member log odds and both normalizers' effect on the leader margin. Show the share of source decisions changing, paired merged-family bootstrap intervals for primary effects and the 607 members, 238 masked, NP97 and Enveda141. The 85/15 mixed result uses all owners. Count misses, one-sided and empty questions unchanged. Exact attribution identifies a computational dependency conditional on the chosen baseline and offers. It cannot identify a training cause, quantify the writer's upstream value or predict deployment gains.

Probe a concrete feature mismatch. The names inc_slot1_hyp and inc_rank_adv suggest the incumbent's slots. In the deployed code they compare the top reranked hypothesis's original position to the top member after reordering. Measure the effect of reading the actual original source heads as an alternative. Separate this from the F0 and classification signal attached to the selected candidate. Trace the hypothesis leader term through SlotFill's learned coefficients, Arm1 additions and physics, and test how much its absolute level matters. Compare the pinned pooled and held-family coefficients via their archived odds on these same conditionals. The original Arm2 training code saved averaged weights and an owner RR tape for v8. The latter has a different mass convention and upstream model and provides only historical context. No estimate of an independently held v13 coefficient vector is available from that export. Expect both original rank and hypothesis level to influence masked identification more than the direct inverse-absence term. Changing to true incumbent positions should increase hypothesis mass for some queries, with possible member harm.

CPU only. Metadata and pinning via 2 CPUs, 2 GiB, 16 s cap, .1 CPU-s / .06 GiB minimum and .4–2 CPU-s / .2 GiB expected. Synthetic tests same cap, .6 CPU-s / .15 GiB minimum, expected 1–3 CPU-s / .35 GiB. Each full measurement 2 CPUs, cap 4 GiB, 49 s. Minimum ~2 CPU-s / .4 GiB for projected archive columns, within-source scoring and per-owner arrays. Expect 5–16 CPU-s (.0045 CPU-h) and 1.6 GiB. Read W1 projections only. Reuse the leader and rank arrays for all coalitions and vary only terms in the fixed model. Keep report and bound audit. No live, reserved, official score or GPU.

### 2026-12-11 · Leader origin and confidence have different effects across masked sources

**The deployed channel model adds .04994 mixed RR25 [.03081,.06856] relative to equal source mass on the same two conditional distributions.** It raises masked Enveda by .15406 [.11219,.19745] and lowers masked NP by .03982 [−.09423,+.01628] in signed units. The NP interval crosses zero. A single aggregate "masked gain" obscures which behavior the fit rewards. Nothing here licenses using the archive for independent model selection.

The final decision is analytic, with no trees at this stage. In [Arm2](../../src/casmi/v8_unify/decision.py) the top hypothesis outranks the top member if the learned log odds plus the log ratio of the two conditional leader probabilities is positive. Within each source, Arm2 gives key i a log score τ × standardized gap(i) − γ × log rank(i), then normalizes the best 25. The stored (τ, γ) are (1.39186, .81803) for members and (1.89119, 1.12588) for hypotheses. Head order stays fixed. A crowded channel splits its mass across more strong rivals and may lose the first slot despite higher total mass.

| RR25 on all owners in group | Members 607 | Masked 238 | NP 97 | Enveda 141 | 85/15 mixed |
|---|---:|---:|---:|---:|---:|
| Deployed | .79792 | .68181 | .76548 | .62424 | .78051 |
| Equal channel mass | .75242 | .60676 | .80529 | .47018 | .73057 |
| Deployed minus equal | +.04551 | +.07505 | −.03982 | +.15406 | +.04994 |
| Deployed minus remove both release terms | +.00406 | +.10441 | +.05087 | +.14125 | +.01911 |
| Deployed minus remove leader level | +.01281 | −.01313 | −.01842 | −.00949 | +.00892 |
| Deployed minus remove all three | +.06960 | +.01988 | −.06700 | +.07965 | +.06214 |
| Interaction of release pair and level | −.05273 | +.07141 | +.09945 | +.05211 | −.03411 |
| Deployed minus remove gap terms in both conditionals | +.00579 | +.01372 | +.01607 | +.01209 | +.00698 |
| Deployed minus set τ and γ to one | −.00378 | +.01415 | +.01474 | +.01375 | −.00109 |
| Deployed minus use family-held channel control | −.00431 | +.02020 | +.04490 | +.00321 | −.00063 |

The release pair's removal costs .10441 [.07500,.13483] masked and switches 85/238 first-slot sources, but removing the pair and the level costs only .01988. The interaction is the full result less both single-block-deletion results plus the joint-deletion result. It is +.07141 [.04750,.09756] masked and −.05273 [−.07241,−.03221] on members. Linear logits interact strongly after sorting. A list of individual deletion effects is insufficient to account for the observed difference.

All 128 subsets of the seven logit terms were evaluated with fixed Arm1 candidates, order and Arm2 conditional probabilities. Each column below allocates the exact deployed-minus-equal RR25 difference, averaging the marginal contribution of adding a term over all orderings. A term removed in one of these interventions contributes zero to the logit. The numbers depend on this baseline and the correlated inputs.

| Arm2 parameter | Weight | Members | Masked | NP | Enveda | Mixed |
|---|---:|---:|---:|---:|---:|---:|
| Bias | +.33597 | −.02750 | +.04581 | +.04988 | +.04301 | −.01650 |
| inc_slot1_hyp | +1.04372 | −.00733 | +.07626 | +.04718 | +.09627 | +.00521 |
| inc_rank_adv | +.53973 | +.03297 | +.02086 | −.03383 | +.05849 | +.03115 |
| f0_hm_gap | +.44658 | −.00020 | +.00626 | −.00123 | +.01141 | +.00077 |
| e2e_p_absent_c | +.24636 | +.00413 | −.00390 | −.01182 | +.00154 | +.00293 |
| s2_m1_margin_z | −.18618 | +.00921 | −.02783 | −.02828 | −.02753 | +.00365 |
| h1_m_level | +.44416 | +.03423 | −.04241 | −.06172 | −.02913 | +.02273 |

* The release log-rank advantage gets +.03115 [.02083,.04180] mixed credit. Its NP allocation is −.03383 [−.06452,−.00466], opposite Enveda +.05849 [.03932,.07834]. The hypothesis leader level receives +.02273 [.01425,.03146] mixed, with negative contributions in both masked groups. This controls for where each term enters the decision. It cannot separate the upstream sources already encoded in those features.
* Even before log odds, the mean log ratio favoring the hypothesis leader is +.2728 on NP and −.2201 on Enveda. Equal mass chooses hypotheses on 74/97 NP and 36/141 Enveda. After Arm2 those counts are 65 and 92. Of 578 two-sided member cases, 120 versus 29 yield a hypothesis first. Only 816 of the 845 have two channels. Empty and one-sided queries stay in RR.
* Inside h1_m_level, the chosen hypothesis's score is divided by three and clipped to [−3,3]. The [SlotFill](../../src/casmi/absent/slotfill.py) log F0 rank coefficient −.52241 receives another −.16842 from Arm1. Together their mean raw score contributions are −2.359 on NP, −.955 on Enveda and −2.018 on two-sided members. Log A′ rank (−.50769) contributes −.532, −.380 and −.876 respectively. The generated flag (+1.90325) is active on 81/97 NP hypothesis leaders versus 0/141 on Enveda. The inserted-write flag (−1.38264) is active on 4/97 NP versus 95/141 Enveda. Directly deleting only SlotFill's log F0 rank from this fixed leader's level improves NP by .02152 and costs .00398 on members. This is the absolute level path only. The chosen key, within-source gap and upstream F0 scores are held fixed. The small direct F0 and inverse-absence allocations do not measure the value of those engines to proposals, ordering or any earlier scorer.
* The [held control](2026-12-11_discovery_decision-refit.md) supplies the same historical offers' channel log odds with the answer's merged family excluded from its fit. Applying those odds to v13's fixed conditional distributions yields .78114, versus .78051 deployed. The paired deployed-minus-held difference is −.00063 [−.00654,+.00615], but +.04490 [.02371,.07132] on masked NP. The matched pooled control gains .00103 [.00006,.00288] over its held counterpart. The controls use different features and training objectives from v13. The older native v8 OOF read .80335 with its original mass convention and different upstream model. Its [historical fit](2026-12-11_discovery_historical-exposure.md) saved averaged coefficients and owner results only. None of these comparisons identifies v13's own training optimism.

### 2026-12-11 · A concrete intervention error and its correction

`inc_slot1_hyp` and `inc_rank_adv` compare the selected hypothesis's original position with the best member's position. Reordering can therefore hide a first-slot hypothesis, and an apparently weak original rank can mean a different hypothesis won reranking. Against the actual two original source heads the flags differ on 16/816 and log-rank advantages differ on 359/816. The built-in `use_post_slotfill_h1_rel` toggle also changes missing inverse-absence handling by taking the first non-null member instead of the winning member. This confounds a release-only intervention. A [fixture](../../tests/test_discovery_v13_weights.py) exposes the coupled change. The [script](../../scripts/discovery/v13_weights.py) changes just the two release columns. This switches 7/578 member and 8/238 masked first slots and gains .01223 [.00445,.02269] masked at a cost of .00555 [.00228,.00915] on members. Mixed −.00288 [−.00618,+.00031] gives no reason to change serving. Future ablations should keep leader origin, original slot and the absence read separate. The current default is meaningful as an origin feature.

Job 36551 bound W1 physics inputs. Job 36581 passed five synthetic checks. The first reconstruction, 36583, failed before attribution on 79,906 offers because I had omitted the gate's pre-Arm1 q−prior input. The original W1 loader computes it before SlotFill. [Restoring the original projection](../../scripts/discovery/v13_weights_replay.py) fixed it. Job 36595 matched 421,417 row scores to 3.56e−15, all issued orders and all 845 owner RR, and reconstructed the hypothesis scores within 1.43e−14. It used 7.95 CPU-s, 1.65 GiB RSS, 1.03 GiB anonymous. Job 36605 verified the [audit](../../data/tmp/v13_weights_20261211/audit.parquet) against the [report](../../data/tmp/v13_weights_20261211/report.json) in .16 CPU-s, .093 GiB RSS. Job 36613 passed seven fixtures including the production flag coupling and missing-PMI regression. Test peak .48 GiB anonymous exceeded .35 expected with the model imports. No training or reserved questions.

Reproduce with `python -m scripts.discovery.v13_weights` via cpujob. Intervals are paired pointwise percentile intervals over 8,192 shared merged-family resamples conditional on the frozen archive, with no correction for adaptive use of the panel. The audit records 845 owner contributions and RR, SHA-256 e2ea66a7b55713bf0e8890399d6262aa4dcba70819f353f36101309fe021c07a. The report includes all contrasts, coefficient values, leader switches and runtime metadata. Together 213,074 bytes. The raw-window offers emulate filtering with inherited scores and cannot create missing keys.
