# What would beat v13?

Independent review · 11 December 2026 · main at `95af68b76`

**Keep v13 as the public benchmark. Continue v33 as the strongest test of whether a model can distinguish close rivals. Give the same model a second job, deciding which rivals are worth finding.** The current training comparison can show whether joint scoring helps on a supplied list. It cannot establish that this is the best list to spend the serving budget on.

## Where the score went

The [transfer table](../experiments/2026-12-11_board_transfer-table.md) links public submissions to offline replays. The offline unit here is tie-aware expected RR@25 on distinct metric keys, with misses worth zero. C1 has reference matches, C2 has database answers and C3 tests answers missing from the catalogue under the evaluation protocol. These groups depend on the retrieval system.

| Version | Recorded public score | What to carry forward |
|---|---:|---|
| W1 with c2 inserts → v7-fix → v8 → v13 | .510 → .518 → .526 → .529 | Preserve v13’s ability to change the balance between generated and catalogue answers per query. The small public differences alone cannot identify which component earned them. |
| v15.9 | .495 | Its .8241 offline class mix beat v13’s .8014 upper replay. This reversal makes a precise public projection for a new architecture hard to defend. |
| v28 → v30 | .431 → .406 | v30 compared compressed scores across candidates. Database priors entered that comparison directly. Clearing them dropped natural-product C2 from .8150 to .3095. This diagnoses dependence. Serving differences and the unusual zeroed inputs limit causal attribution. |
| v31 f=.10 / .35 | .494 / .488 | Separating spectral evidence from priors recovered .5565 on that prior-free slice. Keep both outputs inspectable even if they share a network. |
| v32 zero-shot | Offline at review | Canonical keys and disabling alternative hypotheses give .7590 on the primary mix against the like-for-like .7336 v31 anchor. Most of the gain was already present before the key correction (.7577). |
| v33 | Planned comparison | Observed and predicted-but-absent peaks, fragment states and reference templates can expose evidence hidden in v30’s totals. Their combined value remains unmeasured. |

See the [mechanism comparison](../v13_vs_v30_detail_diff.md), [anchor](../experiments/2026-12-11_v32_full-5fold-eval-and-anchor.md) and [v32 audit](../experiments/2026-12-11_v32_c2-decomp-and-c3-arbitration.md). “Zero-shot” concerns the evidence model. The final decision layer still uses family-disjoint out-of-fold fitting.

### Two comparisons change the decision

**C2 parity depends on a counterfactual.** On 559 C2 queries v32 scores .8125 with database candidates alone and .7992 after generated candidates compete. v13 without writes scores .8152. The reported −.0016 difference zeroes 13 v13 outcomes where the old evaluation supplied a synthetic precursor derived from truth. That is a useful sensitivity test. Only rerunning both with the raw precursor reveals which cases v13 would recover. The published interval for −.0034 belongs to the preceding arm. Equivalence remains unproven.

**The exact mix puts a price on displacement.** The primary mix conditions 405 C3 cases on v13 availability, suppressing DB-only truths on 167 cases where coverage changed. For this calculation use the companion exact mix, weighting 607 C1+C2 cases at 85% and 238 masked C3 cases at 15%. The [two v13 replays](../experiments/2026-12-11_board_transfer-table.md) bracket uncertainty about writes.

| Exact mix component | v13 without writes | v32 | v13 upper replay with writes |
|---|---:|---:|---:|
| C1+C2 | .8227 | .8095 | .8265 |
| Masked C3 | .4492 | .5484 | .6818 |
| Weighted | .7667 | .7703 | .8048 |

Against the upper replay, .0145 of the .0345 gap comes from members and .0200 from masked C3. Restoring the full measured C2 displacement while preserving everything else buys 0.85 × 559/607 × .0133 = **.0104**. This oracle leaves .0241. Against the no-write replay v32 already leads by .0036. Neither bound tells us how many true keys the writer missed. These are offline sensitivities, with the original precursor asymmetry intact.

## My optimum under a fixed inference budget

For each query, a policy chooses what to retrieve, generate or examine more closely. Its objective is the expected sum over ranks 1–25 of P(true key = key at rank r | available evidence) / r. With one correct key, exchanging any inverted pair improves that sum. Sorting solves the last decision. **The earlier decision is which computation most improves that sorted answer.** A query with 60% probability outside the list spread over thousands of indistinguishable keys may deserve less search than one with 15% concentrated on a single recoverable edit.

1. **Explain the differences between structures.** Encode scans jointly with their acquisition conditions. For two positional isomers, cancel the shared scaffold evidence and identify fragments whose masses or survival across collision energies differ under the two attachment sites. An absent diagnostic ion counts against a candidate only to the extent it should have been observable. A shifted analogue can show which side of a cut retained the substitution. Learn these comparisons through shared candidate and peak states so the final scores give one consistent ordering. Repeated scans and templates derived from the same peaks should contribute only their incremental information.
2. **Keep one probability per answer.** Integrate genuinely distinct latent ion and structure explanations. Collapse duplicate proposals before counting mass. Finding the same graph along five edit paths cannot create five independent observations. Let query evidence change member versus generated odds. Preserve a prior-free readout to expose catalogue shortcuts.
3. **Teach the model what a search action buys.** On cached proposals, hide a whole family of keys from the output while holding evidence fixed. The smaller list’s outside mass should equal the larger list’s outside mass plus the revealed keys’ mass. Train a coarse predictor against truth membership and this aggregated target. Real expansion can supply new evidence, so allow it to change old odds. Predict each action’s net change in issued RR from pre-action information, including displacement, then allocate the shared budget by expected gain and cost. Compare with the best fixed allocation at equal cost.

This extends the [open-support proposal](../ideas/open-support-key-posterior.md) with a [specific training objective](../ideas/nested-slate-posterior.md). Adding an outside logit alone preserves rank. The [550-request W1 experiment](../experiments/2026-11-25_bayes-posterior_w1-beam-calibration.md) lowered absence NLL from .92342 to .53196 yet gained only .00348 MRR against the native policy’s .00834. The test is the issued list.

## What I would decide from the next comparisons

**First, separate reach from judgment.** Replay v13 and v32 with identical raw inputs and key handling. For each, record truth presence before pruning, after pruning and in the issued 25. Cross both judges with both proposal sets and a deduplicated union wherever all features can be recomputed. Report unsupported rows explicitly. On the same queries, break RR changes into gained support, lost support and order on common support. If the v13-only keys explain the masked gap, prioritize recovering those proposal families. If both judges have the key and v13 wins, prioritize evidence and competition. A union result alone confounds the two.

**Second, isolate what v33 learns.** The [template probe](../experiments/2026-12-11_v33_t245-af3-template-probe.md) gives the strongest direct reason to pursue it. The prespecified same-formula comparison gained .00959 [.00177, .01639] on 906 pairs. The .01750 shifted-analogue result was exploratory. Neither measures full-list cross-attention. I predict the clearest gains where rivals differ in fragment ownership and a related template exists. Compare true and shuffled template correspondence at fixed whole-molecule similarity, then test missing-ion evidence separately. If the gain survives shuffling, investigate retrieval similarity before attributing it to localization.

The [factorial](../experiments/2026-12-11_v33_joint-forward-pairformer-factorial.md) needs three distinctions in its interpretation.

- Use the planned frozen switch with identical initialization, bags, posterior states, templates, steps and scoring path. Live minus frozen estimates the benefit of updating Forward. A separate removal of posterior states estimates their information value. Detached D changes several inputs and training conditions.
- A versus B′ changes pretraining volume and overlap together. For an overlap claim, compare equal-sized, matched pretraining sets swapping an unrelated fold for the joint-training fold. Keep validation families out of both. B versus B′ also changes update count under the proposed epochs. Report the fixed-update contrast separately.
- Numerically identical forward passes do not imply identical gradients. On a small set of real bags compare the hybrid update with an all-candidate gradient at the same weights. Inspect missed gradient on high-scoring generated rivals. If it concentrates there, change gradient sampling before concluding that joint learning adds little.

**Promotion rule.** Read paired family-level intervals on the primary mix, exact mix, prior-free C2 and displacement together. Keep missed queries in the denominator. Verify the served path against replay. For search, require positive net all-query RR at equal cost on held-out families including series deletion. For a new architecture, public evidence decides whether it overtakes v13. The v33 public ranges are hypotheses. No new run or sealed-panel inspection underlies this review.
