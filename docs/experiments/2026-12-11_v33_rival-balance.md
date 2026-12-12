---
date: 2026-12-11
line: v33
arm: rival-balance
status: completed
result: "3,482/3,600 seen rivals from Forward alone. Catalogue gap +.42354 [.41403,.43276] in 1,739 bags. Source matching flips retrieval gap from −.06271 to +.88026. Joint-only matched support 31 owners."
topics: shortcut-leakage, catalogue-prior, eval-protocol, dev-panels
code: scripts/v33/rival_balance.py
---

## 2026-12-11 · What differs between same-formula seen and unseen rivals

[Arm A](2026-12-11_v33_joint-forward-pairformer-factorial.md) failed the registered seen-minus-unseen gate at −.1571 nats among 1,739 retained development bags, versus −.3779 pooling rival slots. Its source-only probe on *swaps* achieved .6569 AUROC. [Alias audit](../../data/tmp/blind_replay_20261211/dev_bias_aliases.json) found 3,600 registered same-formula rival occurrences among 351,471 positions. The registered test pools 206,049 unseen and 3,600 seen in overlap bags. This follow-up asks about competing explanations before treating this as memorization. The predeclared .15 gate still fails. No saved per-rival scores are assumed.

Reconstruct the registered raw-key pool from retained fold-1 joint targets and the frozen foldA training-key file. Read only Arm A's 2,951 development bags and training metadata. Exclude true slots and other formulas. Count how many owners, formulas and distinct rival identities supply the effects and separate Forward and joint membership. Compare catalogue, source routes, prior support, archived mass and isotope, retrieval and slot-position differences under equal bag weights and after exact matching. Slot position is shuffled in the [original builder](../../scripts/v33/build_joint_bags_from_slates.py), so expect little signal there. Predict an absolute gap above .10 on at least one binary membership or prior support feature, a material concentration of seen occurrences on recurring keys and fewer than 80% of the original bags surviving strict prior matching. A positive prior association would require a negative corresponding physical score response to explain this gate's direction.

Within bag, keep strata containing both seen and unseen. Compare means with stratum weights proportional to n_seen × n_unseen / (n_seen + n_unseen), the information for a difference of means under equal variance. Keep bags equally weighted. Match successively on source, recorded route indicators, database and literature flags, then exact stored prior and seed features. Also compare portions within each fit source against rivals in neither fit. Quantify the shift from restriction alone separately from balancing by recomputing the original contrast on each overlap bag population. Give paired formula-cluster intervals conditional on the observed slates. No learning, thresholds, leaderboard or causal claim. Test an optional external score-array reader on fixtures. Include controls that cannot depend on training membership and distinguish selection from a planted independent seen effect. No score inference.

CPU only, two CPUs and 4G cap, 64s via cpujob. Minimum ~4 CPU-s, .7 GiB for imports, one streamed read of registered training and 215 MiB development shards plus grouped reduction. Expected ~9–24 CPU-s (.007 CPU-h), 1.7 GiB RSS, zero GPU. Synthetic tests under 3G, two CPUs and 38s, 3–9 CPU-s expected vs ~2 CPU-s and .4 GiB minimum for pytest and runtime imports. No persistent product. Reproduce with `python -m scripts.v33.rival_balance` under cpujob and retain aggregate logs only.

### 2026-12-11 · Candidate reuse prediction before reading the shards

While streaming the 5,355 fit bags, count raw IK14 occurrences as an incorrect candidate. A positive may also be a frequent hard negative, and the registered control pool may include many training negatives. Predict more negative reuse among seen rivals, sufficient to make positive-vs-never-used differ from positive-vs-other at the metadata level. Report reuse separately, then include a negative-reuse indicator among the exact prior controls. No bootstrap or conditional match can recreate a randomized training experiment. This uses the same reads and budget. The stored [35964 summary](../../runs/v33_joint_e2e/arm_a_20261211_live/summary.json) reports zero additional positive keys from checkpoint metadata.

### 2026-12-11 · Observed composition, no model reads

36482 reconstructed every registered count. The 3,600 seen positions represent 3,392 distinct keys. Only 376 slots belonged to recurring keys, maximum reuse five, effective count 3,150.2 by inverse squared frequency. Unseen 206,049 slots represent 201,486 keys. Key concentration is modest. Forward contributes 3,482 of the 3,600 seen occurrences (96.72%, 1,711 owners). Joint fit contributes 118 (110 owners). 3,523/3,600 seen rivals are catalogue vs 110,998/206,049 unseen. Only 56 owners support a generated-only comparison. Joint negatives are 7.17% of seen vs 2.44% unseen slots. 5,019 nominally unseen slots have appeared as incorrect candidates. Excluding those controls leaves all 1,739 compared bags.

Mean within-bag seen-minus-unseen differences with 2,048 paired formula resamples, 1,334 clusters. Each line compares the packed metadata. None is a score read. Individual two-sided 95% intervals are descriptive.

| Field | Raw difference | 95% interval |
|---|---:|---:|
| Catalogue | .42354 | [.41403,.43276] |
| Curated DB | .13014 | [.11430,.14632] |
| Literature present | .13152 | [.11644,.14687] |
| Log synonyms | .99411 | [.95005,1.03802] |
| BRICS | −.18485 | [−.19320,−.17660] |
| Analog delta mass | −.12553 | [−.13284,−.11778] |
| Seed similarity | −.20706 | [−.21340,−.20042] |
| Joint negative at least once | .02737 | [.02009,.03515] |
| Fractional shuffled slot | .01299 | [.00105,.02436] |

Log ppm and isotope differences round to .00001 and .00000. NP likeness, guided, beam and IsoRefine indicators were uniformly zero in this census. Within source, log synonyms still differ by .68846 [.64315,.73305]. The reported −.1571 would require a −.371 nat effect of catalogue source if source alone explained it. The pooled effect would require −.877 nat. A single uniform source effect cannot explain both summaries. The gate uses physical scores with no explicit source, retrieval, literature or synonym columns. These covariates can still index underlying differences in graph and evidence distributions. No fraction of the observed bias is assigned to any single cause here.

| Within-bag contrast | Bags | Seen / unseen | Retrieval difference | Raw on same bags |
|---|---:|---:|---:|---:|
| Registered | 1,739 | 3,600 / 206,049 | −.06271 [−.15916,.03529] | −.06271 |
| Match source | 1,739 | 3,600 / 114,093 | +.88026 [.79292,.97272] | −.06271 |
| Also routes | 1,737 | 3,596 / 112,007 | +.87899 [.79049,.97132] | −.06387 |
| Also DB and literature flags | 1,705 | 3,505 / 89,768 | +.73079 [.65307,.81468] | −.07984 |
| Also joint negative flag | 1,699 | 3,477 / 86,185 | +.73395 [.65664,.81924] | −.08212 |
| Also all 11 prior values and seed similarity | 1,259 | 2,436 / 18,592 | +.45965 [.37691,.54719] | −.35533 |

Conditioning on source alone flips the retrieval difference without dropping a single bag. Raw joint positives vs others have a different retrieval contrast (−.51019 [−.77450,−.24609]) than Forward positives (−.04986 [−.14592,.04858]). The two groups use different subsets. Input caveat from [A1](2026-12-11_v33_a1-context.md) applies. Matching uses the packed values the training system actually had.

36482 used 7.32 CPU-s, 1.24 GiB RSS, .82 GB anonymous. 36487 passed five tests including a raw gate failure under a score unrelated to training membership and recovery of a synthetic independent effect.

### 2026-12-11 · Compensation for selection within exact prior cells

The observed retrieval reversal motivates a targeted follow-up. Within each exact prior stratum, keep each seen key whose stored retrieval value lies in the convex hull of unseen retrieval values. Match it to controls tied at its value or interpolate between adjacent controls, averaging ties. No extrapolation. Use equal weight per retained seen key within each bag, then equal bags. Report matched coverage for the combined and separate roles. Expect fewer than 1,000 eligible owners overall and fewer than 100 joint-positive owners. This construction cancels additive contributions affine in retrieval within a matched stratum. It cannot identify absence of bias against arbitrary nonlinear properties. Retrieval can itself be affected by prior training. Keep raw and previous contrasts alongside this sensitivity. Same script and resource cap. Minimum ~4 CPU-s, .7 GiB, expected 8–20 CPU-s, 1.4 GiB RSS and 0 GPU. Additional tests use the prior test cap.

### 2026-12-11 · Retrieval overlap and inference limits

36508 matched 1,510 seen occurrences to 2,842 controls on 889 owners across 712 formulas. Stored retrieval mean difference below 1e−15 by construction. On the same 889 bags the original retrieval gap was −.67478, compared with −.06271 across the registered 1,739. Only 51% of bags support this comparison, with strong selection even inside this development population. Fractional slot difference +.01383 [−.00804,.03561] and joint negative count difference −.00041 [−.00429,.00343]. The separate Forward test covers 874 owners, 1,478 seen and 2,781 control occurrences. The separate joint test covers **31** owners, 32 seen and 64 controls. Those groups overlap on 16 owners. The two smaller comparisons always exclude other positives from controls.

The original assay mostly measures association with pretraining exposure among compositionally different rivals. Even its sign cannot diagnose the effect of *joint* fitting. If replaying a development prediction, use the [in-memory audit](../../scripts/v33/rival_balance.py) on all owners with their ordered keys and the exact tensors from `evaluate_joint_v33_cleared_prior(full_scores_out=tape)`. Pass `ScoreTape(owner_ids, metric_keys, tape["cleared_ll_phys"], tape["cand_valid"])` to `audit`. Check the raw figure first, then use `raw_on_overlap` against the corresponding `gap` within each support, including both fit sources. Changing support itself can reverse an association. The strongest test would compare identical measured rivals and identical proposals when the *same* positive was excluded versus included during fitting. This analysis never retrains, rescores, reads reserved outcomes, imputes unobserved scores, or changes the existing failed gate.

36507 passed [seven synthetic tests](../../tests/test_v33_rival_balance.py) including bounded interpolation, ties, hidden controls and reordered tapes. 36508 used 7.12 CPU-s, 1.24 GiB peak RSS, .85 GB anonymous and 0 GPU. Main-tree command from the root is `scripts/host/cpujob --mem 4G --threads 2 --name arm-a-rival-bracket --time-limit 64s -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.v33.rival_balance`.
