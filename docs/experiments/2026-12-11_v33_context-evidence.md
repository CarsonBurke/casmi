---
date: 2026-12-11
line: v33
arm: context-evidence
status: completed
result: "1,762 extra questions held out by cohort. Normalized .71681 vs pooled .70394 MRR@25, +.01286 simultaneous [.00125,.02448], vs matched calibration .71230 and old SourceOdds .72161 (−.00480 [−.01393,+.00433]). Peak-gap source NLL −.07626 [−.10748,−.04504] vs partition on 1,541 mixed hits."
topics: architecture, neural-ranker, catalogue-prior, c3-absent-truth, shortcut-leakage, eval-protocol
---

## 2026-12-11: context-evidence (v33)

### 2026-12-11 · Before the real evidence run

[Tied physics](2026-12-11_v33_context-separation.md) left only an intercept to learn and source probability accounted for .12183 of .13378 excess NLL. 35964 stores the checkpoint and summary only. The [OOF E archive](2026-12-11_v32_e-grid-same-formula.md) has real signed, per-key zero-shot E and Forward contributions with fixed ordering and no panel fine-tuning. Use the 64L2 d16 no-fragment predeclared primary, no selection. Prior [proposal support](2026-12-11_posterior_owner-quarantine.md) and [proposal perturbations](2026-12-11_posterior_proposal-intervention.md) entangle source mass and conditional preferences. Test [conditional source calibration](../ideas/source-conditioned-context.md) and [catalogue corroboration](../ideas/source-corroboration.md) with identical conditional logits.

Start with the immutable repaired **training** tensors on 1,802 extra questions, with 1,575 canonical hits. Reconstruct the UID and slot alignment, verify the signed evidence and proposal arrays and quarantine. The earlier development identity registry is used only to reproduce the exclusions. No 845 outcomes, 992 confirmation, designated holdouts, signed candidate exports, leaderboard labels or GPU. Exclude overlap with the IsoRefine synthetic census (37 direct IDs reported by the earlier route audit), and conservatively remove any identity overlap with pretraining owners. Use the four held cohorts ex_w1, ex_np500, ex_enveda_series and ex_np_series in turn. Remove from training any held identity, family, shared generic scaffold within formula, shared spectrum or question containing a held truth rival. Retain misses as zero reciprocal rank. These retrospective cohorts are ascertainment groups. They need not represent distinct instruments.

Learn a common monotone evidence calibration from zero-shot E, implied Forward and inverse retrieval. Use compressed likelihood differences against each observer's own leader. No answer labels in feature assembly, copied-reference channels, mass oracle, positional features, explicit decoder flags, counts of available candidates, acquisition labels or owner identity. The archived E and proposal sets still inherit historical conditioning. Use the eight signed catalogue priors and nine proposal observations. Fit a common local correction by within-source and formula conditional likelihood. Hold local scores fixed while measuring three alternatives. A pooled score adds that correction directly, with a fitted source intercept. A normalized version learns the source probability via the positive-slope CalibratedSource on the physical gap and uncertainty or agreement summaries, and preserves physical formula shares within each source. The third uses the same normalization plus a nonnegative coefficient on catalogue corroboration. Its extra evidence is log E over catalogue physical posterior of exp(d) divided by the uniform mean of exp(d) among catalogue candidates in that formula. A source-wide bias, formula-wide popularity shift or deletion of generation route features cannot directly change it. Also report raw E and common learned evidence. Optimize conditional likelihood with fixed ridge, no outcome-based settings. No misses enter a supported-choice objective.

Primary reads are complete-roster MRR@25, generated and member MRR, conditional ordering and source log loss where both sources compete. Contrast normalized vs pooled and corroborated vs normalized and pooled, with physical baselines and explicit catalogue-prior clearing. Read cohort extremes and paired 95% simultaneous uncertainty using formula and family clusters. Predict the context fit gains at least .01 over learned physical on pooled MRR. Expect corroboration to lower source NLL and help member ordering vs normalization, uncertain effect on generated answers. No gates, promotion or board estimate.

Minimum pinned training and evidence reads (~250 MiB), one verified canonical recovery, four held-cohort fits on ~.9 million slots with a few dozen float32 passes. CPU minimum ~13s including imports and historical chemistry-cache reads, ~1.3 GiB resident. Prior 36060 reconstruction 12.15 CPU-s and 2.59 GiB RSS. Plan 3 CPUs, 6G, 182s and 45–205 CPU-s (.013–.057 CPU-h), 2.6–4.1 GiB RSS. Fixtures 1 CPU, 3G, 45s, floor .5 GiB and ~3 CPU-s, expect ~1.2 GiB and 5–12 CPU-s. No persistent prediction or dataset files. Keep aggregate reads here.

### 2026-12-11 · Real physical evidence

36925 passed five CPU fixtures in 3.16s, .46 GB anonymous peak. 36927 ran [the four-cohort fit](../../scripts/v33/context_evidence.py), 18.42 CPU-s with 14.62 in the archive checks and projection. 2.93 GiB process RSS, 1.66 GB anonymous peak. [Immutable inputs](../../scripts/v33/context_evidence_inputs.py) recovered the canonical train tensor exactly. All 37 previously reported possible synthetic overlaps and three connected peers were removed. No pretraining identity overlap by key or declared aliases. 1,762 questions, 861,055 canonical slots, 1,542 answers on the slate. Every missing answer earned zero. Held identities were scored only by a model fitted outside their cohort with the additional purges below. Cohorts, sponsor names, family metadata and target identities are absent from the predictor.

The [learning code](../../scripts/v33/context_evidence_model.py) uses asinh of relative likelihood from each observer. The zero-shot archive stores log_L_E and its additive learned residual. Subtracting the residual recovers relative Forward evidence. The three channels are correlated. The learned physical weights on E, Forward and retrieval are positive. Catalogue and proposal readouts are linear, fitted separately on each source within the exact candidate formula. Coefficients minimize full-batch negative log likelihood with ridge .003. The real CalibratedSource layer gets the physical gap, two posterior-weighted confidence deficits, posterior means of the three scores and E/retrieval cross-ratings of one another's tied leaders. These five summaries stand in for unarchived v33 peak and precursor summaries. Direct C1 channels are zero. The normalized model cannot move source mass through its local residuals. The agreement model refits the same calibration with the additional log ratio.

| Held cohort | Questions | Other related excluded | Rival excluded | Training questions before misses | E, Forward, retrieval weights | Pooled MRR | Normalized MRR |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Enveda series | 702 | 111 | 216 | 733 | 1.669, .085, 1.096 | .80215 | .81622 |
| NP500 | 142 | 26 | 82 | 1,512 | 1.920, .153, 1.096 | .58394 | .58482 |
| NP series | 349 | 68 | 191 | 1,154 | 1.965, .308, 1.025 | .64468 | .64660 |
| W1 extra | 569 | 140 | 243 | 810 | 1.747, .102, .809 | .64908 | .67016 |

MRR@25 uses expected reciprocal rank with ties over all questions. The first two strata are the recorded masking conditions. Conditional NLL, source NLL and generated mass use the 1,541 mixed-source hits only. Of 363 generated hits, five were on unmasked questions. The observed generated fraction was .23556.

| Method | All | 1,195 members | 567 masked | Source NLL | Within-source NLL | Generated mass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E | .55268 | .61370 | .42407 | .61164 | 2.75861 | .32485 |
| Learned physical | .56720 | .62452 | .44638 | .89877 | 1.09102 | .58180 |
| Pooled plus intercept | .70394 | .85061 | .39482 | .50316 | .85587 | .21596 |
| Normalized | .71681 | .86246 | .40982 | .35862 | .87191 | .23974 |
| Agreement | .71505 | .85867 | .41234 | .36272 | .87191 | .24175 |
| Pooled cleared | .61504 | .69053 | .45593 | .71180 | 1.06382 | .47636 |
| Normalized cleared | .68353 | .81292 | .41083 | .35862 | 1.06300 | .23974 |
| Agreement cleared | .68399 | .81405 | .40987 | .35902 | 1.06300 | .24040 |

95% simultaneous paired intervals across 40 predeclared comparisons from 4,096 Gaussian cluster multiplier draws on 1,473 connected formula and family clusters. These intervals describe variation in the fixed cross-fitted scores and omit refit and research selection uncertainty. Normalized minus pooled +.01286 [+.00216,+.02357], member +.01185 [−.00107,+.02477], masked +.01500 [−.00343,+.03344]. The normalized comparison gained in all four cohorts, smallest NP500 +.00088. Its source NLL fell by .14454 [.09603,.19305]. On catalogue answers with generated competitors the MRR rose .86027 to .87230, and on generated answers with catalogue competitors .62519 to .64861. Within source and formula MRR was identical at .88973. The normalized model still lost .03656 [.01422,.05890] over all masked cases vs physical alone, despite the overall gain .14961 [.12593,.17329].

Agreement failed its mechanism prediction. Coefficients were .329–.423, yet the extra interaction changed source NLL by +.00410 [−.00505,+.01326] and MRR by −.00176 [−.00484,+.00132] vs normalized. With priors cleared, normalized source NLL remained unchanged to 5e−9 and MRR fell .03328 [.02184,.04472]. Clearing pooled priors increased source NLL by .20865 [.12234,.29496] and lowered MRR .08890 [.06848,.10933]. Archived support, historical model choices, query conditioning, possible upstream synthetic or copy exposure outside audited identities, and the fixed roster make this a development diagnostic only.

### 2026-12-11 · Capacity and mechanism controls before a second read

The one-intercept pooled comparator has less source capacity. Keep all earlier fits and exclusions fixed. Compare a two-by-two factorial. Source odds use either the same physical peak gap as normalized or the log partition difference of pooled logits. Both get the identical 16 active calibration parameters and physical features. Conditional logits are either pooled within source or normalized again within formula. Include the older SourceOdds readout as a separate reference using the same learned physical and local residuals, same physical summaries and published analog, BRICS, other-route and seed channels. Train only its 64-hidden-unit support network, eight passes, batch 32 AdamW .003, no early stopping. Expect pooled odds with the matched calibration to recover part of the .01286. Predict the remaining change is principally the source gap rather than the conditional formula mass.

Require original aggregate read agreement and issue simultaneous intervals over the earlier comparisons and the new contrasts jointly. This is an adaptive diagnostic. CPU only, same three CPUs and 6G. Replaying the immutable filters and linear fits costs ~18 CPU-s. SourceOdds needs ~14M scored slots over the fits at ~6k FLOPs per slot including backward, ~84 GFLOP and tens of GiB activation traffic. Expect 35–120 CPU-s, 2.95–3.8 GiB RSS vs measured 2.93 GiB resident floor, 145s cap. Fixture costs as above.

### 2026-12-11 · Matched controls

36978 passed six fixtures, 2.55s and .46 GB anon. 36981 repeated the pinned inputs and all eight original MRR values to 1e−7 with [the controls](../../scripts/v33/context_evidence_controls.py) enabled. 29.69 CPU-s, 2.94 GiB RSS, 1.85 GB anonymous. Earlier intervals were simultaneous across the 40 contrasts implemented before the first read. Joint assessment now includes 68 contrasts.

| Source probability | Conditional score | MRR | Member | Masked | Source NLL | Conditional NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Partition with intercept | Pooled | .70394 | .85061 | .39482 | .50316 | .85587 |
| Calibrated partition | Pooled | .71230 | .85796 | .40531 | .43488 | .85587 |
| Calibrated partition | Formula normalized | .71149 | .85489 | .40925 | .43488 | .87191 |
| Calibrated peak | Pooled | .71914 | .86487 | .41200 | .35862 | .85587 |
| Calibrated peak | Formula normalized | .71681 | .86246 | .40982 | .35862 | .87191 |
| Existing SourceOdds | Learned support and pooled | .72161 | .87378 | .40089 | .34358 | .71969 |

Normalized minus intercept +.01286 [+.00157,+.02416]. Calibrating pooled partitions recovered +.00836 [−.00065,+.01737]. Holding pooled conditionals fixed, replacing that partition by the physical peak gap reduced source NLL .07626 [.04590,.10662] and changed MRR +.00684 [−.00005,+.01373]. Subsequently preserving formula mass cost .00234 [−.00279,+.00746]. Normalized vs the fully trained legacy odds layer −.00480 [−.01368,+.00407], member −.01132 [−.02233,−.00031], masked +.00893 [−.00637,+.02424]. The estimated global gain over a single intercept is insufficient to prefer this head over existing SourceOdds.

### 2026-12-11 · Source concentration check before measuring

Existing SourceOdds assigned mean .60314 to generated candidates on 358 masked mixed hits vs .58687 normalized. Its within-generated MRR was .77406 vs .76892. Yet on the 567 masked questions a generated key led only .56966 vs .63316. These marginal comparisons use different denominators. On the same masked hits measure which source places the top key, the probability of that source's own conditional leader and the effect of exchanging source probabilities at fixed within-source choices. Test one calibration intervention per fitted head. On supported training owners fit a separate positive temperature for each source by conditional log loss, with the same ridge centered at unit inverse temperature. Reapply the original source probability exactly. These inputs come from the already fitted training heads so optimism is possible, with the other cohort still strictly excluded. Predict the generated conditional leader of existing SourceOdds is less concentrated than the normalized head. Temperature calibration may restore some masked MRR at the cost of members. No endpoint selection or further tuning.

CPU only. Repeat the common matched fits with additional constants and verify their original aggregate read. Minimum ~30 CPU-s and 2.94 GiB prior RSS. Expect 32–58 CPU-s and 3–3.7 GiB RSS, three CPUs, 6G and 88s for archive read variance. Fixture costs as before.

### 2026-12-11 · Final held-cohort read

37030 passed seven tests, .47 GB anonymous and 2.79s. 37033 reproduced all twelve previous MRRs to 1e−7. 34.05 CPU-s, 2.93 GiB RSS and 1.62 GB anonymous. Run from the repository root with `scripts/host/cpujob --mem 6G --threads 3 --name context-evidence-sharpness --time-limit 88s -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=3 .venv/bin/python -m scripts.v33.context_evidence --sharpness`. Omit the last argument for the first comparison or replace it with `--controls` for the second. The final joint 95% bounds now span 88 contrasts. Peak versus partition with equal calibration capacity and conditional scores changed MRR +.00684 [−.00025,+.01393], source NLL −.07626 [−.10748,−.04504]. Overall normalized versus SourceOdds −.00480 [−.01393,+.00433].

On **the same 358 masked questions** with a retained truth and both sources present, existing SourceOdds gave generated candidates .60314 total probability vs .58687 from normalized. A generated key led .63687 vs .70112. The predicted explanation was wrong. The strongest generated candidate actually held *more* of that source's mass (.67825 vs .59350). The strongest catalogue candidate's share rose far more (.48234 vs .25953). A key's unconditional probability is its source mass times its within-source probability. Thus the relative concentration of rivals also matters for which source wins. The means alone cannot attribute rank changes. The next two exchanges directly hold the other factor fixed.

| Source probability | Conditional ranking | All MRR | Member MRR | Masked MRR |
| --- | --- | ---: | ---: | ---: |
| SourceOdds | SourceOdds | .72161 | .87378 | .40089 |
| Normalized | SourceOdds | .72099 | .87398 | .39855 |
| SourceOdds | Normalized | .71679 | .86338 | .40783 |
| Normalized | Normalized | .71681 | .86246 | .40982 |
| SourceOdds | SourceOdds with temperatures | .72067 | .87350 | .39856 |
| Normalized | Normalized with temperatures | .71834 | .86693 | .40519 |

At SourceOdds conditional scores, exchanging source probabilities moved all MRR −.00062 [−.00697,+.00573]. At fixed normalized source mass, using SourceOdds conditional scores changed member MRR +.01151 [+.00098,+.02205] and masked MRR −.01127 [−.02488,+.00233]. These exchanges localize the observed member gap primarily to conditional scores. The fitted inverse temperatures ranged 1.05–1.16 catalogue and .90–1.05 generated for SourceOdds, 1.26–1.38 catalogue and 1.11–1.19 generated for normalized. Calibrating conditional scores changed normalized within-source NLL −.08981 [−.11968,−.05995], MRR +.00154 [−.00306,+.00613]. For SourceOdds MRR changed −.00094 [−.00273,+.00085]. Probabilities and ranking improved by different amounts. No evidence here warrants replacing existing SourceOdds or claiming a live score lift.
