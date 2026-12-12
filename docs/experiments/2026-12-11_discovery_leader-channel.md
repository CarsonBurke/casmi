---
date: 2026-12-11
line: discovery
arm: leader-channel
status: completed
topics: writer, decision-layer-2q, likelihood-q, shortcut-leakage, eval-protocol
result: "Holding out whole libraries (839 dev), pooled leader pricing vs direct gained .01030 [.0044,.0167] NP at .85/.15 but lost .00792 on PUB members, exact +.00171 [−.0035,.0074]."
scratch: data/tmp/discovery_20261211/
---

## 2026-12-11 · Native leader evidence

[36258](2026-12-11_discovery_incumbent-transfer.md) isolated historical release rank and A′ as candidate evidence for [channel probability](../ideas/leader-channel.md). Important exposure limit on the historical result. [The c2 exposure census](2026-11-22_gen_c2-dev-truth-exposure-and-the-rc-2q-read.md) identified all 1,599 W1 catalogue answers deliberately added to prior training, and [A′'s binding](../../data/eval_lists/v1/q_aprime_step15000/binding.json) records that eligibility as well. Eligibility does not prove the row was sampled. Neither model or its selected rows is admitted here. [SpecGen v2](2026-12-01_specgen_v2.md) inherits analog_v5_24k whose teacher and inventories prompted a [clean retraining](2026-11-28_writer-analog_writer-v5-v4.md). Exclude it too. [Modern direct](2026-12-11_discovery_choice.md) and [novel insertions](2026-12-11_discovery_anchored-writer.md) caution that whole-library generalization may differ from ordinary family folds.

Freeze both global and direct on the modern 34,615 retained offers. Use exact existing fold-specific coefficients on their own training and receiving owners. Purge all relatives of every held fold before fitting the new channel allocator. Draw the eight whole-library comparisons using their own family-purged global and direct weights. Protect against feeding held outcomes back into the second layer by recomputing each training owner's first layer under this same outer training fit. Keep upstream historical v32 and uniform raw V5 fixed. All 845 previously exposed development owners and external refit with three flagged V5 families removed. No sealed evaluation.

Separate keys ever retrieved as a catalogue member from all other canonical keys. Normalize each recipient's top 25 scores per channel before shifting only its generated log odds. Preserve its support, within-channel order and prior behavior on one-channel queries. Expose original search positions (full-slate midranks), V5 ranks and direct inverse ranks before final reranking. Fixed rules transfer the historical release formula to the native search leader positions or use the mean log rank advantage over available rankings. Fit unit-L2 logistic odds conditioned on both channels being present and the answer being among retained offers. The output is the corrected logit. Compare an intercept/temperature control, rank-only, full leading ranks with cross-ranker support and score margins, and a fixed .15 generated total class-weight sensitivity. No cohort labels, database priors, source library features, identities or truth scores enter the features. Keep natural class frequencies in the primary model. Score every inactive and unsupported query on its issued list including zeros. Bootstrap 8,192 family draws. Primary full relative to direct on exposure-purged whole-library exact .85 members / .15 masked. Predict a small positive delta <.005 over direct in ordinary folds and uncertainty including zero across libraries. Expect fixed historical release odds to lose exact.

Scripts/discovery/leader_channel.py implements portable inference and scripts/discovery/leader_channel_eval.py grades it. Output data/tmp/discovery_20261211/leader_channel.json. Two CPUs, cap 3 GiB, no GPU. Minimum one narrow evidence read, three first-pass rankings and 52 tiny fit groups, about 2.5 CPU-s and .65 GiB peak RSS. Expect 4–12 CPU-s (<.004 CPU-h), .8–1.3 GiB. Synthetic tests <.002 CPU-h. Register separate independent likelihood treatment before scoring those inputs.

### 2026-12-11 · Pre-reranking positions

[36301](../../data/tmp/discovery_20261211/leader_channel.json) took 4.25 CPU-s, .802 GiB peak RSS, .62 GB anon. Four tests passed in 36299. All 845 queries preserve both incumbent grades on all cells for each split, before and after external exposure exclusion. Of 607 members, 569 are reached as catalogue answers, 2 as generated and 36 miss the retained menu. Masked has 221 generated hits and 17 misses. Three menus have only one channel.

| Excluding V5 exposure families | Fold exact delta | Whole-library member delta | Whole-library masked delta | Whole-library exact delta, pointwise 95% |
|---|---:|---:|---:|---:|
| Historical release constants, direct | −.00350 | −.00915 | +.03342 | −.00277 [−.0073,.0020] |
| Geometric rank ratio, direct | −.04293 | −.05647 | +.03241 | −.04314 [−.0554,−.0326] |
| Temperature and intercept, direct | +.00108 | +.00140 | −.01682 | −.00133 [−.0041,.0017] |
| Leading ranks, direct | +.00239 | −.00449 | −.01290 | −.00576 [−.0108,−.0012] |
| Leaders and cross-scores, direct | +.00315 | −.00816 | +.01105 | −.00528 [−.0107,.0002] |
| Weighted leaders, direct | +.00322 | +.00017 | −.01308 | −.00182 [−.0064,.0027] |
| Leaders and cross-scores, global | +.00303 | −.01055 | +.01801 | −.00627 [−.0122,.0002] |

Using the entire 845, leaders and cross-scores over direct were +.00320 in folds and −.00443 holding out libraries. The masked fold gain after exclusion was +.04194. Reweighting spared members on whole libraries but lost masked RR. Transferring the historical release constants to native first-pass positions did not recover the historical effect. The experiment exercises the earlier v32, V5 and inverse ranks, not the old release ranking. Availability of a retained generated candidate and its prior ranking can encode the upstream search policy.

### 2026-12-11 · Independent sequence probabilities registered

Use a separate normalized autoregressive SMILES model fitted on the guarded reference bank. The sequence reader shares no learned weights with the proposal model. Its chemistry and retrieved analogs may be correlated with the proposer's evidence. The [signed V5 projection](2026-12-11_discovery_writer-complement.md) contains 236,182 admitted canonical donor owners after global embargo and copy exclusion. Bind every used array and opaque spectrum order. Condition a hierarchical order-three token model on 32 neighbors from carrier-aware fragment and loss retrieval, then exact modified cosine and entropy. The population transition counts use additive smoothing .5 on unigrams and eight prior observations for each successive context length. Conditional probabilities add the local counts for each three-token context, weighted by squared mean spectral similarity, to four observations of that population prior. Read the observed candidate spelling, strip stereo tokens consistently and record vocabulary abstentions. No access to dev key labels during this computation. No fit steps on query strings.

Compare prior-only, conditional, spectrum lift (log conditional minus log prior), and both prior and lift features. Use score and per-token contrasts for the two pre-reranking leaders under each method, writer leader against the search member, and best available by channel. Replace the donors by a one-position rotation in opaque query order to control for generic chemical preferences and spelling. Repeat the established ordinary and leave-library splits and refits. Primary contrast prior plus lift vs fixed leaders on whole-library direct after the same family removals. Predict an absolute change smaller than .004 on exact, with stronger gains on masked than members and a small positive difference versus the rotation. The causal claim requires beating the rotation as well as the prior. No training of the generator from historical evaluation tapes.

Use scripts/discovery/leader_channel_writer.py for label-free observations and scripts/discovery/leader_channel_language.py for the fitted read. Persist the scores, hash binding and report in data/tmp/discovery_20261211/leader_channel_writer.npz, leader_channel_writer.json and leader_channel_language.json. CPU only. Reader minimum one narrow table and posting read, about 10M training tokens, 1.5M answer tokens, 215k exact donor comparisons. Floor 3 CPU-s and .85 GiB including imports. Predict 8–35 CPU-s (<.01 CPU-h) including Numba compilation and .95–1.9 GiB RSS. Grant 3 CPUs / 4 GiB. Evaluation adds one pricing fit per contrast and split to 36301's work. Expect 5–15 CPU-s (<.005 CPU-h) and .85–1.4 GiB RSS (minimum 4 CPU-s and .8 GiB), 2 CPUs / 3 GiB. Synthetic tests <.003 CPU-h.

### 2026-12-11 · Sequence read

[36335 writer observations](../../data/tmp/discovery_20261211/leader_channel_writer.json) used 16.89 CPU-s, 1.021 GiB peak RSS and .52 GB anon. The 236,182 donors supplied 9,840,229 tokens. There were 26,939 positive spectral neighbor matches and two queries without one. Of 34,615 candidates, 34,577 were in vocabulary (24,215 search keys and 10,362 writer-only keys). Eight tests passed in 36341. [36342 comparison](../../data/tmp/discovery_20261211/leader_channel_language.json) used 4.44 CPU-s, .868 GiB peak RSS and .67 GB anon. These estimates exclude the V5 exposure families at training and grading.

| Method minus control | Fold exact | Whole-library members | Whole-library masked | Whole-library exact, pointwise 95% |
|---|---:|---:|---:|---:|
| Joint minus direct | +.00525 | −.02046 | +.01513 | −.01512 [−.02544,−.00655] |
| Joint minus leaders | +.00210 | −.01230 | +.00408 | −.00984 [−.01991,−.00161] |
| Prior minus leaders | −.00086 | −.01186 | +.00278 | −.00966 [−.0170,−.0036] |
| Conditional minus leaders | +.00019 | −.01139 | +.00718 | −.00860 [−.0163,−.0023] |
| Spectrum lift minus leaders | +.00177 | −.00510 | +.00434 | −.00369 [−.0119,.0033] |
| Joint minus prior | +.00295 | −.00044 | +.00130 | −.00018 [−.00596,.00502] |
| Joint minus rotated | +.00224 | +.00085 | +.00525 | +.00151 [−.00432,.00662] |
| Joint on global minus global | +.00555 | | +.01443 | −.01689 [−.02613,−.00908] |

The predicted small change failed. On ordinary folds joint gained .06149 masked over direct but only .00255 over rotated donors on masked. Leave-library-out, using the population spelling prior alone produced nearly the full exact loss. This model did not establish spectrum-specific benefit. It scores emitted traversals, so the source of a proposed spelling can itself affect the score. The independent likelihood is a normalized n-gram model over guarded chemistry with spectral retrieval. It has neither A′'s learned architecture nor its training exposure.

### 2026-12-11 · Domain prevalence control registered after the sequence comparison

The [domain replay](2026-12-11_board_domain-replay.md) found 250 pairwise reversals in 1,103 contrasts. A sender library with almost exclusively catalogue answers can reward recognizing the library itself. In scripts/discovery/leader_channel_matched.py estimate log odds from discordant answer pairs within each acquisition library. Eliminate any library-specific intercept by predicting which member of the pair was generated, keeping full family and whole-library purges. Use weight 2/n within each mixed training library and unit ridge centered on the original log odds. No comparisons from single-class libraries. Restore the global intercept without any held outcomes or library inputs by matching the training predictions' mean channel mass to that of the receiver. Controls include the same intercept constraint on ordinary logistic regression and pooled rather than library-matched pairs.

Use the same leader and sequence evidence from 36342. Primary comparison matched ranks and cross-scores versus unchanged direct on whole-library exact after exposure removal. Look also at rank-only, matched lift, joint, and joint using rotated donors. Predict better transfer than the earlier unstratified leaders, uncertain gain over unchanged direct. If only the intercept correction helps then the class frequency alone better explains the change. Conditional pairing will be hard to estimate if just one mixed library remains. CPU only. Minimum 4 CPU-s, .8 GiB RSS for the previous read plus evaluating the discordant scores. Predict 6–23 CPU-s (<.007 CPU-h), .9–1.5 GiB peak RSS. Use 2 CPUs, cap 3 GiB. Synthetic fixtures <.002 CPU-h. Output data/tmp/discovery_20261211/leader_channel_matched.json.

### 2026-12-11 · Matched comparisons

[36365](../../data/tmp/discovery_20261211/leader_channel_matched.json) took 8.54 CPU-s, .844 GiB peak RSS and .47 GB anon. Ten tests passed in 36362. Whole-library direct after exclusion rose from .78118 to .78258 (+.00140 [−.00319,.00644]). Members lost .00365, masked gained .03004. This beat the unstratified leaders by .00668 [.00262,.01132], but pooled discordant pairs gained .00171 over direct and recentering alone lost .00107. The within-library comparisons themselves have little demonstrated benefit over the same new pair objective and intercept policy without matching. Ordinary fold improvements were .00417 matched and .00153 pooled. Matched leaders on global lost .00182 [−.00708,.00379] across libraries. Matched spelling prior plus lift on direct lost .00994 [−.01826,−.00300]. No robust gain over the unchanged global control (.78380).

### 2026-12-11 · Masked-population contrast registered

The lead observed v13 .76548 vs v32 .42806 on the 97 NP masked owners. The [transfer table](2026-12-11_board_transfer-table.md) reported aggregate masked. Disaggregate the earlier literal rank and price interventions and this record's leader controls into 97 NP masked, 141 Enveda-180 masked and 607 members. Include the fixed c2-off/no-writes tape as a diagnostic anchor and show both original and raw-window v13. For the two modern recipients with complete proposals, include a symmetric common-support ordering test by deleting every key missing from either issuer. Shared answers alone receive a conditional diagnostic. Keep all owners including zero scores for the primary comparisons. Use the saved coefficients unchanged and verify aggregate grades, with family resampling as above. Predict a larger channel sequence effect on NP than Enveda-180, with more exclusive writer support in the latter. Prior exposure and cohort choice make this retrospective and unsuitable for promotion.

Use scripts/discovery/leader_channel_split.py. Output data/tmp/discovery_20261211/leader_channel_split.json. CPU only, 2 threads and 3 GiB cap. Floor 5 CPU-s, .8 GiB RSS including imports, reading pinned archives and computing channel ranks and existing fits' predictions. Expect 8–22 CPU-s (<.007 CPU-h), .9–1.6 GiB RSS. Synthetic tests <.002 CPU-h.

### 2026-12-11 · Historical exposure correction and subgroup results

The [exposure audit](2026-12-11_discovery_historical-exposure.md) identified 602/607 members and zero masked among the deliberately appended prior inputs. A′ sampled 415 members, zero masked. The archived issuer also uses W1-averaged fitted coefficients, including the constants copied by this record's fixed release rule. Treat that rule and every historical transplant as exposed diagnostics. Native pair and logistic fits use no such constants in their features. All results still condition on upstream fitted rankings and a heavily studied development population.

[36400](../../data/tmp/discovery_20261211/leader_channel_split.json) took 9.07 CPU-s, 1.268 GiB peak RSS and 1.07 GB anon. Three tests passed in 36398. All old aggregate grades checked, including each saved fit's ordinary and leave-library predictions before and after exposure removal. NP and Enveda designations below partition only the masked 238. All rank changes retain unshared ranks and all price changes retain within-channel scores.

| Historical comparison | 607 members | 97 NP | 141 Enveda |
|---|---:|---:|---:|
| v13 raw-window | .79792 | .76548 | .62424 |
| v13 original | .82652 | .76548 | .62424 |
| v13 no writer raw-window | .79340 | .77011 | .22849 |
| v32 | .80948 | .42806 | .63114 |
| Raw V5 | .35053 | .51504 | .70771 |
| Global | .81506 | .50650 | .67489 |
| Full rank swap over v32, raw | +.00364 | +.31112 | −.05541 |
| Channel sequence contribution | +.00134 | +.26119 | −.05246 |
| Within hypothesis contribution | −.00084 | +.04993 | −.00296 |
| Equal mass over v32 | −.01637 | +.22213 | −.03364 |
| Historical price over v32 | +.00312 | +.23755 | −.04094 |
| Full rank swap over global, raw | −.00530 | +.24595 | −.04096 |
| Channel sequence contribution | −.00086 | +.21960 | −.05219 |
| Within hypothesis contribution | −.00084 | +.02634 | +.01123 |
| Equal mass over global | −.01296 | +.13505 | −.00291 |
| Historical price over global | −.00598 | +.18871 | −.02344 |

v13 minus v32 on NP was +.33742 [.2523,.4184]. The channel sequence contribution was +.26119 [.1809,.3371] and within-hypothesis order +.04993 [.0102,.0948]. 87 answers appeared on both slates (v32 .47598 vs v13 .82219 conditional on these), eight v13-only, one v32-only and one on neither. Removing all keys absent from either left +.30551 for v13 on NP, −.05151 Enveda. Of 141 Enveda, 103 answers were shared, 21 v13-only, two v32-only and 15 on neither. On global vs v13 there were 91 NP shared answers, four v13-only, one global-only and one on neither. Global gained .10250 [.0575,.1431] NP from including the historical release advantage in the price, .00687 from F0 gap. Original-window changes exactly matched raw-window on both masked slices. Original-window full swaps on members were +.00536 for v32, −.00345 for global.

| Native direct, whole libraries out | 607 members | 97 NP, pointwise 95% | 141 Enveda |
|---|---:|---:|---:|
| Unchanged | .81009 | .49186 | .66931 |
| Rank-only delta | −.00449 | −.04960 [−.0757,−.0259] | +.00968 |
| Leaders delta | −.00720 | +.00305 [−.0234,.0339] | +.01691 |
| Joint spelling and leaders delta | −.01993 | −.01287 [−.0670,.0393] | +.03001 |
| Pooled pairs delta | −.00343 | +.07786 [.0451,.1165] | +.00983 |
| Matched pairs delta | −.00388 | +.06290 [.0271,.1048] | +.00614 |

In ordinary folds the same five NP deltas were +.03670, +.08665, +.09905, +.08481 and +.09003. With the three flagged V5 families excluded and whole libraries held out, pooled pairs gained .07887 on the remaining 94 NP while losing .00436 on 604 members, matched gained .06343 and lost .00365. The original leader classifier's apparent NP improvement did not survive library transfer. The conditional fits protected more of that gain but their member costs keep exact uncertain. Equal mass alone recovered much of v32's NP deficit, with a substantial member cost. The useful question is where to trust a concentrated catalogue distribution.

### 2026-12-11 · Calibrating to the cost of choosing the wrong channel

[Earlier listwise work](2026-11-29_c2-next_final-order.md) used hard rivals. [Loss accounting](2026-12-11_board_loss-atlas.md) distinguished wrong-route errors from those within the correct route. The current conditional classifier targets channel labels regardless of how well either channel identifies a structure. Hold the order within each channel fixed. If a true key occupies slot i within its channel and the other channel's jth key passes it, its reciprocal rank falls by R(i+j−1) − R(i+j), where R(k) equals 1/k through 25 and zero after 25. These costs telescope to the exact change. We can therefore train a smooth surrogate on each crossing using logistic loss with its own cost and each recipient's actual score gaps. Missed answers and opposite-channel keys too deep to change the grade have zero effect. Ties in training use canonical order inside a channel, expected RR on held scores.

Apply this weighted fit to the existing leader inputs with empirical frequencies, a training-only intercept adjustment retaining the mean receiver probability, and a .15 target prevalence sensitivity. Compare the existing pooled-pair objective (fixed anchors verified against 36365), including new generated-minus-member contrasts of channel concentration, margins and independent inverse fit. Concentration comprises the top conditional log probability and entropy of the first 25 scores within a channel. Margins use the top two scores. Inverse fit compares expected fingerprint agreement, precision and recall for channel leaders and for best available agreement. Split concentration and inverse observations with omission controls. Use only signed observations. Units, features and fits are identical for ordinary folds and whole-library exclusion. Use all 845 and flagged-family refits. Report NP members (99), Enveda members (159), PUB members (349), both masked groups and exact. No pool flags in the model. Primary crossing loss with both groups of new contrasts against the existing pooled-pair model on direct, libraries held out after exposure exclusion. Expect improvement on NP masked and exact uncertainty covering zero. Expect the .15 prevalence to protect members and harm masked. The coefficient fit and saved artifacts do not depend on historical v13 parameters or labels.

Run scripts/discovery/leader_channel_utility.py via cpujob 2 CPUs 3 GiB. Analytical minimum 3 CPU-s, .65 GiB RSS for signed reads, channel contrasts, at most 25 terms per training owner and 52 fit sets. Expect 6–24 CPU-s (<.007 CPU-h) and .8–1.35 GiB RSS. CPU-only synthetic tests <.002 CPU-h. Output data/tmp/discovery_20261211/leader_channel_utility.json.

### 2026-12-11 · Crossing weights and calibration

[36438](../../data/tmp/discovery_20261211/leader_channel_utility.json) took 8.32 CPU-s, .804 GiB peak RSS and .50 GB anon. 36433 passed 17 synthetic tests, including exact rank changes at the cutoff in both directions. Whole-library exclusion after removing the flagged V5 families gives these direct deltas. All use the same raw scores within each channel.

| Price training | Ordinary exact | Library exact | NP 99 members | NP 94 masked | Enveda 159 members | Enveda 141 masked | PUB 346 members |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled pairs | +.00153 | +.00171 | −.00180 | +.07887 | +.00178 | +.00760 | −.00792 |
| Crossing, leaders | +.00321 | −.00522 | −.00011 | +.02730 | −.01075 | +.02112 | −.01301 |
| Add concentration | +.00401 | −.00748 | −.00208 | +.04517 | −.01180 | +.02670 | −.01984 |
| Add inverse instead | +.00316 | −.00500 | −.00011 | +.03372 | −.01054 | +.01980 | −.01321 |
| Both | +.00477 | −.00745 | −.00035 | +.04321 | −.01211 | +.02672 | −.01990 |
| Both, training-mass adjusted | +.00340 | +.00009 | −.00798 | +.10802 | +.00749 | +.01368 | −.01681 |
| Both, .15 class weighting | +.00503 | −.00124 | −.00011 | +.00789 | −.00970 | +.02531 | −.00371 |
| Both, pooled pairs | +.00552 | −.00112 | −.00798 | +.09786 | +.00314 | +.01712 | −.01668 |

The registered both versus pooled pairs comparison lost .00916 [−.0153,−.0024] on whole-library exact despite gaining .00324 in ordinary folds. NP masked also fell .03566 vs pooled pairs, contrary to prediction. Intercept correction recovered much of the NP gain but exposed a cost on PUB members. The prevalence sensitivity protected PUB and gave up most NP masked improvement. With all 845 owners the primary difference was −.01079 [−.0170,−.0038]. An exact accounting of ranking changes does not make a smooth loss a calibrated surrogate in other libraries.

[Historical decision-layer receipts](2026-12-11_discovery_historical-exposure.md) confirm all 845 owners entered supervised fitting, with 826 positive targets somewhere in those layers. The 36400 rank attribution is an explanation of an exposed model's behavior only. No fitted v13 release or slot weights enter 36438.

### 2026-12-11 · Paired acquisition populations registered

[36438](../../data/tmp/discovery_20261211/leader_channel_utility.json) found the cost on PUB, a pool with zero masked observations by construction. Close this study by quantifying dependence on that composition. Replay the fitted prices with no further fit. Use .85 members / .15 masked within each of NP and Enveda-180 and show uncertainty for each side separately. Keep PUB members in the primary whole-population estimate and report PUB alone. Report an equal average of the two matched pools as a sensitivity only. Use all owners and refits, both split axes, common 8,192 family bootstrap draws. Report pooled pairs against direct and global and the preregistered crossing treatment and its intercept control. No thresholds selected. Expect positive pooled-pair NP delta and weaker evidence on Enveda-180. No estimate of the missing PUB population. Script scripts/discovery/leader_channel_domains.py and output data/tmp/discovery_20261211/leader_channel_domains.json. CPU only, 2 threads 3 GiB. Estimate 3–10 CPU-s (<.003 CPU-h), .75–1.1 GiB RSS, floor 2 CPU-s and .6 GiB for bound evidence, saved prediction reconstruction and family resampling. Tests <.002 CPU-h.

### 2026-12-11 · Saved coefficient binding

36449 stopped before reporting a score. The utility fit saves coefficients at the fold root while the pooled fit stores them in the weights field. Bind those schemas explicitly. Keep the same tests and compute budget.

### 2026-12-11 · Paired populations and limits

[36452](../../data/tmp/discovery_20261211/leader_channel_domains.json) used 3.38 CPU-s, .808 GiB peak RSS and .63 GB anon. 36447 passed all 18 tests. All prior cell scores matched when reconstructing from frozen weights. The table holds out whole libraries and removes three flagged V5 families before fitting and scoring. NP has 99 members and 94 masked, Enveda-180 159 members and 141 masked, PUB 346 members. NP and Enveda mix .85 members and .15 masked separately. PUB has no masked observations.

| Change | NP mix | Enveda mix | PUB members | Full .85/.15, pointwise 95% |
|---|---:|---:|---:|---:|
| Pooled over global | +.01033 | +.00319 | −.00935 | +.00058 [−.0046,.0063] |
| Pooled over direct | +.01030 | +.00266 | −.00792 | +.00171 [−.0035,.0074] |
| Direct with pooled price vs global | +.01335 | +.00004 | −.01481 | −.00091 [−.0108,.0093] |
| Crossing with both over direct | +.00619 | −.00629 | −.01990 | −.00745 [−.0153,.0010] |
| With train-mass correction over direct | +.00942 | +.00842 | −.01681 | +.00009 [−.0074,.0083] |

Pooled over direct gained .01030 [.00443,.01671] within NP (.07887 [.04574,.11801] masked, −.00180 [−.00591,0] members), .00266 [−.01018,.01454] within Enveda (.00760 [−.00715,.02556] masked, +.00178 [−.01289,.01539] members). PUB members lost .00792 [−.01409,−.00037]. Giving the two paired pools equal weight yields +.00648 [−.00058,.01306]. With all 845 the corresponding NP gain was .01015 [.0042,.0163] and full +.00272 [−.0027,.0088]. In ordinary folds after removal the corresponding NP gain was .01292 [.0063,.0203] and full +.00153 [−.0033,.0065].

These comparisons support using both a member and a masked read within the same acquisition populations. Removing PUB would hide a real regression on a measured population. The data cannot identify the price's utility for masked PUB. Preserve both the full score and the matched contrast. There is no reliable whole-population gain over global from the tested portable prices. Independent spelling, the strongest ordinary-fold indication among these leader comparisons, carried a pronounced transfer risk. A deployable price would need independently trained evidence of a failed catalogue match and a check that it preserves member quality on unfamiliar spectra. These intervals condition on frozen fitted models and do not correct the repeated use of this panel.

### 2026-12-11 · Final verification and precision

36458 reran all 18 tests after the coefficient-binding correction. All passed. Ruff passed on 14 modules and fixtures. In the ordinary folds, the spelling comparison above refers to the gain of +.00555 versus unchanged global within that receiver. Pooled pairs with concentration and inverse on direct gained +.00552 over direct and +.00660 over global on those same folds. Such small differences cannot establish an ordering. Cross-library results remain the transfer check.
