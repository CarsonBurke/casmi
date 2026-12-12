---
date: 2026-12-11
line: v33
arm: response-transfer
status: completed
result: "190 strict cross-channel duels. Full V34 overrides recover 18/22, damage 38/130, mixed RR Δ−.02567 [−.04017,−.01376] on 845. Channel/gap-matched AUC vs Forward Δ+.0120 [−.0974,+.1168]."
topics: eval-protocol, shortcut-leakage, forward-model, neural-ranker, shortlist
code: scripts/v33/response_transfer.py
scratch: data/tmp/v34_transfer_20261211/
---

## 2026-12-11: response-transfer (v33)

Can the training-only V34 response model transfer to genuine [Direct decisions](2026-12-11_board_loss-atlas.md)? [Earlier local_query](2026-12-11_discovery_ion-transfer.md) harmed 83 of 198 correct and helped five of 12 wrong within-channel finalists. [Ion supervision](2026-12-11_v33_ion-direction.md) involves pairs from [the fixed 16,850 roster](2026-12-11_v33_paired-ion-teacher.md). A 50/50 assignment problem can hide poor deployment calibration. Test actual score swaps with one observed spectrum at a time, including cross-channel competition. No fitting or promotion.

### 2026-12-11 · Locked decisions before projection

Use the same signed 845 Direct owner census. Nominate pairs from unlabelled candidates and ranking only, before checking ancestry. Primary is opposing catalogue/generated leaders *of one formula*, for every formula whose leader is in the first 25. Secondary policies are the original top two per formula and channel, top catalogue versus top generated without a formula condition, and the top overall candidate versus rank 2, 3, 4 or 5 separately. Each policy has nonoverlapping slots, strict Direct ties abstain. Do not take the best result across policies. Keep every other score fixed and all owners in .85/.15 RR25. No candidate insertion or truth-conditioned sampling.

Construct all supported votes before any label-specific eligibility. Use the previous high-resolution, positive energy, registered adduct, supported domain/adduct condition and existing MolStore graphs. Orient endpoints by canonical key, never by leader, channel or correctness. Compute per-observation x, q, off and the signed local_query baseline, two graph rows per single-scan vote and the matching PackedSpectra. No alternate observations or labels in scorer files. Compare to the historical within-channel control and a deterministic sign reversal. Require zero ties unchanged, positive favors input column 0. Average peaks per scan then eligible scans per pair. Judge selected pairs with the direct swap policy and family bootstrap, report missed and correct overwrite counts and a perfect flip opportunity ceiling. Expect strict within-channel oracle .00623 before Forward exclusions and greater risk than opportunity on the cross-channel policy. Predict lower transfer than balanced ion assignments.

Separate scan copies, aliases, registered identities, skeletons and formulas against both model training and selection components of the 16,850 pairs. Exclude their intersecting query families and historical V5 family flags. Require both candidate endpoints unseen and resolved. Preserve strict formula exclusion for the primary. Report the skeleton-only sensitivity separately. For models using Forward-v10 Fold A stage 1, separately verify exact pinned base and external fitted positives and adduct-aware copies. Require unseen query and candidate identities and skeletons for this comparison, also measure formula overlap. Keep exposure flags outside model inputs. These are inherited, adaptively used development ranks. This cannot validate the original search or writer.

Budget scripts.v33.response_transfer_inputs via cpujob 4 CPUs, 6G, 91s. Floor previous support authentication ~13 CPU-s / 3.4 GiB mapped, ~1 GiB anonymous, one sparse graph pass per observed graph-scan vote. Expect 16–53 CPU-s (.015 CPU-h), 4.3 GiB RSS, 1.6 GiB anonymous. Separate Forward ancestry audit 4 CPUs 6G / 105s, floor projected roster and precursor-window joins ~6 CPU-s, ~1 GiB, estimate 15–64 CPU-s (.018 CPU-h), 4.4 GiB RSS and 1.6 GiB anonymous. Synthetic fixtures 3G / 2 CPUs / 34s, floor imports ~1 CPU-s/.25 GiB, expect ~4 CPU-s/.6 GiB. Judge-only paired replay 3G / 2 CPUs / 35s, ~1–5 CPU-s vs one bound projection minimum ~.5 CPU-s. No GPU, training, protected roster or test decisions.

### 2026-12-11 · Projection and independent Forward screen

36687 produced [3,499 unique challenges](../../data/tmp/v34_transfer_20261211/receipt.json), 9,212 observations, 355,434 eligible peaks. Raw nominations 5,570. Two stored graphs available for 4,744. Scan and tie restrictions leave 3,499. Strict chemistry eligibility leaves 221 cross-channel and 536 historical within-channel challenges. Before Forward, the skeleton sensitivity gives 492 and 1,224. 16.89 process CPU-s, 3.43 GiB RSS, .94 GB measured anonymous. The 16,850 ancestors cover 27,292 fit and 6,408 selection observations in the pinned study. The previous support count is reproduced.

36703 [Forward audit](../../data/tmp/v34_transfer_20261211/forward.json) checked the actual fixed-step be0e1c8a stage-1 checkpoint and its excluded skeleton folds. Reconstructed 121,058 retained base owners, 775,880 base scans and 1,303 external acquisitions. No W1 owner, key alias, registered identity, row or spec-ID overlap on these 845, but one query triggered the production copy predicate. 43 skeleton hits and 567 formula hits, before family closure. Among pairs, 149 touch an alias, 227 a known skeleton and 2,573 a seen formula. Events overlap. 36.94 CPU-s, 3.74 GiB RSS, .96 GB anonymous. The first pass gives 190 cross-channel and 461 historical comparisons under strict response and Forward skeleton exclusions. A further 80 and 219 survive excluding Forward formulas.

74 Forward drawings lacked both stored and registered skeletons. Before interpreting grades, close this gap with the MolStore heavy-atom certificate from cached arrays and conservatively exclude every compatible non-hydrogen element count when no certificate is available. Preserve the first pass and the published projection. No RDKit or training. Reusing the acquisition checks, estimate 10–19 CPU-s and 3.8 GiB RSS with four CPUs, 6G and 52s, floor original 7.9 CPU-s for roster and SHA verification and sparse graph reads.

36730 [closed](../../data/tmp/v34_transfer_20261211/closure.json) all 74 missing Forward skeletons with cached heavy-atom certificates. No new overlaps or unresolved certificates. 12.49 CPU-s, 3.51 GiB RSS and .87 GB anonymous. The comparison uses registered aliases plus skeletons when the drawn identity digest is missing for 959 source drawings. 36746 [legacy control](../../data/tmp/v34_transfer_20261211/controls.json) reproduced every earlier within-channel read exactly. Cross-channel local_query harmed 55 of 147 correct leaders and helped 15 of 26 wrong ones. Mixed RR Δ−.03888 [−.05575,−.02427]. 1.57 CPU-s, .73 GiB RSS. 36753 passed all 12 new and earlier tests.

### 2026-12-11 · Frozen V34 read before opening grades

Use signed.npz dbe1d2cb under [the single-scan receipt](../../data/tmp/v34_finals_20261211/receipt.json), all eight arms evaluated on matched Forward-eligible slots. Keep full as primary versus Direct and local_query. Include reversed signs and always promoting catalogue or generated leaders as negative controls. No adjustment or fitting. One projection pass and 4,096 common family draws for 65 interventions per exposure scope. Floor 1.6 CPU-s/.73 GiB on the control path. Expect 2–8 CPU-s and ~1 GiB RSS at 2 CPUs, 3G, 35s. All original denominators preserved.

36759 stopped before grading on a check that zero fragment peaks imply a zero logit. Of 99 such votes, 56 have nonzero values for both global Forward channels. [The physical read](../../scripts/v34/finalists.py) evaluates all raw peaks, independently of the fragment selector. Preserve those global votes. Continue to require exact zero for all six fragment arms. Retain the same controls, projection and budget.

### 2026-12-11 · Transfer to fixed Direct decisions

36769 [all eight models and matched controls](../../data/tmp/v34_transfer_20261211/score_dbe1d2cbaf031357a78a0a3e23875f1c910c38cb6fcd4186625c06889386130c_physics.json) cost 1.96 CPU-s and .76 GiB RSS, .40 GB anonymous. **Full V34 loses .025667** [−.040172,−.013761] mixed expected RR on the primary cross-channel decisions. Simultaneous [−.052572,−.007664] across the registered comparisons on this strict support. Compared with local_query it gains .008551 [−.004304,+.021588]. Every estimate includes untouched owners. The negative control reversing V34 signs loses .06602. Always choosing catalogue loses .00989, always generated loses .08320.

| Same-formula cross-channel | Correct overrides / 22 | Harmful overrides / 130 | AUC | Mixed Δ vs Direct |
|---|---:|---:|---:|---:|
| local_query | 13 | 47 | .65210 | −.034218 |
| Global Forward | 16 | 37 | .81538 | −.026499 |
| Observed Forward | 16 | 37 | .81189 | −.026114 |
| Full | 18 | 38 | .82867 | −.025667 |
| No intensity | 14 | 39 | .80594 | −.028911 |
| Independent | 16 | 34 | .83951 | −.023201 |
| Paths | 15 | 43 | .71503 | −.030084 |
| No edit | 16 | 37 | .80000 | −.025254 |
| Physics | 17 | 38 | .82238 | −.025118 |

Of 190 contested slot pairs, the answer is in one slot on 152, yielding 130 correct and 22 incorrect Direct leaders. Estimated benefit is capped at .009546 against .102631 exposed, even granting perfect flips. Full gains .007276 but loses .032943. Members Δ−.036821 [−.05331,−.02311], masked Δ+.037535 [+.01484,+.06277]. This reflects a concrete asymmetry. With a catalogue leader, 17 of 20 incorrect are rescued and 35 of 101 correct are lost. With a generated leader, one of two is rescued and three of 29 lost. The answer's channel and the member/masked assignment are judge-only information. Never condition an issuer on either.

On 461 within-channel comparisons, full improves five of ten wrong and harms 46 of 172 right. Δ−.033908 [−.04829,−.02236]. AUC .74070 vs Forward .65058 and local_query .51715. All five other strict policies also lose, from −.02067 on channel leaders to −.04343 against rank four. Loosening the response formula requirement to skeleton disjointness, 439 cross comparisons give AUC .81116 vs Forward .81944 and Δ−.05327. Further excluding all Forward formulas leaves 80, AUC .84439 vs .73724 and Δ−.01559. Raw directional swaps are unsuitable for promotion.

### 2026-12-11 · Conditional discrimination registration

[Earlier context evidence](2026-12-11_v33_context-weights.md) included a large apparent AUC advantage largely explained by candidate source. On the same locked predictions measure whether full V34 better separates correct from incorrect leaders when both comparisons have the same leader channel and similar Direct score gap. For each policy and support, before considering correctness, bin signed Direct gaps into four equal frequency groups separately for catalogue and generated leaders. Never split tied gaps. Compare an incumbent-correct duel to an incumbent-wrong duel in the same cell from a different merged family, with tied margins worth half. Primary read is paired AUC difference full minus Forward on strict cross-channel; within-channel and skeleton support are sensitivity checks. Report unconditioned AUC controls and further require similar Forward margins in a secondary check, using marginal quartiles in the same channel. Include effective number of wrong owners and paired intervals using 4,096 common draws of merged families, fixed bins and complete-case draws with a valid denominator. No optimization or fit. Predict conditional cross increment <.05 and wide uncertainty. This is a post-read diagnostic.

Budget 3G / two CPUs / 38s. Floor one small receipt read and pairwise count ~1.3 CPU-s/.7 GiB including imports; estimated 2–10 CPU-s (.003 CPU-h), .9 GiB RSS. Repeat focused tests within initial budget including the global-scan exemption for separately named authenticated physics inputs.

### 2026-12-11 · Conditional comparison

36787 [conditional AUC](../../data/tmp/v34_transfer_20261211/auc.json) used 1.36 CPU-s and .77 GiB RSS, .37 GB anonymous. Unmatched owner-level AUC for detecting a correct Direct leader is .7010 for the Direct gap, .8154 for Forward and .8287 for full V34 on strict cross-channel challenges. Within-channel, the analogous AUC values are .9215, .6506 and .7407. Conditioning on both the incumbent channel and the Direct gap quartile gives the following reads across distinct families. Each comparison places a correct incumbent against a wrong one, both with the answer in a nominated slot.

| Support | Comparisons | Wrong owners / families | Forward | Full | Paired Δ and 95% interval |
|---|---:|---:|---:|---:|---:|
| Strict cross | 502 | 22 / 20 | .8048 | .8167 | +.0120 [−.0974,+.1168] |
| Strict within | 137 | 10 / 9 | .6131 | .5985 | −.0146 [−.1332,+.1734] |
| Skeleton cross | 1,761 | 42 / 39 | .7740 | .7666 | −.0074 [−.0831,+.0665] |
| Skeleton within | 878 | 31 / 28 | .6173 | .4977 | −.1196 [−.2673,+.0103] |

4,096 family draws each except strict within with one empty draw. Also controlling Forward quartile leaves 78 strict cross comparisons, full .6667 versus Forward .7436, Δ−.0769 [−.3397,+.1802]. Residual Direct-gap discrimination remains .7649 after matching on the primary, so this coarse match cannot isolate a unique contribution. It shows no resolved incremental order signal over Forward. The V34 signal is more promising for distinguishing the two sources than for deciding which specific same-source leaders to replace.

36794 passed 14 focused tests. Tightened the reader to authenticate the signed final forecast against both adapter receipts and the fixed model, require its Forward exclusions, and support verification against a persistent report SHA. Recheck the sealed grades under the same 3G / two CPU / 35s cap, predicted 2–5 CPU-s / .8 GiB from 36769.

36805 reproduced the entire pinned report under these checks, 2.40 CPU-s, .75 GiB RSS, .39 GB anonymous. Verify without overwriting via cpujob with `python -m scripts.v33.response_transfer --tape data/tmp/v34_finals_20261211/signed.npz --sha256 dbe1d2cbaf031357a78a0a3e23875f1c910c38cb6fcd4186625c06889386130c --physics --verify 5136a97046ba293923c41608f7f3fa72cad19d7a38e4eb3464c9c6d8f35eb5e7`.
