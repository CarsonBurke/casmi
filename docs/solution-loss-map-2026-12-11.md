# Where CASMI loses score

**Keep v13 as the public reference at .529.** The best diagnostic here recovers some mistakes that v13 makes and creates others. It has no deployable head-to-head win. The new trained joint model failed its own checks. [Release audit](release-audit-2026-12-11.md) · [Evaluation contract](validation.md) · [Model capabilities](v13-capability-audit-2026-12-11.md) · [Explore errors and change the mix](reports/loss-atlas-2026-12-11.html)

## Where even perfect ordering fails

Among 238 masked owners, all had the right formula somewhere in search. The [combined structure offers](reports/c3-survival-2026-12-11.html) still missed 13, dropped four before ranking and put five outside the paid 25. Another 102 appear below first in the paid list. Of 32 writer-only answers, zero ranked first. [Paired canonical scoring](experiments/2026-12-11_discovery_canonical-grade.md) on the smaller 839-owner analysis shows 13 of its 31 writer-only answers first when the writer decides alone, zero in the fitted joint price. [Rival updates](experiments/2026-12-11_discovery_rival-field.md) improve 15 of the 31 while leaving every one below first.

## New comparisons on the same decisions

[The V34 and V35 update](optimum-2026-12-11.md) separates retained support .938874 from issued top-25 support .931522, and puts the two public targets under explicit assumptions. [The joint assembly comparison](experiments/2026-12-11_discovery_system-grade.md) displaced 8,404 slots, gained no answers and worsened 38. [Checking the complete generated ranking](experiments/2026-12-11_discovery_system-reach.md) on the 61 misses found zero answers among all 4,225 scored offers. Search must change before this branch can recover those missing keys.

[Physical correction](experiments/2026-12-11_v34_slate-response.md) improved the raw unrestricted scorer by .03565 yet cost .01446 against Direct under strict pooling. [Component attribution](experiments/2026-12-11_v35_pooled-terms.md) found that 15 of 19 newly lost first places were catalogue answers displaced by generated alternatives. The [new attention model](experiments/2026-12-11_v35_choices.md) found little beyond a linear complete-choice reader. [Randomized candidate withholding](experiments/2026-12-11_v35_nested.md) establishes a useful controlled routing result at fixed scan and candidate budget, conditional on being able to generate the withheld key.

## Three comparisons answer different questions

- **Public results.** The [recorded v13 submission](experiments/2026-12-11_board_transfer-table.md) is 59392985. Nothing in these development comparisons measures a new public score.
- **Search and ranking.** The [ledger](experiments/2026-12-11_board_loss-atlas.md) fixes 845 identities. Each missing answer gets zero. Weight the mean reciprocal rank at 25 of 607 catalogue members by .85 and that of 238 catalogue-withheld answers by .15. The original v13 archive scores .80481. Reapplying a measured precursor window gives .78051. Both retain historical proposals and features computed with knowledge of mass. Worse, the [v13 deployment refit](experiments/2026-12-11_discovery_historical-exposure.md) used 824 positives and 21 labelled nulls from these 845 owners. All 581 families contributed. This limits offline interpretation without implicating the public score.
- **Training.** [35964](experiments/2026-12-11_v33_joint-forward-pairformer-factorial.md) had a different question pool and retained-answer K128 support. Its .6978 has no defensible subtraction against any score above. All 992 reserved questions, including 215 misses, remain ungraded.

## The bottleneck depends on the population

[Direct](experiments/2026-12-11_discovery_choice.md) reranks the leading archived v32 search results with raw V5 proposals and inverse observations. Compared with v32 at .77032, Direct scored .78721, a .01689 improvement whose simultaneous interval was [−.00740, +.04119]. Against measured-window v13 the difference was +.00670 [−.01544, +.02642], against original v13 −.01760 [−.03967, +.00228]. Holding out an entire acquisition library at the **last** fit reduced Direct to .77812. This sensitivity and uncertainty make the small average lead a poor release criterion.

The table uses the same 845-owner [aggregate projection](../data/tmp/loss_atlas_20261211/report_slices.json) throughout. “Library” holds out whole libraries at the Direct fit. “Window” and “Original” are the fitted v13 variants. Differences compare Direct against Window. Loss counts are per owner. The last column counts losses where both scorers already have the answer. Family intervals use 8,192 draws conditional on the fitted systems. The first row applies the .85/.15 weights. Other rows use their own denominators and overlap.

| Group | n | v32 | Direct | Library | Window | Original | Difference [95%] | Lost | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed mix | 845 | 0.7703 | 0.7872 | 0.7781 | 0.7805 | 0.8048 | +0.0067 [-0.0154, +0.0264] | 141 | 125 |
| All members | 607 | 0.8095 | 0.8174 | 0.8101 | 0.7979 | 0.8265 | +0.0195 [-0.0037, +0.0396] | 59 | 52 |
| With references (C1) | 48 | 0.9292 | 0.9340 | 0.9323 | 0.9091 | 0.9299 | +0.0249 [-0.0147, +0.0672] | 2 | 2 |
| Other members (C2) | 559 | 0.7992 | 0.8074 | 0.7996 | 0.7884 | 0.8176 | +0.0190 [-0.0065, +0.0407] | 57 | 50 |
| C2, natural products | 381 | 0.7801 | 0.7934 | 0.7822 | 0.7643 | 0.7838 | +0.0291 [-0.0040, +0.0554] | 44 | 37 |
| C2, other | 178 | 0.8401 | 0.8373 | 0.8369 | 0.8400 | 0.8900 | -0.0027 [-0.0364, +0.0305] | 13 | 13 |
| NP example members | 99 | 0.9759 | 0.9758 | 0.9759 | 0.9798 | 0.9798 | -0.0040 [-0.0163, +0.0028] | 1 | 1 |
| Enveda-180 members | 159 | 0.9250 | 0.9228 | 0.9223 | 0.9338 | 0.9338 | -0.0110 [-0.0472, +0.0246] | 13 | 13 |
| Public members | 349 | 0.7097 | 0.7245 | 0.7119 | 0.6844 | 0.7341 | +0.0400 [+0.0040, +0.0694] | 45 | 38 |
| Members within 10 ppm | 574 | 0.8406 | 0.8494 | 0.8416 | 0.8438 | 0.8436 | +0.0056 [-0.0155, +0.0242] | 59 | 52 |
| Members above 10 ppm | 33 | 0.2674 | 0.2611 | 0.2629 | 0.0000 | 0.5297 | +0.2611 [+0.1148, +0.4077] | 0 | 0 |
| All masked (C3) | 238 | 0.5484 | 0.6161 | 0.5970 | 0.6818 | 0.6818 | -0.0657 [-0.1167, -0.0136] | 82 | 73 |
| Masked NP examples | 97 | 0.4281 | 0.5121 | 0.4919 | 0.7655 | 0.7655 | -0.2533 [-0.3317, -0.1732] | 54 | 46 |
| Masked Enveda-180 | 141 | 0.6311 | 0.6877 | 0.6693 | 0.6242 | 0.6242 | +0.0635 [+0.0039, +0.1232] | 28 | 27 |
| Masked with writer analogue | 126 | 0.5586 | 0.6362 | 0.6138 | 0.7431 | 0.7431 | -0.1069 [-0.1756, -0.0317] | 46 | 41 |
| Masked without writer analogue | 112 | 0.5369 | 0.5936 | 0.5780 | 0.6129 | 0.6129 | -0.0193 [-0.0968, +0.0579] | 36 | 32 |
| Recovered by V5 alone | 32 | 0.0000 | 0.1938 | 0.1330 | 0.3221 | 0.3221 | -0.1283 [-0.2641, -0.0003] | 18 | 18 |
| Low literature NP | 79 | 0.6797 | 0.6891 | 0.6886 | 0.6660 | 0.6908 | +0.0231 [-0.0449, +0.1056] | 15 | 9 |
| High literature NP | 349 | 0.8256 | 0.8386 | 0.8263 | 0.8086 | 0.8244 | +0.0300 [-0.0037, +0.0564] | 31 | 30 |
| Heavy, no twin | 79 | 0.8411 | 0.8354 | 0.8281 | 0.7949 | 0.8455 | +0.0406 [-0.0147, +0.0984] | 8 | 8 |
| Public protocol | 234 | 0.6801 | 0.6717 | 0.6681 | 0.6300 | 0.6978 | +0.0417 [-0.0059, +0.0864] | 31 | 26 |
| Enveda-180 protocol | 300 | 0.7869 | 0.8123 | 0.8034 | 0.7883 | 0.7883 | +0.0240 [-0.0083, +0.0566] | 41 | 40 |

### Additional acquisition and chemistry deficits

Every library, instrument, polarity, scan count and mass group below falls short of at least one fitted reference. Repeated populations are shown once. A score gap without an interval has limited family support. These are correlated diagnostics. The [interactive view](reports/loss-atlas-2026-12-11.html) also includes the remaining slices and gross gains.

| Group | n | v32 | Direct | Library | Window | Original | Difference [95%] | Lost | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| enveda-np-examples | 196 | 0.7048 | 0.7463 | 0.7363 | 0.8737 | 0.8737 | -0.1274 [-0.1716, -0.0848] | 55 | 47 |
| mona | 45 | 0.7439 | 0.7096 | 0.7061 | 0.6357 | 0.7524 | +0.0739 [-0.0084, +0.1641] | 3 | 3 |
| other | 22 | 0.7758 | 0.7489 | 0.7413 | 0.7798 | 0.7798 | -0.0309 | 3 | 2 |
| riken | 60 | 0.6058 | 0.6277 | 0.6162 | 0.5908 | 0.7027 | +0.0369 [-0.0553, +0.1257] | 9 | 6 |
| other | 39 | 0.6447 | 0.6492 | 0.6440 | 0.5796 | 0.6790 | +0.0697 [-0.0522, +0.2192] | 5 | 2 |
| qtof | 165 | 0.6507 | 0.6748 | 0.6611 | 0.6546 | 0.7222 | +0.0202 [-0.0313, +0.0615] | 25 | 23 |
| timstof | 496 | 0.7544 | 0.7862 | 0.7769 | 0.8221 | 0.8221 | -0.0358 [-0.0630, -0.0074] | 96 | 87 |
| negative | 94 | 0.8241 | 0.8287 | 0.8260 | 0.8450 | 0.8450 | -0.0164 [-0.0711, +0.0414] | 12 | 12 |
| both polarities | 207 | 0.7641 | 0.7935 | 0.7885 | 0.8141 | 0.8189 | -0.0206 [-0.0578, +0.0202] | 37 | 33 |
| positive | 544 | 0.7100 | 0.7365 | 0.7223 | 0.7328 | 0.7629 | +0.0037 [-0.0298, +0.0339] | 92 | 80 |
| scans, multiple | 620 | 0.7690 | 0.7883 | 0.7806 | 0.8068 | 0.8184 | -0.0185 [-0.0434, +0.0057] | 105 | 93 |
| scans, single | 225 | 0.6448 | 0.6847 | 0.6658 | 0.6507 | 0.6959 | +0.0340 [-0.0184, +0.0745] | 36 | 32 |
| mass <300 | 152 | 0.7260 | 0.7399 | 0.7316 | 0.7819 | 0.7956 | -0.0420 [-0.0854, +0.0067] | 25 | 23 |
| mass 300–550 | 508 | 0.7323 | 0.7562 | 0.7472 | 0.7543 | 0.7729 | +0.0019 [-0.0288, +0.0319] | 87 | 76 |
| mass ≥550 | 185 | 0.7541 | 0.7901 | 0.7732 | 0.7815 | 0.8129 | +0.0086 [-0.0393, +0.0461] | 29 | 26 |
| timstof · members | 258 | 0.9445 | 0.9431 | 0.9428 | 0.9515 | 0.9515 | -0.0083 [-0.0307, +0.0137] | 14 | 14 |
| negative · members | 77 | 0.8949 | 0.8856 | 0.8867 | 0.8922 | 0.8922 | -0.0066 [-0.0667, +0.0591] | 9 | 9 |
| negative · masked | 17 | 0.5035 | 0.5707 | 0.5511 | 0.6314 | 0.6314 | -0.0606 | 3 | 3 |
| both polarities · masked | 78 | 0.5349 | 0.5974 | 0.5924 | 0.6957 | 0.6957 | -0.0983 [-0.1859, -0.0013] | 30 | 26 |
| positive · members | 401 | 0.7631 | 0.7738 | 0.7642 | 0.7516 | 0.7924 | +0.0222 [-0.0092, +0.0501] | 43 | 36 |
| positive · masked | 143 | 0.5611 | 0.6318 | 0.6049 | 0.6802 | 0.6802 | -0.0484 [-0.1210, +0.0237] | 49 | 44 |
| scans, multiple · members | 421 | 0.8604 | 0.8620 | 0.8574 | 0.8529 | 0.8699 | +0.0092 [-0.0128, +0.0310] | 35 | 31 |
| scans, multiple · masked | 199 | 0.5757 | 0.6324 | 0.6182 | 0.7093 | 0.7093 | -0.0769 [-0.1308, -0.0210] | 70 | 62 |
| scans, single · members | 186 | 0.6942 | 0.7164 | 0.7030 | 0.6736 | 0.7282 | +0.0428 [-0.0116, +0.0842] | 24 | 21 |
| scans, single · masked | 39 | 0.4090 | 0.5333 | 0.4888 | 0.5415 | 0.5415 | -0.0082 [-0.1328, +0.1094] | 12 | 11 |
| mass <300 · members | 97 | 0.7623 | 0.7635 | 0.7561 | 0.7580 | 0.7795 | +0.0056 [-0.0374, +0.0569] | 8 | 8 |
| mass <300 · masked | 55 | 0.6618 | 0.6982 | 0.6885 | 0.8240 | 0.8240 | -0.1258 [-0.2129, -0.0417] | 17 | 15 |
| mass 300–550 · members | 335 | 0.8399 | 0.8365 | 0.8344 | 0.8161 | 0.8444 | +0.0203 [-0.0097, +0.0500] | 29 | 24 |
| mass 300–550 · masked | 173 | 0.5239 | 0.6009 | 0.5782 | 0.6346 | 0.6346 | -0.0337 [-0.0960, +0.0283] | 58 | 52 |
| mass ≥550 · members | 175 | 0.7773 | 0.8107 | 0.7935 | 0.7852 | 0.8184 | +0.0256 [-0.0190, +0.0639] | 22 | 20 |
| mass ≥550 · masked | 10 | 0.3471 | 0.4287 | 0.4185 | 0.7167 | 0.7167 | -0.2879 | 7 | 6 |

## What would have to change

Direct loses .21279 to perfect rank one. Assigning each competitor group's marginal cost averaged over all deletion orders gives an additive ledger. This accounting spends knowledge of the answer. A real intervention must decide from the acquisition which rival to demote.

| Stage or competing keys | Lost weighted RR@25 | Share of loss | Evidence and interpretation |
|---|---:|---:|---|
| Never retrieved | .02780 | 13.1% | [Retrieval](experiments/2026-12-11_discovery_upstream-loss.md) had the formula on all 45 v32 masked misses. 39 lacked a free guided slot. [V5](experiments/2026-12-11_discovery_writer-complement.md) adds 32 of the 45 keys, 28 from Enveda-180. |
| Filtered out | .00280 | 1.3% | [Precursor correction](experiments/2026-12-11_discovery_precursor-rescue.md) finds two of 14 difficult public controls at 8.81% extra database exposure. This separate count is an upper bound before ranking. |
| Beyond the shortlist | .03053 | 14.3% | [Score all 395,050 omitted rows](experiments/2026-12-11_discovery_shortlist.md) and the lift is only .000361. Even adding just the answers with hindsight gains at most .000567 under those scores. Median inherited rank and score penalty is 4.848 logits. |
| Same formula and same source | .08798 | 41.3% | Largest single debit. A position or connectivity change can preserve many of the same fragment masses. On [50 one-end repair pairs](experiments/2026-12-11_discovery_frontier-ions.md), 36 have identical one-cut formula sets and three agree through two cuts. |
| Same formula, other source | .04764 | 22.4% | The choice between an existing catalogue entry and a proposed structure is especially expensive on masked NP examples. A single global preference has little upside. |
| Other formula | .01604 | 7.5% | .01037 same source plus .00568 across sources before rounding. This is conditional on an answer having reached the reader. It excludes retrieval failures. |

**Same-formula competition accounts for .13562, or 63.7% of the total.** The search union has 816 answers and the reranker retains 792. The weighted top-one rate is .71880 and top-25 reach .93152. Direct loses to the measured-window v13 replay on 141 questions, 125 with both answers available. These losses cost .06324 gross. Its 139 wins are worth .06994. Even an oracle choosing the better system on every question leaves .14955 unresolved. The 167 additional historical views, some repeating identities, are excluded. There v32 scores .36625 vs .62111 for v13.

### Why copying v13's source preference fails

On the 97 masked NP examples, cross-source competitors at the same formula cost .31500, within-source .06249. In [v32's comparison with v13](experiments/2026-12-11_discovery_leader-channel.md) replacing just the order of shared keys recovers .31112 of a .33742 gap, .26119 from source competition and .04993 within generated candidates. This swap reads historical fitted decisions. No single global price can do that. The [best label-assisted uniform offset](experiments/2026-12-11_board_channel-limit.md) over 28,815 intervals gains only .00078 on Direct. Matching v13's NP result by that route cuts member MRR from .81740 to .51250.

The archive's [no-writes comparison](experiments/2026-12-11_discovery_edit-transfer.md) still incorporates an earlier c2 score. Reconstructing the within-formula step reproduced 384,048 ranks. Removing that signal from just two inputs costs .02523 on the reduced NP replay. Replacing upstream observations by genuinely held ones reversed a later booster comparison. In a [separate refit](experiments/2026-12-11_discovery_decision-refit.md), an apparent +.00076 final-decision gain became −.00075 when each chemical family was held out. A change that merely reproduces the old fitted choices has no independent support.

### What the trained model actually learned

1. **Physical response.** On 2,951 retained development questions Forward scored .5572. Its physical reader scored .6047, the prior-cleared total .6481 and full total .6978. These incremental differences include interactions and are conditional on shared training. The [swap control](experiments/2026-12-11_v33_joint-forward-pairformer-factorial.md) retained candidate identity and destination source. Source alone achieved .6569 after swapping and .5000 within source. [Rival balance](experiments/2026-12-11_v33_rival-balance.md) found 3,482 of 3,600 previously seen rivals belonged only to Forward pretraining. Their catalogue share was 97.86% vs 54.79% on unseen rivals. No isolated causal estimate of memorization follows from the raw bias.
2. **Reciprocal evidence.** On [35 supported pairs](experiments/2026-12-11_v33_reciprocal-score.md) with identical candidate graphs on both acquisitions, Forward got both winners right on 21 and the physical reader on 22. On 31, the physical A-minus-B contrast moved in the correct direction between spectra. In nine, the movement failed to overcome a preference for one key. Removing templates, inherited mass and isotope inputs, or both left the success count at 22. A literature-only comparator gets .71086 AUROC after swapping and zero reversals. 34 pairs had both answers in the catalogue. The experiment has little coverage of generated answers.
3. **Information reaching the model.** The [observed peak census](experiments/2026-12-11_v33_measured-first.md) found 69,952 of 266,953 packed measurements omitted from the bilateral reader. Forward saw them. Reallocating the same 128 columns restores 49,346 at the cost of leaving 389 questions without any absence capacity. A [weak-ion test](experiments/2026-12-11_v33_weak-ion-profile.md) found no weak winners among 486 slots at matched fill on eight training questions. Simply dropping the probability floor fails to address a competition for columns.
4. **Local evidence can hurt globally.** The [signed ion predictor](experiments/2026-12-11_v33_ion-direction.md) improved local accuracy by .05077 on 261 difficult pairs. When [used to overwrite decisions](experiments/2026-12-11_discovery_ion-transfer.md) it spoiled 83 correct finalists while repairing five. Even the [best retrospective linear blend](experiments/2026-12-11_discovery_ion-residual.md) gained only .000053. Test changes on the actual decision boundary.

### A separate route to missing structures

The [structurally separated panel](experiments/2026-12-11_discovery_far-panel.md) holds 739 NP-like development owners in 599 groups. Of those, 159 are absent from the tested inventories, 324 were hidden and 256 are controls. Historical writers saw many of these answers. The [new measured-bridge proposer](experiments/2026-12-11_discovery_far-proposer.md) starts with 4,492 allowed fit owners, joins two donor parts, and grades only after freezing both outputs. It found 122 of 739 in its first 25 vs 79 under intensity shuffling. Mean reciprocal rank improved .03949 [.02474, .05586]. Among naturally absent answers the counts were 58 vs 29 of 159. The full grammar contains 234 answers, including 133/175 acyclic vs 101/564 cyclic. This separates missing generation from poor ordering. All 159 naturally absent cases come from GNPS. No acquisition here is timsTOF. The paired shuffle preserves mass positions and tests only part of the contribution of spectra.

## What makes the next comparison informative

| Decision | Change and decisive control |
|---|---|
| Distinguish same-formula isomers | Compare a common atom-aligned [cleavage representation](../src/casmi/models/v33/cleavage.py) with independent per-peak coordinates and with the original reader. Preserve candidates, negative sampling and loss. Use [paired measured isomers](experiments/2026-12-11_v33_paired-exchange.md), score both directions, report formula clusters, and check unrelated families for regressions. |
| Decide whether to trust the catalogue | Train [source odds](experiments/2026-12-11_v33_source-odds.md) and the [outside event](experiments/2026-12-11_v33_outside-mass.md) on a single masked search policy including failed retrievals. Test natural and induced absences separately. Preserve both prior-cleared and normal C2 performance. A better absence forecast must earn its keep through where search is actually spent. |
| Improve generation beyond known donors | Compare connected edits and fragment assembly against actual independent proposals under the same budget. Report issued reach, valid chemical identities, cyclic support and rank change on the complete population. Check donor source and structural separation before attributing the gain to spectral evidence. |
| Make training and replay agree | Use [fresh observations](experiments/2026-12-11_v33_fresh-observations.md), [corrected catalogue counts](experiments/2026-12-11_v33_a1-context.md), [measured multi-scan inputs](experiments/2026-12-11_v33_augment-acquisitions.md) and [acquisition-local sampling](experiments/2026-12-11_discovery_isorefine-cohort.md) as explicit factors. None retroactively changes 35964. A dataset assembled with prior readers cannot serve as the control for a fresh pipeline. |
| Measure a change that survives optimization | Fit all supervised stages away from scored owners and related structures. Bind proposal, weight and observation hashes before grading. Record every contrast, use one unspent confirmation only on a fixed eligible pair, and independently reproduce raw serving on every group. [Cumulative screening](experiments/2026-12-11_board_cumulative-screen.md) removed all six nominal positives among 118 contrasts. [Family-held historical RMSE](experiments/2026-12-11_board_blind-replay.md) was .05286. The [exploratory .03431 result](experiments/2026-12-11_board_odds-transfer.md) still cannot resolve .01. |

## Compute that changes the feasible comparison

[The pinned 96-query export](experiments/2026-12-11_v33_training-slates.md) took 447.02 seconds with 4.57% sampled GPU activity. The constructor, memory access and CPU chemistry dominate that path. Isolated improvements include [5.72× Pass-1 packing](experiments/2026-12-11_v33_pass1-io.md), [4.35× database assembly](experiments/2026-12-11_v33_stage-key-reuse.md), [3.11× reference work](experiments/2026-12-11_v33_reference-reuse.md), [2.56× warm database search or 1.20× with CPU Spec2FP](experiments/2026-12-11_v33_db-select.md) and [1.49× move edits](experiments/2026-12-11_v33_regio-speed.md). Ordered outputs matched on the measured samples. These intervals overlap and their speedups cannot be multiplied.

[Live K128 calls](experiments/2026-12-11_v33_live-launches.md) fell from 171 to 135 ms on eight examples with unchanged top-one and top-25 sets but some rank movement. [Frozen physical reuse](experiments/2026-12-11_v33_frozen-reuse.md) gave 2.58× on hits and 1.73× including one fill and four hits. Only an unchanged model and complete slate can reuse those states. [Gradient retention](experiments/2026-12-11_v33_grad-retention.md) saved 4% total on five questions and failed the numerical comparison, including some baseline repeats. Keep this separate from the [two-bag matched replay](experiments/2026-12-11_v33_matched-k-grad-numerics.md) which eliminated the observed forward-value drift.
