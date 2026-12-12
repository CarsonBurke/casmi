---
date: 2026-12-11
line: v34
arm: slate-judge
status: completed
result: "845 development owners, Direct .787209. Strict pool Δ−.014456. V35 full vs raw +.015045 [.003136,.028297]. Stable vs uniform +.003994 [.000334,.008230], 1,256-contrast interval [−.004404,+.012392]. All-slot stable .422194."
topics: eval-protocol, metric-key, shortlist, forward-model, shortcut-leakage
code: scripts/v34/slate_judge.py
scratch: data/tmp/v34_slate_judge_20261211/
---

## 2026-12-11: slate-judge (v34)

The [loss atlas](2026-12-11_board_loss-atlas.md) put .13562 of .21279 Direct error in same-formula ordering. [Pair overrides](2026-12-11_v33_response-transfer.md) on 190 strict cross-source duels lost .02567, recovering 18 wrong incumbents at a cost of 38 correct ones. Does signed physical evidence order the full [Direct roster](2026-12-11_v34_slate-inputs.md) better? Predict unsupported slots and a loss of more than .01 exact for standalone raw physical evidence on complete observed slates. Expect both rescues and regressions, with weak separation from raw after conditional correction. No model fitting, threshold search, reserve or submission.

### 2026-12-11 · Protocol before new grades

Require externally pinned score receipts with the projection hash, original slot hash, ordered arm names, sign convention and every candidate score. Validate the support and count against the independent signed geometry. No labels, exposure or eligibility enter the score producer. Reconstruct the exact Direct geometry, original proposals, truth and baseline from the existing archives. Verify all 34,615 distinct owner and metric key positions. Use all 845 unique development owners, with the historical 607 members at .85 and 238 masked at .15. A miss scores zero. Expected RR at 25 uses the canonical tie convention. Earlier fitted upstream components and panel reuse remain, so no claim of unseen performance.

Apply each declared vector high to low, exchanging the original Direct scores among supported slots within an owner. Every unsupported key retains its slot. On equal challenger scores preserve incumbent order, breaking otherwise equal order by the canonical key. The secondary control permits movement only within one formula. Score the entire roster in both cases. Report complete owners separately and preserve the earlier acquisition condition separately. Keep the full technical support and the response and Forward ancestry screens distinct. Strict requires owner and endpoint eligibility under both lineages. Report the relaxed response skeleton and stricter Forward formula sensitivities, and separate complete clean owners from owners with any eligible endpoint. Ancestry-restricted comparisons are judge diagnostics.

Report the exact baseline, same-formula and other-formula rival costs within and across proposal channels, unreachable, filtered and pruned truths, empirical per-arm gross rescues and regressions, top-one and top-25 credit and proposal-source diagnostics. Use 8,192 common resamples of the 581 merged families across arms and cells, preserving the two group weights in each draw. Include paired intervals against Direct and the predeclared raw physical control, plus simultaneous exact intervals across the evaluated menu. Include C1/C2, NP and Enveda masked and member, library, acquisition and support cuts. Retain counts without intervals when fewer than 20 families. All intervals condition on the fixed scores and this reused roster.

Use cpujob under two CPUs. Small schema and fold checks via one CPU, 1G cap, 15s. Minimum one metadata read and runtime ~.15 CPU-s, .1 GiB, expect .2–2 CPU-s (.0006 CPU-h), .2 GiB RSS. Synthetic tests 2G cap 35s, floor imports ~1 CPU-s and .3 GiB, expect 2–7 CPU-s (.002 CPU-h), .7 GiB RSS. Control verification and grade each 3G cap 56s. Minimum one narrow projected archive read, candidate and family sums plus one shared set of resampling counts, ~1.4 CPU-s and .6 GiB. Expect 3–17 CPU-s (.005 CPU-h) and ~1.2 GiB RSS per read, zero GPU. Preserve only cited aggregate reports, no new chemical stores.

### 2026-12-11 · Incumbent verification and locked new contrasts

Job 36859 read the panel schema, .08 CPU-s and .05 GiB RSS. Two historical selector readers stopped before scoring on unrelated NaN fields in the legacy JSON (36887 and 36894). Decode only uid_to_fold in that pinned archive. Job 36896 stopped on a new check requiring every merged family to have a single historical fold. Original assignments predate that merge. [Direct fitting](2026-12-11_discovery_choice.md) purged relatives across folds. Retain the original assignments and resample merged families. Verification 36909 took 1.33 CPU-s, .689 GiB RSS and .45 GB anonymous. Rebuilt the 34,615 slots with digest 1cf1dad8 and every historical RR and error debit. Proposed answers 818 before precursor filtering, 816 after, 792 on slate. Full primary v32 .770316, writer alone .392324, Direct .787209. Use gross and net changes against both original proposal rankings as empirical diagnostics. They have distinct support.

The [projection](../../data/tmp/v34_slate_20261211/receipt.json) 7bf65f43 has acquisitions for all 34,615 keys, contrary to prediction. Of 2,053 total scans, 1,639 on 620 owners pass the older acquisition rule. Every treatment uses all scans. Show owners with any, all and no earlier eligible scans as strata only. Unknown formulas retain their slots under the same-formula intervention. A score computed from all available rival keys can still depend on exposed endpoints when reassigned on a cleaner subset. Only the separate complete-slate sensitivity excludes every exposed endpoint from such a comparison.

Before opening any new results apply both ranking policies to every published arm. Primary physical contrast [conditional minus raw](2026-12-11_v34_slate-model.md). Primary combined contrast pool minus Direct. Include shared, conditional_only, residual, by_origin and independent. Compare library_pool and clear_pool to matched direct_library and direct_clear, respectively. Compare balance to conditional and raw. Include all announced controls, direct and raw comparisons on each scope, preserving technical support, strict eligibility and same-formula sensitivity. No selecting by grade.

### 2026-12-11 · Geometry locked before score receipt

36932 confirmed [prior e1b477c9](2026-12-11_v34_slate-prior.md), start, owner, channel and formula grouping against the signed projection. Maximum absolute score difference from archived Direct zero. Cost 1.37 CPU-s and .659 GiB RSS. [Pool](2026-12-11_v34_slate-response.md) primary is the strict eligibility scope across all formulas. Both prior interventions use their own comparator as the original slot surface and as the contrast reference. Also compare two announced objective arms bt and strict_bt against raw and conditional under the same placement and ancestry rules. Grading time allowance for up to 18 scores, four scopes and both rank policies through cpujob 2 CPUs, 3G, 66s. One application and accounting per arm, common draws across arms and cells. Estimate 7–28 CPU-s (.008 CPU-h), .85–1.55 GiB RSS compared with .659 GiB for geometry and family sums plus bootstrap products. Zero GPU.

### 2026-12-11 · Physical read freeze

The registered [ancestry](../../data/tmp/v34_slate_20261211/ancestry.json) c9e8e164 resolves every endpoint, with 379 strict owners and 247 complete strict slates. The acquisition rule leaves 162 of those 247. It is a separate diagnostic. Admit the independently pinned [model](2026-12-11_v34_slate-model.md) 0f796d60, [balance](2026-12-11_v34_slate-balance.md) 9d3dd71c and [choice](2026-12-11_v34_choice-stability.md) 2867897c as the first physical menu. Evaluate conditional versus raw, balance, bt and strict_bt versus conditional, and all versus Direct, under four eligibility scopes and two slot policies. Use the centered maximum absolute standardized draw over every exact contrast as in the original [Direct study](2026-12-11_discovery_choice.md). The subsequent pool and nomination menus will incorporate all previous contrasts when extending simultaneous intervals. No change in interpretation of individual cells as unadjusted. Eligibility affects only which slots can move. Complete means every endpoint eligible for this scope. Pointwise complete-slate intervals are conditional unweighted owner means with member and masked components reported separately.

36991 stopped during collection when the pytest executable did not include the repository scripts path. 36993 via python -m pytest passed eight synthetic fixtures including comparison against the canonical paired bootstrap. Use the same test budgets for added support slices. Physical read under the prior combined grade budget.

### 2026-12-11 · Original physical projection and combined lock

36999 passed eight fixtures. 37006 [physical.json](../../data/tmp/v34_slate_judge_20261211/physical.json) 520e3521 ran in 5.46 CPU-s, .670 GiB RSS, .49 GB anonymous. The [original observation policy](2026-12-11_v34_slate-physics.md) supplies domain zero to every scan. Treat its grades as historical controls. On all 845 owners and all offered slots raw .393795, conditional .415834, shared .416086 vs Direct .787209. Conditional minus raw +.022039 [.009132,.036744], simultaneous [−.001174,.045253] over 120 exact contrasts. Balance minus conditional −.010183 [−.022192,.001487], bt −.001420 [−.006388,.003063], strict_bt −.001186 [−.006276,.003743]. No model-only replacement win.

Allowing changes only on 15,027 strict slots gives conditional −.206584 [−.260511,−.156763] against Direct on all 845, 26 gains and 247 losses. Preserving formula slots gives −.207826. On 247 fully eligible owners unweighted −.48371. Conditional −.23684 on 607 members and −.03512 on 238 masked. With all physical scores the same-formula cross-channel debit increases .047640 → .297616, same-channel .087983 → .193798. These are changes in competition, with proposal support unchanged.

Pin the registered [combined](../../data/tmp/v34_slate_20261211/combined/receipt.json) 597861ab and rerun the entire menu. Separate actual instrument, library × strict owner, and timsTOF strata including both assignment groups. Earlier domains remain fixed at zero. Predict stronger losses against Direct on members than masked for pool. Use the previous combined budget.

### 2026-12-11 · Combined result under archived observation policy

37032 [combined.json](../../data/tmp/v34_slate_judge_20261211/combined.json) d94f68c6 cost 12.93 CPU-s, .653 GiB RSS, .42 GB anonymous. Strict pool .769201 against Direct .787209, Δ−.018008 [−.029624,−.008603], simultaneous [−.037168,+.001153] over 256 contrasts. There were 27 increases and 49 decreases, seven unique rank-one rescues and 23 losses. Gross +.007451 and −.025459. The same-formula slot control gave Δ−.017758. The within-channel same-formula debit decreased .08798 → .08277, but cross-channel increased .04764 → .06899. By_origin Δ−.002732 [−.009575,+.003487], clear_pool against direct_clear +.004156 [−.005905,+.014582], library_pool against direct_library −.013822 [−.024104,−.005420]. Preserving formula mass leaves a large catalogue-versus-generated displacement risk.

Strict pool had Δ−.022615 in 607 members and +.008100 in 238 masked. The 496 timsTOF owners had unweighted mean −.006436 [−.016613,+.002254], including those with no permitted slot change. Its 156 strict owners had −.020465 [−.051038,+.007316]. On the full 247 strict complete questions across instruments, −.048757 [−.074933,−.023879]. On all slots irrespective of exposures, mixed Δ−.018310 [−.031327,−.006550], timsTOF +.003090, with a −.062215 debit on 99 NP members. The apparent divergence among these cuts depends on the exposure and acquisition distribution.

### 2026-12-11 · Before the instrument correction and extensions

Apply the identical rules to the [measured domain](2026-12-11_v34_slate-physics.md) correction and all registered [combined arms](2026-12-11_v34_slate-response.md). Pair each corrected arm with its uncorrected counterpart and the corresponding corrected model controls on the same draws. Require unchanged timsTOF scores. Expect little change in the overall conclusion given the observed same-formula loss. Include [nomination](2026-12-11_v34_nomination.md) selection minus pair, complete, independent and nominee plus the previously registered physical controls and [unary](2026-12-11_v34_slate-unary.md) minus balance when their score receipts arrive. No other changes to placement or selection. Each extension preserves simultaneous coverage of all prior declared exact contrasts.

Each full read under cpujob 2 CPUs, 3G cap 81s, zero GPU. Minimum signed axes and grouped computation for the full menu, ~4–8 CPU-s and .65 GiB. Predict 12–40 CPU-s (.012 CPU-h) and .85–1.45 GiB RSS for up to 36 arms before restricting to unique contrasts. Reuse sufficient statistics for duplicated slices and identical observed contrasts. Same small-fixture budget for coverage and control extensions.

### 2026-12-11 · Instrument replay freeze

Lock physics 22df6343, model bd417cfa, combined 9234b78e, nomination 1b261d14 under the original observation policy, unary 4abe4cee and 2a52e37c, balance 3e9191a6. Use the same family draws and every prior contrast. 37093 passed nine fixtures. [The independent control audit](2026-12-11_v34_slate-contract.md) found that removing ineligible opponents could change ordering inside partially eligible slates. Complete-slate strata protect against this dependency at the reranking stage.

### 2026-12-11 · Instrument replay results

37110 [domains.json](../../data/tmp/v34_slate_judge_20261211/domains.json) a9fda4e9 took 20.79 CPU-s, .711 GiB RSS and .50 GB anonymous, zero GPU. All 256 earlier pointwise exact intervals and all paired timsTOF scores reproduced exactly. Correcting the earlier input policy for 738 scans gave strict pool .772753 vs Direct .787209, Δ−.014456 [−.025268,−.005589], simultaneous [−.034542,+.005631] over 776 exact contrasts. Versus original pool +.003552 [.000860,.007341]. The change also includes any numerical differences due to [batch packing](2026-12-11_v34_slate-physics.md). Same-formula Δ−.014468 [−.025190,−.005689]. Among 247 fully eligible owners, unweighted Δ−.042170 [−.067215,−.018552], same-formula −.040467 [−.065919,−.016502]. For 132 partially eligible owners, the independent [context audit](2026-12-11_v34_slate-contract.md) found one retained winner change and 534 of 91,232 retained pair orders changed on removing exposed rivals from pooling. Our strict comparison restricts actions, with full rival context in the scores.

Strict pool gained .007655 on 29 owners and lost .022111 on 43, with seven unique rank-one rescues and 19 losses. Same-formula costs within a proposal channel .087983 → .083196 and across channels .047640 → .066140. Against v32 alone gross +.034463 and −.032026, against writer alone +.402853 and −.022424. By_origin vs Direct −.002020 [−.008745,+.004092], residual +.000986 [−.000114,+.002317]. Against their own baselines clear_pool +.006250 [−.003579,+.016285] and library_pool −.013814 [−.024125,−.005390].

Strict pool vs Direct on 607 members −.018436 [−.031255,−.008025], 238 masked +.008100 [−.001442,+.018684]. On 496 timsTOF −.006436 [−.016613,+.002254], 156 strict timsTOF −.020465 [−.051038,+.007316]. On 99 NP members −.051720 [−.099836,−.013710], 97 masked NP +.013079 [−.008836,+.037150], 141 masked Enveda-180 +.004674 [0,+.012092]. Allowing all 34,615 slots irrespective of ancestry gives .771526 mixed, Δ−.015682 [−.027402,−.004657]. Member −.024486 [−.038365,−.012103], masked +.034202 [.012660,.057488]. These are different owner distributions.

All-slot physical raw .385115, conditional .420765, Δ+.035650 [.020249,.050018], simultaneous [.005327,.065973]. Strict Δ+.020924 [.011057,.033090]. All-slot balance .403170 vs conditional −.017594 [−.028911,−.005021], unary .397783 vs balance −.005387 [−.014660,+.004330]. Under original domains unary .396793 vs balance −.008858 [−.017294,−.000346]. Original nomination selection .415446 vs complete −.000941 [−.004793,+.002188] and vs pair +.050782 [.035596,.065101]. Strict selection vs complete +.000030 [−.002926,+.002525] and vs pair +.024331 [.013698,.037367].

### 2026-12-11 · Locked neural extension

Use the [V35 choices protocol](2026-12-11_v35_choices.md) and the signed [all-scan issue](2026-12-11_v35_slates.md), four physical neural arms unary, pooled, full, context from one fixed fit. Same 845 owners, ordering, formula control, ancestry and family draws. Primary strict full minus measured-domain raw, expect −.02 to +.04. Include the fixed conditional model, neural unary, Direct and the [domain-corrected complete head](2026-12-11_v34_nomination.md) 168011a3 as controls. Pair the updated nomination arms with their originals and repeat the declared selection contrasts. Expect full behind Direct. Include the earlier exact contrasts in the simultaneous family. These are descriptive transfer measurements on reused owners and will not select a checkpoint.

Complete grade via cpujob two CPUs, 3G, 81s. Floor ~6–9 CPU-s and .65 GiB for one signed axis read, placement, grouping and common family draws. Estimate 17–41 CPU-s (.012 CPU-h) and .75–1.3 GiB RSS given 37110. Synthetic fixture budget 2G and 35s under two CPUs, ~1 CPU-s and .3 GiB imports, expect 2–7 CPU-s (.002 CPU-h) and .7 GiB RSS. Zero GPU.

### 2026-12-11 · Before neural issuance

The independent [rival context bound](../../data/tmp/v34_slate_contract_20261211/bounds.json) 32385f22 in 37166 limits how much the preceding V34 result can move when excluded opponents are removed from the conditional projection and normalization. The largest possible effect is .003464 mixed RR for corrected pool or .001823 within formula. The measured deficit exceeds these bounds. They apply to these two changes with fixed Direct proposals, weights and scores. A network trained on the full population can depend on its context differently.

Require the [fit grid](2026-12-11_v35_provenance.md) 01677907, 27,292 acquisitions, 139,808 candidate occurrences and 6,403,104 measured rows, ten epochs and an authenticated weight file. Preserve the same judge and use the fit role exclusively. 37210 passed ten fixtures (.46 test seconds, one second in scope, .01 GB sampled anonymous). The tests are shorter than the memory sampling interval. Reduced temporary bootstrap copies by allowing quantile computation in place for the slices that need no simultaneous interval. Recheck earlier pointwise CIs and estimates. Repeat the same fixtures under their original budget after registering the issued score digest.

### 2026-12-11 · Neural issue lock

37229 passed eleven fixtures including full grading with two classes and missed families. Add the existing gross gain and harm accounting to each exact contrast, verifying the expected net against the paired mixed estimate. Accept [37244](../../data/tmp/v35_slate_20261211/receipt.json) b4e813c1 from a30278f8, weights cd980dbf, and require all four measured-domain vectors together with corrected nomination 168011a3 and all earlier controls. Apply the registered budget.

### 2026-12-11 · Neural transfer result

37248 passed eleven fixtures. 37249 [v35.json](../../data/tmp/v34_slate_judge_20261211/v35.json) c0e925d6 took 19.05 CPU-s, .810 GiB peak RSS, .58 GiB sampled anonymous and zero GPU. All 776 previous estimates, pointwise CIs in every slice and paired standard errors reproduced exactly. Critical value 4.122 over 1,080 exact contrasts. Every comparison below conditions on the same 845 reused development owners unless a slice is specified.

| Arm | Strict decisions | Same formula strict | All slots |
| --- | ---: | ---: | ---: |
| Raw Forward | .565309 | .564515 | .385115 |
| V34 conditional | .586233 | .585765 | .420765 |
| Corrected complete | .584646 | .584552 | .415744 |
| Corrected selection | .582145 | .582420 | .411873 |
| V35 unary | .576407 | .575478 | .410234 |
| V35 pooled | .579524 | .579544 | .408394 |
| V35 full | .580353 | .579532 | .409979 |
| V35 context | .579102 | .577505 | .406803 |
| Direct | .787209 | .787209 | .787209 |

Primary strict full minus raw +.015045 [.003136,.028297], simultaneous [−.011303,+.041392]. RR increased on 137, decreased on 99, with gross +.036955 and −.021911. Rank-one rescues 33 vs 18 lost. Same-formula +.015017 [.002471,.028846]. Unweighted gain on 247 entirely eligible owners +.030911 [.001911,.060503] and on 132 partially eligible +.040548 [−.003048,+.085162]. Gains on members +.014674 [.000993,.030035], masked +.017142 [−.001329,+.037204], 496 timsTOF +.010922 [−.000585,+.023032] and 156 strict timsTOF +.034727 [−.001836,+.072798].

Strict full minus neural unary +.003946 [−.000519,+.009134], corrected complete −.004293 [−.010713,+.001845], conditional −.005880 [−.014956,+.002598], Direct −.206856 [−.261457,−.156422]. All slots full minus raw +.024865 [.008045,.041254], unary −.000255 [−.006047,+.006288], corrected complete −.005764 [−.014330,+.003041]. The all-slot same-formula cross-channel cost fell from .316940 raw to .297804 full, still much larger than .047640 Direct. Within-channel cost fell from .206841 to .196227 vs .087983 Direct. Learned evidence changed rankings relative to raw. These comparisons do not separate the contribution of rival attention from learning a unary correction. The measured channel dependence could reflect upstream proposals, fit data or missing predictor inputs.

Corrected selection minus corrected pair +.040822 [.027006,.055013], simultaneous [.011295,.070348] all slots, +.021212 [.010775,.033580] strict. Versus corrected complete −.003871 [−.008133,−.000584], simultaneous [−.011922,+.004180] all slots, −.002501 [−.005435,−.000351] strict. The all-slot gain against pair also appears with the simpler complete head.

### 2026-12-11 · Hard-choice transfer registration

The record search found [V34 nomination](2026-12-11_v34_nomination.md) and [its held comparison](2026-12-11_v34_nomination-hold.md), plus [V35 held](2026-12-11_v35_hold.md). No earlier hard-nominees record. Test five registered linear heads fit on the same uniform grid 01677907 using measured-domain observations. Primary strict hard_stable minus hard_uniform. Expect modest movement within ±.01 given the saturated held comparisons. Repeat on all slots and with formula preserved. Compare gap, placebo and censored against uniform, stable against placebo, uniform against corrected complete and neural full. Include the prior Direct, raw and conditional controls and all cumulative prespecified contrasts. No cross-arm selection or change to the population.

Use cpujob 2 CPUs, 3G, 81s and zero GPU. Minimum one signed verification, placement and batched block products ~7–10 CPU-s, .65 GiB RSS. Expect 18–43 CPU-s (.012 CPU-h), .8–1.4 GiB peak based on 37249. Same test cap 2G, 2 CPUs, 35s. Imports ~1 CPU-s, .3 GiB. Estimate 1–6 CPU-s (.0017 CPU-h), .7 GiB peak.

### 2026-12-11 · Hard-choice issue lock

37288 passed twelve fixtures. Pin the [five-arm issue](../../data/tmp/v35_hard_nominees_20261211/slate/receipt.json) 1c34d14b, fit 4f2d8856. The [registered treatment](2026-12-11_v35_hard-nominees.md) uses the full choice feature family and uniform projection. Its uniform arm refits the older nomination loss, with a new physical grid and a change to the measured weight reductions. The older corrected complete control therefore tests agreement across those fit procedures. Repeat the fixture tests after registering the immutable menu.

### 2026-12-11 · Hard-choice result

37338 passed all twelve fixtures. 37341 [hard.json](../../data/tmp/v34_slate_judge_20261211/hard.json) 735d5a45 used 24.45 CPU-s, .915 GiB peak RSS, .697 GiB sampled anonymous and zero GPU. Every earlier pointwise contrast, interval and paired standard error reproduced exactly. For 1,256 exact comparisons the centered maximum critical value is 4.170. The signed aggregate reports occupy 65,506,337 bytes across the five menus.

Strict stable .588827 vs uniform .584833, primary Δ+.003994 [.000334,.008230], simultaneous [−.004404,+.012392]. There were 64 gains totaling .007583, 46 losses totaling .003589 and seven rank-one rescues against one loss. Same-formula +.004721 [.000813,.009259]. On 247 fully eligible owners +.009882 [.000353,.020652], 132 partial +.008750 [−.006463,+.024836]. Members +.003696 [−.000331,+.008455], masked +.005683 [−.002281,+.014899]. Strict timsTOF 156 owners +.021780 [.005178,.039733]. Masked NP 97 owners +.013943 [.001417,.032482], masked Enveda-180 141 owners 0 [−.010490,+.010580]. All subgroup intervals are pointwise.

Against strict uniform, gap +.003310 [−.001047,+.008187], placebo −.003644 [−.011546,+.004249], censored +.002761 [−.001752,+.007688]. Stable vs placebo +.007638 [−.000849,+.016511]. Against strict Direct, stable −.198382 [−.250966,−.150334]. Most positive movement relative to uniform came from a same-formula cross-channel cost change of .188669 → .185151, with within-channel cost .134525 → .133275. Other-formula costs increased in aggregate. These are loss allocations over competing groups of keys.

Across all slots, uniform .415943, gap .420394, stable .422194, placebo .405625 and censored .418670. Stable vs uniform +.006251 [−.001035,+.012879], placebo +.016569 [.004076,.027542], conditional +.001430 [−.008613,+.010900], raw +.037080 [.020501,.052884], simultaneous vs raw [.002797,.071362]. The refitted uniform model changed only three owner outcomes vs the earlier complete head, Δ+.000200 [0,+.000673]. Uniform vs full neural +.005964 [−.002735,+.014591]. These data leave a modest benefit from ambiguity weighting plausible. They provide little separation from the existing conditional arm, and the standalone physical score leaves substantial cross-source ordering losses. No authorization for promotion.

All neural estimates refer to the pinned b4e813c1 scores. The [independent replay](2026-12-11_v35_lineage.md) 37303 observed CPU versus CUDA differences in exact weak order on five owners for each arm, with changed adjacent gaps no larger than 7.38e−8. The signed issue remains fixed. Agreement across devices is a separate check.

### 2026-12-11 · Numerical sensitivity

[37413](2026-12-11_v35_lineage.md) covered all seven owners with any neural score margin at most 2e−6. Given the full ordinary CPU replay maximum absolute score error below 1e−6 and five changed owners per arm, conservative mixed RR25 movement is below .000514 strict and .001728 strict same-formula, below .003288 on all slots and .004529 all slots same-formula. The primary strict full minus fixed raw point estimate remains positive throughout that envelope. This calculation does not establish stability of the confidence limits. Ordinary CPU changed no winner or top-25 set for the full model. Reproducing the observed CUDA arithmetic restored the unary, pooled and full orders on these seven owners. Corrected replay elsewhere remains untested. The context model retained tiny tie differences with no strict impact. The separate linear hard-choice comparison uses CPU arithmetic and no neural control in its primary contrast.
