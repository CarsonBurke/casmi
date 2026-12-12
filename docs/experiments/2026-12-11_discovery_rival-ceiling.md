---
date: 2026-12-11
line: discovery
arm: rival-ceiling
status: completed
result: "839 exposed, library-held. Label-assisted D or N gains +.025996 [.019775,.031723] weighted, +.157809 on 94 masked NP. N and F each beat D on 31 of 31 masked writer-only answers. N contributes .00304 beyond D, F and P."
topics: decision-layer-2q, writer, metric-key, eval-protocol, shortcut-leakage
code: scripts/discovery/rival_ceiling.py, scripts/discovery/rival_ceiling_read.py
scratch: data/tmp/discovery_rival_ceiling_20261211/
---

## 2026-12-11 · How much of the writer's independent ranking survives the Direct fit?

[37818](2026-12-11_discovery_canonical.md) supplied signed canonical V5 scores and [37820](2026-12-11_discovery_canonical-grade.md) found the combination with P and N−P scored .781896 versus .781177 for held-library Direct on the refit 839. The 31 masked writer-only answers had 13 firsts under native N and none under the joint fit. [Generated position exchange](2026-12-11_discovery_generated-order.md) found a structural limit when one source's positions are fixed. [Historical choice attribution](2026-12-11_discovery_choice.md) and [the loss atlas](2026-12-11_board_loss-atlas.md) distinguish routes from rival deletions. No prior independent conflict census on this triple surfaced.

### Registration before reading scores

Freeze 37818 ca167e72a6cd71b6d768377784df023a71e19a33be02e142debab4f47b22949a and 37820 65767b5454664d21f0e9242ee1b06a4b123c4ebec91d83ed0401db34f85cd739. Reconstruct only already published models with their stored coefficients over the original 34,615 canonical slots. Use the exact refit 839 cohort with the three contact families removed, 604 members/235 masked and 578 merged families. Receive whole acquisition libraries and require recorded family exclusions. Match published scores before reporting. Direct D, canonical native N, donor-free F, formula-only P and existing held-library fits J (D plus P and N−P), DN and DF. Standalone values use native whole-sequence sums. Missing answer or unsupported true sequence pays zero. No refit, new decision rule, policy search, authenticated asset modification or reserved sample.

Report the positive and negative sides of each change at the existing RR@25 metric with the archive tolerance and expected tie credit. The intact-list oracle selects one existing list per owner after seeing its answer. Compute gross wins and losses, head rescues, paid actions, first-answer opportunity beyond both D and the other standalone arm, overlap with P and recovery/harms on those same owners under J/DN/DF. Show conditional rates for observed leader disagreements, losses per actual rescue, roles and library slices alongside their whole-population contributions. The lead predicts an oracle N gain +.034 exact and +.065 on the 94 masked NP decisions. I expect >.01 of exact N headroom on members despite N's aggregate deficit, and over half its masked headroom from cases facing several rivals. An intact oracle estimates complementarity of these rankings. It cannot establish that the information is inaccessible to another estimator.

For a common supported target, split movement in its counts of better or tied rivals into four disjoint groups by same formula and same catalogue/generated route, plus unsupported rivals. Attribute the change in expected RR exactly by averaging marginal contributions across the five groups' replacement orders. Separate unsupported target losses. Repeat independently using proposal origin (search only/shared/writer only) instead of catalogue/generated. These overlapping decompositions are alternative views. Catalogue wins over aliases using the 37820 rule. Include strict pairwise reversals and ties without confusing pair counts with rank utility. Show both isolated opposition and multiway conflicts. Common supported-only comparisons check how much comes from unavailable rivals dropping out.

Separately compute literal ranks by descending score and ascending canonical key. Bound the gain of promoting an existing alternative head when correct, exchanging adjacent reversed competitors, or selecting the best single arbitrary transposition of two keys ordered oppositely under D and a writer. Require a strict supported reversal for the latter two and preserve all other positions. Partition by one or several rivals and give same-formula and cross-route restrictions. A jump from 26 to 25 pays .04, and a jump staying below 25 pays zero. No generated orders for serving. No additive claim across operator limits. Use 8,192 common merged-family multiplicity draws for main intact-list gains and costs and label-assisted local ceilings. Keep the .85/.15 mixture within each exact draw. Report pointwise conditional intervals and no claim of independent transfer.

CPU only. Synthetic test passes, two CPUs 3G 28s, floor .6 CPU-s/.2 GiB with NumPy, expected 1–5 CPU-s/.45 GiB. One frozen aggregate under cpujob, two CPUs 4G 51s, expected 4–18 CPU-s (.005 CPU-h), ~1.4 GiB RSS, minimum 2.8 CPU-s/.87 GiB for authenticated 34,615-slot input construction, rank reductions and paired draws based on [37485](2026-12-11_discovery_system-grade.md). Zero GPU. Save a single signed aggregate, no owner outcomes.

### 2026-12-11 · Before measurement, define formula equivalence precisely

A parallel audit flagged 19 empty formula strings replaced by distinct singleton IDs in the historical prior projection. Bind the original [37736 preparation](2026-12-11_discovery_density.md), SHA-256 f32c8ef004988237938c3f1ad2a04d02defe3768c66f0e81d4bd4891620fa5b4. Group by its actual 16-element formula vectors via the slot index. Treat an absent address as unknown, keep unsupported target/rival components separate, and report old ID versus signed-vector agreement over all known within-owner pairs, truth opposition and within-formula RR. On jointly scored slots all formula addresses must exist. Historical IDs enter the reproducibility and drift checks alone.

### 2026-12-11 · Before the frozen read

Job 37843 exposed a fixture demanding exact decimal equality between −.15000000000000002 and −.15. Updated that assertion to use a numeric tolerance, bound a test's local closure explicitly, and added a negative archive check. Job 37846 passed 11/11 [fixtures](../../tests/test_discovery_rival_ceiling.py), .472 CPU-s and .198 GiB process peak. These include brute enumeration of all reversed transpositions at 37 positions, a 120-order comparison for rival attribution, unknown formulas, paid-boundary moves, unsupported targets and a grade drift trap. Sampling at the wrapper can miss this short process. No production values were read.

### 2026-12-11 · 37849, the answer's origin and the top candidate's origin have very different implications

**The strongest divergence is hidden at prediction time.** Of the 235 masked owners, 31 answers survived only through the writer on this menu. Both N and F improve all 31 against D. That is +.444128 for N, +.401786 for F, accounting for .008788 and .007950 of the weighted gains below. Across the other 204 masked owners N loses .041144 net, F .061079. But when the observable N head comes from the writer alone and differs from D, it rescues 13 firsts and spoils 195 across 295 conflicts. Even on the masked subset it rescues 13 and spoils 21. Members account for the other 174 spoils. These 295 decisions contribute .008152 gross and .242012 cost to weighted RR if switching intact lists there. The hidden answer class explains why treating a writer-only nomination as evidence of a writer-only answer is dangerous.

The 31 cases are 28 Enveda and 3 NP examples. Separately, on the 88 legacy *v13* writer-only masked answers N wins on 25, loses on 19, rescues 13 firsts and spoils 16, with .12544 gross vs .12429 cost. The two definitions use different proposal systems. Shared answers show another split. Among 69 masked NP shared answers N rescues 16 firsts and spoils 8, with .18686 gross vs .08893 cost. Among 101 masked Enveda shared answers N rescues 9 and spoils 18, with .05693 gross vs .12086 cost.

**Intact rankings.** D is Direct fitted on other libraries with family exclusions. N is the native V5 canonical sequence sum, F its donor-free counterpart and P formula-only. Positive change averaged over the entire named population is the gain of selecting the better existing list after seeing the answer. The cost column is the absolute negative part averaged over that same population. Taking N unconditionally gives gain minus cost. Literal first counts use score then ascending key. RR uses the archive's expected tie treatment.

| Population | N gain [pointwise 95%] | N cost | Better / worse RR | Firsts rescued / spoiled | F gain / cost | F firsts rescued / spoiled |
|---|---:|---:|---:|---:|---:|---:|
| .85 members + .15 masked | .025996 [.019775,.031723] | .399068 | 87 / 443 | 42 / 330 | .028441 / .414475 | 42 / 348 |
| Members 604 | .006101 [.001514,.010388] | .449046 | 13 / 388 | 4 / 297 | .010326 / .464481 | 8 / 309 |
| Masked 235 | .138732 [.106527,.173170] | .115861 | 74 / 55 | 38 / 33 | .131090 / .131110 | 34 / 39 |
| Masked NP 94 | .157809 [.101917,.216209] | .132509 | 33 / 28 | 18 / 13 | .154441 / .147949 | 18 / 16 |
| Masked Enveda 141 | .126014 [.085542,.171246] | .104762 | 41 / 27 | 20 / 20 | .115523 / .119884 | 16 / 23 |
| Masked writer-only 31 | .444128 [.338937,.549847] | 0 | 31 / 0 | 13 / 0 | .401786 / 0 | 9 / 0 |

D .781177 rises to .807173 under perfect D/N selection. Equally weighting all owners gives +.043250 on .754244. Thus .034 overestimated weighted headroom while .065 underestimated the masked NP gain. My >.01 member forecast also failed. With 546 observed D/N head disagreements, conditional weighted gross and cost are .036679 and .583730. Among 131 masked disagreements these are .233083 and .202117. In the narrower case of a catalogue D head against a generated N head, the 45 masked conflicts yield 25 rescues and no spoils while the 278 member conflicts yield no rescues and 220 spoils. The split follows availability of the answer under catalogue masking. Treating this as a predictive signal would condition on the outcome.

**Is the useful ranking unique?** Perfect D/N/F selection gains .032172 [.022971,.041076] weighted. Adding N to D/F contributes .003731 [.001808,.006036], or .003038 [.001310,.005141] beyond D/F/P. F is also first on 35 of N's 42 rescues. All seven first rescues exclusive to N against these three controls are masked. By contrast N has .023763 [.017775,.029320] headroom over the best of D, J, DN and DF per owner. J is the published Direct plus P and N−P fit, DN and DF append the corresponding single likelihood to Direct. J captures .001419 of N's .025996 gross under per-owner clipping between zero and N's improvement, and harms .000587 on N's wins. DN captures .001736, DF .001845. All three combined miss 40 of N's 42 first rescues, including all 18 in NP. This establishes rank complementarity and a failure to express much of that complementarity in the published readers. It does not identify the causal donor contribution, an achievable score, or information inaccessible to every estimator. N and F share a model and much of the input.

**Which rivals?** Shapley allocation replaces counts of rivals better than and tied with truth under D by their counts under N in every order of the five disjoint groups. Each contribution below is signed, restricted to N-winning owners and normalized over the entire named population. The rows sum to gross N gains up to rounding. Formula equality uses the actual 37736 vector. Route means catalogue versus generated with catalogue precedence over alternate drawings. Unsupported rivals contributed zero on winners. Unsupported true sequences are separate losses. Restricting D to common spelling support leaves N and F gross gains unchanged.

| Population | Same formula and route | Same formula, cross route | Other formula, same route | Other formula, cross route |
|---|---:|---:|---:|---:|
| Weighted | .010954 | .013441 | .000256 | .001344 |
| Members | .003902 | .001571 | .000192 | .000437 |
| Masked | .050917 | .080706 | .000624 | .006486 |
| Masked NP | .025922 | .121234 | .002320 | .008333 |
| Masked Enveda | .067580 | .053687 | −.000507 | .005254 |
| Masked writer-only | .194478 | .202789 | −.002306 | .049167 |

The same-formula cross-route term in losses is −.200927 on members, −.022286 on masked. A second independent decomposition uses nomination origin (0 search-only, 1 shared, 2 writer-only) in place of route. Within the 31 masked writer-only outcomes, same-formula cross-origin rivals contribute +.412910, with 403 favorable and 1 unfavorable strict pair reversals. Same-formula within-origin rivals contribute −.016121. This cross-origin asymmetry is appreciably stronger than the catalogue/generated split. Both views charge the same outcome and cannot be added. Counts include all strictly reversed pairs over common supported targets, with tied transitions separate.

**Depth.** Of 74 masked gains, 52 pass at least two strictly reversed rivals for .100790 of .138732, above the predicted half. One strict reversal accounts for .03759 on 21, and a tie accounts for the remaining .00035. Of 38 masked first rescues 16 start at rank two and 22 at ranks three or worse. Of the 13 writer-only firsts 10 start at ranks three or worse. Eleven of the 31 previously unpaid answers become paid. Sole-rival arbitration misses substantial headroom.

**Different local ceilings.** Each cell below assumes access to the answer. All start from literal D with descending scores and ascending key. A head promotion moves N's top key to first if useful. An exchange promotes the truth by swapping it with one higher-ranked rival that N strictly ranks below it, ignoring ties and unscored rows. The arbitrary exchange may jump many positions and rejects every other reversal. Even a poor list can provide many opportunities for this operator. Limits overlap, cannot be summed, and give no credit for proposed new molecules.

| Population | D or N literal | N head | Adjacent exchange | One exchange | One within formula | One within formula across route | One F exchange |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weighted | .02605 | .01958 | .02333 | .07780 | .07092 | .03123 | .08000 |
| Members | .00610 | .00373 | .01688 | .04662 | .04003 | .00872 | .04897 |
| Masked | .13909 | .10943 | .05983 | .25444 | .24593 | .15878 | .25586 |
| Masked NP | .15781 | .13159 | .07671 | .30218 | .28977 | .25533 | .31814 |
| Masked Enveda | .12660 | .09467 | .04858 | .22261 | .21670 | .09442 | .22261 | 
| Masked writer-only | .44413 | .30692 | .07067 | .78511 | .74209 | .39184 | .78511 |

The weighted N exchange improves 148 owners with gain .077795 [.059840,.094252], or 136 under same formula alone at .070918 [.052889,.087863]. Adjacent exchange improves 110 for .023327 [.016866,.030219]. In particular the large exchange ceiling survives when N's whole list underperforms on members. A useful arbiter would need evidence specific to the conflict and high selectivity around strong catalogue heads. Source direction alone offers no such protection here.

**Reproduction and drift.** The [analysis](../../scripts/discovery/rival_ceiling.py) and [authenticated reader](../../scripts/discovery/rival_ceiling_read.py) reproduced the published controls in 1,393 checks with maximum absolute discrepancy 2.78e−16. The original 34,615 slots leave 34,369 on the active 839. Across 686,951 within-owner unordered pairs on those active owners, 4,493 involve an unknown formula address, including the eight unsupported answer addresses among 161 unknown slots. Among known pairs the signed assignment adds 550 within-formula pairs and removes none, with 16 additions among 31,124 known answer-rival pairs. At matched known coverage historical versus signed within-formula RR moves from .457781 to .457766 for N, one member and zero masked changes. D is .78293 either way on known addresses. The original .79344 for D includes unsupported targets and rivals and has different coverage. No earlier diagnostics or grades were changed.

[Aggregate](../../data/tmp/discovery_rival_ceiling_20261211/receipt.json) SHA-256 d8a9db062770da31e97282d6c248ac8cb89961f9dc8b14e38b219ce648d591d8, 490,082 bytes. Job 37849 ran `python -m scripts.discovery.rival_ceiling_read` once, 3.161 CPU-s (.00088 CPU-h), .830 GiB process peak, .544 GiB sampled and .59 GB wrapper peak anonymous, zero GPU. Indexing the five groups without enumerating all rival pairs and reusing the signed coefficients held cost near the floor. The common 8,192 family draws resample 578 merged families, recomputing each role's denominator in every draw. Quoted pointwise intervals condition on frozen rankings, already exposed owners and these class weights. No protected sample, policy fit, new ranking or estimate of transfer.

### 2026-12-11 · Transcription correction

A direct check of all 42 operator cells against the [aggregate](../../data/tmp/discovery_rival_ceiling_20261211/receipt.json) identified one transcription error. The final cell on the masked Enveda row, one F exchange, is **.21434** (`intervals["F/one_swap"]["masked_e180"]["delta"]`). The .22261 value belongs to one N exchange only. To clarify the paid denominator, 11 of the 31 writer-only answers were previously unpaid and all 11 became paid. The other 20 already received credit under Direct.
