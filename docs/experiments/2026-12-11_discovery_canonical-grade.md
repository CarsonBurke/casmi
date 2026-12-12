---
date: 2026-12-11
line: discovery
arm: canonical-grade
status: completed
result: "839 held libraries. Canonical N .36929 members and .62808 masked (+.19673/+.39320 vs uniform). Joint .781896 vs Direct +.000720 [−.002031,+.003571]. Two-drawing lift changes matched fit <.000001."
topics: writer, neural-ranker, metric-key, eval-protocol, shortcut-leakage
code: scripts/discovery/canonical_grade.py
scratch: data/tmp/discovery_canonical_20261211
---

## 2026-12-11: canonical-grade (discovery)

### Before receiving the triple

[37753](2026-12-11_discovery_density-grade.md) and [37804](2026-12-11_discovery_uniform-grade.md) found a severe role dependence of Writer V5 teacher-forced scores, reduced by one common traversal. That recovered a loss on held acquisition libraries but added −.00020 [−.00338,+.00355] to Direct on the 839 refit roster. [Training](../../src/casmi/aligned/wdata.py) picks the first canonical spelling when available with probability .5 and otherwise samples among all available spellings, including that first one. The common traversal in 37804 used a different atom order. [Earlier canonical PMI work](2026-11-26_codex-writer-pmi_discriminative-margin.md) used different populations and scoring contracts. Records search found no directly matched canonical-grade study.

**Primary.** On the same 839 exposed development owners, leave one acquisition library out and purge held families from training after excluding V5 contacts and their relatives. Compare Direct plus canonical formula-only P and native conditional lift N−P against Direct, retaining the full 34,615 slots across all 845 owners. Apply the identical within-query transformations for both sums and per-token scores as 37753. Use expected RR@25, weighted .85 members and .15 masked. Bind the 36169 Direct fits, reconstruct archived scores and both published full orders. Keep ordinary cross-fitting and all 845 secondary. Bootstrap the frozen grades with 8,192 common merged-family draws and give simultaneous exact intervals across registered contrasts. No private or new question, feature selection, retraining of the writer, policy changes or recommendation to ship.

**Matched counterfactuals.** In one signed triple, require common formula and support, lengths including EOS excluding BOS, original and uniform support/length agreement with 37801 on common slots, unchanged-triplet exact 37744 reuses and identical scores for every identical spelling. Report rebatched control drift and paired effects within this triple only. Keep unsupported rows in all fits with missing indicator and neutral new evidence. Standalone misses or unsupported answers pay zero. All evidence is built before loading the outcomes. No drawing-change flag enters the reader. Compare canonical joint vs original and uniform joint, plus Direct with P, F (spectrum without donors), N or N−P individually. Report raw and per-token standalone ranking, native N vs uniform N, P and F. Include first/paid changes, NP, Enveda, writer-only, same-route and origin credit. Count changed and unchanged supported answers relative to both original and uniform. These conditional cells are descriptive.

**Two-drawing probability ratio.** On common support take the log of the equally weighted mean probabilities across canonical and uniform for N, and separately for P. Subtract the two logs at each slot. Use float64 logaddexp with the same half weight even for identical drawings. Compare this ratio to single-drawing N−P standalone and as incremental Direct evidence, holding the number of new features fixed. Include a matched raw prior-plus-lift control. These mixture comparisons use whole-sequence sums for both sides because the events can have different lengths. No assumption that these two draws integrate over every representation of a key.

**Prediction.** I expect native canonical RR to exceed uniform on both members and masked by at least .10, reduce the gap between original and uniform on masked, and still trail Direct on members by >.15. On held libraries I predict the joint fit within .005 of Direct with a paired interval spanning zero, and the pooled log ratio less effective than native N standalone. I expect the pooled ratio to change held-library exact by less than .003 either way relative to the single canonical ratio. A consistent improvement over both controls in both the standalone and incremental contrasts would support integrating over more drawings.

**Cost.** [37804](2026-12-11_discovery_uniform-grade.md) took 8.16 CPU-s and .908 GiB RSS for 260 fits. Here 21 augmented prices across 26 partitions cost an estimated 14–30 CPU-s (<.009 CPU-h), projected 1.4 GiB process RSS and .95 GiB anonymous. Floor ~10 CPU-s and .85 GiB for imports, signed inputs, projections, fits and paired draws. One cpujob after explicit GO, 4G/2 CPUs/64s. Small synthetic fixtures 2G/1 CPU/28s, floor .55 CPU-s/.24 GiB imports, expected 1–5 CPU-s/.55 GiB. Zero GPU for judging. Persist one aggregate and fitted parameters under the registered scratch only.

### 2026-12-11 · Before scoring

[Judge](../../scripts/discovery/canonical_grade.py) SHA256 `4c70a44574bccc2ef1188e9206b108f05f332c10d4314d5f7cc47de50c178908`. CPU job 37812 passed [15 synthetic checks](../../tests/test_discovery_canonical_grade.py), .634 CPU-s, .253 GiB peak process RSS. The checks include all five equality partitions of the three spellings, transitivity, non-matching replays, counting supported targets independently of changed rivals, exact reductions to prior fits, a literal probability ratio over two sequences below ordinary exp range, missing rows and a crossing family. Fit 21 matched augmentations and compare 75 prespecified contrasts per roster. P, F and N refer to the same native producer inputs as 37801. The separate 37744 repaired analog arm has no uniform or canonical counterpart in this study. No grades have been read.

### 2026-12-11 · 37820 result

**Canonical spelling restored substantial standalone evidence but scarcely moved the primary combined fit.** On 839 exposed development owners from 578 merged families, held-library joint RR@25 was .781896 against Direct .781177. The primary paired difference **+.000720 [−.002031,+.003571]** has a simultaneous 95% interval [−.004145,+.005584] across the 75 registered exact comparisons. Joint here means adding P and N−P to Direct, with both sums and per-token values. Canonical vs original joint gained +.016777 [.010095,.024022], simultaneous [.004527,.029027]. Against uniform joint it gained +.000216 [−.003712,+.003429]. The results condition on fixed models, nominations and spelling options. These reused owners cannot establish a leaderboard change.

| [Producer forecast](2026-12-11_discovery_canonical.md) on 839 | Prediction | Observed | Forecast event |
|---|---:|---:|---|
| Canonical N, members | .373 | .369286 | >.25 yes |
| Canonical N, masked | .533 | .628077 | >.40 yes |
| Canonical P, masked NP | .302 | .378398 | <.50 yes |
| Canonical joint, held library | .786 | .781896 | >.781177 yes |
| Canonical joint, held library masked | .626 | .603057 | >.60521 no |
| Canonical joint minus uniform joint | +.005 | +.000216 | >0 yes |

| Cohort | Direct | Joint original | Joint uniform | Joint canonical | Canonical minus Direct, pointwise 95% |
|---|---:|---:|---:|---:|---:|
| 839 libraries | .781177 | .765120 | .781680 | .781896 | +.000720 [−.002031,+.003571] |
| 839 ordinary | .787857 | .791817 | .791409 | .790479 | +.002621 [−.000669,+.006339] |
| 845 libraries | .778125 | .762752 | .780895 | .778635 | +.000510 [−.002365,+.003880] |
| 845 ordinary | .787209 | .789118 | .788523 | .788005 | +.000796 [−.002472,+.004687] |

**Controls and exposure.** The [signed triple](../../data/tmp/discovery_canonical_20261211/receipt.json) used the 34,452 common positions of 37801, with 3,427 all-equal rows reused, 19,365 two-spelling rows and 11,660 three-spelling rows. The judge matched all shared spellings exactly within each row, prior support, lengths, archive controls and full published Direct orders. Fresh interleaving moved original N by .293 nats RMS / 2.750 maximum and uniform N by .266 / 1.933 against 37801. Relative to 37804 the held-library original joint moved .765858→.765120 and uniform joint .780973→.781680. The .000216 paired margin is smaller than either arithmetic change. All contrasts here use the same new issue.

| 839 standalone RR | Weighted | Members 604 | Masked 235 | NP 94 | Enveda 141 | Writer-only 31 |
|---|---:|---:|---:|---:|---:|---:|
| Original N | .12446 | .02404 | .69354 | .64932 | .72301 | .62159 |
| Uniform N | .18190 | .17255 | .23488 | .23078 | .23762 | .23590 |
| Canonical P | .18648 | .18004 | .22295 | .37840 | .11931 | .08074 |
| Canonical F | .39514 | .35808 | .60519 | .51300 | .66664 | .53066 |
| Canonical N | .40810 | .36929 | .62808 | .53181 | .69226 | .57300 |
| Canonical N per token | .41113 | .37280 | .62836 | .53466 | .69084 | .55558 |
| Canonical N−P | .12830 | .11905 | .18075 | .08963 | .24150 | .25102 |
| Mean probability N | .40775 | .36951 | .62443 | .53042 | .68710 | .59314 |
| Log ratio of mean probabilities | .12654 | .11752 | .17763 | .08311 | .24064 | .24773 |

Canonical N gained +.196733 [.151269,.246093] over uniform on members, with 333 improved and 153 worsened, and +.393195 [.334253,.451272] on masked, with 162 improved and 22 worsened. It also beat canonical P by +.22163 [.19107,.25725] weighted. The difference against F without donors was +.01296 [−.00480,.03208]. Among 31 writer-only masked answers N alone scored 13 firsts, P alone zero, and the joint reader zero. Rival deletion keeping only the answer's route gave canonical N .5878 members and .6935 masked, keeping only the answer's nomination origin gave .5507 and .7275, and keeping only the answer's composition gave .4241 and .6488. These use labels for diagnosis only and retain all unsupported or absent targets at zero.

**Answer equality and rival effects.** Of 569 retained member answers, 561 were supported. Canonical changed 551 from original and 466 from uniform. Of 218 retained masked answers all were supported, **all 218 were already canonical in original**, and 182 changed from uniform. The 17 missing masked answers and 43 unavailable or unsupported member answers remain in the main grades. There are zero supported original-changed masked cases, so no effect is estimable in that subset.

| Supported answer relative to canonical | Owners | Original N | Uniform N | Canonical N |
|---|---:|---:|---:|---:|
| Member, original changed | 551 | .01995 | .18333 | .39877 |
| Member, original equal | 10 | .35245 | .32056 | .33274 |
| Masked, original equal | 218 | .74762 | .25320 | .67706 |
| Member, uniform changed | 466 | .02173 | .10473 | .38289 |
| Member, uniform equal | 95 | .04624 | .58335 | .46972 |
| Masked, uniform changed | 182 | .73561 | .14238 | .66549 |
| Masked, uniform equal | 36 | .80837 | .81343 | .73553 |

Because every supported masked target kept its exact original log probability within the triple, the drop from original N to canonical N on masked is entirely from rivals. The apparent masked gain over uniform combines changed targets and changed rivals. Which targets are already canonical is related to nomination and role. Even after standardizing every drawing, a generated decoy beat a catalogue decoy under N with average within-owner probability .7070 on members and .7604 on masked. P alone gave .3681 and .3431. Subtracting P increased the preference to .8085 and .8349. Direct subtraction does not remove the observed preference in this setting.

**Fit decomposition.** Primary held-library joint beat Direct on 17 members and hurt 15 (+.001226), with two firsts gained and two lost. On masked it improved 9 and harmed 19 (−.002149), gaining one Enveda first and losing one NP first. Masked NP scored .49376 vs .50651 (two wins, 16 harms, Δ−.01274 [−.02772,−.00239]). Enveda scored .67592 vs .67101 (seven wins, three harms). The writer-only cell went .12887→.12219.

| Additional evidence | 839 library exact | Δ against Direct, pointwise 95% | Members | Masked | Writer-only |
|---|---:|---:|---:|---:|---:|
| Canonical P | .780882 | −.000295 [−.001893,+.001487] | .81180 | .60569 | .12519 |
| Canonical F | .785343 | +.004167 [−.000952,+.008653] | .81625 | .61019 | .14372 |
| Canonical N | .785819 | +.004642 [.000861,.009015] | .81649 | .61204 | .14657 |
| Canonical N−P | .782125 | +.000948 [−.000544,+.002950] | .81306 | .60683 | .12765 |
| Canonical P and N−P | .781896 | +.000720 [−.002031,+.003571] | .81346 | .60306 | .12219 |

The prespecified N-only secondary contrast has simultaneous interval [−.002531,+.011815]. It improved 25 member ranks and harmed 16, saved six firsts and lost two. On masked it improved 17 and harmed three, bringing two new firsts. On writer-only it improved ten and harmed zero, putting one additional answer in the paid 25 but still zero firsts. This contrast warrants direct study without switching the primary arm. Although P + (N−P) equals N on raw logs, the judge subtracts each column's own best value and compresses each gap with asinh before fitting. A linear joint reader cannot in general reconstruct the N transform. In the held NP fit the P sum coefficient in joint was −.647, versus +.152 on the N sum in N-only. All eight N-only fits assigned positive per-token weights between +1.64 and +2.20. The primary comparison leaves the precise source of the difference open.

**Two-drawing control.** The integrated log ratio changed standalone exact by −.001767 [−.003899,+.000339] against canonical N−P. The matched Direct plus whole-sequence ratio read scored .781456 with either ratio, Δ−.000000068 [−.000029,+.000022]. Five improved and two worsened, zero firsts changed. Against the uniform sum ratio the effect was +.000540 [−.001763,+.002145]. With both the whole-sequence prior and ratio, pooling changed the canonical analogue by −.000063 [−.000159,+.000006]. There is no evidence here for better ranking with this pair. This calculation covers just two traversals and their observed sequence probabilities.

**Forecast and interpretation.** Both standalone recoveries exceed the judge's .10 and producer's .12 predictions. The combined effect stays under .005 with uncertainty spanning zero. That meets the producer's predeclared trigger to inspect incremental evidence on close same-formula rivals using a joint conditional objective. Strong standalone and weak incremental value can coexist when previous evidence is redundant, the selection process makes development answers easy, or the reader compresses the wrong scores. A single spelling comparison cannot separate those explanations. The pooled-ratio forecast held. No adoption or leaderboard inference.

[Aggregate and fits](../../data/tmp/discovery_canonical_20261211/grade_ca167e72a6cd71b6d768377784df023a71e19a33be02e142debab4f47b22949a.json) SHA256 `65767b5454664d21f0e9242ee1b06a4b123c4ebec91d83ed0401db34f85cd739`, 6,329,978 bytes. Job 37820 executed `python -m scripts.discovery.canonical_grade --sha ca167e72a6cd71b6d768377784df023a71e19a33be02e142debab4f47b22949a` once. 15.539 CPU-s (.00432 CPU-h), .880 GiB peak process RSS, 15.183 scoped CPU-s, .664 GiB sampled anonymous, zero GPU. Reusing Direct prices and one set of family draws per roster contained resident memory.

### 2026-12-11 · 37830 correction to the composition-only diagnostic

[Independent traversal audit](2026-12-11_discovery_traversal-audit.md) reconstructed the 37736 count vectors for the 34,452 slots common to the three spellings and matched the published canonical N within-formula means using the original prior IDs. Those IDs group literal formula strings and isolate every blank. The decoder conditions on element counts, with 19 omitted formulas repaired upstream. On 839, comparing only rivals with identical decoder composition changed member RR from .4240643171 to **.4240459212** and left masked RR at **.6488447293**. The difference was one member whose same-composition rank worsened. On all 845 the member value changed from .4223697484 to .4223514434, masked unchanged at .6429387415. The signed 37820 release remains unchanged.

The count-vector grouping added 550 unordered pairs across 15 owners, including 16 comparisons to supported answers across 12 owners. It removed none. [36962](2026-12-11_v34_slate-drawings.md) measured only filling blanks while retaining literal string comparison. Atom-count equality can additionally coalesce differing representations of a formula. This diagnostic does not change any all-candidate RR, cross-fit, traversal support, exposure cut or uncertainty interval in 37820. The original formula-restricted values for other arms use the original literal definition.

Independent checks of token equality confirm the 218/218 masked and 10/561 member counts. Using the source of the selected drawing, 218/218 masked answers and 2/2 generated member answers were unchanged, versus 8/559 catalogue member answers. Among supported nonanswers the corresponding unchanged proportions were 19,251/19,270 generated and 206/14,157 catalogue. The difference follows the source of the historical drawing closely. It cannot establish that the decoder identifies the unseen role of a query.
