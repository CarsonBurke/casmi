---
date: 2026-12-12
line: discovery
arm: observed-event
status: completed
result: "39138/39. Product-policy environment .696445 vs .676445 paired on 1,438 (+.02000 simultaneous [.00748,.03252]), history 85/15 .462836 vs .449293 (+.01354 [−.00463,.03171])."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct
code: scripts/discovery/observed_event*.py, tests/test_discovery_observed_event*.py
scratch: data/tmp/discovery_observed_event_20261212/ion_hazard_issue/
---

## 2026-12-12 · Raw ion opportunity likelihood under three independent selection policies

Records search for ion-hazard, observed-cleavage-products and observed-context identified the [fitted hypothesis](2026-12-12_discovery_ion-hazard.md), [original](2026-12-12_discovery_observed-cleavage.md) and [expanded](2026-12-12_discovery_observed-cleavage-early.md) raw controls and [39066/68](2026-12-12_discovery_observed-context.md). The latter found learned rooted chemistry improved prospective .50699 → .52416 on transfer but lost .61536 → .61152 with joint priors. Among newly admitted truths, adding root context to physical events worsened the NLL as well as RR. Opportunity normalization attempts to correct dependence of the reaction-rate penalty on the number of observable ions. Smooth chemistry discounts unseen neighborhoods without a unique weight for each rooted hash.

Compare count-conditioned, learned reliability, two-hop environment and original exposure with environment to the paired physical controls. Also erase chemistry from the environment reader at inference. Use the unchanged signed ion_hazard_issue.corrections on every virtual slice. Compare original transfer, original joint, early joint and [product-weighted early joint](../../data/tmp/discovery_observed_physical_early_20261212/products/) with fixed common physical increments and matched paired controls at every offset. The 39054 controls are .676445/.449293 on all 1,438 prospective and historical 85/15. Keep all empty and censored outcomes, including the 238 globally masked cases. Reuse exactly the 38997 and 39041 additions plus their numerical controls, without constructing a second full graph projection. Replaying the same menu under both offsets should give the same correction. Measure every rebatching discrepancy on shared controls. Preserve original shared values exactly. Read only development outcomes and only after signing all physical increments.

Primary product-policy environment vs product paired. Predict count .677/.450, reliability .680/.454, environment .685/.459, original .681/.455 and erased .672/.447. Also predict original transfer .520, original joint .621 and early joint .671 prospective for environment. Expect underrepresented novel structures to benefit more often than strongly favored known structures. Compare all arms vs paired at each offset, each nonbaseline primary against other hazard interventions and matched policy shifts early vs joint and products vs early, with simultaneous family intervals over all these contrasts. Signals on source, restricted formula and exposure strata are descriptive. No board estimates or exposure-dependent gating.

CPU fixtures via cpujob 2 CPUs 3 GiB 33s, expected 5–10 CPU-s and 1.4 GiB RSS vs 3s imports and .6 GiB anonymous minimum. Actual path profile and incremental evidence issue in a single GPU job via mlq + gpuscope, priority 2, 2 CPUs, 4 GiB host 5 GiB VRAM 34s cap. Estimate 10–19 GPU-s and 10–19 CPU-s (.0053 CPU-h), vs 39029 9.38 CPU-s, 1.67 GiB anonymous, 2.60 RSS and 1.57 device reserved. Minimum ~4s imports, 1s signed reads, .5s device. Expect 2.1 GiB anonymous, 3.3 GiB RSS and 2 GiB device including the additional product projection. First real evidence pass doubles as its own profile. Grade CPU 2 CPUs each 5 GiB 49s, ~14–24 CPU-s (.0067 CPU-h), 3.4 GiB RSS and 1.5 GiB anonymous vs 39066 ~13.6 CPU-s, ~6s signed opening and verified outcomes.

### 2026-12-12 · Raw normalization and smooth chemistry

39115 three fixtures, 39129 four passing. 39117 sealed [all increments](../../data/tmp/discovery_observed_event_20261212/ion_hazard_issue/issue/receipt.json) a10406d0 on fit ce88b2c3. Duplicate public-offset corrections agreed on every value. 4,514 shared controls across two menu transitions, largest environment discrepancy 2.38e−6 and all-arm peak .000399 on reliability under rebatching. Reused the original shared positions in every contrast. 7.98 process CPU-s, 2.54 GiB RSS, 1.64 anonymous and .707 device reserved. Historical profile including startup 1.99s, whole prospective original .237s and each sparse extension .12–.15s. [39138 prospective](../../data/tmp/discovery_observed_event_20261212/ion_hazard_issue/prospective_grade.json) 1cd34f5e and [39139 history](../../data/tmp/discovery_observed_event_20261212/ion_hazard_issue/history_grade.json) e8228676 took 15.36/16.62 CPU-s, 2.91/2.93 GiB RSS, 1.39/1.29 anonymous. Retained all three physical policies, controls and grade receipts, 18,160,488 bytes. All paired grades reproduce [the preceding raw controls](2026-12-12_discovery_observed-cleavage-products.md).

| Reader | Prospective transfer | Joint | Early | Products | History transfer | Joint | Early | Products |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paired | .50699 | .61536 | .66612 | .67644 | .25933 | .36680 | .44140 | .44929 |
| Count | .51260 | .62480 | .67660 | .68303 | .26448 | .37662 | .45468 | .45674 |
| Reliability | .51489 | .62518 | .67651 | .68431 | .26860 | .37834 | .45788 | .46232 |
| Environment | .52307 | .63151 | .68853 | .69644 | .26716 | .37604 | .45861 | .46284 |
| Original exposure | .51640 | .62548 | .67952 | .68731 | .26371 | .37139 | .45075 | .45494 |
| Erased | .49837 | .61376 | .65868 | .66783 | .24873 | .36325 | .43859 | .44599 |

All intervals simultaneous over 48 contrasts on the named panel. Prospective environment relative to paired +.01608 [.00432,.02784] transfer, +.01615 [.00438,.02793] original joint, +.02240 [.00907,.03574] early joint, +.02000 [.00748,.03252] product-weighted joint. For the primary product read, environment over reliability +.01213 [.00179,.02248], over erased +.02862 [.01527,.04196], over original +.00914 [−.00180,.02008]. The comparison against original also changes the reliability rule. Blanket attribution to a single normalizer would be unwarranted. History 85/15 environment over paired +.01354 [−.00463,.03171], over reliability +.00052 [−.01382,.01485]. Even the primary gain remains uncertain on history.

Prospective environment over paired on the same 1,233 retained answers rescues 63 firsts and loses 21. Full denominator first .62796 and paid .84006. Retained NLL 1.2049 → 1.0838. True-formula-only ranking .6906 → .7100, accounting for nearly all of the aggregate gain. Enveda-180 .7831 → .8036, NP examples .5550 → .5906, GNPS .5908 → .6115 and MassBank .5572 → .5731, with lower NLL in each. Train- and v13-clear 1,367 .68109 → .69951. Among 163 newly admitted relative to late .5144 → .5519 vs .8317 → .8535 on 1,067 common to all three menus. Historical NP subset .5574 → .5777, C1 .5547 → .5814, C2 .5263 → .5414. This supports a smoother chemical environment with count and ion reliability as the next matched baseline. It leaves ranking of isomers and generation of absent structures open. The .69644 is exposed prospective development RR, with no hidden test measurements or board claim.
