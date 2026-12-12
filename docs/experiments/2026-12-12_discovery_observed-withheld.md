---
date: 2026-12-12
line: discovery
arm: observed-withheld
status: completed
result: "39498/99. Products topology .72061 vs .71921 repeat (+.00141 simultaneous [−.00551,.00832]) on 1,438, .48214 vs .48724 historical (−.00510 [−.01643,.00623]). Sharp award loses .01458 [−.02585,−.00331] historically."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_event_direct.py, scripts/discovery/observed_withheld_grade.py
scratch: data/tmp/discovery_observed_event_20261212/withheld_ion_issue/
---

## 2026-12-12 · Can other products correct an ambiguous bond assignment in raw search?

Records search for withheld-ion found [the protocol](2026-12-12_discovery_withheld-ion.md) and [the matched reference](2026-12-12_discovery_observed-yield.md). A product that can arrive by many physical routes must not confirm itself. Other observations can resolve the route, particularly when their paths share endpoints. A global sum over a molecule gives the network additional observations without the same local constraint.

Raw application of d667bb0d865db4275295728e857fd67502b3b88a5d866bf1b8d7518c2511861c. Reuse every incidence of the full K1 and K2 resolved bridges under full and products, preserving exact menus and weights. Anchor before opening with the repeat comparator from 39293, bitwise identical to 39322 on both populations under both policies. Also require the earlier paired and hazard grades. No protected folds or visible test. 1,438 prospective and 845 historical. Report RR@25 with zeroes on misses, history .85 members .15 masked. The physical correction must be identical for both offset labels so evaluate it once under the original joint gate.

Primary products topology vs repeat. The 34 matched comparisons of [39338/39](2026-12-12_discovery_observed-yield.md) now cover topology against repeat, global and erased controls, both posterior objectives, hazard and paired, all versus paired and every products versus full. Add global vs repeat, smooth vs sharp and each posterior objective versus repeat under both policies. All 42 contrasts have simultaneous family intervals with 8,192 draws within each population. Describe gains and losses in firsts by formula correctness, split conditional and cross-formula NLL, record heavy550_notwin, NP and source slices.

Parent forecasts .730 vs .719207 and .495 vs .487240. My estimate .725/.491, global .722/.488, topology superior on structure NLL by .01 nats and >5 nat formula shifts uncommon. The sharp .02 objective may saturate on many structures, .723/.490 vs .727/.493 for .10 smooth. Risk that the shared edge does not capture the mechanism of competing isomers or that incorrect assignment of neighboring peaks gives repeated evidence for the wrong formula.

Reuse 39322 cold raw profile. Priority 2 mlq 2 CPUs gpuscope 4 GiB host 5 device 42s cap. Estimate 18–25 GPU-s and .007 CPU-h, 3.3 GiB RSS 2.4 anonymous, device 2.5 GiB, compared with prior minimum 21.2 CPU-s 3.11 RSS 2.18 anonymous and 1.69 reserved. Test cpujob 2 CPUs 3 GiB 35s, .002 CPU-h .65 GiB anonymous vs imports .45 GiB. Two grades via cpujob each 2 CPUs 5 GiB 48s per role .005–.007 CPU-h, 3.2 GiB RSS and 1.55 GiB anonymous versus 39338 13.33 CPU-s 2.99 GiB RSS 1.41 anonymous. No new feature store.

### 2026-12-12 · Sealed assignment

39484 [effects](../../data/tmp/discovery_observed_event_20261212/withheld_ion_issue/issue/receipt.json) 04ff78978ef5a23eff43ba5b080eb9e3c1b6317b88939d28e4e4261683c85414 from d667bb0d. Four physical evaluations 4.33/2.58/3.31/2.04s with 18.15 CPU-s, 3.09 GiB RSS 2.23 anonymous and 2.64 reserved device. Max discrepancy of identical assignments under full and products rebatching .0000153 across any arm, RMS below .00000006, affecting at most five of 88,947 shared historical or 146,790 prospective. 39493 two fixtures passed for 42 simultaneous comparisons, off-support grade rejection and formula vs structure attribution. Grade under the preregistered caps.

### 2026-12-12 · A better prospective isomer loss fails to carry into the historical set

[39498 prospective](../../data/tmp/discovery_observed_event_20261212/withheld_ion_issue/prospective_grade.json) b124b45f and [39499 historical](../../data/tmp/discovery_observed_event_20261212/withheld_ion_issue/history_grade.json) 7e60f960. All repeated-control increments reproduced 39322 bitwise, with identical paired, hazard and repeat credits under both policies. Grading took 13.63/14.85 CPU-s, at most 3.03 GiB RSS and 1.40 anonymous. Retain 14,738,129 bytes.

|Policy|Repeat|Global|Topology|Erased|Sharp .02|Smooth .10|
|---|---:|---:|---:|---:|---:|---:|
|Prospective full|.71507|.71631|.71763|.70998|.71862|.71714|
|Prospective products|.71921|.72160|.72061|.71481|.72235|.71998|
|Historical full|.48643|.47804|.48321|.47751|.47455|.47466|
|Historical products|.48724|.47443|.48214|.47879|.47266|.47655|

The products topology vs repeat comparison remains unresolved on each. Full +.00256 [−.00447,.00960] and −.00322 [−.01338,.00693] also includes zero. Products topology vs global pool −.00099 [−.00933,.00736] and +.00770 [−.00727,.02268], vs erasing this update in the fitted model +.00580 [−.00141,.01301] and +.00335 [−.00804,.01473]. Neither control establishes the added value of an endpoint match. The raw impact depends on composition. These exposed grades cannot select a serving model.

Of 91 changed prospective leaders, topology gained 14 deterministic firsts and lost 17, three rescues and one loss across formulas. Of 84 changed historically, six rescues and 12 losses, two and three across formulas. Retained prospective conditional structure loss .81606→.80446 in line with forecast, formula .14538→.14747. Historical 1.85478→1.88218 and .69953→.77666. On 79 heavy, RR .48976→.50620. Of those, 70 retained had structure NLL 1.8942→1.8166 but formula 1.8323→2.0479. On C2 natural products .49701→.48818, np250 .63277→.61735, C1 .56208→.57192. Enveda-180 .81469→.81940 but NP examples .66123→.64468 with both structure and formula loss increasing. GNPS .64885→.64886 and MassBank .59757→.59540.

Sharp vs repeat products prospective +.00314 [−.00427,.01055] and historical −.01458 [−.02585,−.00331]. Smooth +.00077 [−.00691,.00846] and −.01069 [−.02182,.00044]. Neither had a resolved difference against topology itself. Against repeat, both award fits raised historical retained structure NLL (1.9687 sharp, 1.9565 smooth) and formula (.9701 and .9556). On 70 retained heavy, the increase was concentrated in the formula term (2.946 and 2.867 vs 1.832). The current conditional award loss cannot see these competing hypotheses. Training against measured raw competitors is a better test of the award idea.
