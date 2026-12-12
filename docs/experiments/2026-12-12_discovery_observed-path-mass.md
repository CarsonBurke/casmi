---
date: 2026-12-12
line: discovery
arm: observed-path-mass
status: completed
result: "39283/84. Fixed formula mass lowers independent two-boundary RR by .01835 on 1,438 [−.02709,−.00961] and .00922 on historical 85/15 [−.03047,.01202]. Historical conditional structure loss improves 132 nats but formula loss rises 140."
topics: architecture, inverse, formula-adduct, eval-protocol, dev-panels
code: scripts/discovery/observed_path_mass*.py, tests/test_discovery_observed_path_mass.py
scratch: data/tmp/discovery_observed_path_mass_20261212/
---

## 2026-12-12 · Which formula did the physical reader promote?

Search for retained formula, logmeanexp, decoy normalization, cross-formula and opportunity found [38771/72](2026-12-12_discovery_observed-transfer.md), [38917/22](2026-12-12_discovery_observed-cleavage.md), [39138/39](2026-12-12_discovery_observed-event.md), [39213/14](2026-12-12_discovery_observed-path.md) and [physical opportunity](2026-12-12_discovery_cleavage-opportunity.md). Early physical corrections benefit from moving mass between formulas on the original evidence menu. On 39214 heavy historical queries the independent two-boundary reader lost .0422 despite matching within-formula RR. This adaptively chosen subgroup motivates a diagnostic over both exposed panels. No board extrapolation, training, reserve, visible grade or promotion.

Freeze the raw products menus and all signed path and previous first-boundary effects. For hazard, independent and coupled, compare ordinary cross-formula decision scores with the identical logit corrected by a constant per retained owner and formula. First keep each formula's prephysical retained mass. Second subtract the log mean exp of the physical increment within the retained formula. This is the [uniform permutation null](../ideas/physical-decoy-agreement.md). It permits the formula's mass to change if the two terms agree. Both treatments should be invariant to unrelated owner-formula offsets of any size and preserve within-group odds. A separate diagnostic prices each independent conditional order at the first-boundary mass and conversely to locate the losses only. Never combine models as a predictor.

Primary independent retaining base mass vs independent free on products, compare both directly to 39138/39. Estimate .711 vs .71807 and historical .487 vs .48120. Forecast null correction .716/.489 and independent order under first-boundary mass .717/.492. Predict at least 60% of the excess loss in log probability on the heavy historical subset is from cross-formula displacement. Measure 8,192 family-bootstrap simultaneous intervals on all registered contrasts within role, 1,438 all prospective and .85 historical members / .15 masked, all misses paid zero. Report conditional negative log probability split exactly into formula and structure, attributed firsts and large competing formula shifts with measurement and catalogue context. The historic heavy and C1 slices and the extreme disagreements are descriptive. Hash both prediction populations and all addresses before opening development labels and reproduce both grades exactly.

Use the signed existing increments. CPU fixtures and publication each 2 CPUs 3 GiB 33s. Estimate 5–11 CPU-s (.003 CPU-h) and 1.6 GiB RSS, .85 anonymous vs 3s .5 GiB imports, repeated verified re-projection in place of storing a second identical score tensor. Grade each role 2 CPUs 5 GiB 48s, 14–22 CPU-s (.0061 CPU-h), 3.1 GiB RSS and 1.45 anonymous vs ~14s 2.98 GiB RSS and 1.3 anonymous at 39213/14. Store only the receipt and reports. No GPU.

### 2026-12-12 · Scores frozen

39261 four projection fixtures, including explicit averaging over all permutations. 39263 [both roles](../../data/tmp/discovery_observed_path_mass_20261212/receipt.json) b0abef7a0d55d7aa57cb43b5f2a1d2f78e97a887e71be7cd2dd299246c8d5663, 4.70 CPU-s 1.10 GiB RSS and .64 anonymous. 39281 five passing fixtures including extreme loss decomposition, masks, empty and singleton owners. Nineteen registered contrasts. For each reversal of whether the best product candidate belongs to the retained answer formula between hazard and independent, or change of at least 5 nats in true group surprise, record the corresponding owner index and both competing group shifts after opening. Report the historical heavy and C1 strata separately. Use identical CPU grade caps.

### 2026-12-12 · Absolute evidence helps, with a smaller number of severe reversals

[39283 prospective](../../data/tmp/discovery_observed_path_mass_20261212/prospective_grade.json) 71447eee and [39284 history](../../data/tmp/discovery_observed_path_mass_20261212/history_grade.json) f33343f1 replicated 39138/39 and 39213/14 on all physical candidates. 12.65 and 14.39 CPU-s, ≤2.94 GiB RSS and 1.34 anonymous. Retained 448,832 bytes total. Reported RR historical weights .85 and .15. All conditional log losses below give equal weight to every retained title, 1,233 and 519 respectively. The 19 paired intervals per endpoint have simultaneous family coverage.

| Formula policy | Prospective RR | Historical RR | Formula NLL prospective | Formula NLL historical |
|---|---:|---:|---:|---:|
| Single boundary | .69644 | .46284 | .1122 | .3854 |
| Two independent | .71807 | .48120 | .1437 | .6555 |
| Independent preserving original mass | .69972 | .47197 | .2042 | .4356 |
| Independent against exchangeable null | .70485 | .47092 | .1725 | .4271 |
| Two coupled | .71961 | .47453 | .1548 | .8178 |
| Independent order at single-boundary mass, attribution only | .71566 | .49151 | .1122 | .3854 |

Independent vs single gained .02162 [.00813,.03511] and .01836 [−.00686,.04358]. Preserving original mass cost .01835 [.00961,.02709] and .00922 [−.01202,.03047] vs independent. The exchangeable null cost .01322 [.00529,.02115] and .01028 [−.00973,.03028]. The null recovers .00513 [−.00032,.01058] of the prospective fixed-mass deficit. Agreement between two terms is insufficient. A formula with one drawing or uniform precursor weights cannot gain under this correction, even if the physical data support that formula. Independent conditional order at the prior single-boundary formula mass gained .01922 [.00627,.03216] and .02867 [.00827,.04907] vs single boundary. This last diagnostic isolates the improvement in conditional order without requiring that a different fit's marginal likelihood transfers.

Going to independent, prospective conditional structure NLL .9715→.8146 (−193.49 nats), formula .1122→.1437 (+38.84). Of 71 rescued firsts, 6 came from other formulas. All 35 spoiled firsts were within the correct formula. Historical conditional structure NLL 2.0703→1.8161 (−131.95), formula .3854→.6555 (+140.17). Of 40 rescued firsts 6 came from other formulas. Of 25 spoiled firsts 14 were displaced by a different formula, including 10 within .01 Da and 6 by single retained representatives. Of 25 historical correct-group reversals, 21 had fewer retained structures in the new top group than in the answer group. These counts condition on selected errors and cannot establish a width effect by themselves.

Among 70 retained heavy550_notwin cases the extra .6696 nats per answer splits .4698 formula and .1998 structure, so 70% is from formula decisions. Independent ordering at first-boundary mass yields .5321 RR here vs .4974 free and .5396 single. Historical C1 independent conditional NLL 2.343→2.074, formula .207→.880. The corresponding ordering diagnostic yields .5869 vs .5351 free and .5814 single. On 99 np250 owners independent .6224 and formula-preserved .5882. Correct-group NLL on 93 retained np250 moved .3763→.6128 while independent within-group NLL improved 2.6280→1.9927. Cross-formula problems persist outside the heavy subset.

#### Scale and individual errors

The 10th percentile of all physical increments drops from −8.13 to −23.55 historical and −7.08 to −14.98 prospective. Historical retained answers at the 10th percentile drop from −1.51 to −12.97, prospective .24 to −.46. Seventeen historical answers with >5 nats more formula loss sum to +150.72, exceeding the total change of +140.17. The net increase on prospective is also concentrated, six owners summing +66.55 out of +38.84 net. For adverse titles isolated by the comparison, large physical differences can override the mass and retrieval scores.

* Historical index 580, three scans and 96 selected ions. C56H88O26 loses to a single retained C64H92O12P4, 2.46 mDa lower. The rival started 15.0 logits behind. One boundary added a relative 2.5, two added 26.8. The true increment fell from −3.0 to −35.2. First becomes nineteenth.
* Index 752, one scan and 61 ions. C52H86O21 loses to C72H72F2N4O only 1.26 mDa higher. One boundary added 1.9 to a rival 19.1 behind, two added 26.5. First becomes thirteenth. These examples make the number and calibration of unobserved exposures in oxygen-rich scaffolds a concrete concern.
* Indices 578 and 619, C46H93NO4 and C34H46O19 lose respectively to formulas two hydrogens lighter on alternative precursor channels. Physical margins favoring these rivals rose 13.8→44.0 and 2.6→25.8. Formula surprise increased 26.98 and 17.20 nats. Index 619's composition, scan count and disagreement also occur on prospective row 1394. Treat cross-panel overlap as dependent until exact acquisition identity is resolved.

An independent chemistry fit with branch-aware negative sampling can learn the cost of explaining peaks under an alternate formula. The strongest evidence here favors retaining informative cross-formula claims and validating their tails. An offset-free loss and blanket recentering each discard part of that signal.
