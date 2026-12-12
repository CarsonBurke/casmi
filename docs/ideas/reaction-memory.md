---
idea: reaction-memory
title: Read complementary ion populations as local reactions
status: open
since: 2026-12-12
pitch: Estimate conditional fragmentation and charge retention from repeated oriented chemical environments on other molecules, including observed failures to activate.
topics: forward-model, inverse, library-matching
---

# Read complementary ion populations as local reactions

## Claim

An unmeasured molecule can have a well-measured reaction program. Every observed precursor offers multiple routes to fragment ions. The same cut can leave a detectable charged fragment on either side, both across many molecular copies, or neither. A transferable reaction library should count each opportunity, then ask which endpoint retains charge and what complementary ions or subsequent products occur under the actual energy and carrier conditions. Index local oriented chemical environments, including both sides of the cut, then refine by distant charge sinks, competing reactions and the whole molecule. Reliable and ambiguous witnesses have different weight. Learn a transition kernel over these reactions conditioned on the measurement regime. Its likelihood can distinguish candidates with identical formula and nominal product support, localize changes in generated molecules and constrain structure search. It should still work when whole families are withheld and a donor pointing to a candidate identity is never seen.

## Attempts

### 2026-12-12: Comparable K1 bridge partitions

[First assay](../experiments/2026-12-12_discovery_reaction-memory.md) uses four whole-family exclusions, matched side masses, all four joint activation outcomes, and paired real offers.

Failure locus: pending

[41672](../experiments/2026-12-12_discovery_reaction-memory.md) passed the K1 mechanism check. Out-of-family direction plus activation gave .60531 versus .5328 with sides swapped at fixed masses, .80114 on 10,115 differing reciprocal events. Only 42 of 46,576 contests had N-free, ≥4 O targets.

Failure locus: comparison. Contested matched partitions are not complete candidate menus, and the training domain provides few oxygen-rich molecules.

### 2026-12-12: Price against all challengers on frozen menus

[Transfer](../experiments/2026-12-12_discovery_reaction-transfer.md) moves the same measured reaction frequencies to internally held and exposed development competitions. Each contest can send a likelihood contrast only for a shared observation.

Failure locus: pending

[41692](../experiments/2026-12-12_discovery_reaction-transfer.md) FIT-held +.00770 joint, +.04494 independent, all exposed primary paired simultaneous intervals overlap zero. Direct retained independent .52666 held vs .21151 W1 and .20494 NP500 under .22122 chance.

Failure locus: downstream transport. Offered structures, donor chemistry, measurement density or their interactions differ from the training controls. Isolate shared queries and retained answers.

### 2026-12-12: Match spectra, answers and opponents separately

[Shift](../experiments/2026-12-12_discovery_reaction-shift.md) distinguishes coverage, activated sites, donor support and alterations in the competition on the same molecules.

Failure locus: pending

[41704](../experiments/2026-12-12_discovery_reaction-shift.md) W1 changed the independent direct price of only five truths among 496 shared successes, while increasing rival evidence .260→.580. Direct RR fell .05303 (paired family SE .01203). Both generated and member competitors were hard. Oxygen-rich nitrogen-free R1 support .160 on W1 and .195 on NP500.

Failure locus: comparison and training distribution. Demand offered hard opponents and oxygen-rich measured donors. Site predictive power on the answer alone survives weakly in these cells but does not establish utility against the actual wrong options.

### 2026-12-12: Separate donor support from measurement shifts

[Supplemental chemistry](../experiments/2026-12-12_discovery_reaction-supply.md) compares supplying site-specific versus opportunity frequencies on anonymous internal B4 training components, with acquisition overlap controls. Deployment-only.

Failure locus: pending

[41724](../experiments/2026-12-12_discovery_reaction-supply.md) deployment-only training, B4 local frequencies conditional on FIT exposure .8881→.6481 nats on 11,512 site opportunities. Supplying exposure calibration alone .8758. Matched pair vote .4860→.5860 when supplementing both.

Failure locus: coverage and assay specificity. Only 1,100/2,614 oxygen-rich nitrogen-free owners have opportunities. Similar measured series and acquisition regimes may still align across the recorded component folds.

### 2026-12-12: Probe homolog transfer and reciprocal activation ratios

[Breadth](../experiments/2026-12-12_discovery_reaction-breadth.md) tests exclusion of whole chemical series and paired positions on distinct measured isomers, deployment-only training.

Failure locus: pending

[41735](../experiments/2026-12-12_discovery_reaction-breadth.md) conditional NLL .8881→.6699 despite homolog blocking, but 9,618 of 11,512 measured N-free oxygen-rich events have C≥18 and H≥1.5C. Only 25 changed reciprocal site outcomes and 29 ≥2-fold peak-ratio changes in this class.

Failure locus: comparison. B4 internal responses extend beyond homologs, yet classes outside H-rich series give weak measured-pair support. Ratio changes can be due to simple activation. Isolate quantitative changes while preserving the same activity pattern.

### 2026-12-12: Learn uncensored relative product strength

[Conditional intensity](../experiments/2026-12-12_discovery_reaction-intensity.md) asks whether paired measured ratios identify a local environment when activity is identical.

Failure locus: pending

[41747](../experiments/2026-12-12_discovery_reaction-intensity.md) B4 internal measured pairs after conditioning on identical activation and requiring ≥2-fold measured contrast. Mean log response ratio ordered 68.5% correctly in 905 uncensored N-bearing pairs. Conditional mean ordered 72.0% of 3,312 same-side pairs.

Failure locus: comparison. A matched activation-odds comparator should use the probability of the active side directly. N-free oxygen-rich pairs remain sparse.

[41753](../experiments/2026-12-12_discovery_reaction-intensity.md) measured conditional intensity minus active-side probability +.0411 paired formula SE .0084, using only N-bearing same-side changes. B4 internal training only.

Failure locus: comparison. Stronger side-aware control explains most but leaves a consistent quantitative difference. Assay conditioning and selection remain.

### 2026-12-12: Conditional amplitude density in real competitions

[Strict reaction density](../experiments/2026-12-12_discovery_reaction-density.md) applies relative log-amplitude likelihood to matched positions using strict FIT donors alone. Examine competition against the incumbent's generated structures and the cumulative evidence after activation.

Failure locus: pending

[41764](../experiments/2026-12-12_discovery_reaction-density.md) strict matched amplitude +.00375 held, +.00230 prospective (7 firsts gained, 0 lost). W1 +.00079 and history −.00142, no simultaneous exposed interval excludes zero. Matched generated rival likelihood gain .0691 nats per site vs .0673 truth.

Failure locus: competition and support. A single marginal ion strength is often reproduced by generated rivals. R2 support for measured true sites on H1 and NP500 is under 8%. A stronger test should use joint structure-conditioned responses at multiple sites and scans and address competing routes.
