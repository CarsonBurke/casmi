---
date: 2026-11-28
line: ideate-system
arm: reciprocal-challenge-size
status: completed
result: 'W1 archive W1 top-five gross weight .05886, unique-first harm coefficient .22662, worst unsampled-tail .00057. At modeled p=.60/f=.02, net .03021: 72 rescue pairs/138 controls for .01 with ≥80% power, no qualifying .02 design through 240+240. This sizes an unrun physical test.'
topics: eval-protocol, library-matching, forward-model, decision-layer-2q
---

## 2026-11-28 · Prediction before calculating power

Use the same W1 C1/C2 audit from the ordering red team. Assign independent observation units to two prospective strata. Stage one samples truths at ranks 2–5 in proportion to board-weighted loss. Stage two samples correct unique firsts by boarded class weight. Treat all other rows conservatively as losing one position under an incorrect move list if their truth currently scores, and compute this uniform harm cap by exact expected ties. Define a one-promotion decision which moves just one key to the front while preserving all others. This prevents more than one extra rival ahead of any base truth. Consider an optimistic design model in which error cases recover their full top-five regret with probability p and otherwise stay unchanged, and correct-first controls have false promotion probability f. All other affected owners consume their worst-case cap. This is a power calculation under those assumptions. Partial rescue, harm on the sampled errors, family dependence or missing standards can increase resource requirements.

Set design scenarios (p=.50,f=.01) and (p=.60,f=.02). Size simultaneous one-sided 95% lower net bounds by exact Clopper–Pearson lower recovery and upper bad-flip bounds at .025 each. For each count pair between 15 and 240, compute success probability that the net lower bound exceeds .01 or .02 from independent binomial probabilities. Ask whether 60 positive pairs and 60 controls suffice at .02, then select minimum total experimental units achieving 80% probability in the count grid under each scenario. The inputs are archived weights and hypothetical design effects, never a new fit.

Predict tail harm cap below .005 (P=.70), that neither scenario certifies .02 with 80% power at 60+60 (P=.80), and that p=.60,f=.02 yields nominal net above .02 even after tail harm (P=.75). Refuse to infer any realized gain from this test. Compare optimistic power with data support before proposing collection. Bench compute floor one query projection and vectorized CDF/cumulative table operations. Forecast 1–8 CPU-s and <.4 GiB RSS. H2 sealed, zero GPU or fits and no new acquisitions.

## 2026-11-28 · Conditional power

The W1 C1/C2 top-five regret weight is **.058864**. Correct unique firsts account for weighted .453240 of all queries, so a wrong one-key promotion has cost coefficient **.226620**. The worst one-position displacement over all other supported owners costs at most **.000572**. This gives the idealized design effect .058864 × p − .226620 × f − .000572. Partial and adverse moves on the positive stratum would reduce this number.

| Hypothetical p / f | Nominal net | Power to certify +.01 at 60 + 60 | Minimum in the grid for +.01 at ≥80% | Power to certify +.02 at 60 + 60 | +.02 power at 240 + 240 |
| --- | ---: | ---: | --- | ---: | ---: |
| .50 / .01 | +.02659 | .1442 | 98 rescues + 146 controls | .00029 | .2307 |
| .60 / .02 | +.03021 | .3108 | 72 rescues + 138 controls | .01239 | .5648 |

No sample-size pair in the 15–240 by 15–240 grid attains 80% for +.02. “Rescues” in the count column means independent sampled error pairs, whose actual successes follow the hypothetical p. Technical repeat injections do not count as additional pairs. The W1 archive has 17 rank-2-to-5 C1 cases in 17 families and 115 C2 across 112 families; these are upper counts before insisting on available pure standards, exact same formula, timsTOF settings and independent sourcing. The study would need another approved cohort for representative enrollment. The arithmetic cannot guarantee evidence is present even if the design is large enough.

All three preregistered events held. Brier .064 on this cycle is about resource and effect-model arithmetic. It carries little weight for the probability of a physical finding. CPU read was 1.37 s with .237 GiB RSS. [Power script](../../data/tmp/ideate_system_20261128/reciprocal_design.py) · [Input digest and results](../../data/tmp/ideate_system_20261128/reciprocal_design.json)

Failure locus: budget. A 60-pair rescue and 60-pair correct-first challenge can screen measurement mechanisms under strong conditions, but is underpowered to qualify even the modeled .03 gain at a .02 lower-bound threshold.

### Decisive proposed assay

Freeze exact v7-fix candidate blocks, known truth ranks, and observed high-regret C1/C2 same-formula rival pairs. Stratify by precursor mass, positive/negative ion, measured adduct, energy reporting and competing rank. Screen independent approved physical standards on **both** sides before assigning pairs. Keep counts and covered weight for unavailable standards, counting those skipped owners as no intervention in the final estimate. Reserve families outside ranker training or diagnostic selection. Build matched correct-first controls with the same observed score margins and acquisition strata.

Randomize interleaved A/B injections and blanks in two independent timsTOF blocks, three technical repeats per molecule per block. Preserve the original competition-compatible observation recipe in one arm. The standard-reference arm adds independently measured same-protocol repeats. A second measurement arm adds a short shared CE staircase with unknown-energy intervals explicit. Those extra measurements estimate information headroom. A proposed deployed reader must be assessed using the observations available to the competition pipeline. Hold molecule labels out of feature discovery after the first physical block. On the second block, compare the difference in A-versus-B margin between A and B observations and include identical-standard relabeling. Fixed candidate popularity and additive structure priors cancel in the reciprocal contrast. A shift depending on which standard produced the observed peaks should reverse sign under swapped labels.

Measure actual full-list RR for one frozen allowed promotion, including false promotions and losses among the error cases, plus a formula/adduct-only control and the conditional separability oracle. Reject an evidence channel on overlapping true-first and challenged spectra or persistent placebo effects. For a +.01 claim require a supported paired lower endpoint above .01 on the full roster weighting. For testing the broader +.02 research direction, reject the tested measurement if the optimistic upper endpoint is below .02; otherwise its result may remain inconclusive. A corresponding software comparison needs only fixed candidate scans and inference-only scoring after acquisition, priced from actual staged pair counts. No physical acquisition or GPU work has been authorized or scheduled.
