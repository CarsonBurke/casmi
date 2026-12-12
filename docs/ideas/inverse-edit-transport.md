---
idea: inverse-edit-transport
title: Retrieve a completion parent through the observations its child would have changed
status: open
since: 2026-12-12
pitch: Query the structure catalogue through physically transformed measurements so the inverse selects donors that can produce a missing molecular answer.
topics: inverse, generation, training-recipe
---

# Retrieve a completion parent through the observations its child would have changed

## Claim

A molecule used for completion need not explain the observed spectrum as measured. It must explain how that spectrum would have arisen after its graph changed. Invert an unknown edit on the acquisition before searching the parent catalogue. For each physical occurrence the edit can lie in its retained product, in its lost atoms, or across the cleavage. The first two hypotheses move complementary terms by the same neutral displacement. The third hypothesis can create or remove an observation. Use all scans to learn whether they support each hypothesis with a consistent assignment of the changed atoms.

Share a single inverse network between the direct molecular answer and any conditional search. The identity operation recovers the ordinary lookup. Each other operation asks the same network to infer the structural features of the needed donor and predict the value of completing it. Condition the posterior on feasible charge states, inherited fragments, the uncertainty of each assignment and the chance that the donor has no valid completion. Preserve the edit direction and its exact mass. Learn the value of the remaining search by summing independent ways a nominated donor can reach the true graph. Transfer this evidence across acquisition conditions through the conserved mass equations. Score a donor without enumerating its possible children, retain promising donors from the entire library, and use the expensive atom-specific readings only as assignments become precise.

## Attempts

### 2026-12-12: Physical occurrence transport on verified parent contacts

[Shifted queries](../experiments/2026-12-12_discovery_inverse-edit-transport.md) move every admitted product or loss occurrence under a simple mass-fraction prior. [Paired contrasts](../experiments/2026-12-12_discovery_inverse-edit-grade.md) show raw replacement costs .1472 nats versus signed 40452 on 519 reachable genuine training absences. A calibrated blend wins .25473 nats over calibrated identity, including .17107 on the exact donor-isomer question with target and displacement fixed. Correct movement direction buys .13304 nats even against fitted reverse movement in that question.

Failure locus: inputs. Calibration and evidence support. Moving all measurements without retaining observed evidence worsens unconditional shift selection. The blend changes RR on already admitted donors and gives inconclusive graph RR. The input hypotheses cannot distinguish moves with zero net change in mass, and have no local assignment of retained atoms. This read does not address catalogue-wide nomination.

### 2026-12-12: Expanded parent search and paired observation audit

[Wider nomination](../experiments/2026-12-12_discovery_inverse-edit-wide.md) uses only the frozen held weights and all available calibrated 2,048-deep physical prefixes. Genuine support at 512 grows from 519 to 539 of 1,790. [Measured contacts](../experiments/2026-12-12_discovery_inverse-edit-pairs.md) show 15 net gains even where no legal parent has a FIT measurement.

Failure locus: inputs. Coverage and site attribution. The 2,048 prefix still misses at least 90 of the possible cases under the one-edit grammar. More contact does not yet establish better exported graph rank. Conditioning on a measured sibling during inference is poorly supported here. The measured parent of a training example could instead supply supervision for predicting which of its peaks should appear displaced in its child, which should remain, and which should not survive.

### 2026-12-12: Learn movement direction from observed FIT parent-child pairs

[41211 and v13 grades](../experiments/2026-12-12_discovery_inverse-edit-v13.md) use 945 measured links in connected family folds. Conditional on a parent peak having exactly one match type, retained-site occupancy reduces movement NLL .61927 → .26947. Historical v13 .78051 → .78270 with legal parent overlap, .77985 when global site evidence is added. Confining the effect to resolvable adjacent comparisons changes historical v13 by −.00023.

Failure locus: inputs. The movement event is collected on features that often coincide across children. Among 534 true-vs-sibling comparisons, v13 already orders 512 correctly and only 11 of the other 22 have observable site variation. The masked partition has just .082 of exclusive event weight separating any sibling. Global updates moved unrelated structures, while strict comparison constraints left few actionable differences. The direct measured-parent condition is rare on genuinely missing FIT structures. The verified consistency of observed peak movement can still supervise latent parent assignments on the catalogue, including parents with no measured spectrum.

### 2026-12-12: Pool every acquired FIT scan pair

[41254/41256](../experiments/2026-12-12_discovery_inverse-edit-v13.md) restore all-scan weighting after the strongest-pair fit. With 882 informative identity pairs, held NLL .63092 → .27100. Combined v13 .77981, Δ−.000037 versus strongest-pair fitting.

Failure locus: inputs. Extending FIT evidence retains the directional signal and the placement deficit. Most of the remaining sibling errors would require observations that distinguish their exact differences at inference.
