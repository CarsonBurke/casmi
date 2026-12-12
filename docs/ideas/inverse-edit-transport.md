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
