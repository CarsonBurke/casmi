---
idea: source-population-selection
title: Infer an acquisition population from chemistry shared across catalogued and unwritten structures
status: open
since: 2026-12-12
pitch: Learn which natural-product chemistry a sample can plausibly come from without exposing the membership of the candidate itself, then use it on every structure.
topics: catalogue-prior, np-chemistry, generation
---

# Infer an acquisition population from chemistry shared across catalogued and unwritten structures

## Claim

The physically relevant prior is the chance that each structure could be selected for the measurement in front of us. Candidate names, registry count and literature reports are observations of that selection process. Newly isolated and written structures have none. Draw a sample from each chemically different public population, protect the measurement families, and estimate the distribution change from catalogue coverage to likely acquisition at common mass, precursor and nuisance conditions. Separate the abundance of the formula from how plausible each isomer would be. Teach motifs and formula conservation to explain the population differences on their own, and let censored or missing labels in any archive compete on the same basis. Integrate over uncertainty about which population was actually measured. Give the generator this same structural criterion when selecting parents and finishing a graph.

## Attempts

### 2026-12-12: Public structure-only sample

[Sampling](../experiments/2026-12-12_discovery_selection-sample.md) measures how much matched public contrast survives global visibility exclusions before morphology or prior fitting.

Failure locus: pending

### 2026-12-12: Put prior probability on the structure before observing a spectrum

[Selection prior](../experiments/2026-12-12_discovery_selection-prior.md) treats complete physical and curated registries as different sample distributions and tests their implications within and across formulas on fixed offered keys.

Failure locus: pending

### 2026-12-12: Occupied composition support

[39398](../experiments/2026-12-12_discovery_selection-prior.md) recovers +.00836 in the historical mixture, concentrated in high-literature and heavy members. The same update costs .00151 on the broad prospective roster. Replacing every individual price entirely costs .033/.048. Aggregate formula support is source-specific and cannot disambiguate unregistered structures sharing a composition.

Failure locus: inputs

### 2026-12-12: Direct family exclusion and distance evidence

[39436](../experiments/2026-12-12_discovery_selection-sample.md) leaves 6,542 matched mass pairs after masking. Train a public diagnostic of selection on those pairs to measure [how much structural evidence extends to a missing registry entry](../experiments/2026-12-12_discovery_selection-chemistry.md).

Failure locus: pending

### 2026-12-12: Public discrimination and hard isomers

[39565](../experiments/2026-12-12_discovery_selection-chemistry.md) recognizes 84.7% of 321 matched public same-composition contrasts but only 51.2% and 49.3% of measured close catalogue competitors on historical and prospective controls. Extra formula abundance in 39398 arose from a second count term on top of the precursor route law. [Count correction](../experiments/2026-12-12_discovery_selection-capture.md) will separate the two mechanisms.

Failure locus: objective

### 2026-12-12: Transport density through the first gate

[39643](../experiments/2026-12-12_discovery_selection-capture.md) corrected density shifts historical and prospective product K2 writer by +.00830 and +.00082. [Admission test](../experiments/2026-12-12_discovery_selection-admit.md) moves this population treatment before the 128-key selection and measures overlap with acquisition activity marginalization.

Failure locus: pending

### 2026-12-12: Physical decisions on new offers

[39708](../experiments/2026-12-12_discovery_selection-admit.md) changes 13,438 positions. A [new K2 projection](../experiments/2026-12-12_discovery_selection-physical.md) will price new entries directly and preserve all shared posteriors.

Failure locus: pending

### 2026-12-12: Sparse gate sensitivity

[39775 and 39791](../experiments/2026-12-12_discovery_selection-physical.md) fail exact numerical parity on arithmetic controls even with identical inputs, maximum 5.25e−6. [Decision sensitivity](../experiments/2026-12-12_discovery_selection-stability.md) preserves old physical scores and bounds the effect on grade for uncertain new offers.

Failure locus: comparison

### 2026-12-12: Density and physical scoring are complementary on history

[39854](../experiments/2026-12-12_discovery_selection-admit.md) identifies an incremental +.008875 historical and +.001071 prospective on original addresses after physical activity. [Admission change](../experiments/2026-12-12_discovery_selection-stability.md) adds 15 and 8 answers, all outside tims, with +.003452 and +.001091 additional RR, zero within simultaneous intervals. Conditional composition loss on old answers increases when new competitors enter. A public density argument alone does not determine how far each new competitor should displace existing answers.

Failure locus: inputs

### 2026-12-12: Isolated competition authority

[Production aggregate](../experiments/2026-12-12_discovery_selection-delivery.md) derives public density directly under the competition alias policy and verifies a separate deployment-only namespace.

Failure locus: pending

### 2026-12-12: Deployment archive verified

[39898 and 39908](../experiments/2026-12-12_discovery_selection-delivery.md) implemented the competition public archive with exact visibility per composition and .247s reader cost. This verifies integrity and eligibility alone.

Failure locus: pending

### 2026-12-12: After learning cross-formula competition

[Selection cross](../experiments/2026-12-12_discovery_selection-cross.md) tests whether the visible population retains information after a physical reader learns competition among measured compositions, and what formula mass can support unknown structures.

Failure locus: pending

### 2026-12-12: Other sources explain most of the gain

[39991](../experiments/2026-12-12_discovery_selection-cross.md) cross+D historical +.00617 and prospective +.00108. Historical and prospective tims +.00018 and +.00025. The composition posterior favors measured heavy inventory NP but cannot resolve the natural missing Enveda-180 question where 22/22 formulas were first before the intervention.

Failure locus: inputs

### 2026-12-12: Account for all extra rivals

[39854 decomposition](../experiments/2026-12-12_discovery_selection-competition.md) attributes changes in formula probability to additions and removals through their common support.

Failure locus: pending

### 2026-12-12: New alternatives with implausibly strong physical odds

[40045](../experiments/2026-12-12_discovery_selection-competition.md) measured .23439 extra historical formula NLL from fresh rivals. Two owners carried 95%, and formulas with only one catalogue entry carried .011%. The large shift arose when adding the physical response. The impact of other physical readers under the same admission change is unresolved.

Failure locus: training-signal
