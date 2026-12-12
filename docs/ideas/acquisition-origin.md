---
idea: acquisition-origin
title: Infer how the measured precursor value was generated
status: open
since: 2026-12-12
pitch: Infer the source of every precursor mass and the joint uncertainty of its chemistry and acquisition instead of imposing a common tolerance.
topics: formula-adduct, forward-model, inverse
---

# Infer how the measured precursor value was generated

## Claim

A precursor field can be a theoretical ion rounded for distribution, a measured monoisotopic peak, the center of an isolation window or an isotope shifted by the choice of adduct and charge. The measurement process determines which precision is legitimate. Learn the probability of each acquisition process from the observable decimal precision, repeated acquisitions, precursor envelope, coherent product errors, charge offsets and chemistry. Preserve the full carrier and isotope posterior across alternative formulas. Supervise the true molecular composition with every offered alternative, and condition separate losses on trustworthy carrier and isotope witnesses only. Apply a common likelihood to both retrieved and newly composed molecules. Marginalize acquisition identity and mass uncertainty when assigning products and losses. A competition instrument whose acquisition process differs from public curation then receives a physically appropriate interpretation without inferring truth from a dataset name.

## Attempts

### 2026-12-12: Measured acquisition regimes

[Acquisition regime](../experiments/2026-12-12_discovery_acquisition-regime.md) separates exact metadata prevalence and carrier uncertainty before fitting over complete blinded inventories.

Failure locus: pending

### 2026-12-12: A directional likelihood over physical assignments

[39977/78](../experiments/2026-12-12_discovery_acquisition-regime.md) recovered 19 and 22 additional first compositions. Reflection destroyed 118 and 220 firsts relative to signed orientation. The selected FIT role had no alternate-only target. All-opportunity training and declared training agreed closely. On an independent physical reader signed acquisition rescued five first choices and lost one on each panel. Simultaneous late intervals include zero. Test against the newer cross-formula reader and alternate observation regimes.

Failure locus: training-signal

### 2026-12-12: Measurement-only calibration on current cross-formula decisions

[Acquisition transfer](../experiments/2026-12-12_discovery_acquisition-cross.md) tests a common likelihood conditional on product supervision excluding the same held family at every step. A constant acquisition shift and reflected controls distinguish useful sign information from a lucky production offset.

Failure locus: pending

### 2026-12-12: Carrier transfer to the new competing reader

[40055, 40096](../experiments/2026-12-12_discovery_acquisition-cross.md) improved held-family declared precursor likelihood and showed that most remaining structural rank improvement arose outside timsTOF. Counterfactual centering of the biased measurements turns the signed treatment harmful. A portable 22-channel operator is available to future proposals. Its calibration depends on the measurement regime.

Failure locus: inputs

### 2026-12-12: Shared carrier calibration

[Carrier consensus](../experiments/2026-12-12_discovery_carrier-consensus.md) models whether a common source of precursor values explains all unique measured ions, accounting for correlated repeats, rare carriers and metadata precision before structural selection.

Failure locus: pending
