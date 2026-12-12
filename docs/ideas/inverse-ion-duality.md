---
idea: inverse-ion-duality
title: Make each searchable molecular vector predict the ion distribution
status: open
since: 2026-12-12
pitch: Tie the molecular embedding to a probability law on fragments so the inverse learns a generative comparison for every unseen isomer.
topics: inverse, forward-model
---

# Make each searchable molecular vector predict the ion distribution

## Claim

A spectral search vector can be the sufficient statistic of a learned likelihood. A molecule then predicts a probability law on fragments through its index vector. Comparing two isomers amounts to asking which one predicts the observed departures from typical spectra. Predicting the same event in both directions can constrain every ion and every molecular feature even when sampled rival molecules are easy to distinguish. With a shared dictionary, atoms that explain a difference between spectra also explain how an ion pushes the posterior toward a different structure.

## Attempts

### 2026-12-12: Molecular prediction of measured ion distributions

[Ion decoder](../experiments/2026-12-12_discovery_ion-decoder.md) tests the auxiliary decoder with a learned dictionary and with the existing compressed amplitude dictionary.

Failure locus: pending.

### 2026-12-12: 41180 independent decoder improved both scores

[Free versus tied](../experiments/2026-12-12_discovery_ion-decoder.md) on 18,038, +.01111 vs Duplex, +.00963 vs tied. The separate decoder trains the molecular direction on spectral reconstruction with no change in inference.

Failure locus: objective. Tying the decoder forced the compressed ion embedding to predict a different native-amplitude measure.

### 2026-12-12: Pressure and target shape

[Ion measure](../experiments/2026-12-12_discovery_ion-measure.md) compares the registered independent arm to three alternative measures at increased decoder weight.

Failure locus: pending.

### 2026-12-12: Production likelihood across archived proposal sources

[Independent production decoder](../experiments/2026-12-12_discovery_retrieval-free.md) on the balanced 141,564-owner schedule. Restrict the intervention on v13 to compete inside each formula and calibrated source.

Failure locus: pending

### 2026-12-12: 41224 and 41243–46 balanced production on historical v13 slots

[Independent fine decoder](../experiments/2026-12-12_discovery_retrieval-free.md) gained .01729 over Duplex among the 571 W1 listed hits, conditional listed-only native RR. Reweighting within each formula and candidate source at .25 moved W1 mixed −.00358, H1 +.00066 and NP500 −.00242 against v13, all simultaneous intervals crossing zero.

Failure locus: comparison. Improvement on native training-distribution menus leaves a large deficit against the existing reader even within the listed source. These historical panels cannot identify the counterfactual effect of replacing the acquisition policy itself.

### 2026-12-12: 41251

[Fourfold reconstruction weight](../experiments/2026-12-12_discovery_ion-measure.md) improved training reconstruction CE and worsened sampled retrieval NLL and held RR. The loss is largest on power.

Failure locus: objective. Under fixed representation size and optimization, stronger pressure traded away retrieval quality.
