---
idea: scan-evidence-fusion
title: Jointly count independent spectral observations
status: open
since: 2026-12-11
pitch: estimate the new evidence each acquisition contributes after conditioning on the other scans of its molecule
topics: architecture, forward-model
---

# Jointly count independent spectral observations

## Claim

Different adducts and collision energies can expose complementary losses. An acquisition that sums the same
fragment spectra or repeats an earlier measurement should contribute only its additional evidence. The model
can use physical reconstruction and replicate agreement to distinguish these cases before combining
candidate likelihoods. This lets it retain unusual weak ions and assign the same confidence to equivalent
representations of a bag. The conditional observations also let the model learn which independent departures
encode structure and which come from instrument response.

## Attempts

### 2026-12-11: physical reconstruction and repeated acquisition sharing

[Scan fusion](../experiments/2026-12-11_v33_scan-fusion.md) found .98299 held-out fragment cosine
for a nonnegative mixture of same-source singles versus .96280 for equal averaging over 82
fully covered official steps after the serving cap. Mean centroid TV shift on adding these steps
fell from .03904 to .00134 with a continuous residual gate. Adding a duplicate left that centroid
unchanged to numerical precision. Partial steps had substantially more unexplained signal. No
other-energy same-source targets were available after full step coverage, and centroid stability
does not imply improved ranking.

Failure locus: comparison

### 2026-12-11: incremental ion coverage at the four-scan cap

[Cap test](../experiments/2026-12-11_v33_scan-fusion.md) preserves the initial precursor anchor.
Over the 43 official owners with more than four valid scans, greedy incremental selection retained
all adducts versus four missing under first-four. Within-source fragment TIC coverage was .96244
under first-four and .99247 with selection on complementary bins. The corresponding fold-1 coverage
was .95958 and .98951 over 264 owners. Ten of 43 official owners lost coverage. Shared m/z can
still encode intensity differences. No molecule-ranking result follows from this read.

Failure locus: comparison

### 2026-12-11: gated raw builder and provenance-bound training

[Production and training adapter](../experiments/2026-12-11_v33_scan-fusion.md) preserves
default packed bytes over 7,210 owners. On fold 1 the new choice recovers 239 positions in
215 owners. Both gate and deployment require the same explicit selection. Conditioning
the choice on measured scans can also change the proposal inventory through Pass-1. The
training comparison needs reassembled slates. The independent residual gate remains
standalone and untrained.

Failure locus: comparison

### 2026-12-11: Calibrate evidence within and across acquisition channels

[37723](../experiments/2026-12-11_v35_acquisition-pool.md) improved synthetic 7+1-channel top-1 from .67969 to .72461 and prevented duplicate credit. Balanced channels changed confidence. The data model is known in this test. Conditional dependence and cross-channel bias still need to be estimated on real spectra.

Failure locus: comparison
