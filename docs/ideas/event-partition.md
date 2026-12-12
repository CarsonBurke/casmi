---
idea: event-partition
title: Retain each complete fragmentation path when explaining a shared ion
status: open
since: 2026-12-12
pitch: Model the measured yield of an ion by integrating whole sets of broken bonds and both charge destinations before comparing rival structures.
---

# Retain each complete fragmentation path when explaining a shared ion

## Claim

Two isomers can offer the same product masses and exactly the same atoms at plausible endpoints yet pair those atoms differently in each possible reaction. A union of site flags forgets which assignments coexist. Sum reaction intensities over complete oriented paths, retaining each cut's retained and lost atoms jointly through a nonlinear interaction. Let each path have its own energy, charge, transfer and calibration response. Condition the final odds on what competing molecules would predict at the same measured ion, including weak peaks and an explicit unrelated background. Learn where multiplicity signals higher yield and where several paths merely describe the same accessible product.

## Attempts

### 2026-12-12: Joint event partition over directed paths

[Atom events](../experiments/2026-12-12_discovery_atom-events.md) integrates complete reaction energies on the same leading competitions as atom-contest.

Failure locus: pending.

### 2026-12-12: Chemical weighting and path identity

[41565/83](../experiments/2026-12-12_discovery_atom-events.md) internal .86036 vs separate .85899 vs count .82621. Pairing adds little under current aggregation. W1 +.00021 [−.00308,+.00289], NP500 −.00924.

Failure locus: training-signal. Few K1/K2 pathways with the same mass may require disambiguation on mixed catalogue training. The weighting gain on held FIT did not carry through to a convincing improvement on v13's choices.

### 2026-12-12: Three simultaneous cuts

[Triad](../experiments/2026-12-12_discovery_atom-triad.md) prices complete three-cut reactions by retained and expelled atom sets, projected separately by number of lost components.

Failure locus: pending.

### 2026-12-12: Three-cut read

[41592](../experiments/2026-12-12_discovery_atom-triad.md) K3 prospective update +.00775, same model removing K3 costs .00302. On W1 and NP500, added scores −.00339 and −.01036. Separating the joint channels costs less than .001 on four of five.

Failure locus: comparison. More simultaneous cuts improve the internal likelihood but the prior and proposal mismatch persists. Which products carry information on matched incumbent alternatives remains open.
