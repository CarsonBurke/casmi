---
idea: cleavage-opportunity
title: Separate evidence for a structure from the number of chances it has to explain an ion
status: open
since: 2026-12-12
pitch: Infer how much observed ion likelihood a drawing could accumulate by chance through its exposed bond, charge, ring and rearrangement channels.
---

# Separate evidence for a structure from the number of chances it has to explain an ion

## Claim

A spectrum is evidence against a drawing that has many eligible fragmentation routes but explains few discriminating peaks. It need not be evidence against a ring simply because a bridge index cannot represent ring-opening fragments. Infer a distribution over intrinsic fragmentation propensity and unrepresented chemistry conditional on the graph and acquisition. Marginalize the likelihood of a censored scan over unobserved ions, competing assignments and multiplicity. Compare each observed ion to a matched opportunity process, conditioned on available sites, nuisance losses, assignment quality and prior support among competing structures. Charge background support once for every genuine measurable ion, regardless of how many times the search encountered that explanation. Learn how the difference between chance and observed support changes with topology, energy and the concentration of intensity, including what the current fragment representation could not have captured. Use the same construction on concealed and indexed molecules. The combination can increase acceptance of a real ring while rejecting a chain that has many more cleavage paths.

## Attempts

### 2026-12-12: Leave-one-candidate-out opportunity corrections

[Fixed likelihood exposures](../experiments/2026-12-12_discovery_cleavage-opportunity.md) examine whether a candidate's excess expected support predicted only from competitors and its opportunity count accounts for topology shifts in the frozen physical reader.

Failure locus: pending

### 2026-12-12: 39082/39085 paired answer

[Saturated chance correction](../experiments/2026-12-12_discovery_cleavage-opportunity.md) using integrated rate improved historical conditional NLL 3.408→3.242. Mixed joint RR moved .51083→.51802 [−.00643,+.02081] and supplied RR +.00021 [−.00106,+.00147]. Saturating raw cuts moved +.00006 historical. More than half of the NP250 +.035 gain came from the previously identified nine top-one reversals. Three were restored and six remained below first. Severe macrocycle failure row 453 moved fifteenth to thirteenth.

Failure locus: inputs. Treating a peer's ability to explain a peak as chance conflates true shared structural evidence with repertoire coverage, and rare hits favored rivals in historical menus but favored truth on supplied inventories. Conditioning on learned integrated rate improved calibration while penalty direction still reversed when the target had more possible cleavages than its rivals. An intrinsic process should learn what chemistry was left unrepresented, vary its allocation over acquisitions and infer a support baseline independent of which search policy supplied the alternatives.

### 2026-12-12: Match the spectrum and target across peer inventories

[Peer shift](../experiments/2026-12-12_discovery_cleavage-peer-shift.md) holds the true drawing's observed peak identities fixed across the old retained 41 and the products gate's 128. Exact finite-sample draws and matched Morgan distributions test whether background estimates can transfer if calibrated on search rivals.

Failure locus: pending

### 2026-12-12: Same acquisitions under changed searches

[39167](../experiments/2026-12-12_discovery_cleavage-peer-shift.md) measured +4.234 [3.468,5.000] expected rare truth peaks for twenty peers from raw products vs old menus across 509 common answers and 8,086 jointly supported peaks. Matching competitor similarity bins attenuated the gap by 59% overall and 92% on NP250. The excess support of high-cut NP rivals survived even on products.

Failure locus: comparison. A rate or rarity calibration measured on a historical roster enriched in close rivals cannot be assumed to transport to the broader retrieval policy. Match the deployed search's chemistry when learning any statistic based on the competitors. Keep testing intrinsic rate calibration separately.

### 2026-12-12: Uncertainty about an acquisition's active fragmentation

[Observed products](../experiments/2026-12-12_discovery_products-opportunity.md) transfer the fixed chance estimates, profile the learned weights and integrate over uncertain reaction efficiency with both graph-conditioned and common foreground odds. The physical incidence and query are held fixed.

Failure locus: pending

### 2026-12-12: Secondary activity and competition

[Path opportunity](../experiments/2026-12-12_discovery_path-opportunity.md) extends the fixed electronics of the likelihood to posterior uncertainty over primary vs secondary activity in the independent reader.

Failure locus: pending

### 2026-12-12: Integrated hazard on observed products

[39259/80](../experiments/2026-12-12_discovery_products-opportunity.md) measured a saturated exposure effect of +.00526 prospective and +.00444 historical vs the earlier paired physical head, but +.00025 and −.00025 vs a trained smooth hazard. Common activity uncertainty lowered its scores .00477/.00463. Targets above and below rival cut counts move oppositely. Erasing local environment cost about .021 independently on either rates or marks prospectively.

Failure locus: objective. The learned K1 likelihood already adjusts for a large part of candidate-specific absence. A shared uncertainty prior still misses acquisition variation and the direction of errors varies with topology.

### 2026-12-12: Where activity pays in K2

[39347/48](../experiments/2026-12-12_discovery_path-opportunity.md) measured +.00836 historical mixture for common activity integration and −.00126 prospective. Holding prior formula mass fixed reduces the historical improvement to −.00152. Historical heavy NLL for the correct formula falls from 1.670 to .844, with conditional structure NLL 1.821→1.691. Five of seven lost heavy firsts chose the wrong formula.

Failure locus: training-signal. A model trained mainly among near isomers can learn conditional structure evidence with poorly calibrated overall activity across chemically dissimilar formulas. Train activity and paths with both kinds of alternatives.

### 2026-12-12: Learn the correction per product

[Path orbit](../experiments/2026-12-12_discovery_path-orbit.md) learns the effective multiplicity in opportunity and in observed mark densities.

Failure locus: pending

### 2026-12-12: Shared yield uncertainty for grouping

[Portable conditional pricing](../experiments/2026-12-12_discovery_path-marginal.md) separates shared uncertainty in the amount of signal from localization among structures, using the same physical model exactly once.

Failure locus: pending

### 2026-12-12: Portable formula and structure probabilities

[39614](../experiments/2026-12-12_discovery_path-marginal.md) replayed all conditional prices and the formula-only marginalization exactly for 288,676 retained slots across both exposed rosters. The two channels share a single reader pass. The FP64 differentiable expression matched to 1.07e−13.

Failure locus: none. This verifies implementation precision on the original issuance. It makes no further transfer or board claim.

### 2026-12-12: Measured sensitivity of mark and rate treatments

[39564](../experiments/2026-12-12_discovery_path-orbit.md). Learnable exponents for opportunities alone .151 and .137, adding mark embeddings .107 and −.012. Paired raw shift −.000122 [−.00406,+.00381]. Redundancy information may already reach the score through summed event mass. The larger historical shift is in formula totals. Conditional training never compares their probabilities.

Failure locus: negatives
