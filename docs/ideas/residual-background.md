---
idea: residual-background
title: Compete measured product masses against alternative causes of a precise match
status: open
since: 2026-12-12
pitch: Resolve each peak against calibrated candidate routes, accidental chemistry and broad clutter, conditioning on the measurement window and preserving all competing pathways.
---

# Compete measured product masses against alternative causes of a precise match

## Claim

A matched mass distinguishes ion compositions much more strongly than it distinguishes the bonds that made the ion. Treat a measurement as one event with uncertain cause. Combine all formation pathways leading to the same product. Compete them against causes of an accurate mass that carry little information about this structure, including a chemically plausible product shared by other routes and broad background. A calibrated residual density conditioned on precursor error and on which ions could enter the observation window makes the score comparable across precursor size and instrument precision. Infer noise mixtures, direction and shared drift from the acquisition. Route posteriors then feed their assigned fraction back to the responsible sites, allowing subsequent evidence to refine the physical explanation.

## Attempts

### 2026-12-12: Observation-conditioned competition of measured route masses

[Residual background](../experiments/2026-12-12_discovery_residual-background.md) compares locally normalized fine-mass likelihoods against broad clutter and a composition-aware null, preserving the shared observed signal and exposure integral.

Failure locus: pending

### 2026-12-12: Physical likelihood and nuisance readout fit

[39996](../experiments/2026-12-12_discovery_residual-background.md) lowered fourth-pass TRAIN FIT NLL from .91506 Cross to .90791 Flat and .89932 Chemistry. On 1,494,047 active observations the fused ratio and gradient matched independent Torch/FP64 calculations within 1.1e−6. Only 1,109 of 827,763,970 signed paths hit a residual endpoint. [40007](../experiments/2026-12-12_discovery_residual-background-grade.md) and [40008](../experiments/2026-12-12_discovery_observed-residual-background.md) expose matched controls and density erasures independently.

Failure locus: none

### 2026-12-12: Read the learned precision and unrepresented chemistry on real training exposures

[Residual mixture](../experiments/2026-12-12_discovery_residual-mixture.md) measures the circumstances in which a more accurate product can distinguish the strongest same-composition alternatives and the signed weight response to tims-like calibration.

Failure locus: pending

### 2026-12-12: Relative mass weighting and accuracy at transfer

[40059/60](../experiments/2026-12-12_discovery_observed-residual-background.md) found +.00491 / +.01070 raw RR versus Cross. The chemistry-aware background itself differs little from flat. [40090](../experiments/2026-12-12_discovery_residual-mixture.md) found fitted probability concentrated on the loss response for strong Enveda products, with nuisance mixing .046 positive and .007 negative. Shifting observed products and parent metadata coherently increases the mean conditional log-density +.0162 and +.0083 nats, but degrades other positives. Distinct errors between chemistry and acquisition demand scan-specific calibration and an explicit statement of the unresolved complementary residuals.

Failure locus: inputs

### 2026-12-12: Shared latent calibration within the observed pressure of competing causes

[Precision path](../experiments/2026-12-12_discovery_precision-path.md) fits a shared continuous scan shift and gain for the product and precursor axes using all admitted observations, plus anchor-specific width, reliability and chemical clutter. Evaluate directly against 39996 and 39963, then intervene on one mechanism at a time.

Failure locus: pending

### 2026-12-12: Disentangle absolute shifts from discrimination against nuisance chemistry

[Precision mechanism](../experiments/2026-12-12_discovery_precision-mechanism.md) checks whether the learned calibration matches actual product errors or serves primarily to suppress chemically plausible alternatives.

Failure locus: pending

### 2026-12-12: Precision changes can be misread as a calibrated measurement

[40266](../experiments/2026-12-12_discovery_precision-mechanism.md) recovered learned product/metadata centers of −.229/−.277 mDa for strong positive Enveda anchors against observed +.50/+.72 mDa. Estimated displacement by itself reduced mean conditional log-density in all measured groups. Resolution accounted for the local gain. The discriminative objective does not enforce agreement of charge likelihood with measured mass displacement.

Failure locus: objective

### 2026-12-12: Independent response read

[40269/70 and 40282/83](../experiments/2026-12-12_discovery_precision-path.md) found supplied receiver +.00311 [+.00111,+.00510] vs Chemistry, but only +.00030 vs fixed centers/width. Raw RR .73061/.50861 prospective/historical vs .72926/.51137. Historical retained NLL improved .21517. The apparent gain from full-scan information cannot be attributed specifically to estimated calibration.

Failure locus: objective

### 2026-12-12: Decouple measurement location from structure ranking

[Physical centers](../experiments/2026-12-12_discovery_physical-centers.md) estimates scan-shared product and metadata displacement against signed residuals of unambiguous measurements, preventing ranking gradients from turning calibration into a background discount. Compare the same learned response width without displaced centers.

Failure locus: pending

### 2026-12-12: Recover ion charge, isotope orientation and absolute shifts from the observed events

[Physical centers read](../experiments/2026-12-12_discovery_physical-centers-read.md) compares signed inventory-level residual arithmetic and reconstructed shifts after isolating the calibration loss.

Failure locus: pending

### 2026-12-12: The independent objective recovers the physical center

[40436](../experiments/2026-12-12_discovery_physical-centers-read.md) reconstructed all 986,652 signed product and loss ticks to within half a tick. On strong Enveda positive anchors, median absolute product and metadata error fell .770→.354 and .720→.187 mDa. Activating fitted centers raised mean log-density .08995 nats, while preference against 8,020 distinct unique rival masses moved .790→.791. No heavy true assignments occurred in this training set.

Failure locus: none

### 2026-12-12: Shift recovery and physical ranking have different limiting factors

[40434/35](../experiments/2026-12-12_discovery_observed-physical-centers.md) observed Δ+.00046/+.00043 prospective/historical raw products RR for independently supervised centers vs Width. The confidence prediction for high-drift exposures reversed. The local improvement from [40436](../experiments/2026-12-12_discovery_physical-centers-read.md) is consistent with many hypotheses sharing equivalent products and benefiting together. Current control scores are too close to select a new reader on this input alone.

Failure locus: inputs
