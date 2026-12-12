---
date: 2026-12-12
line: discovery
arm: physical-centers-read
status: completed
result: "40436 TRAIN Enveda strong positive 85,831. Product and metadata median absolute errors .770→.354mDa and .720→.187. Reconstructed 986,652 direct and loss ticks, zero discrepancies."
topics: inverse, architecture, formula-adduct
code: scripts/discovery/physical_centers_read.py
scratch: data/tmp/discovery_physical_centers_read_20261212/
---

## 2026-12-12: Observe the inferred shift and independently reprice the real signed masses

Searches for adduct polarity, carrier electron, isotope transport and precision calibration found [39838](2026-12-12_discovery_path-isotope.md), [39856](2026-12-12_discovery_acquisition-regime.md), [40266](2026-12-12_discovery_precision-mechanism.md) and [40350 and 40357](2026-12-12_discovery_physical-centers.md). The synthetic direct/complement signs pass in both polarities with physical and alternate carriers. The ranking objective alone pushed the fitted product displacements in the wrong direction on 85,831 strong positive Enveda anchors. A regression-only location head directly uses signed targets. Determine if it recovers the center and improves the calibrated score on assigned anchors in the same domain.

Use the exact 8,192-owner TRAIN cohort and the assignments of [40266](2026-12-12_discovery_precision-mechanism.md). Compare detached Physical against Width and the frozen version with shifts omitted, with resolution omitted and with both omitted. Report the same sampled true-anchor and same-inventory distinct-rival margins. This read is conditional on each measured assignment. No raw offer grading or owner NLL here. Include separate [M+H]+ and [M−H]− estimates because a proton or electron counting error would have opposite sign. Predict at least +.005 nats from enabling shifts on positive strong Enveda products and reduced median metadata absolute error. Test the [Physical prediction](2026-12-12_discovery_physical-centers.md) of mean positive product displacement +.35 to +.65 mDa and metadata +.4 to +.9.

In the same verified archive, use the exact top true slots on that cohort plus the remaining reached slots with at least one selected isotope. Independently calculate each product inventory from directed endpoints using 39838. Apply signed carrier and electron and distribute declared heavy shifts according to each signed event. Require every unclipped product and complementary residual to agree within tick and float32 transport accuracy. Report coverage independently by channel, charge and presence of isotopes. The raw measurement is stored before isotope subtraction. Include a counterfactual removing the signed electron and predict it mismatches every tested ordinary ion by about 55 ticks. This tests labeling and arithmetic internally, independently of what the instrument measures.

Fixtures 2 CPUs 3 GiB cap 45s .004 CPU-h and .8 GiB anonymous vs .5 imports. Signed full sparse read 4 CPUs 7 GiB cap 84s, estimate .014 CPU-h, 2.6 GiB anonymous / 6.0 RSS vs 1.90 and 3.45 in 40266. Minimum .006 CPU-h for authenticated metadata plus directed true-slot lookups and ~1.5M measured assignment checks, 1.6 GiB archived read and signed scan payload. Probe representative initial block inside the read; retain aggregate results only.

### 2026-12-12: Signed calibration recovers the observed center

40426 passed three fixtures including a deliberately wrong electron and the M+2 retained isotope. [40436](../../data/tmp/discovery_physical_centers_read_20261212/fit.json) SHA 21b2660b3d039dce89fc7afdf463857da7be175bdf1d040aa820ce5d619fa56a. Reconstructed 50,254 negative and 189,106 positive K1 assignments, 149,133 negative and 598,159 positive K2 assignments. All 986,652 signed direct and complementary residuals agree to half a stored tick. Removing the signed electron disagrees on every assignment. None reached a rail. Maximum difference between the independently rounded direct-plus-loss sum and the observed metadata residual was 11.06 ticks (0.111 mDa), above a one-tick assumption because the stored measured product, loss and metadata have separate float32 roundings. Metadata regression uses the signed tick sum. No true placement among all 65,960 reached FIT owners used any heavy parent isotope, so only synthetic isotope parity is established on true placements. This scope excludes rival offers, where heavy states occur.

| Strong unique products | N | Median measured product / metadata mDa | Mean inferred product / metadata mDa | Median absolute product error | Median absolute metadata error | Δ conditional log-density from fitted center, width held |
|---|---:|---:|---:|---:|---:|---:|
| Enveda positive | 85,831 | +.50 / +.72 | +.5225 / +.7164 | .770→.3543 | .720→.1872 | +.08995 |
| Enveda negative | 18,802 | −.01 / +.25 | −.0090 / +.2586 | .620→.6112 | .280→.1905 | +.00447 |
| Other positive | 102,886 | −.10 / .00 | −.0605 / +.0508 | .220→.1536 | .030→.0590 | +.02384 |
| Other negative | 34,209 | −.56 / +.01 | −.5049 / +.0216 | .690→.2686 | .030→.0544 | +.26583 |

The strong positive Enveda protonated subset has 84,336 observations and predicted shifts +.5234/+.7207 mDa. The 1,495 remaining carriers have median absolute product error 5.43→5.37 mDa vs .76→.346 in the protonated subset. This carrier difference survives the explicit charge accounting check and may reflect weaker support. Deprotonated Enveda negatives (17,075) show median absolute errors .590→.589 product and .290→.184 metadata. The other-source groups have much lower uncorrected metadata errors. The learned correction worsens both, despite improving fragment scores. Enveda-180 is a proxy for tims-like acquisition. No test calibration or origin label enters the model.

In positive Enveda the Physical head puts .9666 probability on the broad direct component vs .5013 on [40266](2026-12-12_discovery_precision-mechanism.md). Disabling both center and width gives .9984 mean conditional log-density, center only 1.0538, width only 1.0680 and both 1.1579. The center effect is +.0554 without fitted width and +.08995 with it. Against 8,020 distinct unambiguous rival signatures the mean margin changes 2.7535→2.7889 when activating fitted center, while preference moves only .7900→.7910. The [independent grades](2026-12-12_discovery_physical-centers.md) test ultimate relevance.

4 CPUs, 30.63 CPU-s in scope, 1.93 GiB anonymous and 4.46 GiB mapped RSS. 7.32s setup, 7.80s independent arithmetic, .66s sparse slot extraction, 3.56s response including .065s first block. Output aggregates only.
