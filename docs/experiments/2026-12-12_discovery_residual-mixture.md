---
date: 2026-12-12
line: discovery
arm: residual-mixture
status: completed
result: "40090 TRAIN strong Enveda anchors .780 positive and .771 negative broad coverage. Fitted loss kernel .770 and .705, correcting +1.75 ppm adds .0162 and .0083 nats. Other positive loses .0177."
topics: inverse, architecture, formula-adduct
code: scripts/discovery/residual_mixture.py
scratch: data/tmp/discovery_residual_mixture_20261212/
---

## 2026-12-12: Is a calibrated product mass useful for the timsTOF assignment?

Searches for residual-background, tims, weight mass and residual density found [39996](2026-12-12_discovery_residual-background.md), [39804 and 39856](2026-12-12_discovery_acquisition-regime.md), [39482 Enveda FIT reference probes](2026-12-12_discovery_reference-portable.md), [39838](2026-12-12_discovery_path-isotope.md) and [40014/16](2026-12-12_discovery_residual-background-grade.md). 39996 fitted a per-measured-point noise mixture, reducing TRAIN loss. On supplied formulas, erasing the mass ratio costs .0372 RR but forcing uniform clutter alone costs little. A +1.75 ppm metadata correction improved positive-mode tims precursor errors in 39856. Direct product residuals, alternative ion effects and the learned acquisition response require a distinct measurement.

Inspect authenticated [39996](2026-12-12_discovery_residual-background.md) weights and the signed [39825](2026-12-12_discovery_fit-routes-two.md) training observations, with [39788](2026-12-12_discovery_fit-routes.md) TRAIN labels linked by the same contract. No development labels, reserve, test or decision changes. The Enveda-180 designation is a proxy for the timsTOF regime as used in 39482. It conflates instrument and source. No source label enters any likelihood. Separate polarities. Use only true placements previously reached in the signed menu. For each, select the highest catalogue prior non-answer of the same molecular inventory when present. Count the signed outcome classes across K1 and K2. Among measured anchors between 10% and 80% of parent m/z, positive power, same measured carrier and without heavy labels, measure retained abundance, no possible route, multiple signed mass pairs and exact mass alias with the rival. Report also high-intensity anchors (≥1% of power). A signed unique ion has one non-clipped measured direct and loss pair across all paths. It need not be a genuine fragmentation of that candidate.

Read the learned noise and background probabilities using their production acquisition features. Use up to 4,096 evenly spaced reached owners per source presence, with one unambiguous rival carrier assignment on the shown peak. Predict a substantial common-drift mixture (≥.20) for timsTOF positive peaks. Expect narrow or drift channels to carry >.50 on repeat or high-power products. Predict rival mixing <.20 on high-power unambiguous products, because a matched ion with low background appears to reward detection. Evaluate the learned mixture over direct narrow, direct broad, loss and drift. For fixed signed residuals probe the change in product density from +1.75 ppm parent and product displacement and from additive metadata/peak displacement (+.70/+.57 mDa positive, +.24/+.08 negative). Hold the measured mass admission window fixed. In each component change the putative source center, accounting for both shifts: direct product displacement, loss centered at observed parent residual minus metadata displacement plus product displacement, fractional drift interpolating between them. Assess log likelihood against uniform and the fitted mixture over measured signatures. Measure the initial discrimination that remains between two individually plausible but distinct signed masses. Hypothesize a positive correction buys ≥.03 nats on average over unambiguous high-power tims positive anchors, ≤.01 on negative, and fewer than 10% of shared high-power unique masses are different enough for this change to distinguish isomers. Probe sign and magnitude without claiming molecular accuracy.

CPU only. Unit fixtures 3 GiB 2 CPUs 40s (.003 CPU-h, 1.0 GiB mapped .6 anonymous vs .45 imports). Real signed read with concurrent archive verification on 4 CPUs under cpujob, 7 GiB cap and 94 s, estimate .028 CPU-h and 3.0 GiB anonymous, ≥6 GiB mapped RSS. Minimum .005 CPU-h and 1.5 GiB anonymous verification plus two sparse slots per owner, ~8M candidate-peak comparisons, ≤75.5M coincidence comparisons and two fitted mixtures. Profile initial disjoint windows during the full diagnostic. Aggregate report only.

### 2026-12-12: Exposure is incomplete and most shared products coincide in mass

40087 passed three fixtures for calibrated drift, censored and repeated signatures and learned density. 40090 [FIT-only report](../../data/tmp/discovery_residual_mixture_20261212/fit.json) SHA 59459d34. Reached 65,960 of 70,902 FIT owners, 65,889 with another same-inventory structure. Every such rival shares the true placement's entire carrier profile. Reached observations only.

| Measured strong anchors (≥1% of scan power, 10–80% of precursor mass, supported declared ordinary carrier) | N | Any true path | True path power | One signed mass | Truth-only support | Rival-only support | Exact tie given both unique |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda positive | 1,880,979 | .7800 | .8829 | .5764 | .1450 | .0528 | .8666 |
| Enveda negative | 428,928 | .7713 | .8854 | .5634 | .1489 | .0528 | .8524 |
| Other positive | 638,229 | .7626 | .8618 | .5647 | .1696 | .0587 | .8370 |
| Other negative | 219,408 | .7589 | .8242 | .5291 | .1546 | .0442 | .8528 |

Power includes only those retained anchors, normalized by scan power before pooling. Truth-only and rival-only fractions use the eligible subset with both offers present. Among all jointly supported strong Enveda anchors, .0852 positive and .0923 negative have different unique signed pairs. Among just the doubly unique subset, .1334 and .1476 differ, above the <.10 forecast. Across all Enveda anchors including low power and near-parent ions, .6923/.6353 matched a true path. Unmatched ions include precursor survivors, chemistry outside the two-boundary support and clutter. These counts alone cannot separate them.

The following uses 8,192 evenly spaced reached owners, half with Enveda measurements present. Apply the trained mixture to the observed source and coincidence channels. Show only strong, unique and uncensored product assignments on the true structure.

| Strong matched group | N | Product median mDa | Parent median mDa | Direct broad | Narrow | Fractional drift | Loss | Uniform | Nuisance mixing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda positive | 85,831 | +.50 | +.72 | .160 | .006 | .054 | .770 | .011 | .046 |
| Enveda negative | 18,802 | −.01 | +.25 | .160 | .004 | .121 | .705 | .010 | .007 |
| Other positive | 102,886 | −.10 | +.00 | .112 | .003 | .041 | .834 | .010 | .009 |
| Other negative | 34,209 | −.56 | +.01 | .099 | .001 | .063 | .827 | .010 | .001 |

Common drift and narrow product responsivity were far below forecast. Most fitted probability went to the loss kernel with its center at the observed precursor deviation. This weight is learned by a structure discrimination objective. Individual components overlap, so it is not a probability that the actual mass arose in that mode. A +1.75 ppm product and metadata displacement under the learned mixture improved mean log-density against uniform by +.0162 and +.0083 nats on Enveda positive and negative respectively. The precommitted additive centers bought +.0187 and +.0115 nats. Neither reached +.03 on positive mode. After the fitted competing background the corresponding gains were +.0123/+.0080 proportional and +.0154/+.0111 additive. On other positive acquisitions unadjusted log-density was higher by .0177 and .0316. On the 8,020 strong positive Enveda anchors with both unique and different chemistry, mean true minus rival log-ratio was 2.6627, 2.6843 and 2.6738 nats. These local shifts do not measure the net score after route reliability, exposure, query weighting and competition. Source- and scan-dependent drift and chemical ambiguity remain separate challenges.

Four CPUs 28.70 CPU-s, 6.65 GiB mapped RSS and 2.09 GiB anonymous. 5.74s authentication, 6.01s sparse read including .61s first window and 2.59s weight probe with .035s first block. No fitted update or validation evaluation.
