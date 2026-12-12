---
date: 2026-12-12
line: discovery
arm: physical-centers-read
status: running
result: unknown
topics: inverse, architecture, formula-adduct
code: scripts/discovery/physical_centers_read.py
scratch: data/tmp/discovery_physical_centers_read_20261212/
---

## 2026-12-12: Observe the inferred shift and independently reprice the real signed masses

Searches for adduct polarity, carrier electron, isotope transport and precision calibration found [39838](2026-12-12_discovery_path-isotope.md), [39856](2026-12-12_discovery_acquisition-regime.md), [40266](2026-12-12_discovery_precision-mechanism.md) and [40350 and 40357](2026-12-12_discovery_physical-centers.md). The synthetic direct/complement signs pass in both polarities with physical and alternate carriers. The ranking objective alone pushed the fitted product displacements in the wrong direction on 85,831 strong positive Enveda anchors. A regression-only location head directly uses signed targets. Determine if it recovers the center and improves the calibrated score on assigned anchors in the same domain.

Use the exact 8,192-owner TRAIN cohort and the assignments of [40266](2026-12-12_discovery_precision-mechanism.md). Compare detached Physical against Width and the frozen version with shifts omitted, with resolution omitted and with both omitted. Report the same sampled true-anchor and same-inventory distinct-rival margins. This read is conditional on each measured assignment. No raw offer grading or owner NLL here. Include separate [M+H]+ and [M−H]− estimates because a proton or electron counting error would have opposite sign. Predict at least +.005 nats from enabling shifts on positive strong Enveda products and reduced median metadata absolute error. Test the [Physical prediction](2026-12-12_discovery_physical-centers.md) of mean positive product displacement +.35 to +.65 mDa and metadata +.4 to +.9.

In the same verified archive, use the exact top true slots on that cohort plus the remaining reached slots with at least one selected isotope. Independently calculate each product inventory from directed endpoints using 39838. Apply signed carrier and electron and distribute declared heavy shifts according to each signed event. Require every unclipped product and complementary residual to agree within tick and float32 transport accuracy. Report coverage independently by channel, charge and presence of isotopes. The raw measurement is stored before isotope subtraction. Include a counterfactual removing the signed electron and predict it mismatches every tested ordinary ion by about 55 ticks. This tests labeling and arithmetic internally, independently of what the instrument measures.

Fixtures 2 CPUs 3 GiB cap 45s .004 CPU-h and .8 GiB anonymous vs .5 imports. Signed full sparse read 4 CPUs 7 GiB cap 84s, estimate .014 CPU-h, 2.6 GiB anonymous / 6.0 RSS vs 1.90 and 3.45 in 40266. Minimum .006 CPU-h for authenticated metadata plus directed true-slot lookups and ~1.5M measured assignment checks, 1.6 GiB archived read and signed scan payload. Probe representative initial block inside the read; retain aggregate results only.
