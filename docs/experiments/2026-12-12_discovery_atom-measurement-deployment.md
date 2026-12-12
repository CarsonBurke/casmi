---
date: 2026-12-12
line: discovery
arm: atom-measurement-deployment
status: completed
result: "41322/29 all 70,662 B4 rows have aligned physical and decoder inputs, max 629 tokens. 125 of 3,112 N-free owners lack a precursor match at max(.002 Da, 10 ppm), 78 lack one at .1 Da. Deployment only."
topics: architecture, training-recipe, instrument-shift, data-sources
code: scripts/discovery/atom_measurement_deployment*.py, tests/test_atom_measurement_deployment.py
scratch: data/tmp/discovery_atom_measurement_deployment_20261212/
---

## 2026-12-12 · Preserve all permitted B4 physical positives

Records searches 39308, 39679, 39766, 40019 and 41290 found [nitrogen coverage](2026-12-12_discovery_nitrogen-coverage.md), [carrier contradictions](2026-12-12_discovery_carrier-polarity.md), [deployment custody](2026-12-12_discovery_deployment-measurements.md), [39766 and 39810](2026-12-12_discovery_deployment-menu.md), [assignment](2026-12-12_discovery_measurement-assignment.md) and [uniform sampling](2026-12-12_discovery_atom-uniform.md). 39308 counted 11,781 N-free B4 owners before custody. 39703 blocked whole contradictory components, covering both signs and earlier guards, so 39714 supplies only 3,112 of these. Of these 39810 retained 2,040 with rivals, leaving out 565 indexed pruned, 493 unindexed and 14 retained without rivals. [Joint atom and ion training](../ideas/atom-ion-foundation.md) needs the physical positive for all of these roles when the separately authorized drawing reader can resolve it.

Bind exactly the 39714 detached anonymous B4 projection, existing 39735 sparse decoder inputs, 39766 menu and 39783 assignment receipt. All input arrays on the 70,662 owner axis without conditioning on survival, chemistry or score. No reissuance of signed ancestors, no protected exposure, no label bytes, no altered carrier, no new models or ranks. The consumer reads the required signed columns in place and exposes only acquisition and decoder fields. Keep this production-only supply separate from FIT and all exposed diagnostic measurements. Expect all 383,119 scans and 65,575,616 peaks plus 36,428,080 sparse tokens to align, and at least one token below 49,152 on each owner.

Investigate whether the deposited precursor supports the approved composition and adduct within max(.002 Da, 10 ppm) as in 39679. Forecast >95% scan agreement and >90% N-free owners with any agreement. Inspect residual isotope-sized errors and CE missingness. These checks cannot resolve isomeric label fidelity. 40019 observed .4965 close N-free assignment on 1,009 pairs but [40203](2026-12-12_discovery_branch-mass-contrast.md) measured .8289 directional vs .4925 Structure on 266 carrier-matched N-free O-rich exchanges. Keep every authorized row regardless of technical agreement.

Fixtures via cpujob 1 CPU 2G 19s, .0015 CPU-h/.65 GiB RSS vs .0007/.42 GiB imports. Issue and authenticate via cpujob 1 CPU 3G 26s, .0025 CPU-h, 1.8 GiB RSS/1.65 anonymous vs .001 CPU-h and 1.46 GiB resident minimum from .75 GiB detached physical, .27 sparse and runtime. Measure real loading and alignment separately. Avoid re-encoding 65.6M peaks, materializing the 415 MiB 96-ion tournament summaries or uploading a GPU model. Retain just a signed receipt.

### 2026-12-12 · Relative custody paths

41318 passed the precursor fixture and refused the absolute test directory in the decoder fixture. Test relative paths from a temporary working directory as the production reader requires. Repeat with the same fixture budget. No changes to the reader.

### 2026-12-12 · First issue and sensitivity prediction

41320 passed both fixtures in 1.58s, .40 GiB anonymous. 41322 issued [64b45d53](../../data/tmp/discovery_atom_measurement_deployment_20261212/receipt.json), binding both immutable projections and the ordered menu and assignment receipts. All 70,662 owners have at least one fine token, maximum total sparse decoder width 629 vs FIT 626. 1.90 process CPU-s, 1.07 scoped CPU-s, 1.70 GiB RSS / 1.37 sampled anonymous. Load .608s, sparse alignment .463s, aggregate precursor check .016s. No new per-owner arrays written.

| Stratum | Owners | ≥1 precursor consistent | All consistent | Scans | Consistent scans | Missing positive CE | Negative scans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 70,662 | 70,223 | 69,828 | 383,119 | 379,949 | 34,868 | 112,779 |
| N-free | 3,112 | 2,987 | 2,888 | 15,136 | 14,150 | 7,502 | 5,810 |
| N-free ≥4 O | 2,614 | 2,520 | 2,446 | 11,704 | 10,979 | 6,629 | 3,926 |

65 scan failures lie within one positive isotope step of the precursor, none on the N-free rows. Both forecasts held. Records search precursor consistency found 39679 as the direct antecedent, no residual audit on this post-guard release. On independent authenticated adapter load, distinguish small instrument offsets from gross mismatch on the 125 N-free owners with no matching precursor. Predict at least half have a scan within max(.01 Da, 50 ppm), fewer than 20 have any opposite-sign fit under 39679 precision. Compare same-sign alternative and opposite-sign fit using the exact same registered vocabulary. These alternatives have more trials, can share nominal mass and cannot imply relabeling. Keep the same unconditional issue. One CPU 3G 17s .0012 CPU-h/1.8 GiB RSS vs measured 41322 floor .0005 CPU-h/1.70 GiB. Report aggregate only, no new arrays.


### 2026-12-12 · Independent adapter readback

41329 authenticated [the production-only consumer](../../scripts/discovery/atom_measurement_deployment.py) from its release pin and original signed columns. 1.66 process CPU-s, .83 scoped CPU-s, 1.71 GiB peak RSS and 1.09 sampled anonymous. Of the 439 owners with no precise precursor match, 161 have one at max(.01 Da, 50 ppm), 203 at .1 Da. Of the 125 such N-free owners, only 36 and 47 do respectively. The small-offset forecast missed. Same-sign carrier alternatives fit at the original tolerance for 21 of 439 and 17 of 125. Opposite signs fit two overall, both also explained by same-sign alternatives, and zero N-free. Neither carrier reassignment nor blanket rejection follows from these diagnostics. There is more residual mass disagreement on N-free owners. Even a perfect formula match cannot establish that the supplied isomer is correct.

Use `atom_measurement_deployment.load()` to obtain the physical table and sparse decoder target in original owner order. The [pin](../../scripts/discovery/atom_measurement_deployment_release.py) binds the approved inputs, and the 2,892-byte receipt is the only new product. Filtering on an accepted offer would erase hard examples before training. Compare any robustness treatment against the full positive supply. No protected measurement, grade, public score or label bytes entered this adapter.
