---
date: 2026-12-12
line: discovery
arm: carrier-polarity
status: completed
result: "39679 FIT sign conflicts 0 of 424,020. B4 320 across 178 owners, 55 supporting only deposited carrier, 161 supporting only opposite mode. Public native conflicts 6,086 across 1,886 owners."
topics: instrument-shift, data-sources, inverse
code: scripts/discovery/carrier_polarity.py
scratch: data/tmp/discovery_deployment_measurements_20261212/
---

## 2026-12-12 · Reported polarity against registered carrier

[39657](2026-12-12_discovery_deployment-measurements.md) halted at the acquisition sign check. The [reported field](../inputs.md) is the input to native physical copy closure, while the [deployed ion projection](../../scripts/discovery/rel_ions_encode.py) uses the adduct sign. A direct all-library metadata count found 6,086 contradictory signs across 1,886 physical owners, including 4,884 RIKEN scans reported positive with negative adducts. Records search on ionization_mode and adduct mismatch found no equivalent audit on this axis. [Omni coverage](2026-11-24_omni-np_v2-coverage.md) previously checked adduct packing. [Acquisition geometry](2026-12-11_v34_acquisition-geometry.md) measured precursor and collision energy retention.

The lead approved a count-only diagnostic on the fixed FIT pairs. Compare contradictory and internally consistent sign frequencies by public source, owner oxygen and nitrogen, registered precursor precision under the deposited carrier and any opposite-sign alternative in the fixed 22-adduct vocabulary. Use precursor consistency within 10 ppm or .002 Da to test whether metadata sign is a plausible simple annotation error. Check the approved B4 metadata and full physical inventory separately for upstream lineage. Never reassign signs to train on these rows or alter any FIT product. The test is informative even at zero FIT mismatches, since a mismatch within unrelated records can break same-polarity acquisition exclusion. Predict fewer than 200 FIT conflicts because Enveda dominates FIT, and >80% of conflicting B4 precursors agree with deposited carriers.

Run through cpujob with 2 CPUs and 4 GiB, 39s cap including import. Expect .002 CPU-h, .75 GiB anonymous, 1.6 GiB RSS vs floor .0009 CPU-h/.38 GiB resident for immutable hashes, three metadata scans, fits and recorded-sign closure. Fixtures with 1 CPU and 3 GiB, 33s cap, 4–8 CPU-s / .65 GiB vs .4 GiB import floor.

### 2026-12-12 · 39679 results

[Aggregate](../../data/tmp/discovery_deployment_measurements_20261212/polarity.json) `8e25cd07aba08192c2528c1a9c5dddf14c323996fbd59af663936b9ba496a82e`. FIT has zero active contradictions across all 424,020 records, although 27 represented owners have a contradictory sibling elsewhere. B4 has 320 conflicting high-resolution acquisitions touching 178 owners, 128 without nitrogen and 108 also carrying four or more oxygens. 223 GNPS, 45 MassBank, 34 MoNA and 18 RIKEN, all registered carriers. 55/320 agree only with deposited adduct, 161/320 only with a reported-sign alternative, and 104/320 neither. Failure of the >80% prior shows there is no reliable unilateral sign fix. The opposite-sign comparison also searched more potential carriers. On all 2,579,713 public records, 6,086 conflicts touch 1,886 owners including 1,551 N-free. Only 716/6,086 conflicts have high-resolution metadata.

[Corpus acquisition](../../src/casmi/data/corpus.py) computes precursor error under the recorded adduct, while the [physical copy matcher](../../scripts/discovery/deployment_recordings.py) groups by reported ionization mode. The public [inverse sparse features](../../scripts/discovery/refit_spectra_features.py) and [tuple reader](../../scripts/discovery/rel_ions_encode.py) both use adduct orientation. Keep existing FIT contrasts fixed. For future inputs, veto whole identity components with contradictions, and check both polarities for additional acquisition contact before release. 39676 both fixtures passed. 39679 used 1.02 CPU-s in scope, 2.23 CPU-s process total, 1.04 GiB RSS and .67 GiB anonymous.
