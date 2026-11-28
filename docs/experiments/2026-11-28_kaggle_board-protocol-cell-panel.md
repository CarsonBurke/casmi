---
date: 2026-11-28
line: kaggle
arm: board-protocol-cell-panel
status: completed
result: 'Host-median W1 timsTOF scenario infers 11.13% heavy (placeholder 0/400, same-protocol NP examples 33/250); historical .498→.510 nominal +.01777 [.01308,.02349], robust public-mixture CI [0,.03608] fails positive-lower-bound gate.'
topics: board-probes, dev-panels, eval-protocol, kaggle-serving
---

## 2026-11-28 · Protocol-cell release gate

Prediction before replay: visible train-copy acquisitions place no weight on heavy
molecules, while the host median scenario and the same-protocol NP set place
material weight there. The historical .498→.510 change should remain positive
under the nominal host-median scenario. Its public-mixture envelope may cross zero
because the gain is concentrated in Enveda-like cells. Test an identical-arm null
and a synthetic mass reversal to verify that the gate requires a positive lower
bound across the declared mixtures.

Use paired issued-answer RR over all 2,750 frozen W1 queries, complete signed
families, and the existing .510 probe weights. Use archived public host metadata
and same-protocol examples alongside the visible placeholder. Keep H2 sealed.
CPU minimum is one projection of scan metadata, one gather of CE and 10,000
family draws over six blocks. Expected under 12 CPU-s and 0.65 GiB peak anon.

### Measured panel and release decision

| Acquisition source | Queries / scans | Median neutral mass | ≥550 Da | Median scans / molecule |
|---|---:|---:|---:|---:|
| Visible training-copy file | 400 / 1,213 | 328.19 Da | 0 / 400 | 3 |
| Same-protocol NP examples | 250 / 1,184 | 354.20 Da | 33 / 250 | 4 |
| Frozen W1 timsTOF subset | 1,250 / 3,384 | 332.16 Da | 33 / 1,250 | 3 |

The archived official description gives about 400 scored molecules,
about 1,500 scans, 1–16 scans per molecule with median 3, all on timsTOF.
The reported full-set neutral-mass range is 157–1,159 Da, with median
348 Da. That bounds its ≥550 Da share at 50%. Per-query scored metadata
and the public slice's mass proportions remain unavailable. The visible
spectra are exact training copies. The same-protocol NP examples were
selected for common chemistry. Their .132 heavy share is a reference
measurement. The historical 34.7% sign crossing applied to H2's
MultiplexHeavy **cohort**, which contains Orbitrap conjugates. The
cohort effect does not identify a change of sign at 550 Da. This work
uses only the already-published H2 aggregates.

The primary read keeps W1 queries with a timsTOF-only acquisition domain.
This retains **56.8%** of the original probe weight and drops all of
W1's `pub` pool. Preserve the probe-weighted contributions of
`(source, C1/C2/C3, archived PubChem presence)` within each C1/non-C1 and
mass block. The host-median scenario rakes to C1=.18 and half the mass at
or below 348 Da. It gives **11.13% heavy** and query-weight ESS 384.6.
It inherits the archive's relative support above 348 Da. The
all-instrument read provides a sensitivity check on the W1 chemistry
composition. Scan count, adduct, polarity, CE coverage and peak count
are profiled for comparison. The board lacks matchable per-query
margins for those dimensions.

The 95% envelope merges paired family-bootstrap draws across C1=.13–.22
and arbitrary public mass-band shares separately in C1 and other
queries. This avoids inferring a public-heavy fraction from the
full-set median. The timsTOF heavy blocks have four C1 families and
21 non-C1 families, entirely from `np`. Report the gate as conditional
on the supported cell distributions. Existing probes do not identify
all chemistry or acquisition differences within them.

On archived .498→.510 outputs, the timsTOF placeholder scenario reads
Δ **+.02196 [.01694,.02799]**. The host-median scenario reads
**+.01777 [.01308,.02349]**. The public-mixture envelope is
**[.00000,+.03608]**, so the strict gate rejects the historical positive
board move. The replay demonstrates the cost of guarding the unidentified
heavy share. Tests recover both a uniformly positive effect and a mass
reversal, and reject a tied arm. Profile plus both paired reads used
about 1.7 CPU-s and 0.44 GB sampled anon in a shared scope.

`scripts.kaggle.protocol_panel --require-pass` requires a complete
paired issued-RR tape and exits nonzero unless the instrument-matched
mixture lower bound exceeds zero. For a release, bind each tape to the
exact v7-fix (.518) control, same acquisitions and candidates where
applicable, and one changed component. The archived pair tests only the
forecasting method. No v8 component has a passing tape on this gate.
H2 stayed sealed. The remaining 59026911 attribution retry 28576 was
cancelled before admission.

[Panel report and input digests](../../data/tmp/kaggle_v8_20261128/protocol_panel/report.json)
