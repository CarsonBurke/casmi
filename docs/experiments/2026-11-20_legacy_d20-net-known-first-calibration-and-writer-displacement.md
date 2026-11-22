---
date: 2026-11-20
line: legacy
arm: d20-net-known-first-calibration-and-writer-displacement
status: legacy
result: assumed .33 absence: W1 minus known-first +.010 = gross C3 writer credit .02154 minus displacement .01154; release archive native RR .11770 vs .0684-.0685 present-truth displacement on C3 <.7
topics: c3-absent-truth, eval-protocol, decision-layer-2q
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 17264 at b2b89c7b
---
### D20 · Net known-first calibration and writer displacement (2026-11-20)

The board comparison is W1 minus known-first = +.010. Keeping writes
earns gross C3 reciprocal-rank credit and displaces some present truths.
Known-first minus W1 has the opposite sign. The offline present-truth
term is the reciprocal rank restored by the actual demotion.

| At assumed .33 absence | Gross C3 writer credit | Present displacement | W1 minus known-first |
|---|---:|---:|---:|
| Fitted with the .484 stand-in | .02154 | .01154 | +.01000 |
| Fitted with the weight-2 stand-in | .02274 | .01274 | +.01000 |
| Unattenuated C3 <.7, .484 present term | .08741 | .01154 | +.07587 |
| W0 transfer on C3 <.7, .484 present term | .03741 | .01154 | +.02587 |

The first two rows reconstruct the board by construction. The W0
cross-probe prediction is .01587 above the point result, inside the
registered .025 board-noise scale. Transporting the .017–.029 offline
C2 displacement endpoints gives a .02139–.02943 required gross
writer-credit sensitivity at the same assumed .33 absence. The
different scenarios preserve the uncertainty in hidden prevalence
and transport.

The cached writer benchmark now reports gross C3 writing credit by
band, C1/C2 truth displacement, uplift and net separately. Against
independently ranked stock alone, the release archive contributes
.11770 conditional native RR in C3 below .7 and incurs .06840–.06850
conditional present-truth displacement. Those terms each have their
own population denominator. The standalone F0 comparison is not an
issued .510 order. For new writers the paired transport projects both
absent credit and present net against the archive under the same
assumed mix. Literal served-list gains and losses remain in the
separate paired issuer read.

Refreshed only the scalar reports from the sealed rank and historical
probe rows. The refresh took .024 scoped CPU-s, .185 GiB RSS and
.083 GiB anonymous. Judge and ranking hashes stayed fixed. Zero GPU.
[Net calibration](data/tmp/writer_yardstick_20261120/calibration.json) ·
[Standalone gains and losses](data/tmp/writer_yardstick_20261120/release512.json).

