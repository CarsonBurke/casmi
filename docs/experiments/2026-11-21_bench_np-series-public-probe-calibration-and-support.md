---
date: 2026-11-21
line: bench
arm: np-series-public-probe-calibration-and-support
status: unknown
result: unknown
---
## 2026-11-21 · NP-series public-probe calibration and support

Pre-registered that matching width would leave both scores misaligned,
that the archive annotation and obscurity mix would reduce the
NP-series popularity read, and that an NP-only .119 popularity stress
read could coexist with a wide range of inverse scores. Upper price
60 CPU-s, .8 GiB anonymous, zero GPU. The final receipt, including
input hashing, used 5.88 CPU-s, .262 GiB anonymous peak and 1.465 GiB
total cgroup peak including file pages. [Predictions](data/bench/series-guard/board-sensitivity-v1/PREDICTIONS.md) ·
[Calibration and inputs](data/bench/series-guard/board-sensitivity-v1/calibration.json)

The public board records .510 combined credit, .063 credit from
PubChem-absent truths, .390 credit on queries whose .510 head is
in COCONUT/LOTUS, and .119 for the historical prior-only release.
The first two masks yield score-bounded empirical query-share
intervals [.063,.553] for absent truths and [.390,.880] for NP heads.
The masks give .124 and .765 as shares of earned credit. The
8bfad7a posterior puts PubChem absence at .273 [.122,.469] under
untied deficits and .202 [.128,.302] under tied deficits, with
e180-like mass about .14 [.08,.23] under either model. Thus the
absence share is sensitive to deficit assumptions and the e180-like
share is conditional on the NP-head rates. The board gives no
standalone inverse measurement or class-specific prior anchor.

Fit all four scores on 2,750 archived eval bags using the .510
replay masks, archived prior responses, and the posterior
medians as auxiliary restrictions. Within each pool and class,
fit equal weights within joint PubChem/NP-annotation,
truth-popularity, nearest-library coverage and catalogue-width cells.
Use a chi-square distance to the old C2 no-spectra reference tilt
for the closest fit, preserving archive class mass in the starting
distribution. The untied solution has 436 effective bags and .156
historical prior in the non-e180 C2 part. Alternative cell weights
can give the historical NP C2 part anywhere from 0 to .517 of the
whole mixture with the same exact probe moments and same assumed
absence and e180 shares. Adding the older NP-first .169 moment
still allows 0 to .473. These are feasibility ranges in the
surrogate, with neither sampling-interval nor private-board
interpretation.

Project the pub/np C2 part onto NP-series on covered cells and
renormalize. All reads are on 1,488 development bags and the
original truth-formula catalogue, with the checkpoint f844f216
EMA 4805. Cell weighting and variant choices use no inverse results.

| NP-series weights | Popularity | NP-first | Inverse all | Inverse in-window | Effective families |
|---|---:|---:|---:|---:|---:|
| Uniform | .397 | .455 | .508 | .511 | 1,018 |
| Width | .334 | .379 | .485 | .491 | 1,073 |
| Annotation and width | .404 | .522 | .357 | .363 | 647 |
| Obscurity and width | .213 | .295 | .454 | .459 | 401 |
| Full projection, untied | .209 | .352 | .364 | .363 | 145 |
| Full projection, tied | .210 | .347 | .345 | .345 | 134 |
| Full projection, untied plus historical NP-first | .191 | .327 | .345 | .345 | 121 |
| Full projection, .121 saved popularity anchor | .210 | .353 | .363 | .363 | 145 |
| Force local popularity to .119 at fixed annotation and width | .119 | .285 | .377 | .379 | 135 |

The full untied projection covers .613 of the target mass and
raises the widest bin from 21% to 45%. It puts 1.5% on timsTOF,
down from 15.1% unweighted. Only one of 225 timsTOF bags on
NP-series is NP-annotated. Only five of all 1,488 truths are
PubChem-absent, and in the projection the absent/NP-unannotated
cells cover zero of the .062 they receive in the archive target.
Assigning the global .273 absence share to these five would
give at most 65 effective bags before any other matching. The
.119 stress holds annotation and width fixed and shifts obscurity.
The inverse reads .377 with fixed-weight family bootstrap 95%
interval [.316,.448]. Equally prior-matched cell weights can move
inverse between .200 and .677 at the same annotation-width
marginal. This feasibility range permits concentrated weights
and measures non-identification, while the bootstrap describes
sampling of the selected weights.

Freeze the panel rows and weights for npchem, prior2, joint and
librival. Use the untied projection to measure chemistry transfer
and the .119 stress to check low-prior robustness. Keep the
uniform NP-series, acquisition-specific and strict historical C2
reads in the comparison. A board-representative primary panel
would require adding guard-clean timsTOF natural-product bags in
the missing obscure and annotation strata, with repeated
families for joint scoring and a separately replayed W1 roster
for width, reach and generated-rival tests. The aggregate
probes alone cannot establish the weights for those strata.
[Weights, builder and metric protocol](data/bench/series-guard/board-sensitivity-v1/README.md)

