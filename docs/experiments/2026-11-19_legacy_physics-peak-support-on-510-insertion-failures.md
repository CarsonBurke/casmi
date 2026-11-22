---
date: 2026-11-19
line: legacy
arm: physics-peak-support-on-510-insertion-failures
status: legacy
result: on .510 insertion crossings (.16269 readable debit) rival wins net peak coverage on 41.0% and truth on 9.1% (native window); no basis for a scalar support bonus
topics: forward-model, decision-layer-2q
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 13085 at b2b89c7b
---
### Physics · Peak support on .510 insertion failures (2026-11-19, CPU)

Astra's frozen .510-to-f0+.1q replay has 5,019 crossings over a credited truth,
allocating .16821 gross historical-judge RR debit. Of 4,872 same-formula crossings,
4,793 have complete fragment records on both sides. These account for .16269 of the
debit (96.7%). All 5,648 exact drawings were in the shared molstore. The other 79
same-formula crossings had truncated records. E180 has zero historical judge weight
and remains in the per-source counts. Use the recorded target drawing and the issued
rival drawing, which can differ from the graph F scored. This is a selected failure
ledger with no fit or rank change.

For each native scan, get the possible ions using the forward model's ion vocabulary
and mass tolerance, excluding precursor-window peaks from the numerator. Peak mass
is measured in sqrt-intensity units normalized by the whole retained scan, then averaged
over scans. Attribute the existing crossing debit to cases where support differs by more
than .01 of this mass, or where the net explained-mass advantage exceeds .01. The
percentages below use readable debit, .16269, as denominator.

| Match vocabulary | Different peaks | Truth-only mass > .01 | Truth net coverage wins | Rival net coverage wins | Different peaks, equal net within .01 |
|---|---:|---:|---:|---:|---:|
| Native F window | 63.0% | 24.0% | 9.1% | 41.0% | 12.9% |
| Strict 10 ppm | 59.8% | 23.1% | 7.4% | 37.5% | 14.9% |
| No H shift or water loss | 84.7% | 62.3% | 20.9% | 53.2% | 10.6% |
| At most one cut, no H shift or water loss | 20.0% | 6.3% | 4.9% | 12.1% | 3.0% |

At the native window, 67.8% of .13483 readable debit had different peak support when
Tanimoto was below .5, versus 30.1% of .00599 when it was at least .7. NP was 78.1%
and public 57.3% across similarity bands. The truth's exclusive mass fell slightly short
of the predicted over-25% share. Raw truth coverage won on 606 of 4,793 pairs (12.6%).
Among same-formula crossings where F's cached native margin itself favoured the false
candidate, the false candidate also won on net coverage for 54.9% of readable debit
and the truth won for 3.8%. This conditions on selection under the failed policy.
A peak that differs between two graphs need not be discriminative under a fresh scan.

Decision: retain the peak identity and the explanation type through candidate scoring.
These failures give no basis for a positive scalar support bonus. A topology/intensity
learner should demonstrate an own-bag effect against an alignment sham on independent
same-formula measurements, then improve standalone full-list RR. For placing c2's
own writes, evaluate a judge whose features are independent of c2's sampling score.
The c2-plus-physics ablation addresses catalogue reranking.

One exact registered fragment lookup per drawing, 11,930 drawing/acquisition matches,
925,907 retained peaks across match calls, zero GPU. The first read used 7.55 scoped
CPU-s, .81 GiB anonymous peak, 1.58 GiB process RSS. Using the registered spectrum
subset reader gave exact parity on the original features and summary, 5.90 scoped
CPU-s, .42 GiB anonymous peak and 1.12 GiB process RSS. The latter includes mapped
fragment and spectrum pages. [Predictions and evaluation plan](docs/history/physics-2026-11-19.md) ·
[Builder](scripts/physics/placement_support.py) ·
[Crossings](data/tmp/physics_20261119/placement_support/crossings.parquet) ·
[Source and similarity splits](data/tmp/physics_20261119/placement_support/summary.tsv) ·
[Native F margins](data/tmp/physics_20261119/placement_support/f_margin.tsv) ·
[Input binding and resources](data/tmp/physics_20261119/placement_support/usage.json) ·
[First resource receipt](data/tmp/physics_20261119/placement_support_first/usage.json).

