---
date: 2026-11-20
line: legacy
arm: physics-pooled-judge-at-128-versus-all-stored-fragment-peaks
status: legacy
result: pooled judge, all stored peaks (<=512) vs 128: RR@25 .25116 vs .25079 (+.00037 [-.00836,+.00848], 122 lists); 254 lists .25399 vs .25118 (+.00281 [-.00589,+.01220]); little ranking benefit
topics: forward-model, neural-ranker
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20534 at b2b89c7b
---
### Physics · Pooled Judge at 128 versus all stored fragment peaks

A paired CPU FP32 refit uses the original pooled topology at both
peak settings. The capped arm selects the strongest 128 peaks
before the narrow precursor exclusion. The expanded arm takes
all peaks stored by the corpus, which upstream retains at most
512, with that same precursor convention. Both use square-root
intensity normalized over the selected scan and its log feature.
Neither applies a 1% floor. The frozen 128 synthetic training
lists retain exactly their original rendered spectra. Each pair of
arms shares the measured roster, optimizer updates, budget-based
partitions, folds and all 861 control rows. No physical view or
candidate support changes between arms.

| Measured fit lists | RR@25 at 128 | RR@25 full | Full minus 128, paired 95% interval | All-64 RR 128 / full |
|---:|---:|---:|---|---|
| 122 | .25079 | .25116 | +.00037 [−.00836,+.00848] | .23903 / .23939 |
| 254 | .25118 | .25399 | +.00281 [−.00589,+.01220] | .23940 / .24208 |

The first capped arm exactly reproduces the original pooled
score parquet byte for byte. The top-1 count is two for both arms
at both training sizes. Full wins/ties/losses are 6/50/5 and 9/41/11.
This shows little consistent ranking benefit in the tested pooled
configuration. The larger fit uses the same protected controls,
so it does not give an independent validation sample. Below .5
Tanimoto, the c2-write truth-win changes are +.009 and −.014
(219 pairs each), catalogue is unchanged (59), generated is 0
and −.033 (30), and c5-write is −.009 and −.026 (114).
The near c2-write cells are small and their deltas are within
two percentage points.

Bank expansion reused all 9,060 measured and 4,323 control views
from the first experiment and added matches in 3,508 and 1,626
views. The larger bank reused all 18,298 views across the first
expanded (9,060) and second capped (9,238) sources, adding matches
only in 3,382 of the latter. Bank builds used 7.51 CPU-s combined,
peak .388 GiB scope anon and 1.160 GiB RSS. The paired fits used
61.75 and 111.51 CPU-s, 1.035/.901 GiB scope anon and
1.673/1.970 GiB RSS. Full added 79% and 69% measured-stage
wall work within the pairs. RR and origin/Tanimoto reads together
used .668 CPU-s. Zero GPU. The requested full N0 score replay
remains unrun under the lead's compute decision. The lead's hold
precludes further physics variants.

[Original-size fit](data/tmp/physics_20261119/full_peak_first/fit_cpu/usage.json) ·
[Original-size controls](data/tmp/physics_20261119/full_peak_first/control_read/control_rr.json) ·
[Original-size bands](data/tmp/physics_20261119/full_peak_first/bands/origin_bands.tsv) ·
[Adaptive larger fit](data/tmp/physics_20261119/full_peak_fit256/fit_cpu/usage.json) ·
[Larger controls](data/tmp/physics_20261119/full_peak_fit256/control_read/control_rr.json) ·
[Larger bands](data/tmp/physics_20261119/full_peak_fit256/bands/origin_bands.tsv).

