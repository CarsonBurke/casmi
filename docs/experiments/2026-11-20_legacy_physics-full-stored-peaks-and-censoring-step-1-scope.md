---
date: 2026-11-20
line: legacy
arm: physics-full-stored-peaks-and-censoring-step-1-scope
status: legacy
result: scope only, no ranking result: full-archive frozen F baseline RR@25 .27399 listed (.25238 with c2 writes), cap-only change touches 3,177 blocker pairs on 328 queries (debit .13747); uncapped and censored read stopped by lead
topics: forward-model, spectrum-density
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20297 at b2b89c7b
---
### Physics · Full stored peaks and censoring, step 1 scope

Step 4737 scores each retained scan as the sum of normalized
sqrt-intensity weights times log mixture density. The fragment term
uses a softmax over every valid formula/ion item and Gaussian m/z
error with domain scale, an absolute scale component, and a
domain/polarity calibration offset. The competing term is
candidate-independent uniform noise with density 1/max(precursor,50).
The gate takes acquisition and observed peak features. The reported
explained fraction is weighted posterior signal responsibility.
Unmatched items compete for the item softmax denominator. The
step-4737 score has no observed-region integral or learned intensity
mark density. The separate kinetics reader already has soft
detectability and renormalization, using the weakest kept peak and
accounting for whether a spectrum was cut. Those terms are absent
from step 4737.

Writer and frozen c2 token reads use the 64 strongest peaks in
`casmi.aligned.pack`, with no relative intensity floor there. F's
weighted reader and the measured physics bank use up to 128.
The fragment bank then masks the narrow precursor band. The analog
cleaner applies its 1%-of-base-peak filter below precursor−1.6 Da
before centroid merging. The shared corpus drops nonpositive or
nonfinite peaks and m/z above precursor+2 Da, limits spectra to the
512 strongest surviving peaks, and normalizes to the base peak.
Absolute intensity and an instrument detection limit are absent from
the registered scan table. The weakest retained mark is a measured
order statistic. A censoring read needs a documented acquisition
boundary or a detection model fit on independent training data.

The frozen blocker cohort contains 10,749 pairs from 839 queries,
24,591 distinct issued drawing/physical scan views and 1,901 scans.
There are 598 scans over 128 stored peaks and 202 at the shared
512 limit. The exact archive supplies 6,450 view scores and 1,307
complete pairs, on which the archived truth-win fraction is .40092.
That subset is selected by archive coverage. The full 2,750-query
archive baseline is expected RR@25 .27399 for listed key reps and
.25238 for listed plus all frozen c2 writes. Native-weighted values
are .23709 and .17569. These are standalone frozen F likelihoods on
the fixed rosters. The full archive has 4,420,017 finite physical
views, 1,746,911 over 128 stored peaks. Full native peak work is
714.28M events versus 329.04M at 128. The archive stores scalar
likelihoods and cannot produce uncapped or censored scores itself.

With the stock shape, extrapolation of f0fast's 145,260-view
production run gives approximately 183 s device-service floor and
715 s at measured production throughput for the whole archive. The
new read has 2.17× native peak events, and requires a real-path
benchmark for the above-cap scorer. The projected exact blocker
read is 24.6k total views before envelope checks, with about 4 s of
stock-shape throughput before setup. The verified inventory used 2.75 CPU-s,
1.052 GiB anon and 1.359 GiB RSS. The compatible-drawing mask and
full key-rep sort increased peak anonymous memory beyond the .90 GiB
forecast. Two finite incompatible release drawings were masked under
the release evaluator's policy. RR was unchanged. No GPU. A first rejected inventory
joined upstream scan labels, corrected by indexing the native peak
offsets directly. Uncapped and censored RR are pending the score
read and a defensible detection calibration.
[Scope and archive baseline](data/tmp/physics_20261119/no_caps_scope/scope.json) ·
[Bound views](data/tmp/physics_20261119/no_caps_scope/blocker_views.parquet).

The cap-only comparison can change 3,177 blocker pairs across 328
queries (debit .13747). By pool, the affected counts are 520/964
Enveda-180, 1,127/1,729 NP and 1,530/8,056 public. Only 313 of these
affected pairs have complete exact archived scores. The affected
query clusters have effective size 32.65 by allocated debit. Report
paired formula/query-cluster uncertainty because a few heavy queries
can dominate. The projected strata read used .019 CPU-s and .043 GiB
anon. Macro's review calls for a tail-addition control with the
original 128 inputs and weights held fixed. The ordinary all-peak
read changes rank/count noise features and normalization as well as
adding peaks, so the two contrasts answer distinct questions.
[Coverage strata](data/tmp/physics_20261119/no_caps_scope/blocker_strata.json).

The lead stopped the frozen f0 rescore after the archive read.
The limited weighted exposure and the existing reader's dependence
on peak-set features moved the uncapped design to the new Judge.
No uncapped or censored ranking result was produced.

F0fast independently published 24,591 paired step-4737 view scalars on
the signed (SID, spectrum_row) support before stopping its jobs. Available
input `data/tmp/f0_nocap_20261120/scores.parquet`, SHA-256
`8838be0cd0aac8d39813815358891e92e7067071dfb3c463c9a95911a3ff3c48`.
The columns include `native_capped128_ll` and `native_plus_delta_ll`
for the matched cap contrast. The scalars lack the per-bin detection
probabilities required for the undetected-bin term. The lead closed the
replay. No aggregation or censoring was run.
[Published view scores](data/tmp/f0_nocap_20261120/scores.parquet).

