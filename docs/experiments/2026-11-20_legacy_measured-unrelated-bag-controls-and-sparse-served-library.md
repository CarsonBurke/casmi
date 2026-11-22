---
date: 2026-11-20
line: legacy
arm: measured-unrelated-bag-controls-and-sparse-served-library
status: legacy
result: unknown
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 13188 at b2b89c7b
---
### Measured unrelated-bag controls and sparse served-library references (2026-11-20, completed)

On real harmful same-formula rank crossings, compare the false write minus displaced truth score on its native query to a non-copy unrelated measured spectrum bag. After fragment provenance exclusions the matched F/F+.1q study covered 3,396 edges and .08621 of .16821 historical judge debit. F’s native-minus-donor margin was +.400 [−.130,1.057]; c2 q on its full supported set was +9.213 [6.781,11.447], and F+.1q on the conservative set was +1.326 [.710,2.042]. Requiring same instrument, exact adduct and equal numeric CE in the same known units left .001506 of historical debit. F-only evidence for a consistent source-invariant structural offset is weak; the joint native preference persists on its supported comparison. On 2,989 exact-adduct-supported crossings, the q0 and measured-donor margins differ in sign on 25.9% of weighted debit and by 5.97 nats in mean absolute magnitude. Code and independent physical parity checks are included. [Measured-spectra result](data/tmp/toys_20261119/astra/challenge_f0_placement/displacement/placebo/scoring/RESULT.md) · [Formula-only prior comparison](data/tmp/toys_20261119/astra/challenge_f0_placement/displacement/placebo/q_prior/RESULT.md)

Of 155,814 served-library reference spectra with up to three peaks, 7,425 match another key by m/z within 1 mDa, same mode and precursor within 1.5 Da. The intensity-consistent subset (cosine ≥.99) has 6,286 rows across 2,774 keys. Reconstructing the exact first analogue under ties and direct candidate maxima, some intensity-consistent flagged reference wins at least one channel for 33 of 2,750 queries (.02011 current native judge RR); all point to an incorrect identity. Removing such direct and analogue evidence on the top-exposed cohort changes the issued native judge by +.000055 (−.000337 for all m/z matches), with stage one, original proposals and unresolved post-deletion structural tie features held fixed. Granting arbitrary new ranks on nine unresolved queries permits −.00374 to +.00111 for the intensity criterion. This bounds the difference from these exposed cases only. Use direct cross-key comparisons for prospective exclusion; globally extending a transitive copy group can connect precursors almost 11 Da apart. [Census, exact matches, sham control](data/tmp/toys_20261119/astra/challenge_sparse_copies/census/RESULT.md) · [Identity witnesses and counterfactual rankings](data/tmp/toys_20261119/astra/challenge_sparse_copies/impact/issued_effect.json)

Final mixed-path validation uses production dispatch and the same 17 extra
lookup entries for the serialized buckets. Legacy buckets see the original
table extents and original module bindings. The two execution bindings share
checkpoint storage. Forecast 25–50 s with FX hits, 0.018 CPU-h (minimum .006),
5.69 GPU-s packing floor and about 7.2 GPU-s at observed batch counts. Forecast
2.9 GiB scoped anon (minimum .2) and 1.45 GiB device (minimum 1.0). Allow a
165 s lease to cover two possible cold legacy lowers plus the loader's measured
variance. The final gate covers all requested scores and both references.

Production dispatch passed in 21884. All 145,260 scores were finite. Against
the paired baseline, 140,104 matched exactly, median error was 0, p99 2.38e-7
and max 1.91e-6 nats. The comparison with job 21750 had max 1.43e-6 nats.
The 24- and 40-atom packages ran with shifted tables and all guards enabled.
The original scorer handled the remaining views with two FX hits. The read
used 47.37 scoped CPU-s, 2.73 GiB scoped anon and 1.30 GiB device memory.
The queue wrapper took 47 s.

| 145,260-pair replay | Scorer wall (s) | First calls (s) | Capture (s) | Loader wait (s) | Static GPU floor (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy loader and warm compile, 21783 | 97.14 | 28.39 | .32 | 58.63 | 5.68 |
| Dynamic loader and warm compile, 21834 | 38.86 | 19.16 | .22 | 8.60 | 6.03 |
| Dynamic loader with two packages, 21884 | 40.48 | 10.44 | .23 | 9.34 | 6.03 |

The final path took 6.7 times its static GPU floor. The packages removed
Dynamo tracing and protected the two validated buckets against new I/O table
extents. Package loading increased graph setup from .76 to 8.96 s in the
two treatment jobs. The mixed path did not improve wall over the loader-only
warm run on these observations. Filesystem conditions varied. Both paths avoid
much of the original replay's wait. The standalone `casmi.one.fread` source is
absent from the base branch. These results and the new default apply to
`challenge_f0_score.gpu` and wrappers that delegate to it.

[Input recovery](data/tmp/f0fast_20261119/prepare-usage.json) ·
[Original CPU loader](data/tmp/f0fast_20261119/loader-4.json) ·
[Dynamic CPU loader](data/tmp/f0fast_20261119/loader-4-dynamic.json) ·
[Demand paging](data/tmp/f0fast_20261119/loader-4-dynamic-demand.json) ·
[Eight workers](data/tmp/f0fast_20261119/loader-8-dynamic.json) ·
[16 KiB advice](data/tmp/f0fast_20261119/loader-4-dynamic-gap16384.json) ·
[EMA comparison](data/tmp/f0fast_20261119/ema-compare.json) ·
[Warm baseline](data/tmp/f0fast_20261119/baseline.json) ·
[Loader-only replay](data/tmp/f0fast_20261119/loader-dynamo.json) ·
[Rejected export replay](data/tmp/f0fast_20261119/aot.json) ·
[Export build](data/tmp/f0fast_20261119/build-usage.json) ·
[Dynamo builds](data/tmp/f0fast_20261119/build-dynamo-usage.json) ·
[24-atom replay](data/tmp/f0fast_20261119/dynamo24.json) ·
[All-package replay](data/tmp/f0fast_20261119/dynamo-all.json) ·
[Production replay](data/tmp/f0fast_20261119/production.json)

