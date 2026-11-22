---
date: 2026-11-19
line: legacy
arm: physics-recover-complete-fragments-for-listed-truth-formula
status: legacy
result: infrastructure: complete depth-three fragments now cover all 931,442 listed truth-formula pairs (14.4 GB added); third-cut formulas explain +6.07 points of peak weight on 96 capped truths (judge effect unmeasured)
topics: forward-model, compute-infra
parent: Centred-f0 fixed lookup packages
moved_from: ABLATIONS.md line 15588 at b2b89c7b
---
### Physics · Recover complete fragments for listed truth-formula pairs

The frozen c2 roster had 66,495 absent and 41,680 capped listed truth-formula
pair occurrences. These reduced to 65,921 absent and 39,749 capped exact
drawings. The shared molstore append added all absent drawings from registered
graph arrays, with 1,732 also hitting the 8,192-fragment cap. On overflow,
the base layout falls back to the complete zero- through two-cut enumeration.
The depth-three extension appends only the missing three-cut records and their
formula table. It covers all 41,481 capped drawings, adds 458,884,978 masks
and takes 14.406 GB in the shared molstore. The standard append added 2.366 GB.
The rebind preserved all 1,382,499 pair identities and native scan lists.
All 931,442 listed truth-formula pairs now have complete depth-three
fragments, including all 2,214 listed truth rows. Written and off-formula
candidates retain their separate coverage cells.

Among the 96 capped truth rows, third-cut formulas newly explain a mean
6.07 percentage points of observed peak weight (median 2.67 points).
73 of 96 gain over one point. Those 73 account for .01824 of full-panel
judge weight, compared with .02298 for all 96. The calculation uses the
truth's own native acquisitions, normalizes square-root intensity over the
top 128 observed peaks before precursor exclusion, and averages over
readable scans. The difference measures peak support; the judge's effect
on reciprocal rank remains unmeasured.

Scoped CPU seconds / anonymous peak GiB were 61.46 / 1.88 for the base
append, 2.17 / .33 for the exact profile, 179.89 / .97 for the rest of the
exact extension, 2.64 / .44 for the truth read, and 2.59 / .92 for the roster
rebind. The base append exceeded the .95 GiB forecast. The exact extension's
largest worker was .39 GiB RSS. No GPU was used.
[Predictions](docs/history/physics-2026-11-19.md) ·
[Inventory and append receipts](data/tmp/physics_20261119/fragment_recovery) ·
[Truth support by pool and class](data/tmp/physics_20261119/fragment_recovery/truth_peak_mass.tsv) ·
[Recovered coverage](data/tmp/physics_20261119/c2_roster_recovered/coverage.tsv).
