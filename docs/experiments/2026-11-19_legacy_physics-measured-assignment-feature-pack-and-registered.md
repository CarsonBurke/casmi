---
date: 2026-11-19
line: legacy
arm: physics-measured-assignment-feature-pack-and-registered
status: legacy
result: feature pack built: 18,825 train and 7,138 S2 measured quartets; registered synth2 has matching rows for only 458 of 18,803 train quartets (forecast 65-90%); no ranking read
topics: forward-model, data-sources
parent: Centred-f0 fixed lookup packages
moved_from: ABLATIONS.md line 15396 at b2b89c7b
---
### Physics · Measured assignment feature pack and registered synthetic support (2026-11-19, CPU)

The first typed explanation pack is prepared. Train contains 18,825 measured
quartets and S2 contains 7,138. The v1 and S2 formulas are excluded from the
training roster. The GPU fit additionally excludes 22 train and 16 S2 quartets
with a frozen CASMI 2022 panel formula. A further 48 S2 quartets have incomplete
fragment records before that filter. The pack uses 81,688 distinct drawing
and acquisition requests, 8.69M relation rows and 3.12M shared observed peaks.
It uses the registered cleavage records and acquisitions, with no chemistry
regeneration. CPU pack cost was 24.89 scoped CPU-s and .49 GiB anonymous peak.
Process RSS reached 1.99 GiB including mapped pages, above the 1.8 GiB
forecast. The mapped matching section took 140.1 s elapsed. Queued fit 21797
uses the measured data to compare two equal-size heads with aligned and
rotated peak explanations. The exact-scan frozen-base export is still pending.

The registered synth2 prior has a unique matching row for both endpoint keys
of **458 of 18,803** eligible train quartets, well below the 65–90% prediction.
Only 198 quartets across 143 groups also have a known-CE compatible simulation
condition pair, and no eligible pair relies on two unrecorded CE vectors.
This is an identity and condition availability measurement. It does not yet
verify that the archived simulator's physical drawing equals the measured
pack drawing. A measure-matched high synthetic dose on this training roster
will need simulated spectra in shared conditions or a separately selected
synthetic roster. A native synthetic read has not been compared. The indexed
support audit used .484 scoped CPU-s, .081 GiB anonymous and .293 GiB process
RSS, with zero GPU.
[Protocol and predictions](docs/history/physics-2026-11-19.md#first-learned-adapter-measured-assignment) ·
[Measured pack](data/tmp/physics_20261119/assignment/usage.json) ·
[Synthetic support](data/tmp/physics_20261119/synthetic_support/summary.tsv) ·
[Synthetic receipt](data/tmp/physics_20261119/synthetic_support/usage.json).

The exact frozen-base request table has 22,071 distinct drawing and single-scan
rows for 7,074 S2 quartets. It binds registered kgroups spellings and formulas
to physical corpus scan IDs. The scan export used .291 scoped CPU-s, .086 GiB
anonymous and .155 GiB RSS. [Base input requests](data/tmp/physics_20261119/base_requests/requests.parquet) ·
[Resource receipt](data/tmp/physics_20261119/base_requests/usage.json).

Complete-list preparation only. The frozen c2 eval roster binds 1,382,499 rows
and 1,311,635 scoring drawings to the token reader's exact ordered acquisitions.
For same-formula false candidates, complete molstore coverage is 821,154/929,228
listed (88.4%) and 416,662/426,872 written (97.6%). For same-formula truths it is
2,113/2,214 listed and 392/393 written. There are 66,495 missing listed records
and 41,680 listed truncations in those same-formula cells. Complete-list physics
scores need this asymmetric coverage explicitly accounted for. Otherwise placing
missing rivals below every finite candidate would advantage written rows via
coverage alone. The cache bindings cost 8.30 scoped CPU-s and .89 GiB anonymous
peak vs forecast .75 GiB. The drawing join and final list binding are held
simultaneously. Process peak was 1.03 GiB. No records were added and no ranking
read was run. [Frozen roster](data/tmp/physics_20261119/c2_roster/roster.parquet) ·
[Coverage by candidate source and support](data/tmp/physics_20261119/c2_roster/coverage.tsv) ·
[Resource receipt](data/tmp/physics_20261119/c2_roster/usage.json).

