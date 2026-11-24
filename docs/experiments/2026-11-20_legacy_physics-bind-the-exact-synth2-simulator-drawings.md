---
date: 2026-11-20
line: legacy
arm: physics-bind-the-exact-synth2-simulator-drawings
status: legacy
result: infrastructure: all 1,091 sampled wpack2 prior rows (320 formula groups) bind to exact synth2 drawings; control roster 1,818 pair views on 512 lists readable (1.057M edges); no ranking result
topics: spectrum-density, data-sources
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 15927 at b2b89c7b
---
### Physics · Bind the exact synth2 simulator drawings

The simulator uses the DB row of the wpack2 prior's raw InChIKey14 and maps
that DB row through `isomers/db_to_row.npy` to the drawn graph. The witness
uses the existing formula buckets and raw DB key/spelling arrays, verifies
the prior key index and DB row round trip, checks the graph's atom-count
vector and hashes its atom/bond/feature bytes. The shared fragment store
uses the same physical spelling and graph arrays. All 1,091 sampled prior
rows from 320 formula groups passed the binding. 955 needed base fragment
records (39.15 MB of columns). The inventory used 1.765 CPU-s / .363 GiB
anonymous; the bounded append and byte verification used 6.130 CPU-s /
.293 GiB anonymous (43 s elapsed with file I/O).

The first simulation roster excludes the frozen S2, v1 truth and W1
formulas, fresh CASMI 2022 and GNPS, and the signed 64-bag control formulas.
It deduplicates registered same-formula DB identities and uses synthetic
scans from the actual prior drawing. All 1,818 pair views on its 512 lists
were readable and produced 1.057M edges and 340,009 fragment entries
(50.8 MB of packed columns). The bank took 3.294 CPU-s / .396 GiB anonymous
and .886 GiB process RSS. Synth2 here was built with forward-v2. No GPU
training or ranking was performed.
[Exact witness](data/tmp/physics_20261119/synth2_drawings/binding.json) ·
[Synthetic roster](data/tmp/physics_20261119/synth2_roster/usage.json) ·
[Bank receipt](data/tmp/physics_20261119/synth2_roster/bank/build.json).

