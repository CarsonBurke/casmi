---
date: 2026-11-20
line: legacy
arm: inverse-host-focus-after-the-fragment-reuse-audit
status: legacy
result: lazy fragment projection rejected; prepared spectrum-window matcher is byte-identical on 1,654,893 warm pairs and cut warm matcher CPU 8.42 -> 3.47 s
topics: speed, inverse
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 19582 at b2b89c7b
---
### Inverse host focus after the fragment reuse audit

Do not build the lazy molecule-fragment projection. The native H1
profile measures 6.93 CPU-s of matching and 4.70 CPU-s of enumeration,
legacy mass sorting and graph gathering across 16 warm blocks. The
enumeration figure is a subterm, below the measured inverse host
interval as a whole and the cold writer fixed cost. The direct
molstore audit covers 26.29% and took 5.36 s to project sampled hits
whose native enumeration took .189 s. Keep the qualified writer
archive and prioritize the exact host matcher. Its existing prototype
gave 7.90 → 3.50 CPU-s and byte-identical pair evidence.

The live scorer prepares the proven spectrum windows once per
view set, keeping the legacy matcher for extraction contexts that
would otherwise serialize the expanded table on every pool task.
The frozen .510 scoring file and H1 runtime stay on their current
bindings. Prediction for the unit suites and real archived H1
matcher recheck: 25–80 CPU-s, 25–90 wall-s and <2.5 GiB peak anon,
at most two CPU cores, zero GPU. The floor is the same frozen
fragment stream and pair outputs plus one prepared range array per
active spectrum/peak/shift. Require exact legacy code, masks and
Float32 stats. The code recheck reads the archived native blocks,
enumerates each block once for both arms and times matching
separately. Cap the replay at 105 s.

The first unit pass had 17 successes and four CUDA skips. The
training-loader fixture failed in the unchanged `MoleculeData`
schema read. Reproduce it on the pre-change commit before attributing
it. Predict <5 CPU-s, <12 wall-s and <1 GiB anon, one CPU and zero GPU.

Job 22164 ran the live implementation against the frozen producer
and matched every code, mask word and Float32 statistic across
1,654,893 warm pairs plus the first block. Warm matcher CPU was
8.42 → 3.47 s (8.47 → 3.47 wall-s). The paired read used 42.61
wall-s, 41.02 scoped CPU-s and 1.35 GiB sampled anon. The
window table uses about 16 KB per scan at the deployed 64-peak
width. Threads and forked workers share the array. The prepared
process-pool extraction path keeps its legacy matcher and ships
no expanded range table per task.

The focused pass had 17 successful tests and four CUDA skips,
including byte parity between the live prepared threaded blocks
and the legacy extraction worker. One training-loader fixture
was excluded after the unmodified commit reproduced its missing
`data/decoys/foreign.parquet` schema-read failure as well. No
production fragment artefact was built. Frozen .510 and H1 source
remain untouched. Full issued-list and T4 measurements of this
live scorer change are still pending.
[Live matcher receipt](data/tmp/pipefast_20261120/live-match-windows-parity.json) · [Driver](data/tmp/pipefast_20261120/profile_live_match_windows.py)

