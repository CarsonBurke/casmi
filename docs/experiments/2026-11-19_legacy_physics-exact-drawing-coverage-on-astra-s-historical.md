---
date: 2026-11-19
line: legacy
arm: physics-exact-drawing-coverage-on-astra-s-historical
status: legacy
result: coverage: of 3,198 graph-available rows in 128 train bags, 209 complete, 7 capped, 2,982 absent in the molstore (122 of 128 truths complete); also bounded the append queue to fix an unbounded memory defect
topics: forward-model, compute-infra
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 15861 at b2b89c7b
---
### Physics · Exact drawing coverage on Astra's historical training side

The historical R1 first128 side contains 5,212 signed pairs. The physics
binder verifies signed native acquisition order, canonical spelling positions
and graph SIDs, then selects 3,198 graph-available same-formula rows in its
128 TRAIN fit bags. Shared molstore coverage is 209 complete, 7 capped and
2,982 absent. 122 of the 128 truths are complete and six are capped.
The forecast that most rivals would already have fragments was incorrect.
All selected drawings already have registered graphs. Price the fragment
fill on the production c2 side once it is signed so each required drawing
is computed once. The lookup took .372 scoped CPU-s, .128 GiB anonymous
and .737 GiB process RSS. No training or GPU use.
[Coverage](data/tmp/physics_20261119/measured_r1/coverage.tsv) ·
[Receipt](data/tmp/physics_20261119/measured_r1/usage.json).

#### Base append memory follow-up

The historical 1.876 GiB anonymous peak includes the parent and all four
forkserver workers. The 2.469 GiB parent VmHWM includes mapped file pages.
The old receipt cannot give each process's anonymous peak. The graph and
cache columns are read-only mmaps. Automatic key-index compaction did not
run because the matching-generation tail was 1.165M rows at commit, below
the 2^21 threshold. Repeating only the historical 65,921 exact graph/key
bindings and reading committed offset spans took .934 CPU-s and .173 GiB
anonymous peak, with 2.448 GiB process RSS. That separates the large
mapped-key footprint from anonymous residency without recomputing fragments.

The concrete defect was the parent-side ordered `Pool.imap` result queue:
a slow earlier task or the writer's fsync could retain already-deserialized
chunks with no bound. The historical 32-row chunks carried a median .84 MB
and a maximum 7.27 MB each, across 2.365 GB of column data. Worker-side record
packing, pickling, and forkserver runtime also consume anonymous memory.
Their individual historical byte shares were not recorded. The CSR writer
now bounds submitted results to twice the worker count, preserves commit
order, writes the NumPy buffers directly, and the recovery append uses
eight rows per task. On the original row sizes the largest eight-task
payload is 14.36 MB before serialization/runtime and handoff overhead.
This measures the queue's payload bound. The next real append will measure
the resulting whole-scope peak.
[Offset and lookup receipt](data/tmp/physics_20261119/fragment_recovery/append_memory.json).

