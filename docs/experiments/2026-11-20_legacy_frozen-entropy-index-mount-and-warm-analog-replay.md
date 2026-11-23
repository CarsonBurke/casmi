---
date: 2026-11-20
line: legacy
arm: frozen-entropy-index-mount-and-warm-analog-replay
status: legacy
result: staged entropy index mounted read-only reproduces all 1,000 archived analog rows exactly (search 10.44 s); library matching only 6.60 s cold/.405 s warm on 58,716 pairs, 1.83 s with restored Numba cache
topics: speed, kaggle-serving, library-matching
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18908 at b2b89c7b
---
### Frozen entropy index mount and warm analog replay

Stage Astra's existing 25-file native-equivalent projection into a
separate W1 overlay. Bind its completion receipt to the exact v4
asset receipt and frozen analog search source. Verify payload SHA-256
offline. The notebook links the verified read-only projection at the
frozen scorer's original work location. This removes local index
construction while leaving the original search and copy guards.
The artifact floor is a reflink and two sequential digest passes over
2.02 GB, without reindexing. Stage the previously qualified guided
asset in the same local overlay. The overlay can be paired with the
full inverse catalogue after that build seals. Predict 14–45 CPU-s,
16–75 wall-s and <.65 GiB sampled anon on two cores, zero GPU. Cap at
95 s.

Run the frozen search entry point through the actual notebook mount
on all 122 acquisitions of the 40-query control and compare exact
analog molecule IDs, similarity bits and source-row IDs with the
archive. Use the same six workers. The work floor is native hybrid
posting traversal and exact per-structure/top-25 reductions over
the two registered polarity indexes. Predict 9–28 wall-s, 25–65 CPU-s
and 1–3 GiB sampled anon, zero GPU, 45 s cap. The fixture suite
covers frozen runtime/corpus/payload mismatch and the mounted seam;
budget <100 CPU-s, <130 wall-s and <2 GiB sampled anon (two cores).

Library host split prediction. Reconstruct the frozen 40-query base
pool from its cached generated drawings and archived keys. Run the
exact library producer twice in one fresh process with a fresh local
Numba cache. Compare every library feature, and count pair and
distinct query/reference spectra inside the native matcher. The
floor is the exact peak matching across the 58,716 sampled pairs
and per-spectrum preparation once per unique input. This diagnoses
how much of the old T4's 765 s could be compilation or repeated
preparation before changing the model input path. Expect 30–95
scoped CPU-s, 25–90 wall-s, and <3.5 GiB sampled anon, with six
Numba threads in an eight-core scope and zero GPU. Cap at 110 s.

Staging job 22115 took 20.35 wall-s, 18.05 scoped CPU-s and .172 GiB
sampled peak anon. The mounted replay 22118 loaded the frozen index
at the normal notebook work path and returned all 1,000 archived
analog rows exactly, including source rows and similarities. Mount
and mask validation took .008 wall-s. Search took 10.44 wall-s,
27.55 scoped CPU-s and .448 GiB sampled anon with six workers.
The old scorer accepted its existing mask and did not rebuild.
The updated asset and bootstrap suite passed 60 tests, including
same-size mask corruption, repeated mounting and both native source
digests. The staged overlay and all verification runs are local.
[Mounted search receipt](data/tmp/pipefast_20261120/entropy-staged-parity.json) · [Driver](data/tmp/pipefast_20261120/check_staged_entropy.py)

22119 reached both matching arms but failed the unqualified bitwise
comparison of the reduction table. In the retry keep a fresh Numba
cache and compare exact raw pair IDs and similarity scores in
canonical pair order. Require unchanged maxima, counts and nulls.
Allow up to 2e-15 in the Float64 group mean due to the native
unordered join/reduction. The retry has the same compute cap. No
changed library implementation is being qualified in this diagnostic.

The existing catalogue-backed 40-query issued-list gate (22086)
will reuse the qualified notebook mount in an isolated frozen W1
work directory. It records the entropy-index digest with its
catalogue parity receipt. This keeps the complete issued-list gate
in the already-budgeted lease. The component search parity above
does not stand in for a completed issued-list replay.

The paired retry 22123 measured 58,716 native pairs over 122 query
and 21,535 distinct reference spectra. All raw match values, maxima,
null masks and counts were exact. The maximum Float64 mean difference
was 1.11e-16. Fresh library work took 6.60 wall-s and 7.98 CPU-s with
an empty Numba cache. The repeated stage took .405 wall-s and 1.98
CPU-s. Whole job cost was 27.24 wall-s, 38.85 CPU-s, peak RSS
1.92 GiB and sampled anon 1.38 GiB. This rules out library matching
as a large warm local workload on this sample. It does not explain
the remainder of the old T4 host interval. The next measured warm
neural term is base inverse; the exact fragment-target result above
has no dependence on the library reducer's mean order.
[Fresh and warm library receipt](data/tmp/pipefast_20261120/library-warm-split.json)

New-process compiler-cache check. Reuse 22123's exact Numba directory,
host, source path and archived feature inputs. The first match in a
new process should load the existing objects and follow the unchanged
pair arithmetic. Predict .6–3.0 first-stage wall-s and 20–45 whole-job
CPU-s, 17–45 wall-s and <2 GiB sampled anon. Six threads, zero GPU,
55 s cap. The floor remains reading the referenced spectra and
computing the 58,716 pair scores.

New-process replay 22126 reopened the 1,059,046-byte same-host
Numba cache. The first library call took 1.83 wall-s, down from
6.60 s with an empty cache. Its immediate repeat was .86 s. Raw
pair scores were exact, and the mean difference was again 1.11e-16.
The whole replay took 21.06 wall-s, 35.50 scoped CPU-s and 1.14 GiB
sampled anon. This qualifies the host compiler-cache reuse on the
local frozen ABI. The staged Kaggle overlay carries the data index,
and compiler objects for the pinned Kaggle host remain unqualified.
[Restored library receipt](data/tmp/pipefast_20261120/library-restored-split.json)

