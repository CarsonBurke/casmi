---
date: 2026-12-11
line: discovery
arm: parent-rank-fast
status: completed
topics: generation, writer, retrieval-recall
result: "Synthetic 95,174-row projected banks, 1,984,560 pairs byte-exact. Lookup 13.53× / 4.15× faster and two-space generation with rescore 1.148× / 1.233× faster for repeated / unique masses. Signed issuers unchanged."
---

## 2026-12-11: parent-rank-fast (discovery)

Can the parent search enumerate exactly the same legal bridge and ring pairs with
one pass over each sorted mass grid per precursor, sharing the donor and ion
evidence between the two geometries?

Records find on compute, cache, reader-refactor, parent-rank, pair_ranges, mass
join and 95,174 located [37261](2026-12-11_v34_reader-refactor.md), whose
129,024-edge synthetic projection already fell from 146.9 to 67.1 ms, and
[37530](2026-12-11_v35_retrieved-reader.md), whose fit took .926 CPU-s over
469,645 censored rows. [V35 layout](2026-12-11_v35_layout-cost.md) found 705
direct blocks vs a floor of 700. The [paired assembly run](2026-12-11_discovery_assembly-search.md)
spent 100.14 CPU-s across both arms, including 85,720,397 bridge and 83,999,106
ring parents per arm. [37311 and 37397](2026-12-11_discovery_system-measured.md)
reported 95,174 parts and 120,638 contributor records before source projections,
and 39.74 CPU-s in scope for the measured issuer including new fits. Those totals
include other work. The cost of the mass join alone remains unknown.

Control is the historical [sorted binary searches](../../scripts/discovery/far_proposer.py)
and two [Parts.space](../../scripts/discovery/parent_rank.py) calls. Treatment
in [parent_rank_fast](../../scripts/discovery/parent_rank_fast.py) uses descending
window boundaries on distinct projected masses and preserves every isomer, every
mass tie and the original score operations. Rebuild the index per donor projection.
No cross-query evidence cache and no change to signed producers.

Synthetic only. [Fixtures](../../tests/test_discovery_parent_rank_fast.py) check
interval endpoints including adjacent floats, self-pairs, many centres,
overlapping windows, duplicate masses, projected donor subsets and empty support.
Require identical ordered ranges, IDs, base and 38-coordinate rescored bytes.
Time warmed A B B A blocks on one process using two admitted CPUs with native pools
set to one thread. Report isolated range lookup and the whole pair of space builds
including rescore, amortizing index construction over six queries for the latter.
Use 95,174 rows with both unique masses and repeated masses, varied neutral targets,
single and multiple acquisitions. Predict >2x faster lookup on repeated masses and
>1.1x overall there, with no substantial overall regression on distinct masses.
This measures algorithm cost, with no estimate of leaderboard effect.

Test and differential harness together forecast 6–30 CPU-s (.0084 CPU-h), 0 GPU-s,
3G cap and 2 CPUs with 54s per invocation including possible cold Numba compilation.
Floor ~2 CPU-s for interpreter and JIT loading plus ordered input and pair-score
passes. Each emitted pair needs at least 16 bytes of scores and IDs plus an
8-byte learned score. Minimum RSS ~.35 GiB for scientific imports and arrays,
expected .55–1 GiB including JIT and equality comparisons.

### 2026-12-11 · Synthetic differential

37588 passed 8 tests in 1.49s with .13 GB sampled anonymous. 37590 built
two synthetic inventories, six queries each, with byte agreement on all
1,984,560 ordered legal pair IDs, base and learned scores. Two A B B A blocks
gave these median CPU ms/query with one thread per native pool.

| Distinct masses | Bridge / ring pairs | Lookup control | Sweep | Both spaces and rescore control | Indexed | Full speed ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12,000 | 670,392 / 327,481 | 2.3860 | .1763 | 19.8835 | 17.3186 | 1.148× |
| 95,174 | 657,640 / 329,047 | 5.2652 | 1.2676 | 23.1145 | 18.7501 | 1.233× |

Lookup accelerated 13.53× and 4.15×. Full median wall times were 19.9136→17.3273
and 23.1732→18.7601 ms. Profile used 2.810 scope CPU-s, 3.097 process CPU-s
including imports, .159 GiB anonymous, .324 GiB process RSS. The reused JIT
and shared imported code put measured RSS slightly under the forecast floor.
These sizes match published inventory counts. The numbers of distinct masses,
query distributions and number of queries per projection are synthetic.

### 2026-12-11 · Follow-up prediction on ordered score accumulation

The sweep leaves >93% of the indexed cost in other work on the repeated grid.
Records find for ordered dot, parent dot and blocked dot found no previous
measurement. The historical rescore loop makes 38 dependent additions per
pair. Test a 64-pair transpose in 19 KiB of scratch, preserving the exact
feature routine, order and floating-point multiply then add, while allowing
the compiler to process distinct pairs in parallel. Require byte equality on
both grids, including final partial blocks. Keep the variant only if the
full indexed path improves on both grids. Predict a further >1.06× overall.
Measure isolated rescore and full search as above. Estimate 5–19 CPU-s
(.0053 CPU-h), .45 GiB RSS, with a floor of ~3 CPU-s for the existing profile
and ~.32 GiB RSS. Two CPUs, native pools one thread, 2G cap, 39s time limit
including a cold compile. No GPU.

### 2026-12-11 · Scratch layout correction

37594 passed all nine tests. 37595 met byte parity but the isolated dot
and feature loop slowed from 14.3792→16.1510 and 14.2881→16.0899 CPU ms/query
for repeated and distinct masses. Indexed totals with the transpose rose
17.4527→19.2390 and 18.8106→20.6615. Reject that implementation. Cost 6.525
scope CPU-s, 6.867 process CPU-s, .315 GiB process RSS, .163 GiB anonymous.

The transpose writes 38 discontiguous columns per pair. Test four contiguous
feature rows instead, each with a separate scalar accumulator, preserving feature
order and falling back to the same dot order for the tail. Predict the smaller
working set and independent additions will beat the transpose and improve both
indexed totals by >3% relative to the original dot. Require both totals to
improve, with the same equality checks, or retain only the mass index. Same jobs
and limits, ~6 CPU-s and .31 GiB floor from 37595, expected 8–15 CPU-s (.0042
CPU-h) with .43 GiB RSS including unit tests and JIT, 0 GPU-s.

### 2026-12-11 · Score order and array layout

37597 passed nine tests. 37598 four independent accumulators kept exact
bytes and modestly shortened indexed time from 17.3667→17.1863 and
18.6496→18.4299 CPU ms/query. Both changes were under 1.3%, short of the
predicted 3%, while a separate scorer needs another JIT specialization.
At 845 queries these differences amount to .15–.19 CPU-s. Retain the original
scorer. 6.140 scope CPU-s, 6.424 process CPU-s, .322 GiB RSS, .165 GiB anonymous.

Records find for column-major found no previous measurement. The feature loop
reads four channels of a single mass twice per pair from a channel-major matrix.
Test arranging those four channels contiguously before calling the unchanged
scorer. Require byte equality and >3% isolated rescore time reduction, including
conversion once per query, on both grids before adopting the layout. Predict
>5% on the larger grid, <3% on the smaller. Final synthetic test and profile
budget 5–16 CPU-s (.0045 CPU-h), floor ~3 CPU-s and .32 GiB from 37590,
forecast .45 GiB RSS, two CPUs, one native thread, 2G cap and 39s limit,
0 GPU-s.

### 2026-12-11 · Final implementation

37603 confirmed exact score bytes but conversion plus unchanged rescore
measured 14.1349→14.1646 and 13.8910→14.1296 CPU ms/query in two A B B A
blocks. Cost 2.698 scope CPU-s, 3.007 process CPU-s, .384 GiB RSS and
.220 GiB anonymous. Keep the original channel layout. 37604 passed all
eight retained tests in .38s with .01 GB sampled anonymous on the short
process. Ruff check and format pass. The retained implementation is the
one measured by 37590.

For a fresh producer construct one `ParentIndex(projected_bank)` per immutable
donor projection, iterate `index.spaces(evidence)` for bridge then ring,
and pass each space to the unchanged `parent_rank.rescore`. The signed
historical issuers remain unchanged. The profile excludes spectrum reading,
donor projection, rendering and downstream selection. It does not establish
real-data throughput. No real inputs, protected rows, releases or GPU accessed.

Reproduce the full differential with
`scripts/host/cpujob --mem 3G --threads 2 --time-limit 54s --name discovery-parent-fast-profile -- env CUDA_VISIBLE_DEVICES='' NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1 PYTHONPATH=. .venv/bin/python tests/test_discovery_parent_rank_fast.py`.
