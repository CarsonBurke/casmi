---
date: 2026-11-28
line: ranker-union
arm: w1-archive-union
status: running
result: "Signed W1 prep covers 1,713 queries; mask 739 exact C3 catalogue keys. All 301 legacy C3 hits independently generated or guided. Actual V7 union recall pending."
topics: retrieval-recall, c3-absent-truth, shortcut-leakage, eval-protocol
scratch: data/tmp/ranker_union_20261128/w1-archive-union/
---

## 2026-11-28 · Before the read

The release owner's conditional catalogue audit reports .71454 legal
union recall from V6 on the first readable archived legacy formula.
That calculation uses truth-formula per-lane ranks intersected with
the historical selector. Issue exact V7 on the measured-acquisition
archive's first readable formula and compare K128/256/512. Predict
.71–.75 union recall with the legacy K128 and fewer than seven new
percentage points at K512. This archive uses historical multi-reader
ordering and does not supply the production Stage-1 formula/rank tape.

Freeze the 1,713 W1 donor-disjoint queries. One query has no readable
legacy nominee and retains an empty V7 branch. Use the signed W1 class
roster (67 C1, 907 C2, 739 C3). Apply the C3 catalogue mask before
key deduplication and K truncation. The archived W1 legacy branch
contains 301 measurable C3 truth hits. All join the original masked
pool as independent generated or guided products, with all four
catalogue/library flags false. Preserve that provenance. Never count
an exact C3 catalogue truth as a generated offer.

Exact formula census covers 1,576 formula groups, 5,443,390 distinct
catalogue drawing rows and 6,328,539 right comparisons across the
1,712 queries with a first formula. The K512 V7 bound is 676,380
distinct keys emitted before the final late-truth read. Report
paired recall on the 1,713 queries, use the six signed chemistry
cells and the separate board class mix where support is defined.
Profile the GPU and CPU paths prospectively before queueing.
[Archived V6 correction](2026-11-28_kaggle_active-v7-board-autopsy.md).

### Legacy generation provenance

The 301 exact C3 hits match upstream `generated` or `guided`
rows 301/301. Of those, 160 have both flags, 116 guided alone,
and 25 generated alone. None has PubChem, COCONUT, LOTUS, or
library membership in the original masked pool. The archive's
display source names record slate provenance and cannot identify
the generation policy. The training contract now binds the
original `legacy_rank` on catalogue offers and a distinct
`legacy_generated_rank` with a signed independent issuance
witness on generated offers.

### Archive preparation admission

Project the frozen W1 rows, bind the original guided pool and
match its physical provenance by bounded Parquet row groups.
Read about 1.2 GB to bind the pool and project at most 390 MB
of needed source and spectral columns. Predict 20–70 CPU-s
(floor the projection, hash and one row-group join), .8–1.3 GiB
anon, two CPUs, 2 GiB host and 120 s. This preparation makes
no GPU call and seals the query, provenance and mask inputs.

CPU 28736 sealed the original pool binding, 1,713 query roles,
1,712 first-readable formula lanes and 739 catalogue exclusions.
The lease took 12 s. Peak anon 1.83 GB exceeded the prediction,
under the 2 GB declaration, with MemoryHigh page reclaim. The
archived V7 slopes and candidate scores have not been reused or
recomputed for this read.
[Preparation receipt](../../data/tmp/ranker_union_20261128/w1-archive-union/inputs.json).

### V7 W1 encoder admission

Encode the 1,712 signed formula/acquisition rows as nine padded
192-query batches using the frozen V7 endpoint. The input pack
is 25 MiB. The comparable H1 one-batch job took 10.6 s scoped
including startup. Predict 10–25 scoped s and about 1.5 GiB anon
and 1.5 GiB VRAM. Declare 2.25 GiB host, 1.75 GiB VRAM, two CPUs
and 75 s. Queue at priority 2 after the H1 Forward job.
