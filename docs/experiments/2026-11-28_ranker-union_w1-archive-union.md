---
date: 2026-11-28
line: ranker-union
arm: w1-archive-union
status: completed
result: "Masked W1 disjoint archive legacy .69060 → V7 K512 union .72154 (+.03094 [.02329,.03955], n=1,713); archived Writer V5 K16 overlay .89784 (+.17630 [.15718,.19615], 302 incremental truths)."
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

GPU encoder 28738 is queued behind H1 Forward job 28735. After
the signed slopes seal, score the 6,328,539 exact right drawing
pairs with the shared vocabulary, frozen source coefficients and
739 key exclusions. The previously measured V7 score rate
gives about 40 s of pair arithmetic. Key frontier resolution
and Parquet output add work for at most 676,380 unique offers.
Predict 40–300 s wall, 200–600 CPU-s and up to 2.5 GiB anon.
Declare 3.5 GiB host, four CPUs and 380 s through cpujob.
The late-label recall read uses projected exact-key hits and
the immutable chemistry reference, predicting 3–15 CPU-s,
less than 1 GiB anon, two CPUs and 1.5 GiB cap.

The dense H1 Forward attempt timed out. Its dependent 28738
was skipped before start. Encoder 28756 has the same declared
budget and waits for corrected H1 Forward job 28755 to reach
a terminal state.

### Writer V5 archive scope

The proven blind score tape comes from an 892-query decode.
That roster selected parent misses, pruned truths and sampled
present controls with W1 outcomes. The blind branches use
label-free formula proposals within that roster. They do not
supply the all-query serving policy requested for this line.
After scoring the catalogue side, the archive can measure its
incremental exact-key support on the covered queries with the
whole 1,713-query denominator retained. A full writer replay
requires a fresh label-free query roster, independent generation
witnesses and the frozen blind formula/donor policy.
[Writer V5 experiment](2026-11-27_writer-analog_w1-c3-rescue-v5-24k.md).

### Archive Writer V5 overlay admission

On the exact W1 archive union, late-join the already-issued
blind V5 top-16 scored prefix over its available query support.
Use the archive's original row order for exact score ties and a
single per-query metric key. Preserve the 1,713 denominator,
three classes, six chemistry cells and five thousand paired
family draws. Within the old selected 892-query cohort, W1
signals suggest perhaps .04–.08 recall increment on the total
denominator. This is realized retrospective archive support;
the original query selection used diagnostic outcomes.
Budget 8–30 CPU-s (one projected nomination read and paired
resamples), two CPUs, 1.5 GiB host and 75 s under cpujob.
No new model inference enters this overlay.

## 2026-11-28 · Masked W1 and Writer overlay results

The first readable archive formula matched 1,609 of 1,713
truth formulas. Encode 28756 processed 1,712 eligible roles
in 8.4 s, at 1.43 GiB anon and 1.05 GiB device peak. CPU
28765 required 134.50 s of scorer wall and 140 lease seconds
with 1.38 GB peak anon. Four shared-cache frontier batches
resolved 1,730 cold metric keys. It issued 676,182 offers
across 1,703 queries in a 12.76 MB tape. Read 28770 used
11 lease seconds and .80 GB peak anon.

| V7 depth | Legacy K128 + V7 | Paired gain vs legacy K128 | Chemistry-weighted union | Union with archived Writer V5 K16 |
| --- | ---: | ---: | ---: | ---: |
| 128 | .71629 | +.02569 [.01864,.03330] | .87013 | .89259 |
| 256 | .71979 | +.02919 | .87399 | .89609 |
| 512 | .72154 | +.03094 [.02329,.03955] | .87592 | .89784 |

Legacy all-source recall is .69060, including its 301
proven generated C3 truths. K512 adds 53 keys (5 C1, 48 C2)
and zero catalogue C3 truths. The catalogue-only union is
.54407 across all 1,713 queries. Widening V7 from K128 to
K512 adds nine truths on this set. The W1 chemistry-weighted
K512 difference against legacy is +.04987 [.03030,.07405].
The separate class standardization moves .71185 to .74761.

The signed Writer V5 prefix supplies 10,832 offers on 677 of
the 1,713 queries. It adds 302 truths at each V7 cap, 291 C3
and 11 C2. At K512 the archive overlay gain is +.17630
[.15718,.19615] plain, +.05402 [.04117,.07074] on the
chemistry-weighted read and +.15903 [.14258,.17482] under the
class mix. The original writer roster selected historical
misses, historical truncation cases, and present controls.
These numbers measure available archived support rather
than the output of issuing Writer V5 on every query. No
ranking change, all-query runtime or V4 fit follows from this
proposal-only late join.

[Exact nominations](../../data/tmp/ranker_union_20261128/w1-archive-union/score/nomination.json) ·
[Paired read](../../data/tmp/ranker_union_20261128/w1-archive-union/score/w1-recall.json).
