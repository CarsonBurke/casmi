---
date: 2026-11-24
line: c3-search
arm: guarded-seed-pools
status: completed
result: "guarded top-16 delta donor coverage vs unrestricted: z_np 91/204 to 195/204; z_other 151/534 to 487/534; np500 224/500 to 475/500"
topics: generation, editsearch-guided, c3-absent-truth, shortcut-leakage
---

## 2026-11-24 · Guarded seed pools for C3 search

The biosynthetic arm retrieved eight analogs without constraining formula. For 88% of the off-formula analogs the
heavy-atom difference exceeded two, and most had no route in the tested grammar. Retrieve both unrestricted and
delta-compatible analogs in one hybrid-entropy search. Filter the latter by exact elemental delta before top K.
A compound beyond the restricted tailoring grammar can still enter through the unrestricted arm. Prior work found
with `records find --topic editsearch-guided` and `records find delta` includes the
[biosynthetic diagnostic](2026-11-21_gen_biosynthetic-edit-arm-on-clean-z-np.md),
[crossover conversion](2026-11-22_gen_crossover-read-at-donor-cap-512.md) and
[D24 two-wave search](2026-11-20_legacy_d24-two-wave-edit-reach-on-exact-c3-510-misses.md).

### Predictions before input assembly

- 738 clean-z queries (204 z_np, 534 z_other) and 500 np500 queries, using the writer-lossless rosters and their
  physical acquisitions. Use the measured target formula as an oracle formula control. Exact truth/series
  identities and their reference copies are ineligible for catalogue and library seeds. Generated writer
  proposals can independently match a held truth. No target label enters the search input.
- Top 16 unrestricted donors have at least one compatible off-formula donor in 40% [25%, 55%] of z_np bags.
  Delta-first selection raises coverage to 75% [55%, 90%]. Spectrum similarity will drop for the compatible arm.
  A later record will test whether this buys exact one- or two-edit reach.
- CPU only. Guard/retrieval estimate 0.30 CPU-h, plus 0.15 CPU-h for reading and keying candidate seeds.
  The analytic floor is one masked selection over the hybrid score vector per physical acquisition, two
  selections sharing that vector, one packed writer decode per selected raw proposal and one certificate per
  unknown candidate identity that can enter the seed slate. Anticipated anon peak 2.8 GiB with four CPU workers
  sharing mapped search indexes. The resident minimum is one similarity/selection workspace per worker plus
  query/owner/seed-column arrays, estimated 0.65 GiB exclusive of Python/Arrow and cached store pages. Register
  any subsequent edit/scoring job separately.

### Acquisition correction before assembly

The switch/control and lossless training streams exclude the 1,238 exact measured identities. The registered
near-copy closure found six query scans with independent-owner copies eligible for both training streams.
Withhold those scans from every new score and analog search. Four clean-z queries lose their archived writer and
catalogue-PMI seed lists because the archives consumed the affected bags. Query 208118 has no original acquisition
left and stays in the denominator. The other three can still retrieve donors from their remaining acquisitions.
No affected acquisition was found on np500. The panel-only assembly is estimated at 10–25 CPU-s, with 0.7 GiB
anonymous peak and a 0.3 GiB minimum for projected metadata, masks and the common key store's lookup.

### Cold writer keying adjustment

Panel binding (24904) and catalogue read (24907) completed. The former used 4.79 CPU-s and 0.63 GiB anon.
The latter retained 15,544 clean-z and 10,520 np500 catalogue rows, using 18.37 CPU-s and 1.66 GiB anon.
The original writer plan tried to key the full first 100 candidates at once. Its progress on 24906 implies roughly
4 CPU-s per 64-candidate chunk, before subsequent lanes. Stop this job and retain 40 candidates per weight
using 16-row increments and validated lane checkpoints. This preserves the top-eight edit seeds and the first 25
native ranked distinct draws. In the output comparisons, Reach@100 is bounded by these input slates and is
reported with their sizes. Estimate 0.88 CPU-h after the cap change (floor 0.78 CPU-h for decode plus measured
keying cost), ~0.9 GiB peak anonymous and ~0.45 GiB working minimum. Run through four CPU workers, no GPU.
The gate remains a comparison at matched candidate budgets.

### Analogue formula-group binding correction

Job 24905 spent 1,052 CPU-s and peaked at 0.83 GiB anonymous. Its preferred channel was uniformly empty because
Polars emitted index-first columns and the mapping was inadvertently reversed. The formula intersection itself
is nonempty on the real library. The retrieval result is invalid for the preferred/unrestricted contrast.
The replacement explicitly selects formula then group code and verifies that a panel has eligible groups before
scanning. Predictions are unchanged. Forecast 0.32 CPU-h (floor 0.29), 1.0 GiB anon with ~0.68 GiB minimum,
and 3 GiB cap for index pages. The first audit job using the invalid seed file was cancelled.

### Measured donor coverage

Job 24926 completed on all 1,238 guarded bags. The hybrid pass cost 1,215 CPU-s and 0.955 GiB peak anonymous memory.
The additional preferred selection and associated process work cost 163 CPU-s relative to the invalid
unrestricted-only first run, a 15.5% difference under shared-host load. The contrast below counts whether a
bag has any off-formula donor compatible with at most two elementary changes among its 16 retained analogues.

| Panel | n | Unrestricted | Delta first | Mean best hybrid similarity |
|---|---:|---:|---:|---:|
| z_np | 204 | 91 (44.6%) | 195 (95.6%) | .686 → .510 |
| z_other | 534 | 151 (28.3%) | 487 (91.2%) | .772 → .577 |
| np500 | 500 | 224 (44.8%) | 475 (95.0%) | .772 → .620 |

This establishes a formula-coverage gain. The exact edit witness audit measures whether the extra analogues
are structurally useful. The scored beam experiment measures whether any reach gain survives the added decoys.
[Seed and resource receipt](../../data/tmp/c3_search_20261124/inputs/analogs.json).

The first guarded K=40 clean-z w=0 lane completed on job 24921 with 29,047 candidates in 2,127 CPU-s and
0.55 GiB peak anon. It is retained. The cold key cost was about twice the all-lane estimate, so split the three
remaining lanes into independently admitted CPU jobs using the same archives, caps and key logic. Forecast
0.56 CPU-h (minimum .50) for clean-z guided and 0.4 CPU-h apiece (minimum .36) on np500, with peak anon
0.65 GiB and 0.4 GiB minimum for each worker set. This changes work placement only.

### Sealed writer and catalogue inputs

The exact K=40 writer slate retains 29,047 unguided and 27,557 guided clean-z rows, plus 19,777 unguided and
18,319 guided np500 rows. The four lane receipts report 5,442 CPU-s combined and 0.55 GiB largest anon
peak. The sealed `inputs/` directory holds roughly 15 MiB. Combining the six source slates checks formula,
seed eligibility and uniqueness by metric key. All 1,238 queries remain on the roster.
[Input manifest](../../data/tmp/c3_search_20261124/inputs/manifest.json).
