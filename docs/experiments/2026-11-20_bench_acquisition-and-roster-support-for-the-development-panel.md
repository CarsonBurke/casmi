---
date: 2026-11-20
line: bench
arm: acquisition-and-roster-support-for-the-development-panel
status: unknown
result: unknown
parent: One native frozen F execution path
---
### Acquisition and roster support for the development panel (2026-11-20)

**Prediction.** Profile the historical C2 archives by pool and the
unlabeled competition input. Use released peak counts, ordered scan
counts, cached exact nearest measured writer-train similarity, and
physical W1 pool and shortlist sizes. Keep both the full roster and
the truth-formula subset of each historical roster. Expect larger
truth-formula shortlists and a higher edited-row share in np/pub than
in e180, and much denser competition spectra than in the Enveda
confirmation release. Reuse the frozen H1 receipts in the comparison.
No H1 profile job, new scorer, ranking or model inference.

The minimum is one narrow projection over the 41.5M historical W1
pool rows and about 1.9M shortlist archive rows, plus existing scan
offset and novelty metadata. Estimate 4–12 CPU-s, zero GPU and
<.5 GiB anon with a 131,072-row streamed projection. Only the small
per-query and per-scan count tables need to remain resident.

**Result.** The metadata replay used 2.79 scoped CPU-s, 1.97 wall-s,
.168 GiB anon and zero GPU after correcting a confirmation schema
projection. Historical np/pub/e180 C2 has 113/779/536 bags, released
peak medians 127/31/223, measured writer-train similarity medians
.781/.729/.643, and truth-formula shortlist widths 478/452/303 at the
median. The full-roster truth-formula medians are 6,713/5,694/4,370.
Generated or guided rows comprise 86%/85%/59% of the respective
truth-formula shortlists. These count physical rows. The competition
input contains 1,213 timsTOF scans and has a median 230 released
peaks compared with 18 on the Enveda outer confirmation release.
The retired H1 archive supplies acquisition and ranking receipts.
A matched H1 nearest-train and roster-size profile remains unavailable.

Use the native-energy timsTOF comparison for test-facing changes and
the independent WFSR/Tübingen comparison for cross-domain claims.
Report the gain on each separately at frozen obscurity weights and
retain the standalone and full-chain reads. No new rank scores or
panel qualification from this census.
[Scoped metadata receipt](data/tmp/bench_20261120/shift_support.json) ·
[Revised qualification protocol](docs/bench.md#primary-development-proposal)

