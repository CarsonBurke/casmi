---
date: 2026-11-25
line: iso-rag
arm: e2e-full-scan-c1
status: completed
result: "Full scans at fixed exact owners improve standalone C1 .43571 to .45286 on 175 bags; the E2E v1 overlay changes C1 −.00381 [−.01382,+.00578]."
topics: library-matching, analogs, shortcut-leakage, eval-protocol
code: scripts/iso_rag/c1_multiscan.py
scratch: data/tmp/iso_rag_20261125/e2e-full-scan-c1
---

## 2026-11-25

The native E2E library input can retain all independent measured
scans for an owner already admitted by bag-level spectral retrieval.
Test the exact comparator on the signed W1 slates with the established
14-owner copy quarantine. Remap historical same-adduct census pairs
through the corrected bag/key crosswalk to native drawings. Reclose
copies using the combined archived census and wider W1 replay edges.
Keep compatible acquisitions only. Exact owners are chosen by the
existing spectrally ranked signed donor roster.

Use one direct cosine recipe throughout. Compare admitted R4
exact scopes across available query scans while restricting the
reference to the physical prefix scans, then expand every independently
authorized reference scan of those same owners. The third arm also
admits same-key owners from the measured wider spectral roster.
For each candidate compare the best qualified cosine per native
query scan and divide the sum by the whole query scan count.
An uncovered candidate has no measurement. An uncovered scan in a
covered bag contributes zero. Class labels are used only in the read.

Predict increased exact support on multi-scan C1 owners while the
paired fixed-donor improvement on the matched same-adduct panel
remains uncertain. Quantify the retained candidate rows, physical
scan comparisons and C1 MRR@25 for the 175 qualified C1 bags.
Report all-W1 C2/C3 coverage through measured score incidence.
The fixed prefix-owner comparison isolates scan expansion.
The wider owner comparison measures an additional authorization step.
Train no coefficient.

Before copy union, 72,645 candidate scan comparisons match wide
owners and 8,861 fall in C1. Reuse independent exact-copy and
processed-copy ledgers plus existing raw spectral arrays. Upper
bound 75,000 candidate comparisons, fewer distinct physical scan
pairs. Forecast 25–130 CPU-s (minimum 12 for signed bytes and
physical cosines), .8–2.1 GiB anon (minimum .6), four slots, 7G cap,
540 s limit, zero GPU. No retriever or new trunk training.
[Prior W1 role verification](2026-11-25_iso-rag_v4-flash-flagship.md)
[Localization controls](2026-11-25_iso-rag_diffspecnet-w1-ab.md)

### Same-adduct result

CPU 26362 scored 65,221 physical pairs on 2,736 W1 queries in
12 s. It used 5.17 CPU-s and peaked at 1.31 GiB anon, 4.24 GiB
inclusive. The combined copy closure vetoed no additional pair
after the 14-owner quarantine. The same-adduct comparison
does not measure carrier-shifted copies of unissued query scans.

| Scope | Candidate rows with scores | C1 MRR@25 |
| --- | ---: | ---: |
| Prefix owners and prefix physical reference scans | 871 | .43571 |
| Prefix owners and all eligible reference scans | 921 | .45286 |
| R25 owners and all eligible reference scans | 1,056 | .45000 |

Scan expansion with fixed owners changes C1 by +.01714
[−.00296,+.04011], and all W1 by +.00645 [+.00343,+.00958].
Widening the exact owner scope changes C1 by −.00286
[−.00882,0] on top of scan expansion. Intervals are paired
95% family bootstrap. These are standalone direct cosine reads.
[Standalone report](../../data/tmp/iso_rag_20261125/e2e-full-scan-c1/read.json)

### E2E handoff and fixed overlay

Export the candidate-level three-arm evidence table. Reuse the
identical comparator and verify the signed E2E v1 W1 score receipt
binds the same candidates and R25 donors. Rank by the frozen score
quantile plus .5 times the difference between full and prefix
exact scores, with zero for missing contributions. The admitted
owners are fixed to the prefix. No validation weights are fit.
Predict a small or uncertain overlay effect on the strong E2E
reader. This is sensitivity on the same W1 cohort. Register the
previous compute declarations and limit. The additional input is
one signed candidate score file and one small feature export.

CPU 26364 completed in 15 s using 6.29 CPU-s and 1.17 GiB
peak anon in the sampling scope (3.49 GiB inclusive). The
standalone arms replayed exactly. On all W1, the E2E v1 base
.46377 moves to .46412, +.00035 [−.00241,+.00293]. On the 175
C1 bags, .57980 moves to .57599, −.00381 [−.01382,+.00578].
The fixed overlay does not support a default E2E change.

The signed candidate export keeps the stored score columns and
missing values per native bag, graph row and corrected key.
For integration, use an optional separately initialized candidate
residual. Keep the spectral retrieval roster identical for
present and ABSENT examples and avoid a raw reference-count input.
The sparse analog site branch should pool joint cleavage events
against native row-level responsibilities. It should carry a
signed physical donor peak coordinate and partial shifts even
when the neutral formulas agree. Test any distinct-owner bonus on
an independent panel against Flash⁴-weighted Morgan with measured
acquisitions held fixed.
[Fixed overlay report](../../data/tmp/iso_rag_20261125/e2e-full-scan-c1-overlay/read.json)
[Candidate evidence](../../data/tmp/iso_rag_20261125/e2e-full-scan-c1-overlay/exact-features.parquet)
