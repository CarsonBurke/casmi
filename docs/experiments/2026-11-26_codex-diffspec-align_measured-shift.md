---
date: 2026-11-26
line: codex-diffspec-align
arm: measured-shift
status: completed
result: "Observed precursor DiffSpec preserves right truth coverage; NP500 swap .06135/rho .04090 and stack +.00244, W1 analog +.01062 but full .00000 and noprov −.00055. Same gate outcome as formula shift."
topics: analogs, formula-adduct, metric-key, shortcut-leakage, training-recipe, eval-protocol
code: scripts/diffspec_align/prepare.py
scratch: data/tmp/codex_diffspec_align_20261126/measured
---

## 2026-11-26 · Observed precursor differences in DiffSpec

The [learned partial-map experiment](2026-11-26_codex-diffspec-align_soft-difference.md)
formed its whole-shift channel from the candidate and donor
exact formula masses, with a carrier hypothesis. This controls
for structure chemistry but also retains candidate formula
information on swapped spectra. Test the specified physical
whole-shift coordinate directly as observed query precursor
m/z minus observed reference precursor m/z. It includes the
carrier offset already. Keep stable and local graph projections,
smooth peak tolerance, donor selection, candidate rows, positive
and negative admission, and formula/ion-matched swap roster.
Reuse the support policy; because it requires nonzero evidence,
some staged contexts can change after the coordinate change.

Use the same 416-parameter head, 1,024 updates, batch 512,
learning rate .001, centered swap objective and exact GPU
score and family-OOF read. Use the same NP500 raw perm .100
and median Spearman .25 limits and positive incremental lift
over the NP500 stack and W1 full/noprov. Predict NP500 and H1
coverage above .50 and W1 within .04 of the previous .433.
The whole-shift change should affect the swap lane more, where
candidates can have formulas incompatible with the measured
precursor. Expect median correlation in .00–.20 and no
decisive strong W1 lift. Read as a fixed variant.

Budget the real CPU staging with the cached graph maps and
identical data binding, measured prior total 121.2 CPU-s
(minimum 75) and 1.46 GiB peak anonymous. Estimate 110–175
CPU-s with 1.4–2.6 GiB anon, 6 GiB inclusive, four cores and
750 wall-s allowing shared mmap I/O. The point test verifies
the observed zero-formula-but-nonzero-precursor fixture along
with the original three channels and missing evidence checks.
Estimate 4–10 CPU-s, 1.2 GiB cap, one thread and 35 wall-s.
Profile 27225 previously measured the same feature dimensions.
Run one fixed GPU job after the held tape is sealed. Forecast
.2–1.5 GPU-s and 15–55 wall-s including compile/cache, with 3
GiB host, 2 GiB device and 160 wall-s. The CPU result read
uses 12–35 CPU-s, 4 GiB cap, four threads and 165 wall-s.

### 2026-11-26 · Signed measured coverage

CPU 27228 sealed all four held packs and the fit tape in 196
wall-s and 64.0 CPU-s, with 1.47 GiB peak anonymous and 5.71 GiB
inclusive. NP500 right, W1 and H1 still score 334/500, 742/1713,
and 107/154 truths. NP500 swap now scores 159/500 versus 155/500
with formula coordinates. The fit roster retains 5,972 of the
original 5,973 matched query/swap/reference tuples. There are
zero newly admitted tuples. The full provenance census and
held-key/copy exclusions are unchanged. Job 27229 passed three
peak fixtures, including the observed precursor displacement.
[Preparation receipt](../../data/tmp/codex_diffspec_align_20261126/measured/staged/prepare.json).

### 2026-11-26 · Matched result

GPU 27230 fit and scored all four lanes in one 14 wall-s lease.
Measured peak VRAM was 1.2 GiB and peak anonymous host was 1.3 GiB.
CPU 27231 replayed all four frozen panels in 24 wall-s, 12 CPU-s
and 1.30 GiB peak anonymous. Estimated and measured geometry
coverage, guard enrollment and acquisition support stay in the
preparation receipt. The OOF family intervals below apply to
the original frozen candidate sets and full 853,685-row W1 shelf.

| Outcome | Formula shift | Observed precursor shift |
| --- | ---: | ---: |
| NP500 standalone | .19400 | .19344 |
| NP500 raw swap MRR | .05739 | .06135 |
| NP500 neutral-fill swap MRR | .09918 | .09990 |
| NP500 median raw Spearman | .04343 | .04090 |
| NP500 stack OOF change | +.00244 | +.00244 |
| NP500 swapped stack, right-weight replay | +.00191 | +.00191 |
| W1 disjoint analog-only OOF change | +.01053 | +.01062 |
| W1 full OOF change | .00000 | .00000 |
| W1 noprov OOF change | −.00097 | −.00055 |
| H1 stage2 OOF change | −.00495 | −.00495 |

The NP500 stack difference from baseline has a family
interval [−.00553,+.01076]. The swap replay difference
is [−.00023,+.00521]. Raw Spearman uses 214 queries with
varying scores in both lanes and 4,725 finite aligned rows.
W1 analog lift has interval [+.00508,+.01625]. NP C2 and
PubChem C2 analog increments are +.01780 and +.01443,
with intervals crossing zero. W1 noprov overall has interval
[−.00153,+.00006]. W1 full +2q also falls .00148
[−.00303,−.00032], and noprov +2q is unchanged.
The original W1 positional pairs still read 11 wins,
one tie and six losses. The observed-coordinate arm passes
both standalone swap gates and misses both strong W1 gates,
even with greatly increased scoreable truth coverage.

[Fit](../../data/tmp/codex_diffspec_align_20261126/measured/fit/fit.json) ·
[Held score receipt](../../data/tmp/codex_diffspec_align_20261126/measured/scored/score.json) ·
[Full measured-coordinate read](../../data/tmp/codex_diffspec_align_20261126/measured/read/report.json).
