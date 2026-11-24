---
date: 2026-11-09
line: legacy
arm: casmi-generate-partspec-the-part-spectrum-generator-and
status: completed
result: partspec part-spectrum scorer on e180 samples (own molecule withheld): C2 MRR@25 .828 (n 86), C3 .409 (n 90); paired vs probe C2 -.003 +/-.019, C3 -.092 +/-.030 (probe used richer queries); all-1000 rows C3 MRR@25 .306 (n 464)
topics: generation, c3-absent-truth, e180
moved_from: ABLATIONS.md line 9487 at b2b89c7b
---
## 2026-11-09: `casmi.generate.partspec`, the part-spectrum generator and scorer as a module (completed, CPU only)

Code: `src/casmi/generate/partspec.py`, `tests/test_partspec.py`. Index: `data/tmp/partspec/index` (412,104 parts of 166,409 enveda-180 molecules outside the eval pools; [M+H]+ only; build 50 s). Scorer is variant C of "What the probe's pooling costs" (per energy class, mean sqrt intensity, bins at or below the part ion). Generated pairs are pre-ranked by a separable bound (composed cosine if the two signatures share no bin), the best 2,000 rescored exactly; ranks are over molecules, not pairs.

| e180 sample, truth's exact mass at 3 ppm, own molecule withheld | n | MRR@25 | top-1 | top-25 |
|---|---|---|---|---|
| C2 among served database rows (cap 2,000), sample seed 1 | 86 | .828 | .767 | .930 |
| C3 among generated molecules, sample seed 1 | 90 | .409 | .311 | .711 |
| C2, sample seed 0 (ranked before the molecule dedup) | 83 | .795 | .699 | .952 |
| C3, sample seed 0 (ranked over pairs) | 92 | .418 | .293 | .761 |

- 8-10% of sampled C3 queries have no [M+H]+ spectrum at a known energy class and are skipped (not in n); C2 also drops queries whose truth is not a served database row. The test store has 193 [M-H]- of 1,209 spectra; no negative-mode index exists.
- C3: truth joined .911 (seed 1) / .967 (seed 0); the bound's top 2,000 lost none of them. On 40 reached C3 queries the truth's rank is identical with 500, 1,000, 2,000 or 8,000 bound-ranked rivals (MRR@25 .392 each): all rivals that beat the truth are in the bound's top 500. Ranking by the bound alone: .407 (seed 1).
- **Paired against the probe on shared queries:** C2 -.003 +- .019 (n=70); C3 -.092 +- .030 (n=71). The probe built the query from every [M+H]+ spectrum of the molecule; an eval query holds a subset (of 300 e180 queries, 47 have all four classes against 168 molecules that do), as test queries do. Truth scores agree exactly where the query has all four classes. So the probe's C3 .516, and both arms of its +.105 per-energy gain, were measured on richer queries than real ones; the gain is not re-measured on real queries.
  - Two explanations I tried first were wrong: rival-set size (see above) and parent sampling (evenly spaced 30 parents .414, 200 parents .411, first 30 by mol_id .409).
- Scores can exceed 1 (max seen 1.13): a query peak is spread over three bins and a signature occupying adjacent bins is credited for each. Inherited from the probe; not fixed.
- **`rows` over all 1,000 e180 eval queries, masses from the query's own [M+H]+ precursors at 5 ppm, 500 molecules per query** (`data/tmp/partspec/rows_e180.parquet`, 14 min): C3 (464) truth in the 500 .793, top-25 .623, top-1 .216, MRR@25 .306; C2 (536, truth competing only with generated rivals) in the 500 .780, MRR@25 .266. Lower than the exact-mass sample; whether from precursor error beyond 5 ppm or the wider window's extra rivals is not separated. The served pipeline solves the formula for 98-100%, so its formula masses should replace the precursor masses.
- Not measured: anything under the served stage 2 or against W1; pooling with database rows using this scorer (the earlier offset result used the pooled scorer and rich queries); np/pub.

