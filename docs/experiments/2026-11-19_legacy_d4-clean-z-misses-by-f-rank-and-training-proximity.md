---
date: 2026-11-19
line: legacy
arm: d4-clean-z-misses-by-f-rank-and-training-proximity
status: completed
result: of 564 clean-z writer misses F ranks truth first on 172 of 563 F-supported (credited 322); truth beats lower writes .845 on true vs .571 on donor spectra; next: transfer F evidence into proposals
topics: generation, forward-model
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 12689 at b2b89c7b
---
### D4 · Clean-z misses by F rank and training proximity (2026-11-19, completed, CPU)

All 564 clean-z misses of writer A step 15000 at 512 draws. Nearest-training Tanimoto
is the v3 holdout's distance to eligible measured training, with .6 fixed as the
near/far split. F is step 4737. Insert the true key for the archived diagnostic
contest against natural A writes, score expected RR at ties, and count first and
positive RR@25. This prices a verifier with the truth made available.

| Training similarity | F first | F 2–25 | Outside 25 | F unsupported |
|---|---:|---:|---:|---:|
| <.5 | 78 | 94 | 104 | 1 |
| .5–.6 | 29 | 26 | 70 | 0 |
| .6–.7 | 15 | 11 | 46 | 0 |
| ≥.7 | 50 | 19 | 21 | 0 |

Reproduced 322/563 credited and 172 first among F-supported misses. Adding the whole
DB formula bucket leaves 313 credited and 169 first. F credits 227/402 distant
(<.6) versus 95/162 nearer misses. On NP-like queries it credits 45/104 distant and
22/53 nearer, 67/157 overall. The largest cell is distant with positive F RR.
An absolute claim about F's spectra needs a same-rival, wrong-bag control.

The paired formula-only and conditional q scores use the archived canonical
serialization. Truth-minus-rival medians on F-first cases were as follows. Compute
PMI per pair as conditional minus formula-only before taking medians. Columns need
not add after aggregation.

| F-first group | n | Median path length | q / prior / PMI against A first write | q / prior / PMI against top-F write |
|---|---:|---:|---:|---:|
| Training similarity <.6 | 107 | 48 | −10.87 / −4.52 / −3.91 | −3.74 / −1.57 / −1.13 |
| Training similarity ≥.6 | 65 | 105 | −17.17 / −27.30 / +6.91 | +25.01 / +13.63 / +8.72 |

The first write is selected by the actual generator, and top-F by the native
forward score. The pair joins use the archive's raw structure IDs. The metric-key
rank replay handles aliases separately, and a crossed scoring comparison needs one
pinned physical drawing per key. Canonical q margins and these selected rivals are
proxies for the underlying graph distribution.
The prediction that q would trail for both groups failed against the F-selected
rival. Choosing A's actual first write recovers a negative conditional median for
both. Formula-only preference matters even where F reads the query; longer paths
coincide with the largest nearer-group prior deficits.

Archived T-C supplies a partial intervention on F. On 302 D4 misses with same-formula,
same-library/domain/adduct donor bags, the mean fraction of sampled lower-ranked
writes that the truth beats is .845 on the true spectra and .571 on donor spectra.
For distant other chemistry it is .872/.492 (179 queries); for distant NP it is
.745/.571 (38). Against the original F-selected top 25, 109 truths lead on the
native spectra and 32 on donors. T-C pairs use matched subsets, nearest collision
energy, and possible donor reuse, with BF16 GPU native scores and FP32 CPU donor
scores. That last rank contrast has selection on the native score. The paired
writer spectrum interaction remains unmeasured.

Decision: prioritize transferring query-specific F evidence into proposals for the
distant, F-readable cell. Keep scaffold/partial-graph conditioning as a distinct
hypothesis for near, long-path cases with positive PMI. Drop standalone graph
marginalization from the next round until identical sampled trajectories show a
material objective benefit. Astra found additional mass on archive hits beyond
D1's cached paths; the complete-path probability on the misses remains open.

Final streaming run used .746 scoped CPU-s, .298 GiB process RSS and .196 GiB
anonymous peak, zero GPU. The first run's .794 GiB anonymous peak exceeded the
forecast because materialized score joins preceded filtering. Pushing projected
query filters into the scans and using streaming reduced that peak.
[Predictions](data/tmp/denovo_20261119/PREDICTIONS.md) ·
[Paired query rows](data/tmp/denovo_20261119/probability_wall.parquet) ·
[Cells and resources](data/tmp/denovo_20261119/probability_wall.json) ·
[First receipt](data/tmp/denovo_20261119/probability_wall_first.json).

