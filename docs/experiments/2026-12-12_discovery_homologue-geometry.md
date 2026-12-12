---
date: 2026-12-12
line: discovery
arm: homologue-geometry
status: completed
result: "40252. Outside supervised formulas, 2,485 close N-free ester contrasts over 89 compositions have unrelated FIT response spread .849→2.059 mixed→2.001 balanced. Aromatic N-bearing 1.343→1.433→1.431. No outcome claim."
topics: inverse, architecture, training-recipe, instrument-shift
code: scripts/discovery/homologue_geometry.py
scratch: data/tmp/discovery_homologue_geometry_20261212/
---

## 2026-12-12 · Does the atom-pair response extend beyond the supervised molecules?

Search for 40098, geometry, memorization, unmeasured pairs and homologous located [the donor contrast](2026-12-12_discovery_branch-mass-contrast.md), [40195](2026-12-12_discovery_deployment-geometry.md), [40125](2026-12-12_discovery_deployment-inverse.md) and [the writer caution](2026-11-30_c3-writer-dpo_v1.md). 40195 found the median unrelated-query response SD rose .686→2.379 on 1,303 close ester contrasts from the direct supplemental assignments. Is that a distinction the new inverse can also express on related catalogue structures never in the supervised chemistry?

Same approved production-only geometry diagnostic. Use public catalogue structure contrasts only, on compositions present in neither fitting source. No additional measured inputs, linked observations, grade, protected role or scores on corresponding measurements. A composition absent from the two training rosters has no positive and no uniform negative exposure from its own formula. Shared substructures and alternative formula representations could remain. Comparing structural response spread is not a test of correct prediction.

Select compositions one to three CH₂ units either side of a 40098 direct close-pair formula, exact counts of every other element, within a 2–4,096 representative interval. These are related compositions, without requiring an actual one-atom edit of a particular molecule. Up to 128 physical groups per nitrogen status, equally spaced after sorting by nearest absolute shift then ID. N-free contrasts require ≥16 carbon and ≥2 oxygen in the new composition. Up to 256 evenly spaced representatives per group, omit four historical alias slots wherever present. Preserve all pairs at Morgan-2 ≥.65 using integer counts. Report complete support first, then bound repeated computation to 32 pairs evenly spaced in stable within-composition order for each of the disjoint ester, aromatic and remaining classes. Measure the same static geometry as 40195, including no-AP, unrelated FIT and terminal directions. Track equal-composition means separately plus common 30–70 changed AP coordinates. Report support limitations if absent.

Predict at least 100 N-free long ester contrasts from ≥10 previously unsupervised compositions, mixed sensitivity at least 1.7× original but smaller than the 3.47× in direct assignments, N-bearing aromatic increase below 30%. Expect the mixed-to-original increase to persist among 30–70 AP changes. Both very small support and equal-composition reversal would limit this inference.

Use only existing graph and packed bit caches. ≤512 compressed tiles (~.85 GB), ≤65,536 selected physical rows and ≤8.36M integer 32-word intersections; stream no graph histories. 1 CPU / 3 GiB cap / 34s for fixtures, .002 CPU-h/.65 GiB anonymous vs .001 CPU-h/.50 GiB baseline. CPU-only aggregate 4 CPUs / 7 GiB / 84s expected .007–.020 CPU-h, 3.8 GiB RSS/1.8 anonymous vs .005 CPU-h and 1.3 GiB RSS for loaded weights, cached addresses, reference vectors and contractions. 40195 needed 25.66 CPU-s, 1.895 GiB RSS and 1.106 GiB anonymous. No intermediate per-row product.

## 2026-12-12 · Response outside all 31,120 donor compositions

40246 passed two fixtures with .51 GiB anonymous. [40252 aggregate](../../data/tmp/discovery_homologue_geometry_20261212/summary.json) `3a58ad9c19d8dcfbd6cdb8d80c13ef9cfb0fb9827f500d84d27c4cf8ba6f4788`, 34.48 CPU-s, 2.294 GiB RSS and 1.437 GiB anonymous. 256 compositions, 88 / 70 / 98 at absolute nearest shifts of one / two / three CH₂ units. 31,282 drawing rows read through 503,614,293 compressed bytes, 694,710 close contrasts, no missing graph. Retained 7,666 contrasts among 9,304 structures after per-composition limits. Median SD on unrelated FIT spectra follows.

| Pair class | Sample | Formulas | Structure | Mixed | Balanced |
|---|---:|---:|---:|---:|---:|
| N-free acyclic long esters | 2,485 | 89 | .849 | 2.059 | 2.001 |
| Same, 30–70 atom-pair bits changed | 1,005 | 84 | .721 | 1.834 | 1.810 |
| N-bearing acyclic long esters | 477 | 21 | .775 | 1.832 | 1.814 |
| N-bearing aromatics | 2,331 | 94 | 1.343 | 1.433 | 1.431 |
| N-free aromatics | 389 | 29 | 1.158 | 1.372 | 1.366 |

N-free ester responses weighted equally over compositions average .898 / 1.976 / 1.925. Median sensitivity after erasing atom-pair bits is .605 / .989 / 1.065, with all channels and artificial orthogonal endpoints .726 / 1.805 / 1.924. A 2.43× change on physical structures from absent compositions is smaller than the 3.47× change within direct assignments. It is consistent with a transferable change in sensitivity, including the response to atom-pair distinctions. N-bearing esters show a similar shift, which argues against reading this as a nitrogen effect alone. Related compositions can preserve fragments, measurement-independent priors and naming conventions. No response was graded against a correct structure. Greater score dispersion can increase both confident mistakes and correct separations.
