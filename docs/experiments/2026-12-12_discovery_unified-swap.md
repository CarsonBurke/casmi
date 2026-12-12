---
date: 2026-12-12
line: discovery
arm: unified-swap
status: completed
result: "38384 supplied-formula TRAIN. Swapping equal-size proposal menus recovered 94.47% [91.16%,97.50%] of indexed RR loss on 274 owners (.19008→.56171). On 137 missing owners RR .14144→.00310."
topics: generation, writer, inverse, eval-protocol, dev-panels
code: scripts/discovery/unified_swap.py, scripts/discovery/unified_swap_grade.py
scratch: data/tmp/discovery_unified_swap_20261212/
---

## 2026-12-12 · Is the generated advantage tied to the spectrum that picked the fragments?

Records search for 38307, same-inventory swaps and winner-source displacement found [38298 and 38307](2026-12-12_discovery_unified-grade.md), [the source mass ablation](2026-12-12_discovery_unified-conditional.md) and [38356 pricing parity](2026-12-12_discovery_unified-writer.md). The raw single-model union loses .38143 on 1,024 indexed controls. A learned-vector advantage of +2.0420 explains most of the +2.1234 winning margin on 334 lost firsts. This can arise if the scorer rewards chemistry typical of the fitting pool, if fragments are selected to exploit the same score used in final ranking, or both. Replacing a generated menu while preserving the exact elemental inventory and the scoring spectrum separates these within the available design.

**Intervention and prediction.** Freeze one rot_pair network, each spectrum, every DB competitor, the inventory and all graphs from 38295. For each of 411 owners with a shared formula, price every candidate generated for any peer in that formula against that owner's actual query. Verify the 396,400 existing owner-slot prices and keep their original values, issuing the remaining comparisons before accessing any answer. Exactly 177 formulas, 624 directed substitutions, 391,628 physical structures, 987,757 query and graph comparisons. Exclude no owner by outcome. After exact DB dedup, preserve shared graphs on both sides and sample excess exclusive proposals down to the shorter list using a fixed graph digest permutation independent of scores. Primary change is paired indexed RR@25 after replacement minus own, averaging uniformly over senders then over recipients. I predict own −.34 vs DB, substituted −.12, recovery +.22 on indexed queries. Expect more than half the loss to disappear. Predict the learned component of the top new score loses 1.3 points and explicit .35. Persistent loss from other spectra would support a source bias independent of self-selection or shared spectral structure. No claim of an independent or public score.

**Controls.** Also score full original and full swapped lists, cardinality-matched random draws from the pair union independent of scoring query, the full unique group pool, the unique pool of other owners and a size-matched draw from that peer pool. Use identical graph, alternate-answer, tie and catalogue witness rules as 38298. Require the original decisions exactly. Report generated maxima and their explicit and learned components, displacement on indexed queries, opportunity on missing queries, exact overlap, wrong-query behavior of the other spectrum's winner, and sensitivity excluding within-family swaps. Cluster 4,096 paired draws on connected components across shared formula and family. Reusing these spectra for both development and diagnosis and reusing the approved old donor inventory make this an adaptive intervention only.

**Resource declaration.** Real path 38295 priced 1,392,434 graphs in 1.10s after 1.82s loading and reserved 2.77 GiB. This run projects only 391,628 unique graphs once and adds explicit dot products, with the same FP32 precision and 8,192-row GPU tile. Forecast 4–9 GPU-s, 4–9 CPU-s ≤.0025 CPU-h, 3.1 GiB process RSS, 1.6 GiB anonymous and 2.2 GiB reserved device. Floor ~2s setup and .31s projection plus required authentication, 1.1 GiB anonymous, 1.0 GiB device. GPU via mlq priority 2 and gpuscope, 2 CPUs, 4 GiB host and 7 GiB VRAM, 26s. CPU grade separately via cpujob 2 CPUs 5 GiB 64s, 5–18 CPU-s ≤.005 CPU-h, 2.4 GiB process RSS, .9 GiB anonymous against 3 CPU-s authentication, contact recovery and family grouping, .5 GiB imports. Fixture checks per module via cpujob 2 CPUs 3 GiB 36s, 2–7 CPU-s, .95 GiB peak RSS against 1.5s/.4 GiB. No additional fit, querying of protected data or deployment decisions.

### 2026-12-12 · Cross-price release before grading

38373 passed both projection fixtures in 1.92 pytest seconds, .47 GiB sampled anonymous. 38374 gave receipt `ef650f940b51c2fcee4da2c03a7940abadd625226a440b3eeaecfe28f59e77c1`. 4.169s immutable input authentication and load, .799s projection and .008s final checks. 5.97 CPU-s, 2.09 GiB RSS, 1.031 GiB sampled anonymous, 1.984 GiB reserved device. For the 396,400 original slots, mean absolute difference 1.40e−8 and maximum 5.72e−6. All comparisons keep the original exact prices on these slots. The remaining 591,357 comparisons provide signed views from the same checkpoint. The scoring process has no answer or family inputs.

### 2026-12-12 · Displacement follows the selecting spectrum

38383 passed three additional fixtures, 2.05 pytest seconds and .46 GiB sampled anonymous. [38384](../../data/tmp/discovery_unified_swap_20261212/grade.json) authenticated 624 directed same-inventory pairs and all 411 original decisions, receipt `f486544a134bd25d3ea67cb20ce7a661e5b75d7fb91ccecb948d36e673f41b44`. 4.532 CPU-s, 1.224 GiB RSS, .458 GiB sampled anonymous. The owner-weighted paired estimates use the same 4,096 cluster draws across contrasts within each stratum, reporting pointwise 95% intervals. Draws use connected components of families via the full comparison graph.

| Menu | 274 indexed receivers | 137 receivers missing from DB |
|---|---:|---:|
| DB only | .583472 | .000000 |
| Original all | .188966 | .147322 |
| Foreign all | .561708 | .003097 |
| Own, paired size | .190075 | .141440 |
| Foreign, paired size | .561708 | .003097 |
| Same size draw from pair union | .239872 | .103124 |
| All peer proposals | .556303 | .003097 |
| Size-controlled peer pool | .560466 | .000811 |
| All peers plus self | .188966 | .147322 |

On 414 indexed recipient swaps across 136 components, the primary RR@25 change is +.37163 [+.32548,+.41617]. The fraction of indexed loss removed, (swap – own) / (DB – own), is **.94468 [.91160,.97500]**. Excluding same-family pairs leaves .94696 [.91325,.97588] over 267 recipients. Own selection beats the best database score 80.29% of the time vs 9.43% for the swapped selection. Their matched mean sizes are both 936.15 after DB deduplication. Just 19.06 generated graphs are shared per pair on average. The full group pool preserves nearly all the original damage. Using peers only, even with a larger 1,448-graph pool, removes most of it.

The best new proposal margin above the database head falls from +1.636 to −5.453. The learned component shifts from +1.536 to −3.350, explicit from +.100 to −2.103. The mean of all proposal scores shifts from 9.711 to .729. Selecting a winner with the other query and keeping that graph fixed scores just 1.761 under the receiving query, compared with 10.010 when the recipient chooses the best of the other's list and 17.099 for its own list. Thus the generated winners have limited unconditional advantage on the other spectra actually observed. No constant shift accounts for selection effects conditional on query and pool.

For 210 missing recipient swaps across 87 components, equal-size RR@25 fell −.13834 [−.19462,−.08925]. Reach fell .4818 to .0146. Correct structures and high-scoring wrong structures both depend on the measured query. Removing access to self-chosen proposals sharply limits the ability to supply missing answers. This intervention changes proposal relevance as well as selection pressure. It does not isolate the contribution of overfitting to generated fragments from selection of chemically plausible near-neighbors. Findings apply to reused TRAIN inventories with multiple owners.

Inputs are the immutable 38295 price and graph releases. The files under the declared path are `cross.f32` (7,902,056 bytes), `cross.json` (2,055), `pairs.npz` (563,720) and `grade.json` (38,002). Run the two modules in issue then judge order under the declared resource envelopes. The judge checks the issue pin and binds the previous physical slot controls.
