---
date: 2026-12-11
line: discovery
arm: system-shift
status: completed
result: "Assembly 84/739 → 27/845 hits. New donor masks account for 22–26. Fixed shared-mask rates can explain the historical mean under library bounds only with ≥70 hits in 74 earlier decisions on disappearing masks."
topics: eval-protocol, prior-shift, generation, instrument-shift
code: scripts/discovery/system_shift.py
---

## 2026-12-11 · Before aggregate comparison

Records search found [37485](2026-12-11_discovery_system-grade.md) with 27 assembly hits on 845 historical decisions, all covered by Direct, and [37178](2026-12-11_discovery_assembly-rank.md) with 84 joint hits on 739 source-excluded decisions. Both are already exposed. The latter reported 24/159 natural, 38/324 deleted and 22/256 controls. What source and acquisition marginals are actually shared, and is the gap confined to a single reported stratum?

Read only the two published aggregate JSON snapshots a735770f and e424b96e. Bind hashes to bytes before parsing. Compare unweighted hit rate and mean reciprocal rank at 25 where supplied. Preserve the separate historical .85/.15 weighted RR and distinguish compact from charged positions. Count source, library and instrument marginals using only reported cell sizes, rank means and explicit hit fields. If hits are withheld use feasible bounds implied by the displayed means and population totals, never individual labels. Check overlap with the published Direct coverage and report only common stratifications that are actually defined identically. No new keys, raw model predictions, individual assignments, policies or data products.

Predict historical owner-average assembly RR remains at least .015 below source-excluded mean RR. Expect little directly comparable source or instrument stratification in the two reports. This can constrain explanations and cannot identify a mechanism from population differences.

CPU only. Tests and aggregate analysis via cpujob 2G, 2 CPUs, no GPU and together below .01 CPU-h. Minimum two short JSON digests and one marginal pass, ~.05 CPU-s and .02 GiB process RSS plus test runner. Predict 1–6 CPU-s combined, <.6 GiB process RSS. No persistent data products.

### 2026-12-11 · Released axes and source-mask sensitivity

37504 authenticated both snapshots. 37517 verified the owner partitions. Both completed in the sub-second monitoring window with a .01 GiB sampled anonymous peak, too brief for peak estimation. 37485 reports 13/607 members and 14/238 masked, all covered by Direct. NP masks have 12/97 hits versus 2/141 for Enveda 180. The [earlier source census](2026-12-11_discovery_far-proposer-source.md) reports 159 natural absences all carrying GNPS among 384 GNPS-associated owners. The grade provides no source-by-instrument intersection. The only comparable endpoint is owner-level coverage within each historical cohort.

Before reading the group counts, extend to the [37514 supply analysis](2026-12-11_discovery_system-supply.md) following coordination with its author. Use only its authenticated aggregate deployments and the [published family mapping](2026-12-11_discovery_system-donors.md). For every earlier mask allocate latent integer hits, preserving 84/739, then project fixed rates onto matching target masks. Bound the resulting expected hit count. Allow unseen target masks any rates first, then restrict them to feasible observed marginal counts as a sensitivity. Enforce the published GNPS association without assuming that every associated owner has an exclusively GNPS mask. Check what changes under that stronger assumption for natural hits. This is rate transport and not a statistical test of equal population rates. Predict aggregate marginals cannot distinguish a rate change from composition alone without additional source constraints. No raw masks or labels. The existing CPU budget covers a further aggregate pass, tests and final run, minimum .1 CPU-s and .03 GiB per pass, expect combined ≤8 CPU-s and ≤.6 GiB resident.

### 2026-12-11 · Prespecified constraints on overlapping sources

37531 read the supplied signed aggregate deployments in .051 CPU-s with .019 GiB process RSS. Shared source vetoes account for 665/739 earlier decisions and 343/845 historical decisions. The eight target families match the [donor table](2026-12-11_discovery_system-donors.md). Of 384 earlier GNPS-associated decisions, the single-family GNPS source mask has 356. Thus up to 28 have GNPS alongside another family. The 24 natural hits do not alone guarantee any minimum on GNPS-only. Preserve that uncertainty.

Compute the minimal number of earlier hits that must be on the 74 vanished-mask decisions if fixed source-specific hit rates can produce the aggregate target expectation with the observed interval of unseen-source counts. Then additionally impose the reported target source bounds one family at a time. Collapse MassBank and MS-DIAL into the reported sixteen-plus-six "other" category where their individual allocations are unknown. Treat these as constraints on expected counts, allowing fractional contributions. Give an explicit compatible allocation if possible. As sensitivity allow arbitrary success on new masks versus observed source-constrained counts, restrict vanished-group hits to at most half of those decisions, and test the stronger hypothetical that all 24 natural hits shared the GNPS-only donor set. No new data or hypothesis tests and unchanged budget.

### 2026-12-11 · Recovered aggregate constraints

37561 authenticated the two grades and matched their issuance receipts to [37514](2026-12-11_discovery_system-supply.md). The owner-average RR fell from .045070 to .016590, a difference of −.028479. The historical .85/.15 mean was .014399. Original charged and compact ranks agreed on credited positions. The proportion of owners in the top 25 fell from 84/739 (11.37%) to 27/845 (3.20%). Mean RR **given a hit** rose from .39650 to .51921. This arithmetic locates the deficit in top-25 coverage. Selection into the surviving set makes the conditional means unsuitable as a ranking comparison on matched truths.

Historical assembly hit 27/784 of Direct hits and 0/61 Direct misses. It hit 13/607 members, 12/97 masked NP and 2/141 masked Enveda-180. Those last two groups each had 11 Direct misses and zero rescues. Earlier source-excluded controls yielded 22/256 hits, deleted 38/324 and natural 24/159. [36548](2026-12-11_discovery_far-proposer-source.md) placed all 159 natural decisions on at least one GNPS source, 142 with Orbitrap and 18 with QTOF. The historical 118 GNPS examples are all members. Earlier sources and instruments can overlap. The historical [acquisition groups](../../scripts/posterior/domains.py) use one library per owner and combine mixed instruments under other. The two grades do not expose the cross-tab needed for a like-for-like comparison.

37517 and 37561 yielded the following conservative count intervals. A cell with h heads and k other hits contributes between h + k/25 and h + k/2 total RR. Keep integer pairs compatible with both rank means and reported totals over each partition independently. Ranges need not be jointly attainable across axes.

| Historical axis | Owners | Assembly hits | Owner RR |
|---|---:|---:|---:|
| NP | 196 | 18–21 | .057732 |
| Enveda-180 | 300 | 4–7 | .005011 |
| GNPS | 118 | 1–4 | .001695 |
| MassBank and MS-DIAL | 22 | 1 | .045455 |
| MoNA, Pluskal, RIKEN and SpectraVerse | 209 | 0 | 0 |
| timsTOF | 496 | 22–25 | .025844 |
| Orbitrap | 145 | 1–4 | .001379 |
| QTOF | 165 | 1 | .006061 |
| Other instruments | 39 | 0 | 0 |
| Member timsTOF | 258 | 8–11 | .023354 |
| Member single scan | 186 | 3–7 | .013313 |
| Masked single scan | 39 | 4–9 | .078205 |

### 2026-12-11 · Can changing source proportions alone explain the count?

Treat an earlier donor mask with n recipients and h unobserved hits as having fixed empirical rate h/n. For m recipients under the same mask on the historical panel this contributes m × h/n expected hits. The six returning masks have 665 earlier and 343 historical recipients. Each earlier hit on those masks contributes at least 118/356 expected hits. The 74 earlier decisions on masks that vanish contribute zero. Allocating 84 integer hits in order of increasing or decreasing m/n gives the extrema.

With arbitrary rates on 502 recipients of the two new masks, expected hits range from 3.315 to 623.455. Using the published library bounds, the 496 Enveda recipients contribute 22–25 of the 27 hits by complement. MS-DIAL accounts for zero or one. Conditioning only on their combined 22–26 leaves the projected interval 25.315–147.455. To attain 27, returning masks can then contribute at most five. This permits at most 15 of 84 old hits on returning masks, forcing **at least 69 hits among the 74 earlier decisions whose masks vanish**.

Impose each historical library bound on expected counts. GNPS can then carry at most 12 earlier hits, MassBank at most two, and the other returning groups zero. This forces **at least 70/74 (94.6%)** on disappearing masks. One feasible allocation for these relaxed bounds puts 12 earlier hits on GNPS-only, two on MassBank and 70 on disappearing masks. Projected expectations are 3.978 GNPS, .762 MassBank, 22.022 Enveda and .238 MS-DIAL. These are fractional means. The argument does not reconstruct any owner's outcome. At least 12 of 24 earlier natural hits would have to be among the 28 GNPS-associated recipients outside GNPS-only.

If at most half of the 74 disappearing-mask owners were hits, the lower expectation rises to 37.579 even allowing new masks the full observed interval. If all 24 natural hits were on GNPS-only, it rises to 29.955. These are sensitivities. The published counts leave room for an extreme allocation and give no sampling uncertainty for the unreported split. A decisive additional aggregate would be the number of 37178 hits on those 74 owners. A result below 70 would exclude this particular fixed-rate explanation of the mean. It would leave open changes in chemistry and measurement within a source, model differences and sampling variation.

Reproduce via `scripts/host/cpujob --mem 2G --threads 2 --name discovery-system-shift --time-limit 22s -- .venv/bin/python -m scripts.discovery.system_shift`. 37560 passed all five [synthetic tests](../../tests/test_discovery_system_shift.py), including exhaustive integer and toy-rank cross-checks. .202 process CPU-s and .039 GiB peak RSS. 37561 used .045 process CPU-s and .021 GiB peak RSS including imports. Scope sampled .026 and .010 GiB anonymous respectively. Only aggregate JSON was read. No GPU, stored data output or new grading.
