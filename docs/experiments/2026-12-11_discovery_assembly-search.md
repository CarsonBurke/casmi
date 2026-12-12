---
date: 2026-12-11
line: discovery
arm: assembly-search
status: running
topics: writer, generation, c3-absent-truth, retrieval-recall, eval-protocol, speed
result: unknown
scratch: data/tmp/discovery_assembly_search_20261211
---

## 2026-12-11 · Expand the parent search before final allocation

[36937](2026-12-11_discovery_assembly-union.md) showed 173 exact matched-source answers in the combined grammar, 100 anywhere in four logs and 76 after allocation. Records find also located [shortlist](2026-12-11_discovery_shortlist.md) on a distinct serving cohort and [36650](2026-12-11_discovery_ring-assembly.md), with most misses outside the top 25 parent pairs. No prior assembly-search run. [Parent ranking](2026-12-11_discovery_parent-rank.md) uses measured matches to the two immediate products and donor similarity. [Mixed chemistry](2026-12-11_discovery_cross-source-mixed.md) also searches internal fragments on the generated side. Distal cleavage predictions on the measured side survive replacement of the partner whenever the cleavage separates the distal fragment from the root.

### Registered treatments and locked comparison

Reuse the 32 source-held contributor masks and trained models, signed measured/pure/mixed dictionaries and two paired observations (factual and full placebo) unchanged. No new donors, labels, fitting, reassignment of formula or precursor, or changed allocation based on the 739. Add the existing chemical primitive's interior-ion term on each measured side. Build it once per unique rooted drawing and use the original masses and polar weights; reuse the small primitive tables where the same drawing already occurs. Invert sparse ion postings so only matched sites need visits in each query. Add the three largest weighted matches with the fixed coefficients 1.35, .90, .55 from the existing synthetic side. The second cross-edge can reconnect the sides of a nominal cleavage, so ring generation and score remain unchanged. Keep bridge 20 + ring 5 and mixed top 25 as direct component controls. All legal mass windows remain eligible until scoring.

Replay each historical source-held parent, mixed and pure top 25 before comparing. Use the frozen no-site control from assembly-union. The site vote did not change its reciprocal ranks and depends on the old parent choices. Replace literal spelling deduplication with canonical *drawn graph* identity across the measured, primitive and mixed families, requiring agreement of labels, hydrogen counts, charge and bond orders. One reciprocal vote per family and rank. Diagnose graph fusion at original depth 25 and depth 128 before adding the distal-ion term at 128 (primary). The measured stream keeps four bridge slots then one ring per five. Use the signed pure-chemistry action log. Do not expand a graph beyond depth if all unresolved tail scores are ignored by construction. Each final list pays exactly 25 slots, including any nulls. Factorized early stopping uses deterministic breaks on exact score ties and positive site penalties only. Do not assume that a deep consensus is the infinite-list result.

After freezing, grade the original and extended lists, count the 73 missing keys in each search stage and separate grammar support, measured mass gating, early truncation, route budgets, and final top-25 crowding. Inspect full legal ranking on eligible witnesses in the judge only. Report natural, deleted and catalogue controls and the intensity placebo. Primary comparison is distal 128 vs registered no-site 25 under unchanged source deletion. Predict raw depth 128 exposes ≥8 additional answers and the primary policy gains ≥2 top-25 hits. This diagnostic reuses a development panel. No holdout, Kaggle or external predictions.

### Resource forecast

CPUjob, 0 GPU. Build the inverted ion table from the signed expanded 139,765 measured sides and profile dense vs sparse lookup on training scans only. Floor ~4 CPU-s chemistry plus ~1 s array joins. Forecast 9–28 CPU-s, ~1.3 GiB RSS including .5 GiB imports, resident minimum ~.7 GiB, two CPUs, 4G cap, 62s timeout. Synthetic checks forecast ~7–15 CPU-s, ~.9 GiB RSS (3 s and .5 GiB for imports), 3G cap, 46s limit. Paired generation estimate 80–165 CPU-s and ~2 GiB anonymous. Grading ~15–55 CPU-s. Reassess from actual inventory and replay counts before each stage.

### 2026-12-11 · Index read and final search budgets

37077 passed a fixture on boundary and repeated peaks, skipped empty projected rows and source-exclusion. 37081 indexed 1,683,672 interior hypotheses over 23,986 mass values. Reused the 390 matching projected primitives. Reversed lookup exactly matched the dense 139,765 scores per owner on 65 fit-only queries, ABBA .50550 → .12746 CPU-s (3.97×). Entire process 5.99 CPU-s, 1.02 GiB RSS, .64 GiB anonymous. Index bfe889e41af84a99ea41fec304c3b1d4fd560822b02d331970ff77d3275d9065.

37140 verified direct canonical joins against the earlier graph function over every tiny fixture pair, rank ties, all original placements, and exact linker and ring reconstruction. Preserve up to 128 bridge and mixed drawings and 32 ring drawings per query, consuming only the first 128 measured allocations for final ranking. The primitive arm has a signed 512-position ledger. Reuse its first 128 entries. Keep a query-local cache of canonical route drawings so reranking never reconstructs the same combination twice. The controller projects every table to the exact signed measurement mask and checks bytes against both 36748 and the mixed run. Independent workers for factual vs full intensity placebo, 5G cap, two CPU workers, 208s limit. Forecast 82–165 CPU-s, minimum ~45 s from the earlier 65 CPU-s paired search including controls and the mixed 8.56 CPU-s placebo, with ~.8 GiB import/model floor and 2.1 GiB expected anonymous. No GPU.

### 2026-12-11 · 37196 paired replay locked before grading

The paired release b3e74c476a576192356bad2e04cfe23c023585a66df7b53b22f6c6660c63b1c6 matched every original parent, mixed and pure list on both arms. The exact counts per arm were 85,720,397 bridge candidates, 83,999,106 ring parents (4,526 and 4,700 expanded to resolve the ranked prefixes), 6,382,136 mixed candidates and 79,529 pure prefix slots populated. Used 100.14 CPU-s, 1.91 GiB anonymous and 1.13 GiB controller peak RSS, .97 and .98 GiB worker RSS including shared pages.

For grading use one grouped lookup for all distinct spellings, 4,096 family resamples per contrast. Floor ~3 CPU-s loading and skeleton lookups and ~1.5 s family draws. Forecast 8–24 CPU-s, ~1.4 GiB RSS (~.7 GiB minimum). Two CPUs, 4G cap, 62s limit. Trace legal candidates and score rank separately via the inverted exact-witness proof, with no need to reconstruct the 176 million products.

### 2026-12-11 · 37224 first grade and witness cost

Grade 43b29b8150a04cec730aec4327a851ed357af9a38527a456ad87aec74453a6af. 82/739 .037456 vs no-site 76 .033652, family paired Δ+.003804 [−.000620,+.008450]. Placebo .029534 vs .026413, interaction +.000683 [−.004341,+.005413]. Natural 24 .036609 vs 22 .025516, deleted 36 .042626 vs 32 .041731, controls 22 .031440 vs 22 .028481. Graph25 77 .035272, graph128 76 .036960. Distal reordering of the measured sides raises direct bridge hits 35→41 but MRR .018008→.017993. Mixed 54→54 .030733→.032704. Component top-25 logs add three and lose two. The final 25 retain only one of the three newly exposed keys. Used 11.31 CPU-s including imports, .78 GiB anonymous and 1.58 GiB RSS.

For exact failure tracing (judge only), enumerate topology-compatible proofs including pre-mass, preserving individual source masks. Evaluate exact rank among every legal route before graph coalescing on the 173 eligible queries only, with a precomputed site index for ring compatibility. Require traced first-25 ranks equal independently graded owner ranks for every arm on the original query stream. Floor ~6 CPU-s physical projection, ~4 s float scoring, ~2 s inverse closure. Estimate 16–46 CPU-s, 1.9 GiB RSS and 1.4 GiB anonymous (minimum ~.9 GiB plus shared pages), 5G cap, two CPUs, 96s limit, 0 GPU.

37247 verified 3,479 topology-compatible witnesses and exact component support [89, 31, 78, 36], then the judge stopped on inconsistent count-column names (the loaded map removed the prefix). No audit report or new grade. Fixed only this lookup in the audit. Reuse the locked outputs and retry with unchanged resource forecasts. First pass peak 1.67 GiB anonymous and 1.71 GiB RSS at the pre-ranking stage.

37252 finished the inverse proof in 12.04 CPU-s including imports, 1.06 GiB anonymous, 1.90 GiB RSS, SHA 43269cf4b447316d81b47bb7f15299f6e19b64836888951620d179d1d3f4d9f8. Paired unit/regression suite across assembly-search, prior union, parent and rings forecast 8–18 CPU-s, ~1.1 GiB RSS and .65 GiB import floor. Two CPUs, 3G cap, 46s limit.
