---
date: 2026-12-11
line: discovery
arm: open-formulas
status: planned
result: unknown
topics: writer, generation, formula-adduct, retrieval-recall, speed
code: scripts/discovery/open_formulas.py
---

## 2026-12-11: open-formulas (discovery)
### Before measurement

[Open molecular support](../ideas/open-molecular-support.md) and [formula distribution](../ideas/formula-distribution.md). Can the Writer V5 precursor window be enumerated exactly without assuming any native frequency table? The [2026-11-25 decomposition](2026-11-25_c3-iterate_formula-decomposition.md) recovered 202/204 z_np and 518/534 z_other formulas at 30 ppm. Its deleted implementation at 3b4322109 restricted halogens to one species and enforced a closed-shell valence rule. The [isotope selector](2026-11-28_ranker-union_isotope-lattice-selector.md), [formula head](2026-11-30_stage1-unified_v4.md) and [V5 comparison](2026-12-11_discovery_writer-complement.md) address ranking or writing under different conditions. None measures the computational price of exposing the full V5 mass window. Today the live path uses the nearest 512 bank compositions then up to three formula routes. Preserve that path unchanged.

Build an optional meet-in-the-middle count-vector stream in Writer element order with explicit inclusive bounds and bounded intermediate blocks. Index and stream disjoint element dimensions. Join by neutral monoisotopic mass and recheck the final inclusive interval. No filtering by popularity, single-halogen assumption, or hard valence rule. Compare against direct Cartesian enumeration on synthetic integer boxes, including endpoints, chunking and counts above 512. Verify native routes including fallback and repeated rows survive optional augmentation and every distinct extra is scoreable.

Only read opaque grouping IDs, adduct and precursor values from the signed [845 development acquisitions](2026-12-11_discovery_system-queries.md) at data/tmp/discovery_system_queries_20261211/query/test.parquet. Convert through float32 precursors and mean neutral mass as in V5. Use half width max(15 ppm, 5 mDa). Benchmark inclusive C 1–120, H 0–191, N 0–16, O 0–40, P 0–2, S 0–4, F 0–4, Cl 0–2, Br 0–2, I 0–1, other elements zero. The box extends the old decomposition to mixed halogens and sets H at the largest unsaturated head index. Report total, nonempty, median, p95, maximum, above 512 and mixed-halogen rows, plus time and memory. Predict median 1–10k, p95 above 20k and over half above 512. This is a count of possible inputs, including implausible compositions. No native table, labels, withheld data, per-structure chemistry, model scoring or decoder. No claim about true novelty, recall or rank.

Use cpujob, one CPU and 2 GiB cap each, no GPU. Synthetic test floor .4 CPU-s and .15 GiB imports, forecast 1–6 CPU-s (.002 CPU-h), .4 GiB RSS, 28 s limit including imports. Census floor around .8 CPU-s and .2 GiB for imports, projected input, two bounded tables and one pass over matched rows. Forecast 4–25 CPU-s (.007 CPU-h), .45 GiB RSS, 60 s limit allowing startup and tail variation. Aggregate log only.

### 2026-12-11 · Implementation binding before the first job

Use measured_neutral_mass from aligned.wdata and adduct_lines from aligned.synth directly on the observed adduct vocabulary and nine slots, as validated in [37627](2026-12-11_discovery_writer-input.md). Their imports include torch even on CPU. Revise the standalone census RSS floor and forecast to .55 GiB and .9 GiB respectively, retaining the 2 GiB cap. The core index and synthetic tests never import these helpers. As a scale comparison count the subset inside the older single-halogen and necessary closed-shell valence rule in the very same windows. No changes to acceptance. This is a count under the earlier predicate restricted to the new H bounds and window.
