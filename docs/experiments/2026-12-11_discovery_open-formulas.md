---
date: 2026-12-11
line: discovery
arm: open-formulas
status: completed
result: "All 845 blind development windows enumerate 28,646,747 count vectors in 1.976 s on one CPU, 794 above 512. Prefix-bounded and exhaustive ranks agree on synthetic fixtures. No label or coverage read."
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

### 2026-12-11 · Unlabelled enumeration

Job 37645 passed 14 synthetic cases including Cartesian parity across four table partitions, exact inclusive endpoints and their float64 neighbours, mixed halogens, score callbacks receiving a winner beyond row 512, fallback preservation and deterministic ties. Pytest measured .39 s. The cpujob outer sample on this one-second process saw .01 GiB anonymous, too brief for an RSS comparison.

Job 37646 ran `.venv/bin/python -m scripts.discovery.open_formulas` on SHA f3e932a65ab7f44930e1b317001c5d6e440bd99569c224eeda6d9a8e67bedd04, 845 owner groups and all 2,053 scans. No grouped outputs retained. Split into 501,840 indexed and 43,200 probe partial counts, a product of 21,679,488,000. Fixed-order float64 mass checks after a conservative search expansion retain exact inclusive endpoints independently of chunking. CPU-only build .042 s, enumeration 1.976 s (2.34 ms per owner), diagnostic count predicates .559 s, full process 4.117 CPU-s, .725 GiB RSS and .383 GiB sampled anonymous peak. Imports include the existing Writer precursor converter.

| Eligible counts in each mass window | Total | Nonempty | Median | p95 | Max | Queries above 512 |
|---|---:|---:|---:|---:|---:|---:|
| Entire box | 28,646,747 | 845 | 3,294 | 184,355.4 | 649,750 | 794 |
| Multiple halogen species | 23,420,203 | 845 | 1,667 | 161,358.6 | 596,368 | 685 |
| Earlier eligibility predicate | 878,958 | 845 | 247 | 4,423 | 19,698 | 285 |

The large tail comes predominantly from combinations of multiple halogen species. Some rows are valence-infeasible. Missing support under observed formulas or the historical vocabulary cannot be determined from these precursor data alone. No count here estimates reach or leaderboard improvement.

### 2026-12-11 · Before exact ranking fixtures

The [earlier formula-slate comparison](2026-11-28_ranker-union_joint-formula-slate.md) and [Stage 1 writer](2026-11-24_writer-analog_stage1-guided-c3-reach.md) do not test exact prefix bounds for this menu. A records search for branch and bound found no prior implementation. The conditional V5 head uses causal self-attention in C,H,N,O,… order. Under a fixed shared P(C,H) table the remaining log probability is nonpositive. For every candidate the prefix alone bounds its full log probability from above. Compare selective scoring with dense enumeration using the very same float64 prefix plus tail decomposition, retaining equality for tie resolution. Include near ties, uniform scores, nonmonotone conditional tails, tight batching, malformed inputs and out-of-class counts. No additional real enumeration, neural model, model data or reference reads. Predict exact top extra slots, complete all-tied evaluation where needed, and fewer than one tenth of evaluations on a synthetic strongly concentrated prefix. Forecast 1–6 CPU-s (.002 CPU-h), .4 GiB RSS, floor .4 CPU-s and .15 GiB imports, one CPU, 2 GiB cap, 28 s limit. JointScore implementation and any measurements of the actual head belong to a separate arm.

### 2026-12-11 · Exact bounded ranking

37663 passed 19/19 synthetic tests. 37683 passed 19/19 after adding the read-only class bound, strided inputs and binary vector identity for native slots, .493 CPU-s and .158 GiB RSS. Exact appended slots matched dense scoring on all four prefix and tail patterns. The concentrated synthetic prefix used under one tenth of tail evaluations. All tied rows had to be evaluated. This does not estimate the speedup with a trained head.

Build `FormulaIndex(BENCHMARK_UPPER, lower={"C": 1})` once. `writer_window(measured)` emits uncapped blocks. `augment(measured, routes, score=fn, extra=k)` appends by any dense score. For the [V5 score adapter](2026-12-11_discovery_open-formula-score.md), `augment_bounded(measured, routes, prefix_lp=head.prefix_lp, tail_lp=head.tail_lp, extra=k)` retains rows whose prefix could tie or beat the current kth full score and updates that threshold after every batch. Exactness requires the same fixed prefix, the same nonpositive tail function and consistent arithmetic. It does not extend to an unrelated bonus or changes in neural precision. Native slots are preserved in count order including repeats and out-of-window fallback. The caller controls extra draws. Ordinary serving is untouched.
