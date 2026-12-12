---
date: 2026-12-11
line: discovery
arm: open-constraints
status: planned
result: unknown
topics: writer, generation, formula-adduct, retrieval-recall, speed
code: scripts/discovery/open_constraints.py
---

## 2026-12-11: open-constraints (discovery)

### Before synthetic validation

[Open molecular support](../ideas/open-molecular-support.md). The [uncapped formula stream](2026-12-11_discovery_open-formulas.md) produces a median 3,294 and maximum 649,750 compositions under one explicit box. Only 878,958/28,646,747 rows pass the earlier [single-halogen and closed-shell predicate](2026-11-25_c3-iterate_formula-decomposition.md). The [fragment comparison](2026-11-25_c3-iterate_formula-ms2-rank.md) already uses P(V), S(VI) and precursor balance. The [V5 head adapter](2026-12-11_discovery_open-formula-score.md) exposes a catalogue-independent scorer once an evidence state is available. None proves that treating any rule as conclusive is safe.

Implement an optional two-way partition with reason bits for every count vector. Require a connected, neutral, closed-shell valence assignment only in the ordinary stream. Include P(V) and S(VI). Use the net elemental delta and molecule multiplicity of every declared adduct. Require an optional single halogen species only if requested. When supplied the actual token-to-heavy-atom matrix and sequence limit, report unsupported elements and heavy counts beyond available non-special slots separately. Preserve every exceptional row in the escape stream, including odd electron cases, salts, unfamiliar elements, unknown carriers and ambiguous measured losses. Keep every requested native slot and reserve a nonzero independently ranked escape budget. Reuse the V5 score decomposition. Exclude any popularity, DB identity or native-bank requirement from the new scorer interface. Leave signed source files unchanged.

Verify the partition against independent Cartesian scalar checks, unusual and unparsed carriers, multimer and net water-loss examples, charged or radical exceptions, unsupported tokens and inclusive decode length boundaries. Compare per-lane bounded selection to dense synthetic scoring, including ties, native repeats, an empty native menu, filled and empty lanes and scores favoring a chemistry exception. Predict complete, disjoint coverage with no change in lane top slots. No labelled or real measurement reads, no GPU and no model weights. Use cpujob, 1 CPU and 2 GiB cap, 30 s limit. Budget .002 CPU-h (1–7 CPU-s), .45 GiB RSS for tests including a synthetic vectorized profile over a single 32,768-row block. Floor .5 CPU-s, .16 GiB for imports and a few MiB of count and score arrays. Predict under 20 ms per block on one CPU. All verification uses constructed count vectors, no chemical structure parsing or derived cache writes.
