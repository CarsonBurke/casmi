---
date: 2026-12-11
line: discovery
arm: open-constraints
status: completed
result: "30/30 synthetic checks passed. Reversible V5 constraints matched 6,336 direct valence and ion checks. One 32,768-row synthetic block took 1.684 ms on one CPU. No real read or gain estimate."
topics: writer, generation, formula-adduct, retrieval-recall, speed
code: scripts/discovery/open_constraints.py
---

## 2026-12-11: open-constraints (discovery)

### Before synthetic validation

[Open molecular support](../ideas/open-molecular-support.md). The [uncapped formula stream](2026-12-11_discovery_open-formulas.md) produces a median 3,294 and maximum 649,750 compositions under one explicit box. Only 878,958/28,646,747 rows pass the earlier [single-halogen and closed-shell predicate](2026-11-25_c3-iterate_formula-decomposition.md). The [fragment comparison](2026-11-25_c3-iterate_formula-ms2-rank.md) already uses P(V), S(VI) and precursor balance. The [V5 head adapter](2026-12-11_discovery_open-formula-score.md) exposes a catalogue-independent scorer once an evidence state is available. None proves that treating any rule as conclusive is safe.

Implement an optional two-way partition with reason bits for every count vector. Require a connected, neutral, closed-shell valence assignment only in the ordinary stream. Include P(V) and S(VI). Use the net elemental delta and molecule multiplicity of every declared adduct. Require an optional single halogen species only if requested. When supplied the actual token-to-heavy-atom matrix and sequence limit, report unsupported elements and heavy counts beyond available non-special slots separately. Preserve every exceptional row in the escape stream, including odd electron cases, salts, unfamiliar elements, unknown carriers and ambiguous measured losses. Keep every requested native slot and reserve a nonzero independently ranked escape budget. Reuse the V5 score decomposition. Exclude any popularity, DB identity or native-bank requirement from the new scorer interface. Leave signed source files unchanged.

Verify the partition against independent Cartesian scalar checks, unusual and unparsed carriers, multimer and net water-loss examples, charged or radical exceptions, unsupported tokens and inclusive decode length boundaries. Compare per-lane bounded selection to dense synthetic scoring, including ties, native repeats, an empty native menu, filled and empty lanes and scores favoring a chemistry exception. Predict complete, disjoint coverage with no change in lane top slots. No labelled or real measurement reads, no GPU and no model weights. Use cpujob, 1 CPU and 2 GiB cap, 30 s limit. Budget .002 CPU-h (1–7 CPU-s), .45 GiB RSS for tests including a synthetic vectorized profile over a single 32,768-row block. Floor .5 CPU-s, .16 GiB for imports and a few MiB of count and score arrays. Predict under 20 ms per block on one CPU. All verification uses constructed count vectors, no chemical structure parsing or derived cache writes.

### 2026-12-11 · First synthetic result and deferred scoring check

37767 passed 29 checks in .46 s, process .611 CPU-s and .211 GiB peak RSS. A single constructed 32,768-row block classified in 1.684 ms with two adducts, mixed-halogen check, heavy-token coverage and a length limit. The direct per-atom and valence checks cover 6,336 synthetic compositions. Dense and bounded per-stream selection agree under ties and an unknown-carrier all-escape case. The token limit is a necessary slot count only. Extra tokens for branches, cycles and bonds can still be required.

The two independently ranked streams can score more conditional tails than a single global budget. A diffuse prefix still requires all rows. Before the next synthetic check, add paired FormulaIndex views with shared tables for a deferred read. Predict either view alone sends only its own rows to a scoring callback and together they exactly reconstruct the source multiset. Prevent accidental recursive filtering of either view. Callers ranking both streams should use the single-pass selector. Forecast the same 1–7 CPU-s, .45 GiB RSS, floor .5 CPU-s and .2 GiB, 1 CPU, 2 GiB cap and 30 s limit. No real or model inputs.

### 2026-12-11 · Reversible selection

37776 passed 30/30 checks in .43 s, .574 CPU-s and .222 GiB peak process RSS. The timing fixture again measured 1.684 ms. Both views shared the index. The scoring callback saw exactly the corresponding subset in each case. Dense and conditional-prefix-bounded results matched the one-pass two-budget selector on the constructed V5-sized count alphabet. These are deterministic arithmetic checks, with no neural weights or catalogue reads.

`Constraints(adducts, single_halogen=True)` opts into the earlier halogen limit. The default allows all mixtures. Supply a V5 heavy-token table and max_len together for decoder checks. A known adduct requires each elemental count of n × neutral + delta to stay nonnegative and the resulting ion to contain at least one atom. This handles multimers, sodium additions, charge magnitude and net water losses. It cannot establish the precursor assignment. Unknowns and formulas outside the valence assumptions stay accessible with reason flags.

`ordinary, escape = rules.lanes(index)` supports deferred ranking. Each view uses the existing FormulaIndex methods. For an immediate read of both, `select(index, rules, score, ordinary=k, escape=j)` takes one pass and requires positive independent budgets. The default native list is empty. Passing `native=score.native()` preserves the original slots, including repeats. `rules.blocks(index, measured)` exposes every row and flag without ranking. Adduct-specific rules belong to one query and one assignment. The ordinary tests are necessary only under their stated assumptions. Escape rows with missing tokens or too many heavy atoms may require another decoder. This experiment establishes neither acceptance on real queries nor the quality of selected structures.
