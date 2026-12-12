---
date: 2026-12-11
line: discovery
arm: open-frontier
status: running
result: unknown
topics: generation, writer, architecture, toy, training-recipe
code: src/casmi/specworld/open_frontier.py, tests/test_open_frontier.py
---

## 2026-12-11 · Decode an entire inventory before fixing the atom states

[Graph completion v1](2026-12-04_specworld_graph-completion-decoder.md) had high validity but zero of 204 exact hits on its masked panel. [V4](2026-12-05_specworld_graph-completion-v4-wrong-core.md) permitted breaking an incorrect donor core. Its reported clean masked successes were donor-only. [Bridge marginalization](2026-12-11_discovery_bridge-marginal.md) can learn from all split paths, yet graphs with no single bridge have none. [Draw survival](2026-12-11_discovery_draw-survival.md) found three of 13 historical misses under the newer V5 draws and one of three remained at the cap. [The grammar audit](2026-12-11_discovery_writer-grammar.md) found only 11/13 composition-compatible historical misses, 236/238 overall with legal V5 traversals and zero net-charged references. A structural mechanism in the other decoder cannot establish the cause of these V5 misses.

### Forecast before execution

[GraphCompletionDecoder](../../src/casmi/specworld/discrete_generator.py#L1483) creates a certified *neutral*, connectable state before asking the charge head, rejects unsupported inventories and jobs beyond max_atoms, then [reprojects charge](../../src/casmi/specworld/discrete_generator.py#L1697) once with the same total. This excludes fixed-charge targets and disconnected products even with perfect logits. The underlying state constructor independently accepts an explicit charge. With correct charges and valences a connected target's own edges provide a completion witness at every prefix. Its action mask does permit rings.

A second, avoidable problem occurs on a neutral target. [The decoder](../../src/casmi/specworld/bond_frontier.py#L1234) combines isolated choices by one minus the product of absence probabilities. Give C4H11NOS the topology C–N–C–O–C–S–C. Set every pair's top class correctly. Six absent C–C possibilities at .35 each give .92458 for any C–C, beating .87066 for each heteroatom group with two true links at .64 and two false links at .001. Predict that the existing first greedy step selects C–C. A whole-drawing maximum over the same pair table should recover all six true edges. This is a strict categorical mode witness. A degenerate probability of one on every true class would remove this failure.

Implement a separate best-first, label-free whole-graph decoder using heavy atom inventory, H count, declared charge and component options and static score arrays. Retain gains on both present and absent edge classes. Bound remaining bond scores jointly by an order-budget recurrence. Determine feasible charges and atom valences conditionally on the graph. Produce ranked, deduplicated exact graph witnesses and a frontier bound on truncation. Predict coverage of a charged quaternary N example and a disconnected inventory, and that the baseline cannot admit either through its normal bootstrap. Expect precisely two C4H10 trees, five C4H8 graphs and all five C6H14 trees in the uncharged fixed-valence grammar, including trees with equal degree histograms. Verify permutation, bounds and gradients of neither model nor scores. No differentiable or training claim.

Synthetic only, no corpus, labels, GPU, new chemistry or per-row RDKit. CPUjob targeted module, 2 CPUs, 3G, 60s cap. Minimum ~2 CPU-s and .45 GiB to import and use cached Numba helpers. Expect 4–20 CPU-s (.0056 CPU-h), ~.8 GiB resident including possible cold compilation. Limit agenda expansion in fixtures and use exhaustive references only on tiny graphs. The decoder does not change production or imply performance under a learned score table.
### 2026-12-11 · Additional controls before CPU execution

Clarify the planned checks above. Test permutation and upper bounds. There is no gradient path through the discrete search. Test the neutral CH3NO2 drawing with N bonded at total order four. If initial charge logits weakly prefer zero, an earlier fixed neutral N has only three units available even with correct bond predictions. Predict joint resolution can prefer N+ with O− when bond scores dominate. Also compare against exhaustive four-atom graph orders under unequal synthetic scores, and verify a synthetic 98-slot chain beyond the default 96-slot embedding can be decoded from externally supplied scores. This does not enlarge a model embedding. No changes to compute budget.

### 2026-12-11 · Initial result and stronger test before extending the decoder

37848 passed 10/10 in .75 s pytest, .13 GB anonymous. Correct per-pair modes still gave the old decoder a false first link. The exact static order scores resolved the whole graph. Among five C6H14 trees, two have identical hydrogen-count histograms. Under 720 permutations each gives all 15 pairs identical single-bond probabilities 240/720. This is an information limit on *unconditional* pair and atom marginals, regardless of decoding quality.

Add a separately supplied nonpositive interaction between the total occupied bond orders at the two ends of each edge. A penalty on terminal-to-secondary adjacency versus one on secondary-to-secondary adjacency should swap the winner between these two trees when high branches are disfavored. This is a deliberately constructed observation. It tests whether retained relation information can change the answer. Also prune atom permutations only for fully exchangeable score tables. Predict identical distinct C6 results and a greater than 4× reduction in search expansions at equal flat scores. Reject any pruning under asymmetric score rows. Same CPU fixture budget. Check an interleaved expansion count profile of C6–C10 trees where tractable, synthetic CPUjob 2 threads, 3G, 45s cap. Forecast 3–12 CPU-s, .5 GiB resident against ~1 CPU-s and .15 GiB imports. Bound expansion counts at 100,000 per inventory. No accelerator or physical data.

