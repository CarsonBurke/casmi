---
date: 2026-12-11
line: discovery
arm: writer-feasibility
status: completed
result: Synthetic CPU legality plus state updates 3.13× native for 1,024 rows × 52 tokens. Removes 12.39% of choices with no veto on 3,520 enumerated walks. No model score or GPU evidence.
topics: writer, generation, speed, c3-absent-truth
---

## 2026-12-11 · Safe prefix feasibility for the V5 Writer

[The representability audit](2026-12-11_discovery_writer-grammar.md) found 236/236 menu-compatible development paths. [The paired draws](2026-12-11_discovery_draw-survival.md) found 208 of those keys at native depth 256, with every matched attempt finite and complete. Length alone is unlikely to recover those missing keys. [FormulaConstrainedGrammar](2026-11-29_c3-writer-next_v1.md) previously increased z_np exact-composition yield 61.7% to 75.0% using hydrogen, valence, grammar, charge and length constraints together. [Prior path study](2026-11-28_ideate-reach_masked-prior-support.md) found a small .03279 nat median strict mask effect on another decoder. Those are separate conditions and populations.

### Before synthetic checks

Implement optional feasibility using the native GuidedDecodeWorkspace state. V5 heavy tokens consume at most one element each. Keep enough room for all remaining heavy tokens, every open branch close, every open ring endpoint and EOS. Require feasible lexical positions and distinct ring partners. Preserve formally charged and disconnected drawings. Use only necessary conditions, fall back to capacity alone on unsupported syntax and avoid any net-charge or hydrogen assumption. Keep source and checkpoint untouched. Compare native heavy-only, capacity, and structural feasibility on synthetic V5-shaped states only. Include dead ends, EOS at the last free position, ring aliases, charge, branches, disconnected spellings, reset and inactive rows.

Predict zero vetoes on hand-drawn and independently enumerated valid paths, rejection of all impossible-capacity fixtures and removal of at least one tenth of native choices over the synthetic structured prefixes. Aim for the full CPU legality-and-state update near or below heavy-only cost by using single-element gathers. This is a throughput and correctness check, with no score, transfer, model probability or GPU claim. All records stay aggregate. No real data, checkpoint, answer, GPU or submission access.

Run each test and profile via cpujob, 2 CPUs, 3 GiB cap, 0 GPU-s. Target 1024 rows × 52 symbols × 15 heavy elements × ~45 steps. The minimum is one read of the remaining inventory, one bit per action and the selected-token state per row. Baseline expands ~40 million comparisons per pass. Estimate 6–24 CPU-s per job (.002–.007 CPU-h) including imports, table checks and paired repetitions, minimum ~2 CPU-s. Minimal memory .5 GiB runtime plus MB of synthetic arrays and grammar state. Predict 1.1 GiB peak RSS. Report scope usage. No persistent output.

### 2026-12-11 · Before graph-compatibility fixture

Add a CPU-only whole-graph TorchDynamo trace of permission and state mutation with the eager backend on short synthetic paths. No Inductor, trained weights or device capture. Expect 4–12 CPU-s, floor ~2 CPU-s for imports and the small trace, 1.2 GiB peak RSS and ~.6 GiB minimum. Same cpujob cap and no GPU. This is a check for graph breaks only.

### 2026-12-11 · Construction and scope

The [opt-in FeasibleWorkspace](../../src/casmi/writer/feasibility.py) uses the same constructor and sampling state as GuidedDecodeWorkspace with the other strict modes disabled. Pass syntax=False for the capacity-only control. Native defaults, existing issuers and signed sources are unchanged. The workspace retains the original failure path for all-invalid rows, supplying an unused placeholder to the grammar lifecycle when the caller has no H counts.

After Writer.step, candidate position p is the next array index, with BOS at zero. There are length − p − 1 slots left after this candidate. Let h be the remaining heavy count after the candidate, d the branch depth and r the number of ring labels awaiting their second endpoint. A completion must spend at least h + d + r + 1 slots on distinct tasks. A single V5 token contributes at most one heavy element, each branch requires its own closing parenthesis, each outstanding label must recur and EOS takes the last slot. The mask reserves these costs per action. EOS itself requires a finished atom expression and zero remaining obligations. The lexical checks exclude malformed starts, premature closing parentheses, incomplete bonds, empty branches and self-ring closures. Unrecognized alphabets fall back to the heavy-capacity check.

Distinct ring labels starting at one atom need different partners. Only atoms on the return stack and future atom tokens can become current again. When the stack is empty and the vocabulary contains no dot, the first new atom will already be joined to the current atom by a chain edge. That further reduces partner capacity by one. Each ring pair also consumes one of at most n(n−1)/2 simple edges. Without a dot, n−1 edges are already needed by the spanning tree. These endpoint bounds are disabled if zero-heavy atom tokens could introduce extra vertices. Formal charges and disconnected components are permitted. An accepted prefix can still be impossible through valence, H count, duplicate edges, aromaticity, detailed connectivity or incompatible bond types. This approach makes no claim of a complete SMILES or chemical validator.

### 2026-12-11 · Synthetic checks and benchmark

37742 checked dialect edge cases. 37775 passed 14 tests, 37782 added the whole-graph trace, and 37786 passed all 15 [final tests](../../tests/test_writer_feasibility.py) in 1.74 s with .46 GiB anonymous memory. Independent enumeration of carbon walks on simple graphs retained 1,087 without dots and 2,433 permitting disconnected chains. Each was replayed at its minimum capacity. These are syntactic walks, some exceeding chemical valence. Explicit cases cover charged salts, isotopes, two-digit and reused rings, branch unwinding, blocked incomplete prefixes and fallback. A tiny randomly initialized Writer runs both conditional and guided CPU steps, including the actual round loop with device graph replay replaced by a direct step. The state update traced in one CPU graph. CUDA capture and device execution remain untested.

37778 ran [the profile](../../scripts/discovery/writer_feasibility.py) on one CPU thread with 1,024 rows, 52 synthetic symbols and 45 next-token decisions. All three paths consumed the same actions. Warm each, then three symmetric forward and reverse sequences for six measurements per mode. Counts sum permissible vocabulary entries over 46,080 prefixes. Times are median microseconds per batch legality check and state advance.

| Length | Mask | Choices | Removed vs native | µs per step | Native / time |
| --- | --- | ---: | ---: | ---: | ---: |
| 162 | Native heavy | 1,334,784 | 0% | 1,011.01 | 1.00 |
| 162 | Capacity | 1,334,784 | 0% | 98.67 | 10.25 |
| 162 | Structural | 1,169,408 | 12.39% | 322.69 | 3.13 |
| 46 | Native heavy | 1,334,784 | 0% | 1,009.60 | 1.00 |
| 46 | Capacity | 1,210,368 | 9.32% | 92.12 | 10.96 |
| 46 | Structural | 1,042,944 | 21.86% | 310.10 | 3.26 |

The main CPU saving is an exact single-column gather per token in place of the native batch × vocabulary × elements comparison. The profile used 2.12 CPU-s (.00059 CPU-h), .797 GiB peak RSS and .432 GiB anonymous. No GPU, release data, checkpoint or new persistent data. A compiled GPU kernel may fuse the original expansion. These ratios apply only to the eager CPU predicate and state update. Removed vocabulary entries are unweighted counts. They may carry negligible conditional probability and renormalization can change ranking. The test isolates impossible syntactic trajectories. It cannot recover a missing menu, repair valid but incorrect structures or establish that poor target probability has improved.

### 2026-12-11 · Scope after static review

The guarantee assumes the standard Writer token interpretation with one atom per atom token and simple undirected molecular graphs. The timed synthetic alphabet contained neither a dot nor an atom token of zero heavy cost, so both endpoint and connected-tree bounds applied. Any dot anywhere in a vocabulary weakens the partner bound and disables the tree subtraction. Any zero-heavy atom token disables endpoint-capacity and density bounds. No production vocabulary was opened in this experiment.
