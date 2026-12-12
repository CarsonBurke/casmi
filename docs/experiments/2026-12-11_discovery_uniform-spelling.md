---
date: 2026-12-11
line: discovery
arm: uniform-spelling
status: completed
result: "34,452 of 34,454 V5 slots preserve graph, formula and support. 30,676 spellings changed and 3,776 stayed identical. One vocabulary rejection and one unresolved certificate. Zero new pair collisions."
topics: writer, metric-key, eval-protocol, shortlist
code: scripts/discovery/uniform_spelling.py, tests/test_discovery_uniform_spelling.py
scratch: data/tmp/discovery_uniform_spelling_20261211/
---

## 2026-12-11 · Use one serialization convention for all retained drawings

[37753](2026-12-11_discovery_density-grade.md) found a large reversal between member and masked candidates scored under the archived V5 spelling. [37740](2026-12-11_discovery_density-collisions.md) found no distinct supported keys colliding at full token length. This leaves a different mechanism. The decoder may assign a systematically different probability to the order chosen by the writer versus the order inherited from search. A source-blind reserialization of every selected drawing can test that explanation while holding the actual graph fixed. No inference about score or accuracy here.

[36962](2026-12-11_v34_slate-drawings.md) binds all 34,615 accepted endpoints to the same physical graph records, including the 263 raw alias slots. The [structure store](../data.md) supplies the drawn element, H, charge, aromaticity and bond graph. A canonical tautomer drawing can change those, and a key lookup can choose a different graph. The candidate archives holding canonical tokens cover different slates. Use the original projected MolStore rows from [7bf65f43](2026-12-11_v34_slate-inputs.md) and [37736's signed owner, formula and support](2026-12-11_discovery_density.md). No grade, winner, alternate search, role-dependent ranking, raw chemistry call, fitting, GPU, external or protected data. Preserve every slot and all old missing positions.

### Before the inventory

First check exact physical availability, clipping, supported atom labels, charge and H inventory, aromatic marks and vocabulary. Expect at least 99% of the 34,454 originally supported slots to be suitable and under 50 ambiguous atom states. Record specific losses before deriving new spellings. No cache writes. Count once per distinct supported MolStore row. CPUjob 2 CPUs / 3 GiB / 32s, floor .9 CPU-s/.3 GiB for the authenticated graph reads and library imports. Expect 1.5–7 CPU-s (.002 CPU-h) and .9 GiB RSS.

If coverage permits, use the existing [exact graph certificate](../../src/casmi/structure/certify.py) to canonically order the same labelled graph and a deterministic depth-first SMILES traversal. A standardization experiment asks for the same atom-order rule in every channel. It does not require the separate RDKit ordering or any per-row RDKit code. Keep formal charge, hydrogen count, aromatic atoms, exact bonds, original elemental vector, owner and Direct ordering. Compare graph round trips for every sequence under a separately checked syntax reader. Preserve the original support mask intersected with successful, in-vocabulary, graph-preserving and length-compatible rows. No fallback to a more favorable representation. Publish only reusable compact arrays for the separate scorer. Verify that renumbering synthetic graphs does not change the result. Predict over half of the originally accepted traversals will change and at least 99% will remain usable.

### 2026-12-11 · Inventory before construction

37779 confirmed every projected MolStore row usable. All 34,454 initially eligible slots match the ordered heavy elements, total H and heavy inventory from 37736. No clipped charge, clipped H or independent H atoms. Across 34,226 distinct supported physical rows there are 1,058,345 atoms and 1,134,338 bonds. 114,819 aromatic carbon atoms used uppercase C, 148,675 lowercase c. One aromatic negative nitrogen used [N-] in its original Kekulé form. The model lacks an aromatic [n-] token. Rare explicit low-valence atoms require their charged or bracket forms. The aromatic endpoint sanity check initially counted all aromatic bonds as malformed because the diagnostic looked up local endpoints in a concatenated atom table without the atom offsets. Correct that diagnostic before construction and require valid endpoints for each graph. No traversal or token emission occurred. Process 1.93 CPU-s, .42 GiB RSS, .20 GiB anonymous, 2.05 GiB with page cache.

Canonicalize the as-drawn graph using atom degree, atomic number, valence, shifted formal charge, H, aromatic state and deterministic grammar token as integer labels. Resolve graph symmetries with exact certificates, refusing unresolved searches. Traverse the canonical graph in increasing neighbor order. Reuse the lowest free ring number, with a maximum of 12, explicit single bonds between aromatic atoms, and explicit double and triple bonds. Independently parse emitted tokens, check every labeled atom and bond and the H and charge rules against the graph, with no neutralization or alternative selection. Keep original supported formula vectors intact and issue zero rows for failures. Reject unsupported token inventory, ambiguous valence or unusual syntax and cap violations. Report counters for all failure paths. This is a controlled serialization, not a recalculation of the submission key.

Fixture budget via cpujob 2 CPUs / 3 GiB / 46s, floor 1.8 CPU-s and .45 GiB for imports, fixture and compiler, expect 3–18 CPU-s (.005 CPU-h) and .9 GiB RSS. One signed read and publish, 2 CPUs / 4 GiB / 54s. Floor ~2 CPU-s/.45 GiB RSS from 37779 plus canonical graph processing and a separate linear check over emitted tokens. Expect 4–18 CPU-s (.005 CPU-h), .95 GiB RSS. Zero GPU or new physical evidence. Preserve the small signed sidecar for the paired scorer. A different implementation or preparation cannot open it as the signed comparison.

### 2026-12-11 · Synthetic guard before issue

37791 rejected methane as designed because MolStore clips hydrogen counts at four. Move methane to the rejected examples and use a one-atom oxygen as the positive case. The real inventory had zero such clipped atoms. Same fixture budget, no projection issue yet.

### 2026-12-11 · Verification failure before publication

37792 passed 25 synthetic checks in .71 test seconds, including independent RDKit readback on fixtures only. 37793 passed the corrected aromatic checks but aborted at graph round-trip verification. No files were issued. Instrument the same run to aggregate verification failure locations and label states before changing any behavior. Same two CPUs, 4 GiB, 54s budget, expect 4–18 CPU-s and .95 GiB RSS. The production gate remains closed on a mismatched graph.

### 2026-12-11 · Independent parser correction

37796 located four rejected graphs. Every atom and edge matched on all four. Each had a degree-two aromatic carbon with zero H, valence four and incident bond codes summing to seven, an aromatic edge and a triple edge. The parser incorrectly expected one H for every degree-two aromatic carbon. Check this edge condition explicitly, require zero H at such a position and test a synthetic aryne in both input orders with independent RDKit readback. Keep the round-trip gate. One distinct atom outside the grammar and one certificate refusal remain unsupported. 3.91 CPU-s, .42 GiB RSS, .23 GiB anonymous. Repeat fixtures and publication under the same pre-registered resource limits.

### 2026-12-11 · Signed matched spelling controls

37798 passed all 28 [synthetic tests](../../tests/test_discovery_uniform_spelling.py) in 3.64 pytest seconds including compilation, .19 GB sampled anonymous. Included different atom numberings and independently parsed examples covering fused cycles, ring closures, aromatic-to-aromatic singles, charged and explicit H atoms, aryne, branched, phosphoryl and sulfur structures. Fixtures also exercise malformed bonds, altered closures and atoms, symlinks, tampered payloads and unsupported-slot changes.

37799 issued and re-opened the [signed sidecar](../../data/tmp/discovery_uniform_spelling_20261211/receipt.json), SHA-256 53218449d80f3296637284a33324d8b7b86b1bbc20427af7bb83fbd42eafcbec. [Producer](../../scripts/discovery/uniform_spelling.py) SHA-256 d25bb026ae0effc11afd7e80d6a7ba4d3a4732db1b54306337f97ae28ebc309e. Byte counts are 5,607,758 for tokens.npy, 277,048 for length.npy and 2,289 for receipt.json. The [paired scorer](2026-12-11_discovery_uniform.md) calls uniform_spelling.load with the receipt digest during the life of the authenticated [37736 preparation](2026-12-11_discovery_density.md). That preparation supplies the fixed opaque owner indices and unchanged original candidate formulas. The issued token and length axes include all 34,615 slots. Never use a zero length as scored evidence.

| Development input | Slots |
|---|---:|
| Both traversals available | 34,452 |
| Same tokens | 3,776 |
| Changed at identical length | 14,714 |
| Shorter after standardization | 14,922 |
| Longer after standardization | 1,040 |
| Previously unsupported | 161 |
| Additional unsupported atom | 1 |
| Additional certificate refusal | 1 |

The matched support includes all 845 owners, 818 complete. At 1,801,980 teacher targets the canonical traversal preserves 99.994% of the old scoreable positions. No extra length, disconnected or ring-slot failures. Origin, prior, owner, selection rank and decoder probabilities play no role in the traversal. The old lexeme is used to check semantic compatibility. The table of raw atom and bond inputs has no clipped H or charge values here. All heavy counts and hydrogen totals matched the original signed formula before the intervention. The supplied formula remains the model condition regardless of graph H. There are zero new within-owner token collisions.

The independent production check reconstructs the emitted labeled graph against the cache certificate, including every bond. No submitted structure string or metric key is replaced. This protects the as-drawn chemistry represented by these graph fields. It does not rerun RDKit sanitization, tautomer enumeration or evaluation of a new submission string. The control changes aromatic notation, branch order, start atom and ring numbering together. Any measured movement concerns this combined convention. The authenticated public file contains no grade. Process 2.12 CPU-s, .42 GiB RSS and .24 GiB anonymous. Compiler and graph pages were warm from the diagnostic and fixtures. Ruff checks and formatting passed.
