---
date: 2026-12-11
line: discovery
arm: canonical-spelling
status: running
result: unknown
topics: writer, metric-key, eval-protocol, shortlist
code: scripts/discovery/canonical_spelling.py, tests/test_discovery_canonical_spelling.py
scratch: data/tmp/discovery_canonical_spelling_20261211/
---

## 2026-12-11 · Use the canonical training traversal of each original graph

[37804](2026-12-11_discovery_uniform-grade.md) recovered a .01511 held-library deficit using [the common traversal](2026-12-11_discovery_uniform-spelling.md), reaching parity with Direct. That traversal sorted neighbors by its own graph certificate. Training [pack.build](../../src/casmi/aligned/pack.py) instead initializes _spell with drawing=False and writes Chem.MolToSmiles(stereo_free(mol)) first. [spelling_draws](../../src/casmi/aligned/wdata.py) picks that spelling with probability .5 + .5/n among n available distinct spellings if present. This intervention targets the canonical component alone. No score, grade, alternate proposal selection, new target, protected data, fitting or GPU.

### Before inventory

The [data registry](../data.md) locates W1 and wpack tokens keyed by ik14 or pack row. Neither address proves exact graph identity, and training or evaluation role tables are out of scope. CanonicalDrawings changes tautomer and charge. [36962](2026-12-11_v34_slate-drawings.md) showed alternative spellings of the same key can represent different drawings. Check only candidate literals from the signed [37707](2026-12-11_discovery_density-input.md) selection against raw literal columns in the legacy writer_lexical_tape and writer_canonical_formula_ca842b7895ba property caches (historical td_keys.normalize and hardneg/c2.py before 763d6ade6). Require the corresponding graph and exact output-order witness for reuse. The corpus_structure_info_v1 property preserves stereo and cannot be accepted on that field alone. No new raw parses. Expect fewer than 1% of slots to have even a literal-level match.

Use only authenticated 37736, 37799 and the same exact 7bf65f43 MolStore rows for the representation itself. A new narrow casmi.cache property, if required, maps a lossless labeled graph identity to stereo-free RDKit SMILES and atom output order. Rebuild only uncached graphs once, from tensors via [e2s.graphs.to_mol](../../src/casmi/e2s/graphs.py). Keep original H, charge, aromaticity and bond order. Require each sanitized graph to match and verify its emitted SMILES lexemes and bonds independently. No tautomer search or reparsing real SMILES. Preserve all 34,615 slots. Intersect 37736 with the canonical representation independently of the earlier common serializer. Compare both to the same input graph, and count common, differing, gained and lost spellings. Predict over 99% remain representable, over 50% differ from the 37799 common traversal, zero new graph disagreements. Publish only signed numerical inputs for the separately run scorer.

Pre-compute inventory through cpujob two CPUs / 3 GiB / 28s, floor one candidate projection and two narrow property scans ~.75 CPU-s, .35 GiB RSS, forecast 1.2–5 CPU-s (.0014 CPU-h), .95 GiB RSS. CPU-only synthetic tests 2 CPUs / 3 GiB / 35s, floor .8 CPU-s/.25 GiB for imports and arrays, expect 1.5–9 CPU-s and .8 GiB RSS. Cache build and verification budget to follow the inventory. No writes during inventory.
