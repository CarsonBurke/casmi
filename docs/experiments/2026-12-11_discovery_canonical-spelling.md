---
date: 2026-12-11
line: discovery
arm: canonical-spelling
status: completed
result: "34,453 of 34,454 eligible slots have an exact RDKit training spelling. Of 34,452 shared with the uniform control, 28,377 differ and zero disagree on graph or formula. One lexeme loss, zero new key collisions."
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

### 2026-12-11 · Inventory and build

37809 found 399 and 2 matching literals respectively in the two stereo-free writer caches among 34,226 distinct eligible physical rows. All matched literals were fixed points of canonicalization. There were also 346 matches in corpus_structure_info_v1, 283 differing from the canonical field, with stereo retained. No training-role read or raw SMILES parsing. Process 1.21 CPU-s, .89 GiB RSS, scope .76 CPU-s and .71 GiB anonymous.

Use verified stereo-free lexical fixed points only. Check against the exact ordered graph. Otherwise derive the stereo-free RDKit spelling once for each missing graph with the persistent RDKit-versioned writer_asdrawn_rdkit_v1 ValueStore, including atom traversal witness. Use the graph's full element, degree, H, charge, valence, aromatic and bond certificate as the key. Preserve the ordered graph on exact-certificate refusal. Verify every new emission against its source graph in output order. Compare with the prior traversal only after issuing spelling choices. No raw or uniform fallback.

Cold build and issue through cpujob 4 CPUs / 4 GiB / 60s. The irreducible work of reconstruction, sanitization and emission for ~34k uncached graphs is estimated at ~6.8 CPU-s (.20 ms/graph), plus linear checks, cache commit and one projection read. Forecast 11–42 CPU-s (.0117 CPU-h), .45 GiB parent minimum plus at least .13 GiB per worker, 2 GiB aggregate RSS and 1.3 GiB anonymous. Re-reading the signed sidecar and confirming a warm cache if necessary through cpujob 2 CPUs / 3 GiB / 30s, minimum 1 CPU-s and .4 GiB, forecast 2–6 CPU-s and .9 GiB RSS. No GPU.

### 2026-12-11 · Signed release

37815 passed 19 fixtures in 2.69 pytest seconds and .16 GB sampled anonymous. Synthetic tests exercise the exact pack._spell policy, invariance to atom renumbering, stereocenters and directional bonds, rings, charged and aromatic atoms, vocabulary errors, bond and charge sensitivity, corrupt output-order witnesses and persistent cache reuse without parsing. Ruff checks and formatting passed.

37816 built and reopened the [numerical sidecar](../../data/tmp/discovery_canonical_spelling_20261211/receipt.json), SHA-256 44ee1236fed54db675e4eae754cc4a018eb9b7e3309b271d47539bbf0aa07e43. [Producer](../../scripts/discovery/canonical_spelling.py) SHA-256 c0058094909c0d13847c31b2b1eee5e21d972d4a105c796df933d7b5cde1b36e. The [separate scorer](2026-12-11_discovery_canonical.md) uses canonical_spelling.load with that digest while 37736 is present. Total 5,887,710 bytes. [Property cache](../data.md) 3,067,404 bytes, RDKit 2026.03.3. Scope 23.52 CPU-s, .68 GiB anonymous and 2.27 GiB with mapped pages, parent 3.51 CPU-s, .60 GiB RSS.

34,226 distinct physical rows yielded 34,219 distinct graph keys. One symmetric graph exceeded the certificate search limit and retained its exact original order in its key. The build reused 405 canonical fixed points with original graph witnesses and reconstructed 33,814 further graphs once. Every reconstructed graph retained its atoms, H, charges, degrees, valence, aromaticity and bonds under sanitization. There were no sanitizer failures and no chemistry calls on individual slots. The one aromatic [n-] occurrence outside the vocabulary was excluded. No length loss. 34,453 scoreable slots, 845 owners, 819 complete and 1,808,629 teacher targets. The 161 earlier failures remain unavailable. No pair of distinct metric keys within an owner collapses into the same available spelling.

| Comparison against canonical | Raw | Uniform |
|---|---:|---:|
| Both available | 34,453 | 34,452 |
| Identical | 19,795 | 6,075 |
| Changed spelling | 14,658 | 28,377 |
| Only canonical available | 0 | 1 |
| Only comparison available | 1 | 0 |

On shared uniform support 4,588 canonical spellings are longer and 1,647 shorter. All 34,452 map back to the same exact labeled graph arrays in two independent traversal orders and preserve the given elemental vector. This comparison concerns stereochemistry-free, as-drawn graph fields and the canonical portion of the training traversal policy. It makes no claim about upstream drawing standardization, calibration, grade or score.

### 2026-12-11 · Reconcile the cache counts

37809 queried the archived raw strings, whereas 37816 compared the decoded preprocessed 37736 tokens. Reconcile the 399 and 2 literal matches with the 405 graph keys on the stereo-free strings. Reopen the warm ValueStore and the signed sidecar, verify all six exposure-free graph and spelling checks without any RDKit calls or writes. Use the warm budget above, two CPUs / 3 GiB / 30s.

37819 was stopped after 16s, .67 GB anonymous. Object-array np.isin would compare all candidate spellings with the entire legacy set. Replace the two diagnostic set checks with hash membership. This concerns only the independent verification command. The producer already uses hash lookup. Re-run using the same warm resource estimate.

37822 confirmed the four additional fixed points are original strings whose stereo markers were stripped by 37736. 401 original hits, 405 preprocessed hits, four gains and no losses. Re-encoding the archived selection with the exact 37736 lexical rule reproduced every supported physical row. The warm ValueStore returned all 33,814 properties, all equal to the released canonical strings on supported rows. The sole rejected token is [n-]. Checked all three signed projections, the exact graph-key set and common support. No chemistry calls. Process 3.67 CPU-s, .86 GiB RSS. Scope 3.22 CPU-s and .57 GiB anonymous. Only the read-only comparison command changed after 37819.

| Equality partition of the 34,452 jointly supported slots | Slots |
|---|---:|
| Three different spellings | 11,660 |
| Only raw and RDKit canonical agree | 16,368 |
| Only raw and uniform agree | 349 |
| Only RDKit canonical and uniform agree | 2,648 |
| All three agree | 3,427 |

The many raw and canonical agreements mean that grade movement can concentrate on a selective part of the roster even when all three arms use common support. These are token counts only. No outcome or protected roster entered these checks.
