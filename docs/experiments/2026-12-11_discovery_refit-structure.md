---
date: 2026-12-11
line: discovery
arm: refit-structure
status: completed
result: "88,940 authorized TRAIN owners have all four packed fingerprint families and exact formulas. Of 1,107,041 same-formula owner pairs, one ties on Morgan r2 and zero on r2+r3."
topics: inverse, eval-protocol, training-recipe, metric-key, shortcut-leakage
code: scripts/discovery/refit_structure.py, tests/test_discovery_refit_structure.py
scratch: data/tmp/discovery_refit_structure_20261211/
---

## 2026-12-11 · Physical training targets for spectrum-to-structure refits

[37883](2026-12-11_board_panel-nested.md) fixes the nested family complements. [37611](2026-12-11_board_panel-allowlist.md) authorizes 88,940 TRAIN owners through 530,024 physical scan pairs. [37681](2026-12-11_board_panel-spectra.md) orders those bags by physical owner and scan. Restrict all source lookups to approved owners before collecting structure fields. Exclude all other owners, all assessment or grade inputs, pre-trained structure encoders, external roles and new parses. A target cache does not confer training authority on an owner outside the current teacher complement. Only matching approved fit rows may supply labels, counts, class frequencies, formula rivals or negatives.

[Member structures](2026-12-11_discovery_member-structures.md) found 11 of 91 close endpoint pairs tied under Morgan radius two. [SpecWorld](2026-11-27_specworld_substructure-v3-families.md) showed that larger neighborhoods and atom-pair presence are available on a second, wider fingerprint scale. [The registry](../data.md) identifies the 2048-bit Morgan CSR and the 4096+2048+1024 count CSR. Neither uses learned parameters. Their concatenation should split most exact same-formula ties, though no fingerprint fully specifies an arbitrary graph.

### Before cache coverage

Read the independently pinned 37611 pairs first. Authenticate the approved structure namespace. Select only those authorized owner IDs before materializing literal SMILES and formula. No corpus gradient roles or archived OOF packs. Inspect exact literal hits and nonempty lengths in morgan_cache and inverse.fingerprint.fp_cache via the read-only found and arrays interfaces. Predict 100% Morgan coverage, >99% radius-three/atom-pair coverage, less than 0.1% invalid or charged formula literals. Fail closed on a missing owner or unresolved target. No reads of owner identities or unapproved scans outside this filter. No report of owner identities.

This needs one authorized key projection and two sparse index lookups. Estimate .7 CPU-s and .18 GiB anonymous minimum. Forecast 1.3–9 CPU-s (.0025 CPU-h) and .9 GiB RSS plus read-only index pages. cpujob 2 CPUs / 4 GiB / 38s. CPU only, zero GPU. Synthetic consumption checks via cpujob 2 CPUs / 3 GiB / 35s, minimum .6 CPU-s / .16 GiB for imports and tiny fixtures, forecast 1–7 CPU-s (.002 CPU-h) and .52 GiB RSS. Build budget and independently trusted owner→target bindings follow coverage.

### 2026-12-11 · Inventory and construction

37885 found 88,940 distinct physical TRAIN owners, 88,940 exact structure literals and 21,587 formula strings. All parsed without unknown elements or trailing charge. Morgan radius 2 has 4,166,657 active positions with 6 to 110 per record. The inverse count CSR has 21,368,590 active positions with 14 to 1,034 per record. Both supplied all 88,940 literal matches. 1.64 CPU-s, 2.80 GiB peak process RSS, .18 GiB anonymous. Random lookup of exact SMILES through mapped index pages accounts for the gap. No new chemistry.

Build by physical owner from the authenticated structures table and cross-check exact signed owner and 157-byte SMILES axes with the separate training target release. Emit four bit-presence channels in a single uint8 array in the order Morgan r2, Morgan r3, atom pairs, torsions. Preserve the full r3 contribution even though r2 and r3 overlap. Retain formula in ELEMENTS order. Its mass is computed deterministically from the structure, never from spectra. Hash the normalized layout, lineage and individual files, with no timestamp. Check exact 37883 fixed-plan teacher pair digests. Return only that teacher's entire fit complement to a model using for_fit. A projected owner cannot reslice into a wider role.

Count same-formula ties in each representation by exact row grouping on TRAIN only. Expect the extra atom-pair and torsion reach to remove more than half the tied pairs on Morgan radius 2. Report remaining ambiguity without using scores or selecting labels. Verify sorting, cache-provided count values, nonempty fingerprints, bit ordering and byte-stable release against independent readback. Keep arrays in a single compact training pack. Use no training data outside the 37611 roster.

Cold build cpujob 2 CPUs / 5 GiB / 57s, .19 GiB anonymous minimum from 37885 plus ~.10 GiB output and ~25.5 million bit scatters. Aim 2.5–10 CPU-s (.0028 CPU-h) vs ~1.9 CPU-s floor, .56 GiB anonymous and 3.1 GiB RSS accounting for sparse read-only indexes. Align warm consumption checks with the other signed TRAIN targets and verify all 15 fit complements through one cpujob 2 CPUs / 2 GiB / 32s. Floor .6 CPU-s / .2 GiB, forecast 1–5 CPU-s (.0014 CPU-h) and .64 GiB RSS. No GPU.

### 2026-12-11 · Staging path correction

37898 passed 11 checks. 37901 computed the unissued payload and rejected its absolute temporary directory at the physical ancestry boundary. No output retained. The same root relative to the repository honors the guard. Add a fixture using the actual staging routine, restrict the NumPy shape deprecation warning to its deliberate corruption check and repeat both tests and issue with unchanged budgets. Observed .30 GB anonymous and 4.75 GB with mapped pages on 37901.

### 2026-12-11 · Construction results

37907 passed 12 [synthetic checks](../../tests/test_discovery_refit_structure.py) in .85 pytest seconds and .11 GB sampled anonymous. All 15 fixture complements, rejection of omitted, duplicated, permuted and outside-fit rows, forbidden widening, in-place header mutation, independent target substitution, sparse bit order and CSR validity, publication and staged re-opening covered. Ruff and formatting passed.

37908 published and opened the [TRAIN structure receipt](../../data/tmp/discovery_refit_structure_20261211/receipt.json), SHA-256 73a914f256f883e4a37cfead018570a40784c17dfb6def3f520c51fa734bbc79. [Builder](../../scripts/discovery/refit_structure_build.py) SHA-256 e2c2b0b3fcecf88561d0df5e47550e8a9eefe33be165e0fbe76dd4998129ee85. [Loader](../../scripts/discovery/refit_structure.py) SHA-256 7f57789f39f04aeda61a9e82bd333f8465770506596cc78a30aa13a1d90b602b. The 105,310,199 bytes include 102,458,880 packed fingerprint bytes, 2,846,080 formula bytes and 5,239 metadata bytes. Each of the 88,940 owners has 1,152 MSB-first bytes, Morgan radius two 256 bytes, Morgan radius three 512, atom pairs 256 and topological torsions 128. The last three encode presence via the exact positive-count CSR positions. The original radius two field agrees with chem.pack_morgan on every row. Signed formula is a separate int16[16] vector in chem.ELEMENTS order. The optional mass projection uses this formula. Neither mass nor formula is an observed spectrum feature.

| Cumulative equality | Groups with ties | Owners in ties | Equal owner pairs |
|---|---:|---:|---:|
| Formula | 9,862 | 77,215 | 1,107,041 |
| Plus Morgan r2 | 1 | 2 | 1 |
| Plus Morgan r3 | 0 | 0 | 0 |
| Plus atom pairs and torsions | 0 | 0 | 0 |

These are exact pair counts from grouping equal bytes, all 21,587 formulas. The added radius removed the one remaining r2 tie. This roster is far larger and less selective than a collection of narrowly competing errors. It gives no spectral distinguishability guarantee, no estimate of external candidate recall and no denominator for explaining the prior close-error incidence. Bit-count magnitudes have been discarded. The value of the wider channels as learned auxiliaries remains an empirical question. The build used 4.12 process CPU-s, 2.93 GiB peak RSS, .33 GiB anonymous and 4.47 GiB including mapped pages. No new chemistry.

### 2026-12-11 · Independent consumption

37922 authenticated the [independent owner and target release](2026-12-11_board_panel-targets.md) c662d70045abe932a790137c155a7cee05e06c766e1e8865a8eef4178035e4fe and the [physical spectrum owner pin](2026-12-11_board_refit-spectra.md) 1749ccdc3289b2d3fb28036f78e7ce365a465101e45be1805e0aa1fc659ef611. All three use owner SHA-256 53cc6881d7f97ff18b680c47fe33a315fbae54694018386e6b1a6054b7e2bcf2. All 15 exact teacher complements matched panel_targets.teacher, including every owner, formula and fingerprint byte across 889,400 teacher-owner positions. Popcounts reproduce all 4,166,657 r2 positions and 21,368,590 wider positions. The open loader checks the literal string binding with the independent issuer as well as owner order.

The full verification used 8.84 CPU-s, .54 GiB peak RSS and .32 GiB anonymous. This exceeded the 5 CPU-s warm prediction. Attribute a single real teacher load, independent role check, packing and bitwise verification separately. No artifact changes. Forecast .8–3.5 CPU-s (.001 CPU-h) and .55 GiB RSS against an estimated .6 CPU-s/.25 GiB minimum, 1 CPU 1G 19s via cpujob.

37928 on teacher (0,) took .409 CPU-s to load and cross-check, .042 to allocate, .005 for the plan role, .120 for a second independent source open, .046 for its own role, .594 to extract the immutable fit, .026 for equality and 1.135 on the optional whole-pack bit count. Scope 2.38 CPU-s and .33 GiB anonymous, process 2.87 CPU-s / .54 GiB RSS. The overrun came largely from repeatedly materializing every complement and verifying all active positions. Normal training needs to construct only the one requested fit and never recount global target bits.

Test an immutable gather that joins consecutive owner runs directly from the byte-backed bank, skipping the dense temporary. Compare the same teacher's complete selected rows in an interleaved run against the current indexing and tobytes, verifying exact outputs. Count in 64-bit lanes and check against the registered counts. No implementation or product changes during measurement. Four gathers of ~82 MiB output each plus a real load, forecast 1–4.5 CPU-s (.00125 CPU-h) vs .6 CPU-s floor, .63 GiB RSS vs .25 GiB minimum. Use cpujob 1 CPU 1G 20s.

37934 measured teacher (0,) across 70,902 complete owners, 14,490 contiguous runs and 81,679,104 selected fingerprint bytes. The interleaved timings in ms were 16.6 current, 17.9 runs, 7.8 runs, 23.6 current, all four payload digests identical. The first run-based result overlaps the current timings. Population count on uint64 views took .010 CPU-s and agreed exactly. Total .90 process CPU-s, .51 GiB RSS and .23 GiB sampled anonymous. The difference between the two jobs is larger than the difference between implementations. Keep the signed current extraction and perform it once per model, outside the training loop.

Use the declared teacher's actual physical pairs with `refit_structure.load().for_fit(plan.fit_rows(teacher), teacher=teacher)`. Verify equality of its owners with the corresponding signed spectral rows before creating the model, all derived statistics or any negatives. The returned immutable view has its own bytes. Consumers using the original complete bank directly can bypass the role restriction, so always preserve the independent plan and target pins and check the consuming code. This projection supplies development training inputs only.
