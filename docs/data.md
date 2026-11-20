# Data registry

Every persistent store and derived artefact under `data/`, what it holds, who builds and reads it, and where the
same value is held twice. Check here before deriving any per-structure or per-spectrum value (AGENTS.md
"Compute and data"); register every new persistent artefact here.

Snapshot 2026-11-12. RDKit 2026.03.3. Disk: 3.7T, 617 GB free (83 %) after the approved cleanup of 2026-11-12
("Removed 2026-11-12" below).

Conventions:
- **Size** is `du` (apparent). The filesystem is btrfs and several trees are reflinked copies, so where it
  matters the btrfs **exclusive** size (what deleting the path alone frees, `btrfs filesystem du -s`) is given as
  `excl`.
- **Rows** come from parquet metadata, CSR index parts or `meta.json`. **Fields** come from file headers and
  builder code.
- Marks: **V** means verified (file metadata, `meta.json` or index opened, or the builder code read). **I** means
  inferred (names, docstrings, a grep with no code read).
- "keyed by SMILES" means the exact stored string. Two drawings of one compound are two rows.
- The mount is `noatime`, so access times say nothing. Staleness here comes from mtime and from a grep for
  readers.

## Where to read a per-structure value

| value | definition | read it from | do not |
|---|---|---|---|
| drawn graph: element, H, charge, bonds and type | stereo removed, no tautomer search | DB rows: `data/e2s/pack` `g_atom`/`g_bond` by store row (90.4M). Other structures: `e2s_graphs_drawn_max96` by SMILES. **Superseded** by `graph_drawn_a9_b3_387346d8e26b` (`casmi.structure.graph`, below; built 2026-11-12, every DB row by sid) **V**; old stores stay until their readers migrate (step 5) | parse the database again |
| atom and bond features, 9 + 3 (`molstore.atom_features`) | drawn | `molgraph_a9_b3_max128` (47.3M SMILES) or `molstore_k3_*` `atom_feat`/`bond_feat`. **Superseded** by `graph_drawn_a9_b3_387346d8e26b` (H and charge unclipped; `structure.graph.clipped` gives molgraph's form); `mol_cache()` now fills misses from it **V** | derive them from pack arrays: hybridisation and conjugation agree on 99.8 % of rows only, and records need RDKit's bond order |
| canonical-tautomer graph | the metric's tautomer | `e2s_graphs_taut_max96` (**removed 2026-11-12**). No reader: E2S reads rows as drawn and `casmi.e2s` has no tautomer path (2026-11-12) | extend it (7-15 ms per row) |
| bond-cleavage fragments (k ≤ 3) and their formulas | drawn graph | `molstore_k3_f8192_*` by SMILES (14.5M) | enumerate again for a row the cache holds. Enumeration is numba over (element, H, bonds): from pack arrays it needs no RDKit |
| skeleton, certificate digest (`casmi.structure.skeleton.skeleton_of`; definition tag `SKELETON = "certificate-v1"`, recorded by every store of skeletons and checked by every reader: `IsomerStore` (store meta and masks manifest), `Pack`, reach rows' inputs via `kgroups.Reach.check`, `DigestStore`; a mismatch raises) | heavy atoms and bonds, exact; RDKit's ElementGraph hash where a certificate is refused | DB rows: `data/e2s/isomers/skel.npy` (installed 2026-11-12 from the DigestStore; equal to it on all 90.8M rows) **V**, the pack's link to it. Every structure by sid: `casmi.structure.digests.DigestStore`, `graph_drawn_a9_b3_387346d8e26b/digests_910c9be1810a/` (built as `digests_35161c1b5981`, renamed when the code digest changed in the unparsable branch only, which no row took) **V**; a tautomeric duplicate's is its representative's (375,584 checked: 0 disagree) **V**. Structures of no DB row: `digests.skeletons(smiles)` (ids by `sids`, appending what the stores lack; the DigestStore is dense by id, so it is digested through the largest id asked, not past it); the 910,192 listed evaluation structures outside the store have sids since 2026-11-12 (job 19897; graph_drawn and DigestStore 91,731,933 rows) **V**; the backlog other paths drew without digests (6,392,172 rows) was digested 2026-11-19 by the streamed `extend` (mlq 21509: 0.196 CPU-h, 129 s, anon peak 0.71 GB; 3,000 sampled skeletons equal `skeleton_digest`; graph_drawn and DigestStore 98,581,719 rows) **V** | parse with RDKit per SMILES and compare with these: a per-SMILES skeleton is `skeleton_digest`, equal by test but not checked against the tag |
| skeleton, RDKit `ElementGraph` hash (blake2b → uint64), **retired** 2026-11-12 | heavy atoms and connectivity; parts tautomers RDKit cannot sanitise alike (3 classes in the masks) | none: `skel_elementgraph.npy` and `masks_elementgraph_20261111/` were deleted 2026-11-12 (lead-approved, after reach 19899/19900 and kgroups 19920 passed on the certificate masks) | read it: no reader is left, and the tag check refuses a store or masks of it |
| metric key (stereo-free, tautomer-canonical InChIKey14) | `chem.metric_key`, 5-15 ms | `metric_keys_nostereo` via `eval.candidates.metric_keys` (19.3M SMILES); `isomers/key` (3.0M DB rows in shared formula and skeleton classes); the `key` column of corpus, library and decoy tables | call `metric_key` raw on a table that has a `key` column |
| standard InChIKey14, formula, mono mass | drawn | DB rows: `db/structures.parquet`, `isomers/ik14.npy`. Products: `identities` | |
| identity digest, drawn (`products.database_identities`[0]) and tautomer ([1]) | certificate | drawn, every DB row: `data/tmp/datacore_20261112/digests/identity.npy` (interim) **V**; stable: `DigestStore.identity` (a duplicate's is its own drawing's, equal to its representative's on 3 of 375,599 rows; equal to the interim on every row) **V**. Tautomer: the tautomer-digest store, reach `skeletons/identities_v1` (`reach.read_identities`: row i64, drawn u64, canonical u64; `manifest.json` names the store build; rows of another build, or of none, are refused). Extended lazily, once ever a row, by each rows build for the rows its products' skeletons reach (1,576,991 rows, 28 MB, after the full v6 build); read by the rows builds and by serving (`reach.serve(..., identities=)`, `ServedRows`), which makes a row it lacks once a process. Not made for every row: 3,000 uniform rows take 5.5 ms each (median 0.9, p99 126, max 957), ~140 CPU-h for 90.8M, against ~0.025 CPU-s a served query. Kept in the definition: 3.2% of parts_c owner-list database hits (11,101 of 350,743) and 2.0% of decoy-list hits (1,015 of 50,521) match only as the row's tautomer | `DigestStore.identity` equals reach's stored drawn digest on all 371,482 rows **V** |
| seed graph and cuts (`products.Seed`: atom labels, elements, bonds, attach points; per cut core, substituent, atoms, formula) | drawn, as `products.seed_of` makes it | reach `graphs/structures.arrow` (`products.SeedGraphs`, by `smiles_hash`; 728,756 seed-world and corpus structures since 2026-11-12: 659,737, plus the 69,019 uncut world natural products that `reach extend` added (job 19930), from architect-decode's cuts, `data/tmp/reach_20261111/v7/precut.parquet`) **V** | `seed_of` on a stored SMILES (RDKit, ~2 ms) |
| Morgan r2/2048 bits | `chem.morgan_fingerprints` | DB rows: `isomers/fp.npy` (dense, 90.8M). Others: `morgan2-2048` (35.2M SMILES) | call `morgan_fingerprints` on database SMILES |
| inverse fingerprint (count Morgan r3/4096 + AP 2048 + TT 1024) | `inverse.model.fingerprint` | `fp_morgan3-4096_ap2048_tt1024` (38.0M SMILES). Training tables: `decoys/*_fp`, `corpus/fp` (row = table row) | |
| per-spectrum peaks | | `corpus/spectra_store`, `library/spectra_store` (`spectra.SpectrumStore`) | |

## `casmi.structure`: the canonical per-structure layer (data-core, in progress)

| module | what |
|---|---|
| `structure.certify` | canonical certificates (moved from `generate.certify`): identity labels, skeleton certificate, digests |
| `structure.digests` | `skeletons(smiles)`: the skeleton of any structure by its sid, checked against the tag. `batch_digests`/`graph_digests`: skeleton and drawn-identity digests of CSR drawn graphs in numba; flags rows for RDKit (refused, unfoldable H; the caller adds radicals, isotopes, other bond types). `rdkit_digests(smiles, refused)`: the RDKit fallback, never re-running a certificate search known refused (refused rows cost 78 ms with it, ~0.4 without). `DigestStore` / `build` (`python -m casmi.structure.digests build`): per sid skeleton, identity, route; append-only (`meta.json` the commit record and the skeleton tag; `extend` refuses a store of another tag). `sids(smiles)`: structure ids, appending what graph_drawn lacks and digesting the store through the largest id returned (`DigestStore.extend(upto)`; ids are positions, so every row below it too, none past it). `extend` streams: one chunk of 262,144 rows read by row range, digested (radicals parsed in one forkserver pool) and committed before the next, so memory is a chunk's, not the backlog's, and an interrupted extend resumes at its last commit. `python -m casmi.structure.digests extend --workers 8`: the whole backlog, measured under `usage.Scope` |
| `structure.skeleton` | `skeleton_of`, `skeleton_digest` (moved from `generate.products`, which re-exports them) and `elementgraph_hash` (the old `isomers._skeleton`: RDKit's hash, the certificate's fallback for a refused graph); `SKELETON` (the definition tag) and `check_skeleton` |
| `structure.graph` | `drawn_graph` (molgraph's 9 + 3 features, H and charge exact, RDKit bond order) and `graph_cache`: `graph_drawn_a9_b3_<digest>`, a CSRCache whose rows 0..90,821,722 are the isomer-store rows in order (`build`; `database.json` records the store build); other structures append after. Built 2026-11-12: 36 GB, 2.375G atoms, 2.551G bonds, 26,715,861 rows copied from molgraph, 0 without a graph, 100k sampled rows equal to `drawn_graph` (0 wrong), 27 min wall on 8 workers **V** |
| `structure.pieces` | H-capped pieces of drawn graphs in numba: `enumerate_pieces` (whole, one-cut sides, two-cut middles at acyclic single bonds; exact certificate digests, rooted at the cut for sides) and `scan`, which matches target pieces across graph-store rows and bins each matching row by Morgan Tanimoto to the piece's owner, or into the skeleton bin; `formula_scan`, which finds every vocabulary piece sharing a target piece's molecular formula (additive formula hash) with the row's bin against each owner. Nothing is persisted; studies `studies.assembly_ceiling`, `studies.assembly_select`, scratch `data/tmp/assembly_20261119/` (`select/`, `m4/select/`: per-side held same-formula digests, about 53 MB) |
| `structure.features` | the same features derived in numba from (element, H, charge, bonds); a cross-check, 99.72 % row parity |
| `molstore.record_from_graph` | a shared-store record from a drawn graph without RDKit; equal to `process_smiles` (test pinned to digest `b370d7adc364`) |

Measurements behind it (2026-11-12, `data/tmp/datacore_20261112/`): table fingerprint stores are 48 % covered by
the keyed fp cache (corpus 98.5 %, decoys 86.9 %, hard 59.2 %, mined 47.1 %, foreign 40.8 %, generated 28.6 %); DB
rows: 29.4 % in molgraph, 21.2 % in the fp cache; no DB row has an atom with H > 4, 1,922 have |charge| > 2 (molgraph
clips them), 4 have explicit H atoms, 1.67 % have > 64 atoms, 56,064 are radical.

## `data/cache/rdkit-2026.03.3/` (`casmi.cache`: append-only, keyed by SMILES, shared by every run)

CSR caches hold `index/*.parquet` (smiles, row; one part per commit, named by its first row) plus `<column>.bin` and offsets, and `keys/<rows>/` (since 2026-11-19, `casmi.cache.KeyIndex`): the index's keys as a sorted 128-bit BLAKE2b hash, `hash.npy` u64 (sorted), `check.npy` u64, `row.npy` i64, 24 B a key, over the first `rows` rows (`keys.json`: rows, the cache's generation, hash name). `CSRCache.found` binary-searches the memory-mapped hash and joins only the parts committed since (an append merges a tail of >= 2^21 rows, `KEY_TAIL`), so a lookup's memory is the query's: the R1 path (324,191 SMILES) went from +3.2 / +2.6 / +9.8 GB anon (molgraph 47.8M / fp 38.2M / graph_drawn 98.6M rows; the streaming join it replaces) to +0.12 / +0.13 / +0.14 GB, the same rows; graph_drawn 0.9 s warm, 2.0-2.4 s with the key files evicted (7-13 s on a machine swapping, against the join's 8.1 s), molgraph 0.85 s, fp 0.72 s (`data/tmp/cache_index_20261119/`) **V**. Built 2026-11-19 for the six caches below with an index (`python -m casmi.cache keys ROOT...`; 509 CPU-s, 406 s wall at 8 workers; 6.4 GB on disk: graph_drawn 2.3G, molgraph 1.1G, e2s_graphs 0.93G, fp 0.88G, morgan2 0.82G, molstore 0.39G). A builder task is one parquet row group; a batch of 2^24 keys takes ~1.6 GB anon with 8 workers (fp rebuild: 82 CPU-s, outputs equal) **V**; a batched build keeps one version on disk between batches. An append that crosses `KEY_TAIL` rewrites the whole key index under the cache's lock (graph_drawn ~2.4 GB, ~10 s). Derived data: deleting `keys/` loses nothing (lookups fall back to the join over every part; the next append rebuilds it, ~3 min for graph_drawn). Value caches are parquet parts of
(key, values). A lookup (`cached_values`) reads the parts one record batch (2^18 rows) at a time, so its memory is the found rows plus one batch; membership is the wanted keys' sorted 64-bit hashes, binary-searched per batch, with an exact check on the found rows. 67k wanted metric keys of 20M cached: +3.3 GB / 2.1 s (anti and semi joins over every part) became +0.49 GB / 5.8 s; 1M of the 71M identities: OOM at 10 GB became +0.61 GB / 18 s; same rows (2026-11-20, `data/tmp/rethink_20261120/`) **V**.

| path | size | rows, key | contents | builder | consumers | status |
|---|---|---|---|---|---|---|
| `molstore_k3_f8192_b370d7adc364` | 438G (excl 365G) on 11-12; 478G exclusive on 2026-11-18 | 14.47M SMILES **V** | Graph: `atom_feat` (A,9) i8, `bonds` (B,2) i16, `bond_feat` (B,3) i8. Fragments: `frag_lo/hi` u64 atom masks, `frag_cuts` i8, `frag_cut_bonds` (F,3) i16, `frag_formula` i32 → per-molecule `formulas` (U,16) i16, `formula_mass` f64. `status` i8 (0 ok 14.15M, 1 truncated 324k, 2 unusable 864). Drawn. 771 fragments and 279 per-molecule formulas per molecule **V** | `molstore.mol_cache().rows()` (CSRCache, `process_smiles`: RDKit parse and features, numba enumeration; ~1-5 ms per row) **V** | forward/score `candidate_store`, v4_data, v4_budget, rag_eval; e2s/kgroups (extends it through `kgroups.records`, ≤ 8 workers; no private store since 2026-11-12); studies/chimera_fault; scripts/fcp/prepare **I** | current. Bytes: formulas 129G, frag_hi 89G (sampled 3.3 % nonzero: 1.3 % of molecules have > 64 atoms) **V**, frag_lo 89G, cut_bonds 67G, frag_formula 45G, formula_mass 32G |
| `molstore_k3_f8192_b370d7adc364` (append, 2026-11-19) | +31,480 records (index part `000016777932`) | 2017 NP world SMILES (`mmp_20261109` world, 324,191) the store lacked | the same records | `mol_cache().rows` in toy-holders R3 (`data/tmp/toys_20261119/holders/fragments/score.py`; 176.8 CPU-s, 10.4 GB anon, all in `rows`) | toy-holders R3 | current |
| `molstore_k3_f8192_b370d7adc364` (append, 2026-11-19) | +~20G | +~840k SMILES (16.86M rows in `frag_off.bin` at 16:41 the same day, with other agents' appends) | the same records, for the same-formula store-bucket rivals of the toy-discriminate D/S/P truths the cache lacked | `mol_cache().rows(smiles, workers=8)` in `scripts/toys/discriminate/prepare.py` (branch toy-discriminate) | the toy's fragment pack (`data/tmp/toys_20261119/discriminate/pack`); any later reader of those rows | current; rows are part of the store above, not a separate store |
| `molstore_k3_f8192_901c868be249` | symlink | | → b370 | perf-integrate worktree digest | | stale alias |
| `molgraph_a9_b3_max128` | 20G | 47.34M SMILES **V** | Byte record per structure: n, m, atom_feat (n×9 u8), bonds (m×2 u8), bond_feat (m×3 u8). Empty when unparsable, > 128 atoms or bad element. Drawn **V** | `molgraph.graph_cache()` (`encode`) **V** | inverse train (`MoleculeData`), ranking, score; studies csls, sigreg; scripts/inverse_architecture **I** | current. The same featurisation as molstore `atom_feat`/`bond_feat` |
| `molgraph_a9_b3_max128` (append, 2026-11-12) | +166M (~465 B a record) | +356,085 SMILES; 47,699,868 rows after it (`off.bin`) **V** | the same records, for the reach_20261111 universe structures (canonical form) the store lacked | `graph_cache().rows(smiles, workers=4)` in decode `kcount.py prep` (job 19850, 0.07 CPU-h) **V** | decode reach count (`data/tmp/decode_20261112`: skeleton and frame keys per universe row) **I** | current; rows are part of the store above, not a separate store |
| `molgraph_a9_b3_max128` (append, 2026-11-19) | +87,066 records | 2017 NP world SMILES the store lacked | the same records | `CSRCache.rows` in toy-holders R1 (`data/tmp/toys_20261119/holders/inverse/run.py`, 8 workers, 52 s wall with the fp append) | toy-holders R1 (inverse world embeddings) | current |
| `table_arrays_<ELEMENTS>_molgraph_a9_b3_max128.<gen>` | 1.6G | one subdirectory per training table version | per table row: metric-key hash, formula, graph row, atoms | `inverse.train.table_arrays` (`cache.file_arrays`) **V** | inverse/train only | current |
| `fp_morgan3-4096_ap2048_tt1024` | 32G | 38.00M SMILES **V** | CSR `idx` u16, `val` u8, `off` | `inverse.data.fp_cache()` **V** | inverse score, ranking; studies csls, p3; scripts/inverse_architecture **I** | current (inverse/W1) |
| `fp_morgan3-4096_ap2048_tt1024` (append, 2026-11-19) | +219,443 rows | 2017 NP world SMILES the cache lacked | the same rows | `fp_cache().rows` in toy-holders R1 (as above) | toy-holders R1 | current |
| `morgan2-2048` | 3.9G | 35.20M SMILES **V** | CSR on-bit indices u16 | `chem.morgan_cache()` **V** | analogs, transductive, studies/loss_budget, scripts v13, dreams **I** | current. Duplicates `isomers/fp.npy` for DB rows |
| `e2s_graphs_drawn_max96` | 4.9G | 28.99M SMILES **V** | `status` u8; `atom` (A,3) i8 = element, H, charge; `bond` (B,3) u8 = i<j, type. Drawn, stereo removed | `e2s.graphs.graph_cache()` (the only reading since 2026-11-12, `graphs.READING`); CLI `python -m casmi.e2s.graphs` **V** | `Graphs()` in e2s/data, score, regions, wrongs; coupling `mol_tensors` **V** | current. A projection of molgraph (H capped at 4 and charge clipped to ±2 there) |
| `e2s_graphs_taut_max96` | 3.7G | 20.88M SMILES committed (offsets hold 20.98M: an interrupted append, truncated by the next one) **V** | as drawn, but the canonical tautomer | none since 2026-11-12: the canonical path was removed from `casmi.e2s` **V** | none **V** | **removed 2026-11-12** (lead; listed in `data/tmp/archive/deleted_2026-11-12.txt`) |
| `metric_keys_nostereo` | 351M | 19.35M SMILES **V** | (smiles, key) | `eval.candidates.metric_keys` (`cached_values`) **V** | most-shared cache: data/{decoys,foreign,hard,generated}, eval candidates and pool, inverse/exclusions, forward v4_data and reference, generate pipeline, editprior, reach, e2s regions and isomers, scripts **I** | current |
| `identities` | 1.4G | 71.04M SMILES **V** | (smiles, ik14, formula, mono) | `generate.pipeline.IDENTITY_CACHE` **V** | generate guided, couple; studies partspec_admit; denovo/bench **I** | current |
| `edit_products_659dae6b4fb3` (+ alias `_4580…`) | 56M | 922k (edit, seed) tasks **V** | products list | `generate.pipeline.EDIT_CACHE` | guided, denovo/bench **I** | current. The alias is a perf-worktree hash |
| `couplings_2ad0af43291b` | 73M | 4.53M tasks **V** | coupled SMILES | `generate.couple` | couple, studies/parts_coupling **I** | current |
| `hydrolysis_11c0c43a7547`, `role_sites_11c0c43a7547` | 21M | 645k, 340k **V** | cuts, sites | `generate.couple` | | **stale** code hash (current `_CODE` is `2ad0…`) **I** |
| `part_identities` | 5M | 334k **V** | (smiles, formula, mono) | `generate.couple` | couple | a subset of what `identities` holds |
| `isomers_8f475a3f6d78` / `isomers_43f778b8f254` | 4M / 92M | 1k / 47k seeds **V** | products, ops, spans | `generate.repair.ISOMER_CACHE` | repair, studies/repair_gate | 8f47 current; **43f7 stale** **I** |
| `observe_parts_338e2498bcfc` | 36M | 1,248,230 SMILES (corpus structures, np-ex DB windows; +338,668 toy-prior confusable rivals, 2026-11-19) **V** | per structure: aglycone SMARTS family, sugar units, aglycone, Murcko scaffold, generic scaffold, decorations and their formulas, ring count, acyclic flag | `studies.observe.annotate` (`cached_values`; 650 CPU-s at 6 workers, anon peak 1.8 GB) **V** | toy-observe scripts (`scripts/toys/observe/{measured,npex}.py`), toy-prior `scripts/toys/prior/panels.py` **V** | current; hash covers the annotation code |
| `np_score_rdkit` | 5.7M | 363,693 SMILES (toy-prior panel truths and confusable rivals) **V** | RDKit Contrib NP_Score (Ertl, `publicnp.model.gz`), one float per structure; the store's `np_likeness` is COCONUT's value and NaN outside COCONUT, so it cannot be used as a structure score | `studies.prior.np_scores` (`cached_values`; 77 CPU-s, anon 1.1 GB) **V** | `scripts/toys/prior/npscore.py` **V** | current |

## `data/e2s/` (E2S stores; `casmi.e2s` package)

| path | size | rows, key | contents | builder | consumers | status |
|---|---|---|---|---|---|---|
| `isomers` | 32G (excl 24.8G) | 90,821,723 DB rows of 91.05M (dropped: 212k > 96 atoms, 15k unparsable), 2,925,791 formula groups by mass **V** | `fp` (N,32) u64 Morgan r2/2048 (22G); `skel` u64 certificate skeleton (`structure.skeleton`, tag `certificate-v1` in `meta.json`; `describe` 2 since 2026-11-12, `skeleton_installed` records the swap; the ElementGraph array it replaced was deleted 2026-11-12); `ident` u32; `ik14` S14; `key_rows`/`key` (3.05M metric keys); `flags`, `atoms`, `np_likeness`; `smiles_heap`/`off` (DB SMILES as drawn); `db_row`/`db_to_row`; strata; `anchors/` (corpus by mol id); `masks/splits/` (certificate masks since 2026-11-12: blocked 1,632,314, skels 1,590,445; the manifest carries the tag; the ElementGraph masks were deleted 2026-11-12) **V** | `python -m casmi.e2s.isomers map\|index\|keys\|write\|anchors\|masks\|stats` (scripts/e2s/isomers_submit.sh). `map` runs `describe` per DB row (parse, formula, Morgan, skeleton) **V** | `IsomerStore` in pack, slices, kgroups, wrongs, generate/reach (9 sites), scripts/e2s **I** | current; `build a8aca4…`. **Fix at next store rebuild:** `ident`/`key_rows` are of the ElementGraph identity classes; under certificate-v1 4 pairs of rows are one metric key each but 2 identities (8 rows, groups C18H12N4O and C18H12N4O2; keys OEEMCZMNAPGGNY, TXCYMKNFGGWHCK, XKMWVBVOQZNCOM, YNCKYSCTGVAOHI; rows 32661968/32662086, 32662088/32662240, 37652557/37652610, 37652676/37653091; one side of each draws an imine `[H]`, which ElementGraph kept). No split, no other merge (job 19925, `data/tmp/datacore_20261112/ident_diff.json`). Deferred (lead, 2026-11-12): fixing it reorders 2 groups, so the build id and every store-row index (pack, masks, anchors, DigestStore, reach, kgroups, slices) would follow; an in-place patch breaks `group_rep`'s representatives-first range |
| `kgroups` | 38G (packed 36G, spectra 1.6G; built 2026-11-12, job 19920, on reach v6 and certificate-v1 masks) | 1,322,367 packed records; 262,318 members, 20,000 list groups, 1,202,578 candidates: every member truth and list candidate, one record per distinct SMILES; `spectra/` the members' spectra | `members.parquet`, `cands.parquet`, `packed/` (`kpack.PackedStore`: molstore records re-laid for the ragged loader, formulas sorted by mass, plus pair codes), `spectra/` (`kpack.PackedSpectra`), `build.json` | `python -m casmi.e2s.kgroups --out data/e2s/kgroups` (mlq; CPU-h written in predictions before queueing, ≤ 8 workers). Records come from `molstore_k3_*` (`mol_cache`, extended through `kgroups.records`); `kpack.pack_store` re-lays them | the fragment-kinetics trainer (`casmi.e2s.kpack` `RaggedCollator`) | current; rebuild when reach, the masks or the splits change (`Reach.check` binds them). `packed/` is a layout of molstore rows for this build's row order, not a second featurisation |
| `kgroups/edges.npz` | planned (trainer step 2; not built until the lead approves `ktrain prepare`) | one entry per (store row, spectrum) instance the trainer can read, keyed `row << 32 \| spectrum` | `keys` (sorted u64), `edges` (per-instance match-edge totals, the packer's `edges` cost), `widest` / `hits` (the widest match window) | `python -m casmi.e2s.ktrain prepare` (`count_universe`, GPU, `gpumatch.count_edges`) | `ktrain.CostTables` (packing plans of both arms) | per-structure-and-spectrum value, computed once; rebuild with kgroups |
| `ksel` | planned (trainer step 2; not built until the lead approves) | S1: ksel's queries (e180 and other) with their lists; S2: 1,000 held-out kgroups list groups (`ksel.draw_held`, seed 0) and their members; memo: 1,000 R training members | `queries.parquet` (qid, mol_id, e180, formula, own spectra, donors: up to 6 of {mol_id, ik14, spectra}, none of the truth's structure, window_n), `lists.parquet` (qid, row, kind truth/slice/generated/window, is_true, ik14), `s2.parquet`, `memo.parquet` (mol_id, group, spectra), `packed/` + `spectra/` (kpack, S1's rows only), `edges.npz` (as kgroups'), `build.json` | `python -m casmi.e2s.ksel` (CPU) | `casmi.e2s.ktrain` (`Reader`; `held_groups`: S2 trains in no arm, and its structures, by key or store row, are dropped from every training list), `casmi.e2s.kread` | read set of the step-2 trainer; rebuild with kgroups |
| `pack` | 15G (excl 0: reflinked into e2s_serve rehearsals) | the store's rows; graphs for the 90,446,124 representatives **V** | links to the isomer store's per-row arrays (`ident` linked 2026-11-12: a row's representative, for serving's identity matching), `identity` (u64, each row's drawn identity digest, copied from the DigestStore; `meta.json` `identity.code` is the digests' code, which `Pack` checks; equal to `products.digests` on 4,000 sampled rows) **V**, plus `g_atom` (A,3) i8, `g_bond` (B,3) u8 and `g_status`, in drawn form (`graph_digest 6c7ae5…`); `meta.json` carries the skeleton tag, which `Pack` checks **V** | `python -m casmi.e2s.pack graphs\|assemble` (0.26 ms per row, ~7 CPU-h) **V** | `generate.reach` serving (`ServedRows`: `skel`, `ident`, `identity` (the drawn digest, `DigestStore.identity`'s), `smiles` for a tautomer the store lacks); its slice-scorer stack was retired (`data/tmp/archive/e2s-slice-scorer-2026-11-12.tgz`); `tests/test_e2s_pack` **I** | current; kept for a serving cascade |
| `membership/corpus` | **removed 2026-11-18** (6.2G arrays; lead, refused tautomer form) | 274,194 corpus molecules, 2.18M spectra **V** | per-molecule atoms and fragments on the **tautomer** graph (`tautomer: true`); per-spectrum peak and fragment matches, alternatives **V** | `python -m casmi.e2s.membership build`: 318 s × 12 workers ≈ 1.1 CPU-h **V** | its own module only (`coverage`, `discriminate`) **I** | tautomer form, against the drawn decision; **refused** by `MembershipStore` since 2026-11-12 (tautomer form, no recorded reading): rebuild as drawn if needed |
| `seeds` | 1.9G | 2,187,858 library spectra **V** | ms-entropy flash index (positive/negative) | `python -m casmi.e2s.seeds build` **I** | the serving cascade's generation stage (reach seeds; `seeds.analog_seeds`); e2s/serve and kaggle/e2s/build retired 2026-11-12 **I** | current |
| `top_analogs` | 6M | 3 parts **V** | owner analog lists | no builder in the repo (`/var/tmp/e2s_top_scratch`) **I** | none in the repo | retired staged-judge pipeline (lead.md) **I** |

## `data/decoys/` (training tables of the inverse model and E2S lists)

| path | size | rows | contents | builder | consumers | status |
|---|---|---|---|---|---|---|
| `decoys.parquet` + `fp/` | 54M + 1.8G | 2.36M **V** | formula, key, smiles, source; CSR inverse fingerprint per table row | `python -m casmi.data.decoys`; `casmi.inverse.data` main **I** | inverse train `TABLES`/`FP_STORES`, v4_data, e2s isomers `--decoys`, scripts **I** | current |
| `foreign.parquet` + `foreign_fp/` | 113M + 2.8G | 4.32M **V** | mol_id, formula, key, smiles | `casmi.data.foreign` | inverse train, e2s regions, isomers | current |
| `hard.parquet` + `hard_fp/` | 191M + 5.8G | 8.55M **V** | + tanimoto | `casmi.data.hard` | inverse train, v4_data, e2s regions, isomers | current |
| `mined.parquet` + `mined_fp/` + `mined_owners` | 316M + 8.8G | 12.76M **V** | + score, rank | **no builder in the tree** (`casmi.data.mined` is cited but absent) **I** | inverse train, exclusions, e2s regions, isomers | current; not reproducible |
| `generated.parquet` + `generated_fp/` + owners | 79M + 2.7G | 3.53M **V** | + tanimoto, same_formula, edit_name | `casmi.data.generated` | none (scripts/datacore/measure0 archived in `data/tmp/archive/datacore-skeleton-switch-2026-11-12.tgz`; e2s/slices' generated rows retired 2026-11-12: kgroups reads reach v6) | v4 generator; superseded by reach |
| `generated_far.parquet` + `_fp/` + owners | 109M + 3.7G | 4.68M **V** | + far | `casmi.data.generated --far 128` | inverse train, exclusions | current |
| `reach/splits` | 16G | 728,756 seed structures (all 702,487 seed-world rows), 702k world rows, 42 cut parts, 274,194 owners **V** | `graphs/structures.arrow` (2.4G; `encode_structures`' form since 2026-11-12: core/sub/formula dictionary-encoded, read from Arrow buffers by `products.SeedGraphs` with no RDKit; `subs.parquet` removed, the generator's `substituents.parquet` replaces it), `cuts/` (273M; part 41 holds the 69,019 uncut world NPs. Their cuts were read from `data/tmp/reach_20261111/v7/precut.parquet`, which holds architect-decode's `onemiss_20261112/out/uncut_cuts.parquet` (smiles, key, core, sub; sha256 82618d41…). On a uniform sample of 2,000, these equal `products.cuts` of the stored SMILES in key and in cut order (`v7/check_precut.py`). `extend` refuses cuts that differ from the stored ones. The graphs manifest lists the extension), `skeletons/` (`identities_v1/`, reach's store-row identity cache; the old skeletons stage's `db.npy`, `blocked.npy`, `mismatch.parquet` and `manifest.json` (706 MB, unread since the skeleton switch: reach and kgroups read `store.skel` and `store.blocked_skeletons()`) were deleted 2026-11-12, with the lead's approval, after reach rows 19899/19900 and kgroups 19920 passed), `owners_r.parquet`, `world.parquet`, `pool.npy`/`pool_sim.npy`/`far.npy` (owner × seed-world index, f32 sims), `far_sim.npy` (274,194 × 8 f64: each far seed's Tanimoto to its owner, NaN past the end; 20 s, `reach._far_sims`), `deleted.parquet`. Rows: `parts` (v5, 361M), `parts_5000`, `parts_wcl` (v5 wide_cond_lift, 896M), `parts_wcl_1000`, `parts_c` (v6, decision C: work budget, exact masks and truth; job 19878, parts 0-10, 380M; tables sealed in `parts_c/sealed/`, 45,056 owners, 11.97M rows) **V**, `parts_v3` (v3, superseded), `parts` (v6 full, after the skeleton switch: job 19899, 67 parts, 2.3G, 1,003 s wall on 8 workers, owners' CPU 1.23 CPU-h (store rows' digests not timed; since then `rows` times them in the workers and logs workers' CPU-h and peak RSS from inside them), peak 6.7 GiB main, workers' peak not measured; parts 0-10 equal `parts_c` row for row). Sealed tables in the splits root (job 19900, 2026-11-12 18:31; `manifest.json` holds each table's sha256, re-checked): 274,194 owners, 72.86M rows, 4.19M self rows, 24.72M decoy rows **V**. `parts_v7` (v7, adopted 2026-11-12: all 64 near seeds of the pool, lists at 300; job 19934, 67 parts; 6.1G with the tables; 1,342 s wall on 8 workers; workers 2.20 CPU-h (owners 1.73, store rows' digests 0.43 for 811,720 rows, now in `identities_v1`, which holds 2,388,711), main 0.15; peak 7.1 GiB main, 2.8 GiB largest worker). Its tables are sealed in `parts_v7/sealed/` (job 19935; manifest `inputs.version` 7, sha256s re-checked): 274,194 owners, 78.90M rows, 4.19M self rows, 34.04M decoy rows, in a database .032 of rows **V** | `python -m casmi.generate.reach seeds\|cuts\|graphs\|rows\|deleted\|seal` (`rows` writes `far_sim.npy` if absent; the `skeletons` stage was removed with the skeleton switch) **V** | e2s/kgroups `REACH`, e2s/kdraw (`SeedGraphs`), scripts/e2s/tautomer_check **I** | current (e2s-reach). v4/v5 `parts*`, `parts_wcl*`, `parts_5000`, `parts_v3` and `parts_c` are superseded by the sealed full v6 tables. The root's v6 tables serve trainer step 2, and the v7 tables in `parts_v7/sealed/` follow them. Serving entry point: `reach.serve` (`ServedRows`, `stored_seeds`, `seeds_of`), tests/test_generate_reach.py |

The `*_fp` directories hold the same fingerprint definition as `fp_morgan3-4096_ap2048_tt1024`, in table-row order
(25.8G including `corpus/fp`). The keyed cache holds 48 % of their 36.5M rows (measured 2026-11-12, `data/tmp/datacore_20261112/coverage.json`).

## `data/molstore/` (standalone `MolStore`s in fixed row order; `molstore.build_store`, CLI `python -m casmi.molstore`)

| path | size (excl) | rows | consumers | status |
|---|---|---|---|---|
| `corpus` | 7.5G | corpus structures by mol id **I** | forward train (`TrainConfig.molstore`), bench, rag, reference, v4_data; e2s kgroups (`training_spectra`); action_evidence (sha-pinned) **I** | current: fwd-v2 training store |
| `fcp_dev` | 6.0G | FCP dev candidates | forward/rag_eval `dev` set, scripts/fcp, weight_space **I** | frozen FCP; mtime 10-09 |

These hold the same records as `molstore_k3_*` for the same SMILES. The FCP protocol needs file-hash-stable
stores (maintenance.md), which is why they are separate.

## Corpus, library, database, splits

| path | size | rows, key | contents | builder | consumers |
|---|---|---|---|---|---|
| `db/structures.parquet` | 2.5G | 91,048,415, one per standard ik14, sorted by mass **V** | ik14, smiles, formula, mono, source flags, cid, PubChem counts, coconut_id, np_likeness | `casmi.data.structure_db` | candidates, generate, e2s/isomers, denovo, data/*, kaggle/build_assets **I** |
| `db/pc_sids.parquet`, `curated_flags.parquet` | 845M, 3M | 91.03M **V** | ik14 → pc_sids; curated flags | structure_db, `casmi.data.curated` | kaggle kernel (flags) **I** |
| `corpus/structures.parquet` | 12M | 274,194 by mol_id **V** | mol_id, **key** (metric key), smiles, formula, mass, charge, n_heavy, train_ik14s, libs | `python -m casmi.data.corpus` | about 60 modules **I** |
| `corpus/spectra.parquet`, `spectra_store/` | 2.3G, 3.2G | 2,184,776 spectra by spec_id **V** | metadata; mz, intensity, peak_off, ce (`SpectrumStore`) | `casmi.data.corpus` | about 100 call sites (`spectra.CORPUS`) **I** |
| `corpus/fp` | 196M | corpus rows | inverse fingerprint CSR | `casmi.inverse.data` main | inverse train, studies/p3 |
| `library/` | 3.2G (excl 30M since 2026-11-19: its store arrays share extents with `corpus/spectra_store` by FIDEDUPERANGE, contents verified by sha256; the 2026-11-12 "reflinked with corpus" no longer held, excl was 3.17G) | 274,340 structures; corpus + 3,082 MassBank-ext spectra **V** | same layout as the corpus | `casmi.data.library_build` | analogs, submit, rehearsal, eval/library, e2s/seeds, kaggle **I** |
| `library/mirrors/` | 65M | 2,187,858 library-store rows (`group`); 207,443 copy pairs (`a`, `b`, `dmz`, `icos`, `n`, `dprec`, `same_mode`) **V** | acquisition copies across and within libraries: equal peak count n >= 4, every sorted m/z within 1 mDa, intensity cosine >= .99, same mode, precursor within 1.5 Da; `group` is each row's connected component (smallest row). 286,543 rows (13.1%) in 126,898 groups. Directory keyed by the rule's constants and the store's `mz.npy` size and mtime (`file_arrays`), so a store rebuild invalidates it. Processed copies (a subset of the other's peaks) are not in it | `python -m casmi.data.mirrors` (2026-11-19: 3.8 CPU-s, anon peak 0.54 GiB) | `casmi.data.mirrors.Mirrors.copies`; `scripts/mirror/*` (ABLATIONS `mirror-audit`). Not yet read by splits, eval/library or analogs: the audit's recommended exclusion |
| `library_hmdb/` | deleted 2026-11-19 | built and measured, not adopted, deleted: `library/` row for row plus 243 HMDB-copy spectra (`hmdb-mona_ext` 130, `hmdb-massbank_ext` 113) on 113 structures, 1 of them new; 1 first-reference structure; ceiling 53 unreferenced metric keys, 30 NIST-only (ABLATIONS 2026-11-19 HMDB) | `library.json` format 3 (`high_res_required` count; HMDB, structures and MoNA input digests) | `python -m casmi.data.library_build --hmdb --out data/library_hmdb --workers 8` (`casmi.data.hmdb`; 2026-11-19: 336 CPU-s, 122 s wall, anon peak 2.5 GiB). Open defect: 195 CPU-s of it is `corpus.build_structures`' RDKit pool recomputing metric keys and parses the metric-key cache already holds, on every `library_build` run | none |
| `splits/` (+ `splits_{npf0-4,npv,npall,rf,rf2,v1}`) | < 1M each | queries, folds | | `casmi.data.splits`; the variants have no builder in the tree | `splits/` is core; the variants are passed only by `--set splits=` **I** |
| `raw/` | 31G | source downloads (PubChem 23G, MoNA, COCONUT…); `raw/hmdb/msms_experimental/hmdb_experimental_msms_spectra.zip` (88.6M, HMDB 5.0 2023-07-01, 65,030 XML, sha256 78fd0ff6…, downloaded by the user 2026-11-19) | | `casmi.data.*` downloaders | builders; the HMDB zip: `casmi.data.hmdb` |
| `denovo/corpus` | 10.5G | v13 de novo corpus: corpus.parquet, fps, embed, vocab **V** | | `python -m casmi.denovo.corpus` | denovo bench/evaluate, scripts/v13 **I**. v13 line; mtime 10-11 |

## Evaluation stores (`data/eval`, `data/eval_v2`, `data/eval_v2g`)

| path | size | contents | builder | consumers | status |
|---|---|---|---|---|---|
| `eval_v2g/pool.parquet` | 1.2G | 41,518,496 (qid, DB row columns) **V** | `eval.pool --guided` via `data/tmp/guided/chain.sh` (not in scripts/) **I** | transductive, eval/extend, generate/repair, about 12 studies and scripts **I** | live W1 evaluation set **I** |
| `eval_v2g/shortlist_v3_frag_nosid_f.parquet` | 31M | W1 shortlist | `eval.shortlist` | envprior, rag_eval, e2s isomers and kgroups (`A3_SHORT`), inverse_architecture | current |
| `eval_v2g/{scores,peaks}` | 2.5G, 5.0G | per-candidate model scores and peak evidence | inverse.score, forward.score, analogs | rank, studies | current |
| `eval_v2g/ranked_*` (8) | 6.6G | ranked outputs | `casmi.rank` | `ranked_v3frag_g_s2` (16 refs), `ranked_v3_frag_hn_nosid` (22) | others unreferenced |
| `eval_v2/pool.parquet`, `candidates.parquet` | 1.1G, 527M | 37.7M and 22.0M rows **V** | eval.pool, eval.candidates | guided, shortlist, studies | v2 set (Oct) |
| `eval_v2/{scores,peaks,analog_index}` | 7.5G, 4.8G, 1.9G | | | studies and scripts | mtime ≤ 10-12 |
| `eval_v2/ranked_*` (27) | 18G | ranked outputs, 2026-10-02 to 10-12 | `casmi.rank` | 4 referenced by code (`ranked_v3_frag_hn_nosid`, `ranked_v3_frag_hn`, `ranked`, `ranked_e7`); the rest named in docs or ABLATIONS.md | kept: every file whose name appears in code, docs or ABLATIONS.md (57 others removed 2026-11-12) |
| `eval/analog_index` | 1.9G published (`versions/4ebcb5e4…`), plus the 10-01 legacy layout (`positive/` 1.5G, `negative/` 476M, `usable.sha256`) | 2,185,491 of 2,187,858 store spectra usable (3,082 massbank_ext), 1,508,846 positive and 549,840 negative indexed after cleaning; `analogs.main`'s mask (`eval_library` of today's `splits/queries.parquet`) **V** | `analogs.build_index` via `data/tmp/reach_20261111/scripts/analog_index.py` (job 19964, 2026-11-12: 140 CPU-s, 103 s wall, peak 9.2 GiB); `index.json` holds the definition and the file receipt that `AnalogIndex.published` checks sizes against **V** | `analogs.main` (default `--index`), reach_20261111 `serve_reach.py` **V** | current generation; the legacy layout has no receipt and `AnalogIndex.validate` refuses it, so its old readers must open `AnalogIndex.published` (e2s-reach) |
| `eval/` (v1) | 5.4G | v1 pool, candidates, scores | CLI defaults | live CLI defaults in `eval/library.py` (real runs pass `--pool`) **V** | superseded by v2/v2g; kept while those defaults point here |

## Kaggle, models, other

| path | size (excl) | contents | consumers | status |
|---|---|---|---|---|
| `kaggle/assets` | 6.0G (0, reflinked) | W1 release tree: src, wheels, data (corpus, db, models, analog indexes) | build_assets, rehearsal | current |
| `kaggle/casmi-poe-assets-20261107`, overlays `casmi-overlay-*`, `casmi-a3-lgbm`, `casmi-rf-poe` | 6.0G (0) + ~2G | released datasets and overlays | heldout_rehearsal runtime, scripts | release provenance |
| `models/` | 0.9G | inverse.pt (+ .bak), rankers, readouts | rank, submit | current |
| `external/ms-pred/` | 122M | git clone of github.com/coleygroup/ms-pred at e2fc3a95022b (2026-11-02); untrusted code, read only, never imported or run; no checkpoints or NIST data | [ms-pred-code-2026-11](papers/ms-pred-code-2026-11.md) | reference copy (2026-11-19) |

## `data/tmp/` topics over ~5 GB (scratch; `excl` = btrfs exclusive)

| topic | excl | what | read by current code | status |
|---|---|---|---|---|
| `toys_20261119/discriminate` | 0.4G (`pack/` 5.7G deleted 2026-11-20 by lead; it rebuilds in about 9 min) | toy T-B (ABLATIONS `toy-discriminate`): `pack/` 5.7G (per-candidate k <= 3 fragment pack of 1.09M list candidates: graph arrays, `frag_lo/hi` atom masks, `frag_cuts`, `frag_heavy` (heavy-formula id in its group dictionary), `frag_h`, `dict_keys/off`, `group_ids`; built by `prepare.py` from `molstore_k3`), `lists`/`cands`/`rivals`/`queries` parquet, `peaks.npz`, `views.npz`, `runs/` (result, test reads, scores, residuals), `baselines.parquet`, `NOTES.md` | `scripts/toys/discriminate/*` only | scratch; `pack/` can be deleted once no T-B follow-up reads it (rebuild: `prepare.py`, ~9 min) |
| `perf_20261109` | <0.1G | perf-integrate's small reports and `e2e/compare-*.json`; the `e2e/` W1 replays (74G) were stripped to their json/md/txt (removed 2026-11-18, lead; `data/tmp/archive/deleted_2026-11-18.txt`) | none | scratch |
| `reach_20261111` | 0.7G | `generator/` (the frozen generator tables, `Generator.FILES`: `vocabulary`, `rates`, `rates_lib`, and `substituents.parquet`, `products.write_substituents`' per-substituent graph table), vocab and seed evaluations, `predictions.md`, one-off scripts (`encode_structures.py`, `far_sim_f64.py`) | `generate.reach.TABLES` (reach rows), kaggle/e2s/build (serving release), e2s generated | `generator/` is a build input: keep. The rest is scratch (e2s-reach) |
| `e2s_serve_20261111` | ~3.3G (rehearse_full, full2, full3 share 10.6G with the pack; each ~0.01-0.3G exclusive) | serving rehearsals (pack_dev and pack_drawn_try removed 2026-11-12) | none (ABLATIONS cites) | old rehearsals free ~nothing |
| `e2s_20261109` | 30G | `isomers/map` 26G (isomer-store build scratch: describe output per DB row group), `isomers/index`+`keys` 1.7G, `e3/molstore` (E3's private molstore, 10.4G) removed 2026-11-18 (E3's cited `build.json`, `read/`, `truths`, `pool` kept), `s0` 3.5G, `pmi0`/`pmi0_big`/`fragcost` stripped to json 2026-11-18, tautomer, slices, membership, logs | slices `INDEX` (`SliceIndex`: kgroups' NP members and masks digest; rebuilt 2026-11-12 on the certificate-v1 masks, 2 MB; its graph map, generated rows and token proposal were removed), e2s train, evaluate, scripts/e2s | live topic. `isomers/map` is reusable only to re-run `write` |
| `fgate_20261109` | 0.9G | dev sample and protocol; a3; readout (`dev/batches` removed 2026-11-12) | fgate_standalone reads `dev/sample.parquet` and `protocol.json` only | current |
| `ragfwd_20261108` | 1.8G | `ref/` 1.5G, eval, scores (`dev/batches` and `collated` removed 2026-11-12) | forward/rag `reference_dir` = `ref/`; rag_eval `eval/` | current |
| `fcp` | <1G | protocol, `batches.json`, dev candidates, snapshots; `batches/` (34G) (removed 2026-11-18, lead; `data/tmp/archive/deleted_2026-11-18.txt`); rebuild hash-verified with `scripts/fcp/replay_batches.py` | v4_train `protocol.json`; provenance sha-pins; scripts/fcp/replay_batches | frozen FCP; batches regenerable |
| `lb_diag_20261108` | 2.4G | runtime tree (reflinked), phases | ~15 scripts | keep (small) |
| `heldout_rehearsal_20261108` | 7.9G | runtime 14G, phases | e2s/evaluate `STRATA`, scripts | keep strata; runtime is release copy |
| `e180fix_20261109` | 0.15G (was 11.8G) | cited `rag_errors.parquet`, models fold, reports | scripts/e180fix | stripped 2026-11-18 (lead): kept json/md/txt, code, files < 2M and paths cited in ABLATIONS/docs/predictions |
| `chain_sf_20261109` | 0.12G (was 10.1G) | scores, sf, ctlj, cands | scripts/chain_sf | stripped 2026-11-18 (lead): kept json/md/txt, code, files < 2M and paths cited in ABLATIONS/docs/predictions |
| `refactor_20261106` | 5.6G (was 9.6G) | chimera and sigreg probe outputs | about 10 studies/chimera_* | stripped 2026-11-18 (lead): kept json/md/txt, code, files < 2M and paths cited in ABLATIONS/docs/predictions |
| `weight_space_20261108` | 9.4G | domain_e2e, phase2, poe | scripts/weight_space | lead decides |
| `dreams_20261108` | 4.0G (was 7.3G; `emb` cited, kept) | DreaMS embeddings and downloads | scripts/dreams | stripped 2026-11-18 (lead): kept json/md/txt, code, files < 2M and paths cited in ABLATIONS/docs/predictions |
| `repair_top_20261025` | 6.7G | `gate/{a3_short,fold_map}.parquet` (widely read), pool 1.3G, scores 2.3G, ranked, scratch | `gate/` by about 25 files | kept whole (lead decision 2026-11-12) |
| `w2_p1_20261022` | 0.6G (was 5.7G) | scores, parity, ranked | studies p5, p7, chimera_*; scripts | stripped 2026-11-18 (lead): kept json/md/txt, code, files < 2M and paths cited in ABLATIONS/docs/predictions |
| `v13`, `v12` | 5.1G, 2.0G (v12 was 4.4G) | de novo v13 execution roots; v12 studies | denovo prepare and bench; studies repair_gate and chimera | v12 stripped 2026-11-18 (cited paths kept); v13 kept (every bulky file cited) |

## Same value, several stores

1. **Drawn graph** in four stores: `molgraph` (47.3M), `molstore` atom/bond (14.5M), `e2s_graphs_drawn` (29.0M), pack
   `g_*` (90.4M DB rows). One RDKit featurisation, four layouts.
2. **Tautomer graph** (`e2s_graphs_taut`, membership) next to the drawn decision.
3. **Skeleton**: one stored definition since 2026-11-12, the certificate digest (`structure.skeleton`, tag
   `certificate-v1`: `isomers/skel`, its masks, the pack, reach rows, `DigestStore`), and the only one computed:
   evaluation's truth labels (`eval.candidates.label_truth`) read it by structure id (`structure.digests.skeletons`);
   `generate.repair` and the studies compute it per structure (`skeleton_digest`/`skeleton_of`). The RDKit
   ElementGraph string, the prefilter before (2026-11-12), split tautomers drawn with a hydrogen atom of their own
   and is gone; ElementGraph survives only as the certificate's fallback for a refused graph and in
   `studies.mmp_reach.graph` (marked fragments, a different object). Its stored uint64 hash was deleted.
4. **Metric key**: `metric_keys_nostereo`, `isomers/key`, the `key` column of corpus, decoy and library tables, and
   private `structure_keys.parquet` files (`forward.reference`).
5. **Morgan r2/2048**: `isomers/fp.npy` (all DB rows), `morgan2-2048`, private `structure_morgan.npy`, and uncached
   calls.
6. **Inverse fingerprint**: `fp_morgan3…` cache and the per-table `*_fp` stores.
7. **Fragment records**: `molstore_k3_*`, `data/molstore/{corpus,fcp_dev}` (`e3/molstore` and membership removed 2026-11-18)
   (tautomer form).
8. **Formula and mass**: `identities`, `part_identities`, molstore per-molecule `formulas`, isomer group formulas, and
   the DB columns.

## Removed 2026-11-18

Disk full (8 GB free). The lead approved the Tier B items; every path, its exclusive size and how to rebuild it is in
`data/tmp/archive/deleted_2026-11-18.txt`. In summary:
- `/var/tmp/torchinductor_marvin`: files with mtime more than 3 days old (the mount is noatime). Agreed with make-fast.
- `data/tmp/perf_20261109/perf-integrate/e2e`: the W1 replays (74G), stripped to their json, md and txt files.
- `data/tmp/fcp/batches` (34G; `scripts/fcp/replay_batches.py` rebuilds them, verified by hash), `data/tmp/e2s_20261109/e3/molstore`
  (10.4G), `data/e2s/membership/corpus` (6.2G).
- Stripped of bulky files, keeping json, md, txt, code, files under 2 MB and every path cited in ABLATIONS.md, docs/
  or predictions files: e180fix, chain_sf, refactor_20261106/07, dreams, w2_p1, v12, forward_primary_recovery, and
  `e2s_20261109/{pmi0,pmi0_big,fragcost}`.
- Second pass (user: "checkpoints we wouldn't use"): `*.pt` of the read and retired arms in `runs/`: aligned/ab arms om-a, om-ab, t12-pair, t12-pairswap,
  t12-synth0, t12-tmatch, t12-contest and t21-d6k; e2s/ktrain/*, the older e2s and omni ladder arms, and forward, inverse, joint, ablations and critic runs that no code
  or submission tree names. Every run's reads, dev.jsonl, status.json, tb/ and logs are kept. Also stale `cagents-offload-*` build dirs in /var/tmp/cargo-build.
- Kept by the lead's decision: `molstore_k3_*`, `isomers/map`, lb_diag, heldout_rehearsal, `repair_top_20261025`,
  weight_space, v13, and the e2s_serve rehearsals.

## Removed 2026-11-12

The user approved the cleanup list and the lead deleted 79 paths. The full list with sizes is in
`data/tmp/archive/deleted_2026-11-12.txt`. In summary:
- `data/tmp/perf_20261109`: perf-generate, perf-inverse, perf-serve, perf-stage, `perf-integrate/{e2e-heldout-superseded,prebuilt}`.
- `data/molstore/{eval_v2_shortlist,val_isomer}`, `data/inverse_architecture`, `data/sim/v2`,
  `data/kaggle/assets.previous-83ed…`, `data/e2s/pack_test_drawn`, `data/e2s/membership/corpus/chunks`.
- `data/tmp`: `fcp_transfer_v3/cache`, `fgate_20261109/dev/batches`, `ragfwd_20261108/{dev/batches,collated}`,
  `diffms_compare_20261024`, `serving_parity_20261109`, `measured_alignment_execution_20261016`,
  `e2s_serve_20261111/{pack_dev,pack_drawn_try}`.
- 57 `data/eval_v2/ranked_*.parquet` files named nowhere in code, docs or ABLATIONS.md.

Code, same day (untracked, so archived before deletion): the slice-scorer stack (scorer, slicedata, slicetrain,
slicescore, exactscore, slicereport, tokens, serve, slots, servebench, judge, generated) and `prior`, E3's `fwdrank`,
`kaggle/e2s/`, 11 scripts under `scripts/e2s/` and 7 tests, with `slices.generated_rows` and the token proposal.
Archive: `data/tmp/archive/e2s-slice-scorer-2026-11-12.tgz` (paths relative to the repo root; `pre-edit/` holds
slices.py, kgroups.py and test_e2s_kgroups.py as they were); `prior.py`, and pack.py, slices.py, seeds.py before
the slice index's graph map and `pack --reuse` were dropped, are in `e2s-prior-graphmap-2026-11-12.tgz`. Paths
are listed in `deleted_2026-11-12.txt`.

Later the same day (data-core, lead-approved once reach 19899/19900 and kgroups 19920 passed on the certificate-v1
masks): `data/e2s/isomers/skel_elementgraph.npy` (693M, btrfs-exclusive 0: shared extents) and
`data/e2s/isomers/masks_elementgraph_20261111/` (359M), the retired ElementGraph skeletons and masks; listed in
`deleted_2026-11-12.txt`.

Kept from the proposed list, by the lead's decision: `perf-integrate/e2e`; `data/eval` (live CLI defaults);
`repair_top_20261025`; `e2s_20261109/isomers/map`; all of tier B; and every `eval_v2/ranked_*` whose name
appears anywhere.

## Two-spectrum and graph-question experiments (2026-11-19)

Retained reads under `data/tmp/toys_20261119/astra/`, consumed by the four `toy-*` experiments recorded in ABLATIONS.md and the local `REPORT.md`. These are experiment-specific training, candidate and evaluation receipts.

| Files | Rows and producer | Size |
|---|---|---:|
| `question_train.parquet`, `question_queries.parquet`, `question_splits.npz`, `question_run.json`, `question_{ranks,branches}.parquet` | `scripts/toys/question_run.py` fits four nested prefixes of 32,768 corpus keys and ranks 1,096 v3 query bags against 3,746,648 candidate-key rows. Training rows give wpack2 spectrum positions. Query and donor bags give corpus store positions. The splits file gives storage and native Morgan bit IDs. | 0.54 MiB combined |
| `question_{summary,cells,contrasts,clusters}.parquet` | `scripts/toys/question_read.py` aggregates per-query ranks by panel, NP-like cell and series component, and resamples shared formula buckets for paired intervals. Consumed by REPORT.md. | 0.04 MiB combined |
| `relation_{panels,split,predictions,reference}.parquet`, `relation_results.json` | `scripts/toys/relational.py` fixes 468 disjoint pairs (936 endpoint panels) from 2,750 query rows, fits at four sizes, and compares held-out endpoint rankings with independent-reference and W1 reads. Panels include candidate keys and spectrum row IDs. | 0.15 MiB combined |
| `relation_core_predictions.parquet`, `relation_core_results.json` | `scripts/toys/relational_core.py` reads those frozen panels against stored rooted cuts. Holds endpoint scores for 164 held-out pairs and fit parameters for the nested training sets. | 0.013 MiB combined |

Builders read the existing wpack2, isomer/anchor fingerprints, catalogue facts, v3 holdout, K1 score and reference tables, clean spectral links and reach cut dictionary. `NOTES.md` and `RELATION_NOTES.md` hold the before-run predictions and resource measurements. `REPORT.md` and `RELATION.md` interpret the results.

The same directory holds `panel_support.parquet` (1,096 graph-question query rows and 328 paired endpoints, full DB/library and actually compared rival counts), `popularity_standardized.parquet` (frozen-arm scores matched to clean z_np spectrum multiplicity, weight coverage and effective sample size), and `panel_coverage_usage.json`. Combined size 26 kB. `scripts/toys/panel_coverage.py` builds these from the saved ranks, library table and isomer/anchor indexes. The four toy reports use them to qualify the observable fraction and the transfer to less measured truths.

## Observability ceiling (toy-observe, 2026-11-19)

Retained reads under `data/tmp/toys_20261119/observe/`, cited by the ABLATIONS.md entry `toy-observe` and `NOTES.md`
there. Builders are in `scripts/toys/observe/`. `tasks.parquet`, `feats.npy`, `margins.parquet` and `pair_struct.parquet` (367M) were
deleted after the entry; `fit.py` then `measured.py` rebuild them in a few minutes.

| Files | Rows and producer | Size |
|---|---|---:|
| `measured.parquet` | `measured.py`: 1.19M truth-vs-rival margins (4 scorers) with relation, Tanimoto, band, family and NPClassifier fields | 28M |
| `key_struct.parquet` | `measured.py`: per measured key, family, NPClassifier and literature count | 3.1M |
| `near_copy.parquet` | `ceiling.py`: 48,954 measured queries with a truth template at cosine > .995 | 0.3M |
| `npex_windows.parquet`, `npex_queries.parquet`, `npex_truths.parquet` | `npex.py`: np-ex DB same-formula windows (250 queries), query spectra (store rows), truth annotations | 15M |
| `npex_rivals.parquet`, `npex_rival_p.parquet` | `npex.py`, `ceiling.py`: per DB rival, spectra flag, Tanimoto, relation; served confusion probability | 15M |
| `npex_ceiling.parquet`, `npex_vs_models.parquet`, `npex_cross.parquet` | `ceiling.py`, `vs_models.py`, `npex_cross.py`: per-query ceilings, c2/F loss split, cross-acquisition margins | 0.1M |
| `ceiling.log`, `vs_models.log` | stdout of the final runs | 28K |

### Constructive writer toys, 2026-11-19

Under `data/tmp/toys_20261119/astra/`, `REPORT2.md` uses two CPU writers which emit structures. The following artifacts contain new labels, predictions or evidence on the recorded experimental populations. Canonical SMILES-to-metric-key mappings are shared through the existing `metric_keys_nostereo` cache.

| Path under the experiment | Row set, builder and use |
|---|---|
| `peptide/{labels.parquet,census.json}` | `scripts/toys/peptide_labels.py` recognizes the 2–4-residue grammar in the registered corpus graph arrays, indexed by corpus mol_id. 193 exact neutral-drawing labels from 6,235 formula-compatible molecules. |
| `peptide/{bags,controls,ladders,gate,conditional,ranks,measured_scores,emitted}.parquet`, `weights.npz`, `gate_weights.npz`, `fit.json` in that directory | `peptide_run.py` reads the above labels and wpack2. Stores acquisition indices, splits, 12 likelihood fits, binary applicability fit, matched negative controls, theoretical ion matches, spectral arms and actual ranked SMILES/keys. The primary fit has 83 training, 38 test molecules. |
| `peptide/{per_truth.parquet,analysis.json}` | `peptide_analysis.py` summarizes held-out orders, matched swaps, given-information controls, first-emission errors and precursor-only formula recovery. |
| `peptide/{read_support,read_reference,read_frozen}.parquet`, `read.json` | `peptide_read.py` joins primary predictions to independent measured spectra, full DB counts, the spectrum-count target and frozen general-writer emissions. |
| `peptide_transfer/` | The same layouts and builders for the metric-verified drawing extension and length-held-out experiment. `peptide_transfer.sh` reuses the original labels and preserves the original test identities. |
| `bond/{discovery.json,panels,ranks,writes}` (tables use `.parquet`) | `astra_bond.py` fits 256/512/1,024/2,048 queries, enumerates formula complements across distinct retrieved donors and records representations, diagnostics and proposal spellings for 685 K1 queries. Peak and graph data come from wpack2, K1 retrieval and the shared reach cut table. |
| `bond/{emitted,read}.parquet`, `issued.json` | `astra_bond_keys.py` issues deduplicated top-25 metric-key lists, preserving the two donors, query, arm and actual ranks. Compares with emitted holdout-writer lists. |
| `{peptide,peptide_transfer,bond}/all_formula_absence.{parquet,json}` | `peptide_absence.py` audits catalogue membership across formulas using the registered, drawn-graph skeleton digests, SID map and metric-key cache. The bond table covers the primary K1 population. Peptide tables cover same-formula absences. |
| `bond/winning_drawings.json` | `astra_bond_drawings.py` compares the four distinct issued hits across widths to both donor graphs, original target identity and standardized target cuts. 4.3 KiB. |

`NOTES.md`, `BOND2_NOTES.md`, `PEPTIDE_READ_NOTES.md` and `PEPTIDE_ABSENCE_NOTES.md` contain the predictions and usage records. `BOND2.md` and `PEPTIDE_READ.md` give the detailed audits.

Total file sizes for these experimental data and receipts are 109.6 KiB for `peptide/`, 130.8 KiB for `peptide_transfer/` and 1.49 MiB for `bond/`. The expanded census holds 233 key-verified peptide identities. The length-transfer fit trained on 67 dipeptides and issued lists on 81 other keys.

## Structure prior among confusable isomers (toy-prior, 2026-11-19)

Retained reads under `data/tmp/toys_20261119/prior/`, cited by the ABLATIONS.md entry `toy-prior` and `NOTES.md`
there. Builders in `scripts/toys/prior/` (run from the worktree root with `PYTHONPATH=src`).

| Files | Rows and producer | Size |
|---|---|---:|
| `queries.parquet`, `t_fp.npy` | `panels.py`: 9,935 panel truths (X 250, L 4,000, M 5,000, N 685): store row, group, literature, flags, packed Morgan fp | 2.9M |
| `rivals.parquet` | `panels.py`: 20.6M (truth, same-formula rival) rows: Tanimoto, band, relation (confusable only), e180 p1/pm, catalogue flags, literature | 156M |
| `ptable.parquet`, `ptable.json` | `ptable.py`: toy-observe's per-(relation, band) e180 confusion table and pi | 2.5K |
| `knn_np.npz` | `knn.py`: per truth and confusable rival, exact catalogue-NP neighbour counts at .4-.9 and top similarity, truth removed / truth series removed | 31M |
| `score_*.parquet` | `npscore.py` (npl), `contrast.py` (np_mlp[_f*], np_linear, measured_mlp), `knn_scores.py` (knn_{s,l,x}_{top,n6}), `writer.py` (writerA_prior): (q, row; -1 = truth, score) | 125M |
| `read_pm.parquet`, `read_pm.txt`, `breakpoint.parquet` | `evaluate.py`, `breakpoint.py`: per design and cell AUCs, resolved mass, ceilings; job-2 AUC by catalogue distance | 44K |

### Issued-list evaluation manifest

`data/eval_lists/v1/` is the common W1 and c2 writer row set for the next-submission read and C2 verifier. It retains 2,750 query bags including the empty list, 1,371,319 original W1 rows and 482,217 actually emitted rows from both W1-formula decoder shards. The 1,817,476 distinct (query, physical drawing) pairs can be scored once and joined back to every source row. `queries.parquet` carries corpus spectrum-row IDs, class, source and judge weights. `rows.parquet` preserves native IDs, catalogue provenance, release fusion/order, canonical writer scores, separate eligibility/admission and the exact competition identity of the output spelling. `structures.parquet` maps 1,696,675 scored drawings to the registered graph and metric-key stores. Use a drawing ID for model inference and the competition identity for an output slot. The three tables occupy 212 MiB. The [schema](../data/eval_lists/v1/SCHEMA.md) and [immutable input and output hashes](../data/eval_lists/v1/build.json) record the build. Builder [challenge_f0_manifest.py](../scripts/toys/challenge_f0_manifest.py). Consumers are the matched f0 placement study and c2-rank's verifier evaluation.

The [f0 step-4737 evidence](../data/eval_lists/v1/f0_step4737/) joins to the manifest on `(qid, drawing_id)`. Its `scores.parquet` gives the number of native acquisitions requested, the number scored and the sum of their log likelihoods. A missing acquisition makes the sum null. The table `view_ll.parquet` maps graph SID and corpus spectrum row to the individual log likelihood and its archive origin. Acquisition input signatures, learned condition/noise vectors and the checkpoint binding accompany it. The five published files occupy 51.6 MiB, with 1,817,476 drawing/bag rows and 4,420,017 usable drawing/acquisition likelihoods. Graph encodings were reused within the run. Future encoders can use the registered fragments and spectrum inputs or retrieve exact scalar likelihoods for the same checkpoint and acquisitions. The [placement evaluation](../data/tmp/toys_20261119/astra/challenge_f0_placement/evaluation/) stores the actual top-25 competition keys, paired query outcomes and formula-cluster uncertainty. The [compiler cache receipt](../data/cache/torchinductor_f0_step4737/astra_f0_compiler_cache.json) identifies reusable compilation products. [Score builder](../scripts/toys/challenge_f0_score.py) · [Placement evaluator](../scripts/toys/challenge_f0_evaluate.py)

### Independent challenger reads, 2026-11-20

All paths below are relative to `data/tmp/toys_20261119/astra/`. These receipts and projected query outcomes are used by `CHALLENGE.md` and the corresponding ABLATIONS entry.

| Directory | Rows, builder, approximate size |
|---|---|
| `challenge_editor_menu/` | `retrieved_starts.parquet` stores the 16,549 original K1 donor occurrences and their cached Tanimoto values. `per_query.parquet` covers all 685 held-out queries, empty repair menus, exact reach and incumbent overlap. `witnesses.tsv` identifies the two incremental keys. The directory’s `read.py` joins the K1 and BOND2 archives with the registered fingerprints, about 200 KiB total. |
| `challenge_c2_witness/` | Issued W1 and W1+2c2 for 2,750 eval queries, matched-reference controls and exact-label audit. Local read.py. 108 KiB. |
| `challenge_c2_attribution/` | 2,749 response vectors for 23 historical scores, exact extremizing weights and bounds. Local read.py. 268 KiB. |
| `challenge_c2_transfer/` | 2,750 pre-issuance query outcomes, whole-source and whole-formula held-out fits and a supported-reference slot guard. Local run.py and protect.py. 250 KiB. |
| `challenge_write_budget/` | Five retained-budget replays for 688 clean-z queries plus exact-key reach bounds for real serving draws on 490 pool-absent eval C3 queries. Local read.py and serve.py. 180 KiB. |
| `challenge_writer_pair/` | Two 512-draw writer archives on the same 688 clean-z queries, per-query coverage and 25-slot replay. Local read.py. 33 KiB. |
| `challenge_insert_misses/` | Release gate and final-rank replay across 2,750 lists, 490 W1-absent C3, 43 exact zero-credit traces; three policies, f0 archive coverage and oracle checks. Local read.py, f0.py and admitted.py. 119 KiB. |
| `challenge_isotopes/` | 1,428 C2 queries with actual first two W1 identities and scan-level carbon and sham statistics aggregated per query. scripts/toys/challenge_isotope.py. 70 KiB. |
| `challenge_writer/` | 688 clean-z queries on written and full formula buckets, 143,313 reconciled writer ID rows, 2,155 simulated spectra and 120 searches. Builders `scripts/toys/challenge_writer.py` and `scripts/toys/challenge_writer_keys.py`. About 1.5 MiB. |
| `challenge_blockers/` | T-B fold-0 exposure for 1,130 training identities, 75 paired C2 contests, C2 stage 1c query-weighted intensity summaries and visible/proxy intensity floors. Local `read.py`, `crossed.py`, `intensity_weight.py`, `floor.py`, `outer.py`, `arbiter.py`; includes 34 outer-fold reader comparisons and reference coverage for W1/c2 failures. About 80 KiB. |
| `challenge_observe/` | Sensitivities of the 250 np-ex formula windows and measured intersections on 166 truths. Local `read.py`, `nulls.py`, `cross.py`. About 44 KiB. |
| `challenge_mix/` | 2,749 complete historical 23-arm response vectors and 188 dated M4 keys. Local `audit.py`, `rejudge.py` and panel builder. About 72 KiB. |
| `challenge_consensus/` | 547 missed clean-z truths, 39 strictly matched swaps, graph predicates and rooted one-bond splice witnesses. Local `read.py`, `control.py`, `crossover.py`, `skeleton.py`. About 260 KiB. |
| `challenge_switch/` | Five blind writer and five DB starts for 564 missed truths, 5,552 start-query records, 11 identified edits, and structural reach bounds. Local `read.py`, `refine.py`, `tagged.py`, `check.py`. About 0.3 MiB excluding compiled caches. |
| `challenge_sour/` | 683 scorable verified absent truths with saved F and PMI scores, top-64 analogue selection and 39 acquisition-matched swaps. Local `read.py`, `randomise.py` and `soft.py` also persist the ten source IDs and hard/soft bit losses and identity ranks. About 524 KiB. |
| `challenge_prior/` | 685 clean-z queries and matched NP-NP polarity controls. Local `rivals.py`, `paired.py`, `ion.py` and control read. About 172 KiB. |
| `challenge_pieces/` | 688 clean-z and 2,167 temporal grammar misses; cached cut-index lookup. Local `read.py`. About 88 KiB. |

Under `data/tmp/toys_20261119/astra/challenge/`, `gate_queries.parquet` (48 KiB, 2,750 original evaluation queries) and `gate.json` (11 KiB, paired results and accounting) are built by `scripts/toys/challenge_insert_gate.py` from the archived i_w1_0/1 writes/rows, placement and release RR tables and stored split metadata. `calibration.json` (3.8 KiB, 880 S1 queries, five formula-held-out fits) is built by `scripts/toys/challenge_calibration.py` from member_rows and ksel identities. Both feed the independent challenge and `gate_findings.md`; neither is a training input.

Under `data/tmp/toys_20261119/astra/challenge/`, `observe_repeated.parquet` stores intact and independently recombined ranks for 28,952 measured formula-fold/identity/acquisition cells from e180 and Pluskal (457,544 B). `observe_db.parquet` stores the three dependence calculations on the full rival set and strict c2/F blockers per np-ex query (750 rows, 21,898 B). `observe_cross.parquet` stores cross-source empirical and transported ranks for two models on 159 np-ex queries (318 rows, 8,136 B). `observe_result.json` contains grouped results, support and resource accounting (4,987 B). Builder `scripts/toys/challenge_observe.py` reads the registered T-A measured margins, near-copy list, frozen np-ex bag IDs, windows, rates and c2/F score tables. Consumer is the observability and allocation audit in `observe_findings.md`.

`tmp/toys_20261119/astra/challenge/write_temporal.parquet` stores 555 observed (temporal NP, rollback) rows, 14,100 bytes. `write_assembly.parquet` stores 2,986 temporal structural rows with prior-route witnesses, single- and two-pair outcome statistics and same-formula donor controls, 89,222 bytes. `write_results.json` stores the grouped endpoints and job usage, 12,189 bytes on the original run. Builder `scripts/toys/challenge_write.py` joins already registered `tmp/reach_20261111/{m4_temporal,m4_seeds,temporal_spectra_targets}`, `tmp/lead_20261109/temporal/y2017/reach`, `tmp/mmp_20261109/{sample,two}`, `tmp/assembly_20261119/m4/{truths,cover,cuts,rr_by_cut,joins}`, `tmp/toys_20261119/astra/bond/all_formula_absence`, `splits/queries`, `library/spectra_store/meta` and `tmp/toys_20261119/unlisted/study/{truth,rows}`. Consumed by this report and the cross-toy challenge. No spectral, catalogue or graph cache extension.

`tmp/toys_20261119/astra/challenge/placement_queries.parquet` and `placement.json` (8,966 and 2,891 bytes) contain one row per visible rehearsal query (400) and aggregate placement bounds for `gate_findings.md`. Builder `scripts/toys/challenge_placement.py` uses both frozen submission CSVs, old ranked W1 rows, plain baseline outputs and the stored test query ID map. No hidden labels or inferred keys.

`tmp/toys_20261119/astra/challenge/c3_transport.json` (8,639 bytes) holds grouped outcomes for all 2,750 paired release queries, C3 by source and stage, and a cross-archive identity discrepancy. `scripts/toys/challenge_c3_transport.py` joins stored gate outcomes, unlisted truth flags, historical shortlist ranks and c2-rank headroom. It feeds `c3_transport.md` and the challenge log.

`write_w1.json` (2,933 bytes) records ten exact W1 acquisition matches and single-cut priors. `write_w1_case.json` (1,365 bytes) traces the same-bag simulated-C3 recovery against all frozen candidates and modern catalogue flags. Both are in `tmp/toys_20261119/astra/challenge/`, built by `scripts/toys/challenge_write.py` for `write_report.md`.

`data/tmp/toys_20261119/astra/challenge/rank*` | transient conditional ranking experiment | `rank_weights.npz` (722,042 B; four coefficient matrices, 16,384 full-fit corpus IDs and mean labels), `rank_cases.parquet` (118,629 B; 1,893 truth bags, observable source and donor IDs), `rank_pairs.parquet` (196,514 B; per-query conditional AUC arms and matched D5), `rank_frontier.parquet` (93,884 B; top-25 counterfactuals on 250 X / 685 N), `rank_run.json` and `rank_summary.json` (costs/coverage/strata), `rank_ties.json` (5,018 B; adjudication on W1 C2 pools), `rank_notes.md` (predictions and report) | builders `scripts/toys/challenge_rank_{adduct,read,ties}.py`; input T-P panel/nearest-NP scores, registered isomer/anchor FPs, wpack2/SpectrumStore and frozen candidate scores. Model outputs never recompute structure descriptors. Consumer: Astra challenge and C2 ranker design.

`data/tmp/floor_20261120/` | floor-check (ABLATIONS) | `sources.json` (per-library low-peak distribution of the test, corpus stores and raw competition train/test), `kept.json` (sub-1% share inside the 64/128/512 reader caps), `NOTES.md`; about 30 KiB | builders `scripts/floor/{sources,kept}.py` read the stores' `intensity.npy`/`peak_off.npy`/`meta.parquet` and the raw parquet; no new per-spectrum store. Consumer: the floor-check entry.

### Denovo reach and protected admission

`data/tmp/denovo_20261119/` contains the preregistered D0/D1 predictions and D0 replay results.
D0's `per_query.parquet` contains 2,750 native issued pairs, the exact full-pool availability
flag, writer coverage, issued list length, and RR for each reserve/scorer (85,341 B).
`result.json` holds source and policy aggregates and resource receipts (49,275 B).
[scripts/denovo/admission.py](../scripts/denovo/admission.py) reads eval_lists/v1, the
unlisted study truth flags, the native .510 metric-key issue, and the frozen clean-z write
budget. Consumers are the D0 loss decomposition and the never-listed research decision.
[scripts/denovo/decoder_law.py](../scripts/denovo/decoder_law.py) reads the registered wpack2
spelling and spectrum arrays to reconcile 688 clean-z queries and plan the decoder audit.
The preflight receipt `decoder_plan.json` records the number of queries, paths, tokens,
spectra and resource use (704 B). These reads derive no new molecular descriptors.

D1's `spelling_scores.parquet` stores the exact wpack2 spelling-row ID, query, canonical flag
and summed teacher-forced losses under six token laws for 6,192 distinct cached paths
(195,069 B). `decoder_law.json` binds the checkpoint, holdout and aligned code, and reports
known-path reach and costs (5,609 B). The builder is `scripts/denovo/decoder_law.py`, job
21698. The graph-mass decision and the D1 entry in ABLATIONS consume these outputs.

The D1 draw-budget export `draw_budget.parquet` (22,422 B) gives each of 688 clean-z
targets its cached spelling support, expected reach at 512 draws, and draw count for
50% reach of the known paths. `draw_budget.json` (839 B) binds the existing score file
and records quantiles and scoped cost. Builder `python -m scripts.denovo.draw_budget`
reads the baseline masked scores and reconciles the original D1 summaries. The lead's
reach diagnosis and the D1 ABLATIONS entry consume the export.

`headroom.json` (5,793 B) is the D2 source/formula ceiling and mixture grid from the D0
receipts, built by `scripts/denovo/headroom.py`. `series_reach.json` (3,807 B) carries the
1,313-query D3 comparison as raw summaries and ten common cells with counts, rates and
effective sample sizes. `scripts/denovo/series_reach.py` reads the archived v3 A read and
gathers existing heavy-atom counts from wpack2. The D2/D3 ABLATIONS entries and generation
decision consume both receipts.

D4's `probability_wall.parquet` (80,990 B) contains all 564 A misses, training and prior
similarities, F ranks, and canonical conditional/formula-only margins for two physical
emitted rivals. `probability_wall.json` (36,229 B) carries crossed cells, archived T-C
wrong-bag summaries, and resources. `probability_wall_first.json` (21,670 B) retains the
first host-cost receipt. `scripts/denovo/probability_wall.py` reads D1, the existing
A and F score archives, K1 forced-truth read and T-C result. Consumers are D4 in ABLATIONS
and the next writer-mechanism decision.

### T-D forced-prefix steering

`data/tmp/td_20261119/` holds the prospective 200-query clean-z A-miss test. `plan.parquet`
(63,822 B) stores the original wpack2 acquisition rows and 8–24-token blind stems for
both selection rules. `plan.json` (1,311 B) records eligibility, cached truth-path
overlap, vocabulary and build cost. Builder `scripts/denovo/td_plan.py` uses the archived
A writes and f0 scalars, plus the v3 query builder at novel-read 1275dbe. The generator
`td_decode.py` uses the RNG-fixed aligned revision d20266e, and saves compact
`tokens.npy` and `logp.npy` for all 307,200 paths, with `decode.json` binding the plan,
checkpoint and scope. The raw tape is about 49 MiB, and is also the incremental probability
audit input.

`td_keys.py` normalizes each distinct raw spelling once into the scratch
`lexical_chemistry.parquet` using the registered skeleton definition. It reads the
existing truth graph digests and appends exact keys through the shared
`metric_keys_nostereo` cache. Outputs `reach.parquet` and `reach.json` cover all
query/arm pairs, and `proposals.parquet` holds up to 32 incremental keys per arm on
queries with a natural hit. `td_score.py` reads exact matching f0 graph/bag sums and
uses the existing packed spectra, graph store and f0 read for new supported pairs.
Its `rr.parquet` and `evaluation.json` feed the T-D decision. Compute receipts and
retained outputs for the completed read are recorded in ABLATIONS.

`cost_reconciliation.json` reconciles the T-D framework's decode timers with the
wrapper and the actual scheduled lane counts. It reads the T-D decode and E2S
usage receipts, and is consumed by the T-D ablation.

`hit_paths.parquet` (2,468 B) pins each successful T-D draw to its exact tape and
matched D1 spelling row, if present, with both log probabilities. `hit_paths.json`
(667 B) records the numerical comparison and scoped CPU use. Builder
`scripts/denovo/td_path_audit.py` reads the existing lexical/metric caches and raw tape.
Consumers are the T-D ABLATIONS entry and follow-up likelihood parity checks.

The T-D F verification leaves `drawings.parquet` (actual drawn-store SIDs), the physical
score roster, and `f0/` with 1,587 log likelihoods bound to the reused L2 packed spectra.
The archived reader at basin's snapshot wrote those scalars. `f0/publication_usage.json`
records CPU recovery of its 316 score rows, and `evaluation.json` plus `rr.parquet` issue
the complete 600 query/arm RR observations. T-D read those F scores and discarded
zero-hit query scoring by construction. See the T-D entry in ABLATIONS for coverage
and queue costs.

### D5 blind retained-graph compatibility

`data/tmp/partial_graph_20261119/` stores one cached-graph assay on the 200 T-D
archive misses. `masks.parquet` (147,145 B; 6,368 rows) binds query, parent
competition key and drawn-graph SID to each blind mask. `compatibility.parquet`
(160,714 B; same rows) adds strict and relaxed target embedding outcomes, search
trials and status. `queries.parquet` (4,482 B; 800 rows) includes one record per
query, parent selector and removal size, including queries with no mask.
`result.json` (2,982 B) provides group counts and resource use. Builder
`python -m scripts.denovo.partial_graph` reads the T-D plan, holdout and L2 SID
tables, and the registered drawn graph store. No structures or descriptors are
added to that store. Consumers are the D5 entry in ABLATIONS and the de novo
generation decision note.

### D6 same-path probability replay

`data/tmp/denovo_mass_20261119/` uses the existing 200-query T-D restart tape and
the corresponding D1 spelling rows. `paths.parquet` is the frozen 92,491-row union,
with exact uint8 token byte strings, EOS status, draw multiplicity, incremental
log probability and optional D1 spelling row. `nonfinite.parquet` records 200 query
denominators and `prepare.json` binds the T-D and replay stores by SHA-256. Builder
`scripts/denovo/mass_replay.py` also produces `teacher.parquet`, independent
teacher-forced log probabilities on those path IDs. `scripts/denovo/mass_partition.py`
reuses T-D lexical chemistry and the registered metric-key cache for
`path_keys.parquet` (49,642 valid-formula finished sampled paths). It resolves
candidate truth matches and possible same-query drawing aliases by actual key. Other
single-drawing skeleton classes use a query-local identity under the registered
metric-key skeleton invariant. The absolute key on those rows can be null.
The same script groups the stored probabilities into `path_labels.parquet`,
`drawings.parquet`, `keys.parquet` and `truth.parquet`. Stage JSON files record
coverage and resources. `sampled.json` retains the provisional incremental-only
partition and all four sampled truth hits. Consumers are the D6 experiment and
training decision.

### D7 canonical path parity

`data/tmp/denovo_parity_20261119/` binds the 18 same-canonical Astra archive-gap
cases to their corresponding D1 canonical paths. `paths.parquet` (36 rows, 8,105 B)
stores per-path scores at FP32 and BF16. `positions.parquet` (1,550 rows, 23,902 B)
stores token IDs and each of the four compared scores. Builder
`scripts/denovo/canonical_parity.py` uses the historical aligned checkout, A checkpoint,
wpack2 and the registered Astra/D1 scores. It writes `result.json` (1,626 B) with
resource counts. A scoped Polars reduction of the path table writes `bridge.json`
(1,156 B) with the direct CUDA comparison and conditional unshared-mass bound.
Consumers are D7 and the graph-mass decision.

### D8 and D9 F-readable steering

`data/tmp/td_20261119/readable.json` (3,707 B) opens D4's F-readable subset in
the completed T-D paired outcomes without rescoring. Builder `scripts/denovo/td_readable.py`;
consumer is the D8 entry in ABLATIONS.

`data/tmp/denovo_steer_20261119/preflight.parquet` contains one row for each of
the 564 clean-z misses (9.6 KiB). `preflight.json` records rank-stratified held-out
F prediction and scoped cost. The earlier all-pairs variant is in `all_pair_preflight.json`. The builder is `scripts/denovo/steering_preflight.py`.
`guide.parquet` (1.6 MiB) binds 564 spectrum/formula rows, the 200 T-D fresh
restart rows, and 323,328 sparse transitions, action tokens and soft scores.
`guide.json` gives capacity, vocabulary, SHA-256 and scoped cost. Builder
`scripts/denovo/steering_plan.py` uses the registered L2 and holdout F scores,
wpack2 and the T-D plan. Consumers are `scripts/denovo/steering_decode.py`,
the D9 ablation and `scripts/denovo/steering_eval.py`.

`reuse_formula.json` records zero mismatches in the 200 reused query formulas.
The transient D9 submit service was paused when the lead held further writer
work for the shared precision correction and native benchmark. The paired decoder
and its predictions remain available. Fresh F scoring depends on actual capped
shape counts.

### Fixed crossed bags and prefix branch support

`data/tmp/denovo_crossed_20261120/` binds 132 clean-z query rows to 259
own/donor physical scan pairs and 660 exact drawn graph SID/token rows.
`pairs.parquet` (8.7 KiB) and `drawings.parquet` (20 KiB) are bound by
`plan.json`. Builder `scripts/denovo/crossed_bags_plan.py` reuses T-C donors,
native spectrum rows, wpack2, corpus structures and the shared graph index.
`f_views.parquet` (29 KiB), `scores.parquet` (26 KiB) and `queries.parquet`
(7.4 KiB) hold raw F views, F/A candidate scores and query interactions.
`scripts/denovo/crossed_bags_score.py` streams cached F step-4737 members and
reads A on CPU. `scripts/denovo/crossed_bags_sensitivity.py` produces
`sensitivity.json` (3.8 KiB), with checkpoint receipts and score-margin
direction by T-C rival role. Consumers are the D10 ablation and value-head plan.

`data/tmp/denovo_value_20261120/` records signed guarded first128 R2 native
candidate branch support. `branches.parquet` holds 512 path divergences and
D10 formula eligibility; `preflight.json` binds the published physical side
and reports support. `prepared_only.json` is the preliminary c5-only witness and
`overlap.json` the exact D10 identity/formula/scan check. Builder is
`scripts/denovo/value_branches.py`. It reuses guarded candidate token offsets and
adds no molecular descriptors. Consumers are D11 and the prefix-value prototype.

### Native CUDA crossed read and training teacher requests

`data/tmp/denovo_crossed_cuda_20261120/` holds the D12 CUDA read of D10's
identical draws and native scans. `teacher.parquet` (660 rows) stores A's masked
and unmasked own/donor scores. `scores.parquet` adds archived F and
`queries.parquet` stores per-query contrasts. `result.json` binds inputs and
scope. Builder `scripts/denovo/crossed_bags_cuda.py`, job 21954. Consumers are
the q parity and continuation-generation decisions.

D13 adds `teacher_{pairs,draws,requests}.parquet` to
`data/tmp/denovo_value_20261120/` for 76 signed native training bags, 152 exact
matched scans and 1,520 unique (graph SID, corpus spectrum row) F observations.
`teacher_plan.json` binds both training embargoes and the branch/source SHA.
Builder `scripts/denovo/value_teacher_plan.py` reuses official physical stores.
`scripts/denovo/value_teacher_labels.py` binds the returned F scores and
derives crossed terminal targets. `scripts/denovo/value_rollouts.py` writes
A's `rollout_tokens.npy`, `rollout_logp.npy` and the binding and occupancy
tables once job 21964 succeeds. Consumers are the physics teacher export and
the prefix-state adapter.

### Native writer benchmark

`data/tmp/denovo_writer_bench_20261120/baseline.parquet` binds all 2,750 exact
.510 query ranks, true competition keys, formula clusters, source, W1 score,
weights and exposure flags to Astra's signed 524-query far C3 head metric.
`baseline.json` stores input SHAs, counts and CPU usage. Builder and optional
paired list scorer `scripts/denovo/writer_benchmark.py`; consumes
`challenge_native_sim/binding/joint_incumbents_2750`, the release order,
eval_lists/v1 truth and existing mix24 witnesses. Consumer is writer-arm
evaluation. It uses the existing Astra issuer and derives no new chemistry.

Astra's sealed CASMI 2022 catalogue-deleted tier is a separate prospective
writer read. Its private mask stays inside the trusted harness. Writer consumers
receive blinded bags and provenance-screened per-query views. Natural and
deleted formula, memory, proposal and guide caches have separate bindings.
The historical writer benchmark above retains its own rank and source ledger.
[Sealed binding receipt](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/catalogue_deleted/binding.json) ·
[Integration contract](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/catalogue_deleted/INTEGRATION.md)

### Native judge-guided edit search

`data/tmp/judge_search_20261120/` stores the 64-qid native .510 edit pilot.
`queries.parquet` (4 KiB) binds W1 formula and measured acquisition row IDs;
`release_order.parquet` (632 KiB) is the complete original order for these
queries. `anchors.parquet` (68 KiB) gives 1,024 exact issued drawings, with
509 tagged as initial parents. `wave1.parquet` (76 KiB) contains 892 novel
keys, exact drawings, edit depth and parent lineage. `judge_wave1.parquet`
(116 KiB) is the 1,916-row blinded physical scoring request.
`prepare.json` binds the outputs and resource use. `prepare_v0.json`
records the cold proposal cost before the final issued-SID binding.
`initial_graphs/<seed-set SHA256>/structures.arrow` (1.5 MiB) extends
the existing reach SeedGraphs layout for 441 missing physical seed strings.
`data/cache/rdkit-*/judge_edit_drawings/` (32 KiB initially) caches bounded
`cuts.couple` results keyed by the marked core and substituent strings
(the distinct attachment operation, separate from the reactive-site
couplings cache). Competition keys use the existing `metric_keys_nostereo`
store. Builder is `scripts/denovo/judge_search.py`; consumers are the
independent judge export and Astra's issuer.
[Search contract](history/judge-search-2026-11-20.md)

D13's completed A tapes in `data/tmp/denovo_value_20261120/` are
`rollout_tokens.npy` (6.1 MiB), `rollout_logp.npy` (156 KiB),
`rollout_bags.parquet` (76 training bags, 8 KiB) and
`rollout_occupancy.parquet` (304 checked prefixes, 12 KiB). The builder
and checkpoint are bound in `rollout.json`. The planned continuation
head was retired at the judge-search pivot.

### Full .510 roster miss ledger

`data/tmp/roster_misses_20261120/` covers the 151 exact competition keys
missing from the complete native .510 order. `misses.parquet` (~32 KiB)
binds weighted query, stage, formula and indexed catalogue-witness fields.
`raw_hits.parquet` and `pool_hits.parquet` (~6 KiB total) retain the
underlying masked retrieval and W1 pool matches. `by_source.tsv` groups
these by source, formula correctness and observed mass window. The
two C2 retrieval discrepancies have `alias_mass_check.parquet` (~5 KiB),
which binds all matching certified aliases to their source DB formula and
mass. The scope receipts include `receipt.json`, `initial_receipt.json`,
`alias_receipt.json`, and the projected mass parity read
`mass_reconstruction.json` (150 paired observations). One query without
an archived mass keeps only a separate estimate.

Builder `scripts/denovo/roster_misses.py` consumes the frozen denovo
baseline, eval_v2/candidates, eval_v2g/pool and eval_lists/v1, plus rerank's
`catalogue_c3.parquet` and its membership reader (rerank `c5e7174` in
`PYTHONPATH=src:.:../rerank`). The reader uses the shared isomer index,
skeleton certificates and metric-key cache. Consumers are the D15
ablation and the lead's macro allocation.

### Same-token precision replay

`data/tmp/denovo_precision_20261120/` holds D16 receipts. `cuda.json`
(~3 KiB) contains one 43-position archived T-D replay, with the named
prefix and suffix scores, historical D1/incremental references and GPU
job 22002 resource measurements. Builder
`scripts/denovo/precision_replay.py` reads the T-D plan/token tape, A
checkpoint and wpack2 without materialising additional structures.
`layers.json` (~60 KiB) contains four eager CPU traces (two paths × two
precisions) and paired output-rounding interventions, built by the
sibling `layers.py` from the same checkpoint and archived D1 spellings.
`operator.json` (~1 KiB) retains the negative first small-model result.
Consumers are the D16 ablation and the independent q precision work.

D17 adds `positions.tsv` (~12 KiB) and `positions.json` (~1 KiB) to
`data/tmp/denovo_precision_20261120/` for the 43 scored positions of the
single q172005 path under BF16 and FP32. They contain chosen and maximum
logit differences, normalization terms and chosen-token log probabilities.
Builder `scripts/denovo/path_positions.py` checks the raw tape against
the D1 spelling and uses the same registered A checkpoint, wpack2 and T-D
evidence rows. Consumer is the decoder parity reference and D17.

D15's `protocol_summary.tsv`, `protocol_by_source.tsv` and
`protocol_receipt.json` (about 2 KiB combined) are the evaluation-safe
regrouping produced by `roster_misses.py --protocol`. These summaries
classify every C3 miss as absent by construction and restrict catalogue
retrieval and cut categories to C1/C2. The original `by_source.tsv`
and indexed-witness fields are a current-membership audit and must stay
out of the candidate and guide pipelines. The receipt also counts the
predeclared C3 nearest-library < .7 writer slice.

### Frozen independent writer yardstick

`data/tmp/writer_yardstick_20261120/` holds the reusable 512-draw
benchmark produced by `scripts/denovo/writer_yardstick.py`.
`panel.parquet` (68 KiB) retains the 2,750 signed evaluation labels and
weights. `bags.parquet` (36 KiB) binds the native physical acquisition
IDs and archived W1 formula. `stock.parquet` (22 MiB) stores 1,314,419
fixed W1 identities and F0 scores, with exact C3 target keys removed.
The archive baseline `release512.parquet` (116 KiB) stores one row per
query with reach and independent ranking results. Its source/similarity
breakdown and receipts appear in `release512.tsv` and `release512.json`.
`calibration.json` (8 KiB) binds the A1 and W0 probe replays and transport
scenarios. All inputs are existing stores. The labelled panel and
background are evaluator-only. Future arm results are keyed by the
arm binding hash and use the same immutable background and judge.
[Protocol and arm contract](history/writer-yardstick-2026-11-20.md)
