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
| skeleton, certificate digest (`casmi.structure.skeleton.skeleton_of`; definition tag `SKELETON = "certificate-v1"`, recorded by every store of skeletons and checked by every reader: `IsomerStore` (store meta and masks manifest), `Pack`, reach rows' inputs via `kgroups.Reach.check`, `DigestStore`; a mismatch raises) | heavy atoms and bonds, exact; RDKit's ElementGraph hash where a certificate is refused | DB rows: `data/e2s/isomers/skel.npy` (installed 2026-11-12 from the DigestStore; equal to it on all 90.8M rows) **V**, the pack's link to it. Every structure by sid: `casmi.structure.digests.DigestStore`, `graph_drawn_a9_b3_387346d8e26b/digests_910c9be1810a/` (built as `digests_35161c1b5981`, renamed when the code digest changed in the unparsable branch only, which no row took) **V**; a tautomeric duplicate's is its representative's (375,584 checked: 0 disagree) **V**. Structures of no DB row: `digests.skeletons(smiles)` (ids by `sids`, appending what the stores lack); the 910,192 listed evaluation structures outside the store have sids since 2026-11-12 (job 19897; graph_drawn and DigestStore 91,731,933 rows) **V** | parse with RDKit per SMILES and compare with these: a per-SMILES skeleton is `skeleton_digest`, equal by test but not checked against the tag |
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
| `structure.digests` | `skeletons(smiles)`: the skeleton of any structure by its sid, checked against the tag. `batch_digests`/`graph_digests`: skeleton and drawn-identity digests of CSR drawn graphs in numba; flags rows for RDKit (refused, unfoldable H; the caller adds radicals, isotopes, other bond types). `rdkit_digests(smiles, refused)`: the RDKit fallback, never re-running a certificate search known refused (refused rows cost 78 ms with it, ~0.4 without). `DigestStore` / `build` (`python -m casmi.structure.digests build`): per sid skeleton, identity, route; append-only (`meta.json` the commit record and the skeleton tag; `extend` refuses a store of another tag). `sids(smiles)`: structure ids, appending what graph_drawn and the store lack (`DigestStore.extend`) |
| `structure.skeleton` | `skeleton_of`, `skeleton_digest` (moved from `generate.products`, which re-exports them) and `elementgraph_hash` (the old `isomers._skeleton`: RDKit's hash, the certificate's fallback for a refused graph); `SKELETON` (the definition tag) and `check_skeleton` |
| `structure.graph` | `drawn_graph` (molgraph's 9 + 3 features, H and charge exact, RDKit bond order) and `graph_cache`: `graph_drawn_a9_b3_<digest>`, a CSRCache whose rows 0..90,821,722 are the isomer-store rows in order (`build`; `database.json` records the store build); other structures append after. Built 2026-11-12: 36 GB, 2.375G atoms, 2.551G bonds, 26,715,861 rows copied from molgraph, 0 without a graph, 100k sampled rows equal to `drawn_graph` (0 wrong), 27 min wall on 8 workers **V** |
| `structure.features` | the same features derived in numba from (element, H, charge, bonds); a cross-check, 99.72 % row parity |
| `molstore.record_from_graph` | a shared-store record from a drawn graph without RDKit; equal to `process_smiles` (test pinned to digest `b370d7adc364`) |

Measurements behind it (2026-11-12, `data/tmp/datacore_20261112/`): table fingerprint stores are 48 % covered by
the keyed fp cache (corpus 98.5 %, decoys 86.9 %, hard 59.2 %, mined 47.1 %, foreign 40.8 %, generated 28.6 %); DB
rows: 29.4 % in molgraph, 21.2 % in the fp cache; no DB row has an atom with H > 4, 1,922 have |charge| > 2 (molgraph
clips them), 4 have explicit H atoms, 1.67 % have > 64 atoms, 56,064 are radical.

## `data/cache/rdkit-2026.03.3/` (`casmi.cache`: append-only, keyed by SMILES, shared by every run)

CSR caches hold `index/*.parquet` (smiles, row) plus `<column>.bin` and offsets. `CSRCache.rows` finds SMILES with `found`, a streaming semi join reading the index in morsels against a hash table of the wanted SMILES only (since 2026-11-12: 1.2 s and +5.1 GB for 1.86M SMILES against graph_drawn's 91.7M rows; the in-memory joins it replaces loaded the whole index, 3.5 s and +14.6 GB, job 19901) **V**. Value caches are parquet parts of
(key, values).

| path | size | rows, key | contents | builder | consumers | status |
|---|---|---|---|---|---|---|
| `molstore_k3_f8192_b370d7adc364` | 438G (excl 365G) | 14.47M SMILES **V** | Graph: `atom_feat` (A,9) i8, `bonds` (B,2) i16, `bond_feat` (B,3) i8. Fragments: `frag_lo/hi` u64 atom masks, `frag_cuts` i8, `frag_cut_bonds` (F,3) i16, `frag_formula` i32 → per-molecule `formulas` (U,16) i16, `formula_mass` f64. `status` i8 (0 ok 14.15M, 1 truncated 324k, 2 unusable 864). Drawn. 771 fragments and 279 per-molecule formulas per molecule **V** | `molstore.mol_cache().rows()` (CSRCache, `process_smiles`: RDKit parse and features, numba enumeration; ~1-5 ms per row) **V** | forward/score `candidate_store`, v4_data, v4_budget, rag_eval; e2s/kgroups (extends it through `kgroups.records`, ≤ 8 workers; no private store since 2026-11-12); studies/chimera_fault; scripts/fcp/prepare **I** | current. Bytes: formulas 129G, frag_hi 89G (sampled 3.3 % nonzero: 1.3 % of molecules have > 64 atoms) **V**, frag_lo 89G, cut_bonds 67G, frag_formula 45G, formula_mass 32G |
| `molstore_k3_f8192_901c868be249` | symlink | | → b370 | perf-integrate worktree digest | | stale alias |
| `molgraph_a9_b3_max128` | 20G | 47.34M SMILES **V** | Byte record per structure: n, m, atom_feat (n×9 u8), bonds (m×2 u8), bond_feat (m×3 u8). Empty when unparsable, > 128 atoms or bad element. Drawn **V** | `molgraph.graph_cache()` (`encode`) **V** | inverse train (`MoleculeData`), ranking, score; studies csls, sigreg; scripts/inverse_architecture **I** | current. The same featurisation as molstore `atom_feat`/`bond_feat` |
| `molgraph_a9_b3_max128` (append, 2026-11-12) | +166M (~465 B a record) | +356,085 SMILES; 47,699,868 rows after it (`off.bin`) **V** | the same records, for the reach_20261111 universe structures (canonical form) the store lacked | `graph_cache().rows(smiles, workers=4)` in decode `kcount.py prep` (job 19850, 0.07 CPU-h) **V** | decode reach count (`data/tmp/decode_20261112`: skeleton and frame keys per universe row) **I** | current; rows are part of the store above, not a separate store |
| `graph_drawn_a9_b3_387346d8e26b` (append, 2026-11-18) | store 38G after it | +3,743,163 rows between reads at 21:2x and after the job (other appenders not excluded); 96,344,942 rows after it **V** | the canonical spellings of `data/aligned/cands_holdout` (the drawings the writer reads) | `graph_cache().rows(smiles, workers=8)` in `python -m casmi.one.fread prepare` (job 21354: 615 CPU-s, 102 s wall, anon peak 6.9 GB) **V** | `casmi.one.fread` read workers (records built from the graphs, not stored) **I** | current; rows are part of the store, not a separate store |
| `runs/one/forward/f0/holdout_bucket/` | 652M **V** | rows.parquet: cands_holdout table rows less 2 dropped queries (t, qid, ik14, is_true, graph row, supported, spec_id list); instances.npz: (graph row, spec_id) pairs sorted; spectra/: PackedSpectra of the 3,436 query spectra | F (f0 step 4737, EMA) per instance in ll_<shard>.npz; scores/f_ll.parquet (qid, ik14, score: sum of log p(spectrum | structure) over the query's spectra, null unscored); scores/f.json (step, label, dropped queries, unscored counts, prepare and read reports) | `python -m casmi.one.fread prepare / read / finish` | K1 (agents/objective, DESIGN.md section 6) **I** | current; labelled not clean (5 warm-up draws of 4 hold-out-adjacent molecules) |
| `runs/one/forward/f0/step4737/last.pt` | 627M **V** | f0's checkpoint at step 4737 (model, EMA, optimiser, recipe) | a frozen copy of f0's last.pt before the released chain (21293) moves it | `cp` 2026-11-18 23:48 | K1's F read and its fill (`fread read --run runs/one/forward/f0/step4737`) **I** | current; keep while K1's F row is cited |
| `runs/one/forward/f0/holdout_fill/` | small | the 199 rows of the 172 candidates the store first left unspelled (132 still unspelled after novel-trunk's `score respell`, drawn by `fread.respell`; 40 spelled by the store) | as holdout_bucket, restricted (`prepare --only`); `fread fill` writes its scores into holdout_bucket's f_ll.parquet and records it in f.json `fills` | `python -m casmi.one.fread prepare --only / read / finish / fill` | K1 **I** | current |
| `table_arrays_<ELEMENTS>_molgraph_a9_b3_max128.<gen>` | 1.6G | one subdirectory per training table version | per table row: metric-key hash, formula, graph row, atoms | `inverse.train.table_arrays` (`cache.file_arrays`) **V** | inverse/train only | current |
| `fp_morgan3-4096_ap2048_tt1024` | 32G | 38.00M SMILES **V** | CSR `idx` u16, `val` u8, `off` | `inverse.data.fp_cache()` **V** | inverse score, ranking; studies csls, p3; scripts/inverse_architecture **I** | current (inverse/W1) |
| `morgan2-2048` | 3.9G | 35.20M SMILES **V** | CSR on-bit indices u16 | `chem.morgan_cache()` **V** | analogs, transductive, studies/loss_budget, scripts v13, dreams **I** | current. Duplicates `isomers/fp.npy` for DB rows |
| `e2s_graphs_drawn_max96` | 4.9G | 28.99M SMILES **V** | `status` u8; `atom` (A,3) i8 = element, H, charge; `bond` (B,3) u8 = i<j, type. Drawn, stereo removed | `e2s.graphs.graph_cache()` (the only reading since 2026-11-12, `graphs.READING`); CLI `python -m casmi.e2s.graphs` **V** | `Graphs()` in e2s/data, score, regions, wrongs; coupling `mol_tensors` **V** | current. A projection of molgraph (H capped at 4 and charge clipped to ±2 there) |
| `e2s_graphs_taut_max96` | 3.7G | 20.88M SMILES committed (offsets hold 20.98M: an interrupted append, truncated by the next one) **V** | as drawn, but the canonical tautomer | none since 2026-11-12: the canonical path was removed from `casmi.e2s` **V** | none **V** | **removed 2026-11-12** (lead; listed in `data/tmp/archive/deleted_2026-11-12.txt`) |
| `metric_keys_nostereo` | 351M | 19.35M SMILES **V** | (smiles, key) | `eval.candidates.metric_keys` (`cached_values`) **V** | most-shared cache: data/{decoys,foreign,hard,generated}, eval candidates and pool, inverse/exclusions, forward v4_data and reference, generate pipeline, editprior, reach, e2s regions and isomers, scripts **I** | current |
| `metric_keys_nostereo`, molstore (append, 2026-11-17) | not measured | keys of c2's top 100 written structures a query (2,750 evaluation queries) and molstore records of ~126k written structures (`candidate_store`: 277,232 good, 11,468 and 2 in the other statuses over the union) **V** | the same records, for written structures the stores lacked | `data/tmp/aligned_20261116/agents/open-set/prep.py` (1.0 CPU-h, 8 workers) **V** | the open-set union's forward scores | current; rows are part of the stores above |
| `identities` | 1.4G | 71.04M SMILES **V** | (smiles, ik14, formula, mono) | `generate.pipeline.IDENTITY_CACHE` **V** | generate guided, couple; studies partspec_admit; denovo/bench **I** | current |
| `edit_products_659dae6b4fb3` (+ alias `_4580…`) | 56M | 922k (edit, seed) tasks **V** | products list | `generate.pipeline.EDIT_CACHE` | guided, denovo/bench **I** | current. The alias is a perf-worktree hash |
| `couplings_2ad0af43291b` | 73M | 4.53M tasks **V** | coupled SMILES | `generate.couple` | couple, studies/parts_coupling **I** | current |
| `hydrolysis_11c0c43a7547`, `role_sites_11c0c43a7547` | 21M | 645k, 340k **V** | cuts, sites | `generate.couple` | | **stale** code hash (current `_CODE` is `2ad0…`) **I** |
| `part_identities` | 5M | 334k **V** | (smiles, formula, mono) | `generate.couple` | couple | a subset of what `identities` holds |
| `isomers_8f475a3f6d78` / `isomers_43f778b8f254` | 4M / 92M | 1k / 47k seeds **V** | products, ops, spans | `generate.repair.ISOMER_CACHE` | repair, studies/repair_gate | 8f47 current; **43f7 stale** **I** |

## `data/e2s/` (E2S stores; `casmi.e2s` package)

| path | size | rows, key | contents | builder | consumers | status |
|---|---|---|---|---|---|---|
| `isomers` | 32G (excl 24.8G) | 90,821,723 DB rows of 91.05M (dropped: 212k > 96 atoms, 15k unparsable), 2,925,791 formula groups by mass **V** | `fp` (N,32) u64 Morgan r2/2048 (22G); `skel` u64 certificate skeleton (`structure.skeleton`, tag `certificate-v1` in `meta.json`; `describe` 2 since 2026-11-12, `skeleton_installed` records the swap; the ElementGraph array it replaced was deleted 2026-11-12); `ident` u32; `ik14` S14; `key_rows`/`key` (3.05M metric keys); `flags`, `atoms`, `np_likeness`; `smiles_heap`/`off` (DB SMILES as drawn); `db_row`/`db_to_row`; strata; `anchors/` (corpus by mol id); `masks/splits/` (certificate masks since 2026-11-12: blocked 1,632,314, skels 1,590,445; the manifest carries the tag; the ElementGraph masks were deleted 2026-11-12) **V** | `python -m casmi.e2s.isomers map\|index\|keys\|write\|anchors\|masks\|stats` (scripts/e2s/isomers_submit.sh). `map` runs `describe` per DB row (parse, formula, Morgan, skeleton) **V** | `IsomerStore` in pack, slices, kgroups, wrongs, generate/reach (9 sites), scripts/e2s **I** | current; `build a8aca4…`. **Fix at next store rebuild:** `ident`/`key_rows` are of the ElementGraph identity classes; under certificate-v1 4 pairs of rows are one metric key each but 2 identities (8 rows, groups C18H12N4O and C18H12N4O2; keys OEEMCZMNAPGGNY, TXCYMKNFGGWHCK, XKMWVBVOQZNCOM, YNCKYSCTGVAOHI; rows 32661968/32662086, 32662088/32662240, 37652557/37652610, 37652676/37653091; one side of each draws an imine `[H]`, which ElementGraph kept). No split, no other merge (job 19925, `data/tmp/datacore_20261112/ident_diff.json`). Deferred (lead, 2026-11-12): fixing it reorders 2 groups, so the build id and every store-row index (pack, masks, anchors, DigestStore, reach, kgroups, slices) would follow; an in-place patch breaks `group_rep`'s representatives-first range |
| `kgroups` | 38G (packed 36G, spectra 1.6G; built 2026-11-12, job 19920, on reach v6 and certificate-v1 masks) | 1,322,367 packed records; 262,318 members, 20,000 list groups, 1,202,578 candidates: every member truth and list candidate, one record per distinct SMILES; `spectra/` the members' spectra | `members.parquet`, `cands.parquet`, `packed/` (`kpack.PackedStore`: molstore records re-laid for the ragged loader, formulas sorted by mass, plus pair codes), `spectra/` (`kpack.PackedSpectra`), `build.json`; `smiles.parquet` (18.7M; row i64, smiles: every packed record's SMILES in record order, 1,322,367 rows, all distinct) and `smiles.json` (its report), recovered 2026-11-19 **V** | `python -m casmi.e2s.kgroups --out data/e2s/kgroups` (mlq; CPU-h written in predictions before queueing, ≤ 8 workers). Records come from `molstore_k3_*` (`mol_cache`, extended through `kgroups.records`); `kpack.pack_store` re-lays them. `smiles.parquet`: `build` writes it since 2026-11-19; for this build `python -m casmi.e2s.kgroups --out data/e2s/kgroups --recover-smiles` (`recover_smiles`: each packed record's mol_cache rows by equal graph arrays (`kpack.source_rows`, the 15,255,345 rows committed when packed/ was written), 1,315,806 records one row, 6,561 two or three spellings (aromatic/Kekulé, with/without stereo), decided by provenance: member truths as `build` spells them, database candidates by a stored row of their formula and key, drawings stereo-free RDKit writing (447,419 one-spelling drawings: 0 with stereo); 0 left ambiguous, 0 missing; sample of 5,000: 1,012 member and 100 truth-drawing metric keys equal the corpus key, 5 drawn candidates equal their listed key, 2,356 database candidates are a stored row of their key; 110 CPU-s, 5.4 min wall on a loaded machine, anon peak 3.1 GiB, of which ~2.7 GiB is `metric_keys`' join over the 20.5M-row key cache) **V** | the fragment-kinetics trainer (`casmi.e2s.kpack` `RaggedCollator`); `smiles.parquet`: the c2-rank head tables (`c2tables/v1/kgroups5k`, the c2 writer's reads of kgroups lists) | current; rebuild when reach, the masks or the splits change (`Reach.check` binds them). `packed/` is a layout of molstore rows for this build's row order, not a second featurisation |
| `kgroups/edges.npz` | planned (trainer step 2; not built until the lead approves `ktrain prepare`) | one entry per (store row, spectrum) instance the trainer can read, keyed `row << 32 \| spectrum` | `keys` (sorted u64), `edges` (per-instance match-edge totals, the packer's `edges` cost), `widest` / `hits` (the widest match window) | `python -m casmi.e2s.ktrain prepare` (`count_universe`, GPU, `gpumatch.count_edges`) | `ktrain.CostTables` (packing plans of both arms) | per-structure-and-spectrum value, computed once; rebuild with kgroups |
| `ksel` | planned (trainer step 2; not built until the lead approves) | S1: ksel's queries (e180 and other) with their lists; S2: 1,000 held-out kgroups list groups (`ksel.draw_held`, seed 0) and their members; memo: 1,000 R training members | `queries.parquet` (qid, mol_id, e180, formula, own spectra, donors: up to 6 of {mol_id, ik14, spectra}, none of the truth's structure, window_n), `lists.parquet` (qid, row, kind truth/slice/generated/window, is_true, ik14), `s2.parquet`, `memo.parquet` (mol_id, group, spectra), `packed/` + `spectra/` (kpack, S1's rows only), `edges.npz` (as kgroups'), `build.json` | `python -m casmi.e2s.ksel` (CPU) | `casmi.e2s.ktrain` (`Reader`; `held_groups`: S2 trains in no arm, and its structures, by key or store row, are dropped from every training list), `casmi.e2s.kread` | read set of the step-2 trainer; rebuild with kgroups |
| `pack` | 15G (excl 0: reflinked into e2s_serve rehearsals) | the store's rows; graphs for the 90,446,124 representatives **V** | links to the isomer store's per-row arrays (`ident` linked 2026-11-12: a row's representative, for serving's identity matching), `identity` (u64, each row's drawn identity digest, copied from the DigestStore; `meta.json` `identity.code` is the digests' code, which `Pack` checks; equal to `products.digests` on 4,000 sampled rows) **V**, plus `g_atom` (A,3) i8, `g_bond` (B,3) u8 and `g_status`, in drawn form (`graph_digest 6c7ae5…`); `meta.json` carries the skeleton tag, which `Pack` checks **V** | `python -m casmi.e2s.pack graphs\|assemble` (0.26 ms per row, ~7 CPU-h) **V** | `generate.reach` serving (`ServedRows`: `skel`, `ident`, `identity` (the drawn digest, `DigestStore.identity`'s), `smiles` for a tautomer the store lacks); its slice-scorer stack was retired (`data/tmp/archive/e2s-slice-scorer-2026-11-12.tgz`); `tests/test_e2s_pack` **I** | current; kept for a serving cascade |
| `membership/corpus` | 6.3G (arrays; build scratch `chunks/` removed 2026-11-12) | 274,194 corpus molecules, 2.18M spectra **V** | per-molecule atoms and fragments on the **tautomer** graph (`tautomer: true`); per-spectrum peak and fragment matches, alternatives **V** | `python -m casmi.e2s.membership build`: 318 s × 12 workers ≈ 1.1 CPU-h **V** | its own module only (`coverage`, `discriminate`) **I** | tautomer form, against the drawn decision; **refused** by `MembershipStore` since 2026-11-12 (tautomer form, no recorded reading): rebuild as drawn if needed |
| `seeds` | 1.9G | 2,187,858 library spectra **V** | ms-entropy flash index (positive/negative) | `python -m casmi.e2s.seeds build` **I** | the serving cascade's generation stage (reach seeds; `seeds.analog_seeds`); e2s/serve and kaggle/e2s/build retired 2026-11-12 **I** | current |
| `top_analogs` | 6M | 3 parts **V** | owner analog lists | no builder in the repo (`/var/tmp/e2s_top_scratch`) **I** | none in the repo | retired staged-judge pipeline (lead.md) **I** |

## `data/aligned/` (the aligned writer; `casmi.aligned` package, worktree `.worktrees/aligned`)

| Store | Size | Rows | Content | Builder | Consumers | Status |
|---|---|---|---|---|---|---|
| `wpack` | 7.3G | 1,873,102 spectra (1,863,357 training, 2,986 S1-query, 6,759 evaluation-query), 78,962,222 peaks, 266,527 molecules, 4,368,287 spellings, 8,378,423 prior rows **V** | per spectrum: its 64 heaviest peaks with weight and the 4 nearest ion subformulas under the molecule's formula (`casmi.aligned.annotate`: counts, error, ion kind, fits), adduct, CE, precursor; per adduct id its ion deltas (`adduct_deltas`); per molecule: formula counts, its stereo-free spellings as token ids (`denovo` vocabulary; the canonical one first where `canonical`, 266,200 molecules, then 16 random), `train`, `e180`; prior rows: `data/denovo/corpus` usable rows as token ids (held-out metric keys checked by skeleton then key: 0 beyond `excluded`); `queries.parquet` (S1 and evaluation queries as pack rows); `build.json` | `python -m casmi.aligned.pack build` (job 20873: 0.17 CPU-h, 8 workers, 144 s, anon peak 5.6 GiB) **V** | `casmi.aligned.wdata` (training and read batches), `reach`, `novelty` | current; rebuild when the corpus, the splits or `data/denovo/corpus` change |
| `novelty.parquet` | 0.1M | 3,632 queries (882 S1, 2,750 evaluation) **V** | per query truth: largest Morgan r2 Tanimoto to a usable prior row (`prior_nn`) and to a training molecule (`train_nn`) | `python -m casmi.aligned.novelty` (0.28 CPU-h, 134 s, 8 threads) **V** | reach by novelty band | current; rebuild with `wpack` |
| `runs/aligned/c2/reach` (a run's read, not under `data/aligned/`) | 14M | 2,750 evaluation queries **V** | c2's free decode under the truth's formula, 512 draws: `rows.parquet` (per query the distinct written SMILES and scores, best first, and the truth's rank), `report.json`, `cells.parquet`, `by_novelty.parquet` | `python -m casmi.aligned.reach --run runs/aligned/c2 --set eval` (job 21066, 584 s wall, 539 s decode) **V** | the open-set union (`data/tmp/aligned_20261116/agents/open-set/prep.py`); the reach-gate check | current |
| `cands_w1` | 143M | 768,605 distinct structures of `data/e2s/omni/w1/table.parquet` (766,419 spelled), 2,282,459 spellings **V** | per structure (`cands.parquet`: ik14, spellings, canonical): the canonical spelling and 2 random ones as token ids (`sp_tok`, `sp_off`, `c_sp`), `vocab.json` | `python -m casmi.aligned.score cands` (0.095 CPU-h, 50 s, 8 workers) **V** | `casmi.aligned.score run` (the writer's likelihood of W1's shortlist rows) | current; rebuild when the W1 table changes |
| `cands_s1` | 9.7M | the 53,738 same-formula rows (truth + `slice`) of the 882 S1 lists (`data/e2s/ksel/lists.parquet`): 53,065 distinct structures (53,028 spelled), 157,956 spellings **V** | as `cands_w1`, plus `table.parquet` (qid, ik14, is_true; grouped by query) | `python -m casmi.aligned.score cands --lists s1` (0.02 CPU-h, 24 s, 8 workers; main peaks at 9.7 GiB in the `data/db/structures.parquet` join) **V** | `casmi.aligned.wtrain` (the ranking read at every development read: `read/s1_slice_*` in TensorBoard), `casmi.aligned.score dev` | current; rebuild when the ksel lists change |
| `cands_w1_all` | 126M | 1,251,711 distinct structures of W1's whole evaluation shortlist (`data/eval_v2g/shortlist_v3_frag_nosid_f.parquet`: 1,371,319 rows, 2,749 queries, every formula stage 1 kept), 1,247,129 spelled **V** | as `cands_w1` with the canonical spelling alone, plus `c_formula.npy` (each structure's element counts: the hypothesis its row is read under) | `python -m casmi.aligned.score cands --lists w1_all` (0.08 CPU-h, 55 s, 8 workers; main peaks at 1.5 GiB) **V** | `casmi.aligned.score system` (the judge as W1's stage 2: `w1_system/` in TensorBoard) | current; rebuild when W1's shortlist changes |
| `cands_bucket` | 148M | 2,057,773 distinct structures (2,056,527 spelled) of 2,206,938 list rows of 700 evaluation queries (`casmi.aligned.score.BUCKET_DRAW`, seed 0: all 250 np, 300 pub C2, 150 e180 C2): every identity `data/e2s/isomers` holds of the truth's formula (its representatives: 2,025,662 rows), the truth where the store lacks it (4 queries; 3 rows beyond the shortlist), and W1's truth-formula shortlist rows that are none of those (181,273: 179k generated structures, 2.3k tautomeric duplicates) **V** | as `cands_w1_all` without `c_formula.npy`, plus `table.parquet` (qid, ik14, is_true, row: isomer-store row or -1, member: COCONUT or LOTUS flag, bucket, w1; grouped by query) | `python -m casmi.aligned.score cands --lists bucket` (0.14 CPU-h, 132 s, 8 workers; scope peak 7.3 GiB) **V** | `casmi.aligned.score run --lists bucket` (RUN/bucket/scores/writer_canon.parquet, 29M a run: c2, c4); `data/tmp/aligned_20261116/agents/whole-bucket/report.py` | current; one drawing per identity (the representative's), which is not always the one the writer reads best (ABLATIONS.md 2026-11-17) |
| `c2tables/v1/eval` (2026-11-20) | ~0.4G | 1,382,499 (query, drawing) pairs of `data/eval_lists/v1`: every key-rep row (`is_key_rep`, `q_smiles` present) of the query's truth formula (1,358,707) or W1's first formula, 2,732 queries; 1,311,635 distinct drawings, all spelled **V** | `cands/` (a `Candidates` store keyed by drawing id, the `q_smiles` spelling), `folds.parquet` (qid, formula, fold: hash(0) of the truth formula % 5, `head.py folds`; bind to the file), `pairs.parquet` (table order: qid = bag, drawing_id, metric_key, is_true, source, formula, q_cond, q_prior, w1/weight2 scores, issued_smiles, generated, listed, admitted50, truth_formula), `tok.npy` ((targets, 2) fp16: c2 step-3000 per-token NLL with the query's q_spectra, with the formula alone; NaN unread) + `tok_off.npy`, `tanimoto.parquet` (Morgan r2/2048 of issued_smiles to the truth, row-aligned), `spell.json`/`read.json` (cost, parity with q_cond/q_prior) | `scripts/c2rank/tables.py spell-eval` (40 CPU-s, 2.0 GB anon) **V**, `read eval` (GPU, mlq), `tanimoto eval` (52 CPU-s) **V** | `scripts/c2rank/head.py` (the c2 head read), `data/tmp/c2rank_20261119/selfpref/` | current (c2-rank) |
| `c2tables/v1/kgroups5k` (2026-11-20) | ~0.4G | the 5,000 kgroups list groups of lowest `hash(1)`: 300,700 candidates (one record per metric key a group, truth records first; 72 unspelled dropped) x 27,683 bags (a list member's known-adduct spectra of one library, first 9; 32 bags sharing a mirror copy group with another member of their group dropped) = 1,658,727 pairs, 27,675 true **V** | as `eval`: `cands/` (keyed by kgroups record), `bags.parquet` (bag, mol_id, group, lib, spectra), `pairs.parquet` (bag, group, mol_id, lib, c, row, kind, drawn, formula, metric_key, is_true), `tok.npy` + `tok_off.npy` | `scripts/c2rank/tables.py spell-kg` (663 CPU-s, 3.3 GB anon) **V**, `read kgroups5k` (GPU) | `scripts/c2rank/head.py` (row and column terms; lists of an S2 (`ksel` held-out) formula never train: 21,995 row and 18,992 column lists remain) | current (c2-rank). Members are c2 training molecules: their cond reads are on fitted spectra |
| `c2tables/v1/s2scan` (2026-11-20) | <10M | physics2's S2 base requests (`data/tmp/physics_20261119/base_requests/requests.parquet`): 22,071 (kgroups row, spectrum_row) pairs, 4,206 structures (all spelled), 7,923 one-spectrum bags **V** | as `kgroups5k`: `cands/` (keyed by kgroups record), `bags.parquet` (bag, spectra: one row), `pairs.parquet` (bag, c, row, spectrum_row, formula, instance), `folds.parquet` (row, spectrum_row, formula, fold), `tok.npy` + `tok_off.npy` | `scripts/c2rank/tables.py spell-scan` (6.6 CPU-s, 0.84 GB anon) **V**, `read s2scan` (GPU), `head.py folds` | `scripts/c2rank/head.py` (scored out of fold, never trained; `export` writes the arms for physics' `compare_base.py`) | current (c2-rank). Every request spectrum is a c2 training spectrum: c2's read there is in-sample for the writer |
| `wpack` formula index (`f_*.npy`, `prior_f.npy`, `m_f.npy`, `prior_key.npy`, `m_key.npy`, `index.json`, inside `data/aligned/wpack`) | 0.2G | the pack's 8,378,423 prior rows grouped by their 493,353 distinct formulas (ascending mass), each molecule's formula in that order (264,202 of 266,527 have one), and u64 ids of the prior rows' InChIKey14 and the molecules' metric keys **V** | `casmi.aligned.pack.FormulaIndex` | `python -m casmi.aligned.pack index` (31 s, 0.01 CPU-h, peak RSS 1.9 GiB) **V** | `casmi.aligned.wdata.Lists` (a truth's rivals: same-formula rows, rows of formulas within 5 ppm) | current; rebuild with the pack |
| `synth` | 8.2G | per pack prior row (8,378,423) x 2 drawn conditions: the 64 most probable fwd-v2 ions. 2,358,885 rows simulated so far (a uniform sample: rows run in random order), 6,019,332 pending **V** | `ion_mz` f32 (n,2,64), `ion_logp` f16, the present conditions alone as `c_ion_mz`, `c_ion_logp`, `c_at` (1.9 GB: what the loader reads, pre-read into the page cache), `cond_adduct`/`cond_ce`/`cond_pmz` (the exact ion m/z; the loader adds a measured template's precursor error), `adduct_line` (adducts,2: each adduct's ion m/z as a line in the neutral mass, written 2026-11-17 from `SpectrumStore().adducts` and checked against `cond_pmz`), `ok`, `present` (n,2), `state` (resume record), `build.json` | `python -m casmi.aligned.synth build --minutes 11` through mlq, resumable slices (closing alone: `--minutes 0`, CPU, 56 s); fidelity `synth real` | `casmi.aligned.wdata.SynthStore` (the writer's synthesised rows, `wtrain --recipe '{"synth": ...}'`) | partial; more slices only if the synth arm earns them |
| `wpack2` | 7.4G | as `wpack` (1,873,102 spectra, 266,527 molecules), prior 8,380,876 rows: the corpus's 8,378,423 usable rows, then 2,453 catalogued query truths (`prior_added.parquet`: 536 e180 C2, 40 + 113 np C1/C2, 136 + 774 pub C1/C2, 292 + 562 S1 e180/other; 1,546 flagged natural products), 383,442 natural products in all **V** | `wpack` with the query truths the competition's database holds as formula-only prior rows (their canonical spelling; no measured spectrum of theirs trains; C3 truths stay out), and its formula index | `python -m casmi.aligned.pack build` then `index` (2026-11-17: 153 s, 0.17 CPU-h, 8 workers, anon peak 5.9 GiB; index 23 s) **V** | `casmi.aligned.wtrain`, `score`, `synth` (the default pack) | current; the evaluation aligned with the competition. `wpack` remains for runs through b1 and is removable once nothing reads it |
| `synth2` | 13G | per `wpack2` prior row (8,380,876) x 2 drawn conditions: the 64 most probable fwd-v2 ions; 8,380,605 simulated (48,329 from fragments of at most 2 cuts), 271 without a usable graph, 0 pending **V** | as `synth`, whole; `cond_energies` f32 (n,2,6) every collision energy of each condition (26% stepped; `cond_ce` is its first column; 402 MB, memory-mapped, read under `WriterConfig.energies` > 1) | `python -m casmi.aligned.synth build --minutes 11` through mlq (jobs 21035, 21036, 21045: 2.86M + 2.35M + 3.17M rows, 1,963 s wall, 526 GPU-s) **V**; `cond_energies` added 2026-11-18 by `synth conditions` (the seed's draw again, CPU, < 1 min; asserted equal to the stored `cond_adduct`, `cond_ce`, `cond_pmz`) | `casmi.aligned.wdata.SynthStore` (`wtrain --recipe '{"synth": "data/aligned/synth2"}'`) | current |
| `w1pool.parquet` | 0.1M | 2,750 evaluation queries (1 without a pool) **V** | per query of W1's served pool (`data/eval_v2g/pool.parquet` row sources, `ranked_v3frag_g_s2` order): rows, made rows (generated or guided), truth's rank in the pool and among made rows, truth present as a row that was not made | `python -m casmi.aligned.reads pool` (8 s) **V** | `casmi.aligned.reads reach` (the generator control and the truths outside W1's pool) | current |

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
| `tmp/aligned_20261116/agents/collection-prior/taxa.parquet` (scratch-derived) | 21M | 479,944, one per ik14 (any structure with a LOTUS or COCONUT organism or a COCONUT collection) | ik14; `species`, `genus`, `family`, `coll` (sorted unique string lists). LOTUS taxonomy (species falls back to `organism_name`) plus COCONUT `organisms`, whose genus is the first capitalised word and whose family is LOTUS's most frequent family for that genus; COCONUT `collections`. Coverage: genus 188,967 (12,450 genera), family 181,103, species 73,382 distinct strings (~20% are subspecies or author variants), collections 479,690 | `agents/collection-prior/taxa.py` (from `raw/lotus/260413_frozen_metadata.csv.gz`, `raw/coconut/coconut_csv-10-2026.csv`) | collection-prior's analysis (ABLATIONS 2026-11-18); nothing in `src/`. The store's `coconut_organisms`, `lotus_organisms`, `coconut_collections` are only counts |
| `db/pc_sids.parquet`, `curated_flags.parquet` | 845M, 3M | 91.03M **V** | ik14 → pc_sids; curated flags | structure_db, `casmi.data.curated` | kaggle kernel (flags) **I** |
| `corpus/structures.parquet` | 12M | 274,194 by mol_id **V** | mol_id, **key** (metric key), smiles, formula, mass, charge, n_heavy, train_ik14s, libs | `python -m casmi.data.corpus` | about 60 modules **I** |
| `corpus/spectra.parquet`, `spectra_store/` | 2.3G, 3.2G | 2,184,776 spectra by spec_id **V** | metadata; mz, intensity, peak_off, ce (`SpectrumStore`) | `casmi.data.corpus` | about 100 call sites (`spectra.CORPUS`) **I** |
| `corpus/fp` | 196M | corpus rows | inverse fingerprint CSR | `casmi.inverse.data` main | inverse train, studies/p3 |
| `library/` | 3.2G (excl 0: reflinked with corpus) | 274,340 structures; corpus + 3,082 MassBank-ext spectra **V** | same layout as the corpus | `casmi.data.library_build` | analogs, submit, rehearsal, eval/library, e2s/seeds, kaggle **I** |
| `splits/` (+ `splits_{npf0-4,npv,npall,rf,rf2,v1}`) | < 1M each | queries, folds | | `casmi.data.splits`; the variants have no builder in the tree | `splits/` is core; the variants are passed only by `--set splits=` **I** |
| `raw/` | 31G | source downloads (PubChem 23G, MoNA, COCONUT…) | | `casmi.data.*` downloaders | builders |
| `raw/gems/` | 11G | GeMS (HF `roman-bushuiev/GeMS`, MIT; unlabelled MS/MS from MassIVE): `GeMS_A1_DreaMS_rand500k.hdf5` 2.2G (500,000 spectra, 128 peaks, DreaMS embeddings), `GeMS_A1_DreaMS_rand50k.hdf5` 0.2G, `GeMS_C/GeMS_C.0.hdf5` 9.3G (20,122,333 spectra, 60 peaks; one of ten shards; re-downloadable in ~15 min, delete first if space is needed), `massive_metadata.tsv` 18M (instrument, species per MassIVE dataset) **V** | precursor_mz, charge, RT, accuracy estimate, lsh, name (MSV id + run), spectrum (n, 2, peaks); no adduct, energy or polarity | `curl -C -` from the dataset's `data/` tree (2026-11-17); no h5py in the venv: `data/tmp/aligned_20261116/agents/self-train/h5conv.sh` (h5dump to raw arrays) | the feasibility read of 2026-11-17 (ABLATIONS); nothing in `src/` |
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
| `kaggle/casmi-writer-c2` | 208M | a writer release (`kaggle/build_assets.py --writer casmi-writer-c2 --run runs/aligned/c2 --weight 2`): `run/best.pt` (c2, step 3,000), `src` (the committed source that reads it), `w1.py`, `casmi-writer.json` (checkpoint sha256, the stage's arguments), `casmi-release.json` (sha256 and size of each file). Uploaded as the private Kaggle dataset `marvintmb/casmi-writer-c2` (version 2: the release the fused submission ran from; later policies are staged under other slugs so this one stays what was scored) | kernel `marvintmb/casmi-w1-writer` (`kaggle/writer/`), beside W1's own `casmi-assets` and `casmi-overlay-v10-guided` | release provenance |
| `kaggle/casmi-writer-c2-tail` | 208M | the tail probe's writer release (`--writer casmi-writer-c2-tail --run runs/aligned/c2 --weight 1 --stage policy=tail`, head 4f9762d/0082e32: rows W1 answers with by the scorer's key left out); private Kaggle dataset `marvintmb/casmi-writer-c2-tail` v1, kernel `casmi-w1-writer` v2. The pre-fix staging (never uploaded) is kept beside it as `casmi-writer-c2-tail.previous-*` | kernel `marvintmb/casmi-w1-writer` | release provenance |
| `kaggle/casmi-writer-c2-insert` | 208M | the interleave policy's writer release (staged by submit-fused, never uploaded or scored) | none yet | staged |
| `tmp/aligned_20261116/submit` | 0.4G | the fused submission's scratch: `local_eval.py` (the served fusion, the written lists and the insert on the evaluation queries), `check_sub.py`, `dry.sh`; `eval_bf16`, `eval_fp16` (c2's likelihood of every contested shortlist row through `casmi.aligned.serve`, jobs 21065/21068); `w_*` (written lists, jobs 21085-21088); `i_*` (insert gate, jobs 21095-21107: `rows.parquet`, `written.parquet`, `answers.parquet`); `check/` (the visible test's served shortlist, 200k rows: private Kaggle dataset `marvintmb/casmi-writer-check`, which makes a kernel run a check of the stage alone); `t4_check/`, `t4_full/` (kernel outputs) | ABLATIONS.md 2026-11-17 (the fused submission; the insert gate) | scratch; `check/` is the source of a Kaggle dataset |
| `tmp/aligned_20261116/agents/submit2` | ~0.1G | submit2's checks of the writer kernel: `kout_latest/` (v1 kernel output), `verify_kernel.py` (frozen W1 re-derives the kernel's files; drawings; scorer vs stereo-free key; tail clashes), `stage_replay.py` + `compare_replay.py` (`replay_fp16`, `replay_bf16`: the c2 stage replayed locally on v1's ranking, job 21201), `tail_replay/` (the fixed tail stage on v1's ranking, job 21195), `tail_local.py` (+ .parquet: the tail probe's local RR per cell), `tree/`, `stage_src_c2/` (writable copies of the frozen W1 and c2 release sources), `kout_tail/` (v2 kernel output) | ABLATIONS.md 2026-11-18 (the fused LB score; the tail probe) | scratch |

## `data/tmp/` topics over ~5 GB (scratch; `excl` = btrfs exclusive)

| topic | excl | what | read by current code | status |
|---|---|---|---|---|
| `perf_20261109` | 87G apparent | `perf-integrate/e2e` W1 replays (74G) and perf-integrate's small reports; the other perf-* trees were removed 2026-11-12 | none. lead.md: perf-integrate STOPPED; rerun the gate on `e2e/` only "if W1 speed ever matters" | kept (lead decision on `e2e/`) |
| `reach_20261111` | 0.7G | `generator/` (the frozen generator tables, `Generator.FILES`: `vocabulary`, `rates`, `rates_lib`, and `substituents.parquet`, `products.write_substituents`' per-substituent graph table), vocab and seed evaluations, `predictions.md`, one-off scripts (`encode_structures.py`, `far_sim_f64.py`) | `generate.reach.TABLES` (reach rows), kaggle/e2s/build (serving release), e2s generated | `generator/` is a build input: keep. The rest is scratch (e2s-reach) |
| `e2s_serve_20261111` | ~3.3G (rehearse_full, full2, full3 share 10.6G with the pack; each ~0.01-0.3G exclusive) | serving rehearsals (pack_dev and pack_drawn_try removed 2026-11-12) | none (ABLATIONS cites) | old rehearsals free ~nothing |
| `e2s_20261109` | 47G | `isomers/map` 26G (isomer-store build scratch: describe output per DB row group), `isomers/index`+`keys` 1.7G, `e3/molstore` 10.5G (E3's private molstore; unread since fwdrank's retirement 2026-11-12, kept: ABLATIONS cites E3), `s0` 3.5G, `pmi0` 2.2G, tautomer, slices, membership, logs | slices `INDEX` (`SliceIndex`: kgroups' NP members and masks digest; rebuilt 2026-11-12 on the certificate-v1 masks, 2 MB; its graph map, generated rows and token proposal were removed), e2s train, evaluate, scripts/e2s | live topic. `isomers/map` is reusable only to re-run `write` |
| `fgate_20261109` | 0.9G | dev sample and protocol; a3; readout (`dev/batches` removed 2026-11-12) | fgate_standalone reads `dev/sample.parquet` and `protocol.json` only | current |
| `ragfwd_20261108` | 1.8G | `ref/` 1.5G, eval, scores (`dev/batches` and `collated` removed 2026-11-12) | forward/rag `reference_dir` = `ref/`; rag_eval `eval/` | current |
| `fcp` | 34.3G | `batches/` 35G; protocol, dev candidates, snapshots | v4_train `protocol.json`; provenance sha-pins; scripts/fcp/replay_batches | frozen FCP replay; `batches/` lead decides |
| `lb_diag_20261108` | 2.4G | runtime tree (reflinked), phases | ~15 scripts | keep (small) |
| `heldout_rehearsal_20261108` | 7.9G | runtime 14G, phases | e2s/evaluate `STRATA`, scripts | keep strata; runtime is release copy |
| `e180fix_20261109` | 11.8G | ranked_* (830M each) | scripts/e180fix | lead decides |
| `chain_sf_20261109` | 10.1G | scores, sf, ctlj, cands | scripts/chain_sf | lead decides |
| `refactor_20261106` | 9.6G | chimera and sigreg probe outputs | about 10 studies/chimera_* | lead decides |
| `weight_space_20261108` | 9.4G | domain_e2e, phase2, poe | scripts/weight_space | lead decides |
| `dreams_20261108` | 7.3G | DreaMS embeddings and downloads | scripts/dreams | lead decides |
| `repair_top_20261025` | 6.7G | `gate/{a3_short,fold_map}.parquet` (widely read), pool 1.3G, scores 2.3G, ranked, scratch | `gate/` by about 25 files | kept whole (lead decision 2026-11-12) |
| `w2_p1_20261022` | 5.7G | scores, parity, ranked | studies p5, p7, chimera_*; scripts | lead decides |
| `v13`, `v12` | 5.1G, 4.4G | de novo v13 execution roots; v12 studies | denovo prepare and bench; studies repair_gate and chimera | lead decides |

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
7. **Fragment records**: `molstore_k3_*`, `data/molstore/{corpus,fcp_dev}`, `e2s_20261109/e3/molstore`, membership
   (tautomer form).
8. **Formula and mass**: `identities`, `part_identities`, molstore per-molecule `formulas`, isomer group formulas, and
   the DB columns.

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


### Library analog inputs for the shared judge

The eval bank at `data/tmp/judge_analog_20261119/eval/` is keyed by the same
`qid` as the held-out c2 PairTable. [The bank builder](../scripts/rerank/analog_bank.py)
retrieves up to eight donors per query from the published hybrid index.
`donors.parquet` names the donor molecule, physical donor and winning query
acquisitions, similarities, measured precursor deltas and registered
`molgraph_a9_b3_max128` rows. `peak_off.npy` indexes the donor's rows in
`peaks.npy`. Each row has query m/z, query neutral loss and intensity, followed
by the matched donor intensity and residual for each of the direct and
precursor-shift alignments. Up to 32 cleaned query peaks enter per donor.
`build.json` binds the query file and graph/index generations.

The eval query removes its acquisition copies and known processed C1 copies.
The existing C1 reference policy permits independent spectra for the same
identity. The KG builder uses the `bag` ID in place of `qid`, withholds the
bag's own identity and acquisition copies, and globally withholds acquisition
groups and known processed copies from the held-out eval bags.

The consumer is [PairAnalogChannel](../src/casmi/analog_channel.py). Construct
`AnalogBank(bank_dir, query_file)` and pass the PairTable's query IDs in its
exact row order to `PairAnalogChannel`. Register the resulting module in
`Judge(..., channels=[channel])` and pass PairTable row IDs through
`Judge.forward(..., ids=pair_ids)`. CPU row IDs avoid a device synchronization
for bank lookup. The channel learns through the judge's listwise loss. It
encodes each unique donor graph once per batch and returns candidate-conditioned
evidence with an availability bit. The [c2-rank reader](../.worktrees/c2-rank/scripts/c2rank/head.py)
accepts the resulting held-out scores as `arms/<name>.parquet`, keyed by
`(qid, drawing_id)`.

The eval bank occupies 10.9 MiB. It holds 21,931 donor records and 386,499
peak rows for 2,743 queries. Its lookup added two entries to the existing
`molgraph_a9_b3_max128` cache at rows 47,786,934–47,786,935 via the usual
`graph_cache().rows` path. One lacks a usable graph. The
[bank receipt](../data/tmp/judge_analog_20261119/eval/build.json) records
the retrieval and validation resource use.

The eval bank's `conditions.npy` adds 1.0 MiB for 21,931 donor/acquisition
alignments. It stores equality and availability for the library label,
instrument family, instrument text and adduct, plus recorded collision-energy
differences with a comparable-unit flag. Library equality uses the same
`lib` field as Astra's deposit comparison. It has library-level resolution.
The [condition builder](../scripts/rerank/analog_conditions.py) joins the
physical rows back to the registered corpus and extension spectrum metadata.
The [condition receipt](../data/tmp/judge_analog_20261119/eval/conditions.json)
binds its rows to the donor table. The bank loads this evidence by default.
Use `conditioned=False` for the same-roster, zero-context control.

The [collation receipt](../data/tmp/judge_analog_20261119/collation.json) (584 B)
records the full truth-formula PairTable host-loader comparison using the
eval bank. It records batch tensor equality and timing for the ABLATIONS entry.

### Fixed-background f0 input for PairTable

`data/tmp/f0_centre_20261119/` binds the step-4737 reader, the issued eval
PairTable and corpus acquisition rows. [Builder](../scripts/rerank/f0_centre.py).
`bank.parquet` (149 kB) holds up to four independent registered background
identities per exact formula/adduct cell across 8,584 scans. The corpus
selection withholds issued query identities, registered copy groups and
known processed copies. The frozen f0 checkpoint inherits its own training
exposure. A candidate's own metric key is omitted without replacement.
`native.parquet` (26.9 MB) binds native f0 to each physical PairTable drawing
and `acquisitions.parquet` (15 kB) fixes native adduct counts. The full
`groups.parquet` (19.8 MB) and `f_requests.parquet` (10.1 MB) record the
projected full read, including reused f0 rows. [Plan receipt](../data/tmp/f0_centre_20261119/plan.json).

The `frontier/` ledger restricts new reads to candidates from the union of
the top 25 W1-listed and top 25 released-c2 scores per query. The 5.9 MB of
Parquet inputs records the selection, the registered graph-to-fragment
binding and physical requests inherited from the whole-bank plan. The compact
scoring pack (59 MiB, before GPU output) is read by
[the scorer adapter](../scripts/rerank/f0_centre_score.py), Astra's ledger
runner and f0fast's packaged executor. [Frontier receipt](../data/tmp/f0_centre_20261119/frontier/frontier.json) ·
[Preparation receipt](../data/tmp/f0_centre_20261119/frontier/scoring/prepare-f.json).

The publication stage emits `centres.parquet` (physical SID, exact
formula/adduct, readable and requested counts, raw and shrunk means) and
`features.parquet` (PairTable `qid, drawing_id` with native mean f0,
centre and support). The shrinkage prior is two observations at the mean
of readable structures in the CH2 formula family and adduct. Each query's
acquisition counts weight the stored adduct centres. The
[PairTable adapter](../src/casmi/aligned/f0_centre.py) supplies separate raw
and background channels. A raw-plus-support control zeroes the centre while preserving the channel
shape and coverage features. The
[slot replay](../scripts/rerank/f0_centre_read.py) uses the full issued W1
roster to compare raw and centred evidence on the same eligible positions.

The [eligibility receipt](../data/tmp/f0_centre_20261119/frontier/eligibility.json)
and its empty `unsupported_fragments.parquet` bind the 93,224 registered
fragment rows to the frozen trunk's atom, H, charge and status envelope.

The same explicit `f0_frontier` bit is published for every PairTable key,
including rows with missing native f0. All judge arms use it. The
frontier-only arm zeroes the other fields. The raw-plus-support arm preserves
raw availability and support while zeroing the centre. The
[full-cache shape census](../data/tmp/f0_centre_20261119/full_price.json) (1.1 kB)
prices the 4,684,030 fresh physical requests by graph and view occupancy.
