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

## Unified Open Spectral Library v2 (`data/library_open_v2`) & SpecEmbed-ANN v1 Cache

`data/library_open_v2/` (3.5 GiB, **V**, built 2026-12-02 by `python -m casmi.data.library_build --base data/library_gnps --skip-massbank --enveda180 --hmdb --mona --massspecgym --out data/library_open_v2 --workers 4`, `cpujob` mlq 31411, 319s wall, 3.41 GB peak anon): strictly Zero-NIST, Zero-Proprietary, provenance-audited extension of `data/library_gnps` adding `enveda180_zenodo` (CC-BY-4.0, +13,834 spectra), `MassSpecGym1.5.tsv` (MIT, +7,845 spectra), and traced open `hmdb` (+172 spectra; `mona_ext` had 0 net-new surviving dedup/copy filters). Holds `413,901` structures (+3,713), `406,198` HR keys (+2,266), `2,579,713` spectra (+21,851; `2,432,069` HR, +16,133). 100% drop-in compatible with `data/library_gnps` (`structures.parquet`, `spectra.parquet`, `spectra_store/`, `library.json` with `provenance_audit`). [Experiment](experiments/2026-12-02_analogs_reflib-open-v2.md)

`data/cache/specembed_ann_v1_library_open_v2/` (206 MiB, **V**, built 2026-12-02 by `scripts/v10_release/build_specembed_cache.py`, mlq 31413, 36.91s on RTX 5090, 4.44 GiB peak VRAM, 3.05 GB peak anon): precomputed L2-normalized FP16 `SpecEmbed-ANN v1` (`runs/analogs/specembed_ann_v1/best.pt`) per-key bag embeddings over all `406,198` HR Zero-NIST keys of `data/library_open_v2` (`1,589,946` scans encoded, `<=8` scans/key). Contains `embeddings.npy` (`(406198, 256)` float16, 208.0 MB), `keys.parquet` (7.1 MB), and `meta.json`.

`data/cache/specembed_ann_v2_library_open_v2/` (206 MiB, **V**, built 2026-12-02 by `scripts/v10_release/build_specembed_cache.py`, mlq 31461, 99.8s on RTX 5090, 5.22 GiB peak VRAM, 3.73 GB peak anon): precomputed L2-normalized FP16 mass-invariant dual-channel `SpecEmbed-ANN v2` (`runs/analogs/specembed_ann_v2/best.pt`, `7.16M` params, trained strictly on `380,146` V4-clean HR keys of `data/library_open_v2` via `scripts/analogs/train_specembed_ann_v2.py`, mlq 31460) per-key bag embeddings over all `406,198` HR Zero-NIST keys of `data/library_open_v2` (`1,589,946` scans encoded, `<=8` scans/key). Contains `embeddings.npy` (`(406198, 256)` float16, 208.0 MB), `keys.parquet` (7.1 MB), and `meta.json`. Consumed by `casmi.analogs_c2`, `casmi.analogs_embed`, and `scripts/analogs/eval_specembed_ann_v2.py`. [Experiment](experiments/2026-12-02_analogs_specembed-ann-v2.md)

`data/cache/specembed_ann_v3_library_open_v2/` (206 MiB, **V**, built 2026-12-04 by `scripts/v10_release/build_specembed_cache.py`, mlq 32363, 42.6s on RTX 5090, 5.24 GiB peak VRAM, 3.2 GB peak anon): precomputed L2-normalized FP16 CE-aware mass-invariant dual-channel `SpecEmbed-ANN v3` (`runs/analogs/specembed_ann_v3/best.pt`, `9.36M` params, co-trained strictly on `772,082` V4-clean unified keys from `data/library_open_v2` + `2.44M` distilled dual-pol `timsTOF` COCONUT+LOTUS NPs with 50% CE-dropout and trained multi-scan `scan_gate` via `scripts/analogs/train_specembed_ann_v3.py`, mlq 32347, `v4_leak_check=0`) per-key bag embeddings over all `406,198` HR Zero-NIST keys of `data/library_open_v2` (`1,589,946` scans encoded, `<=8` scans/key). Contains `embeddings.npy` (`(406198, 256)` float16, 208.0 MB, sha256 `d8f45b368f...`), `keys.parquet` (7.1 MB), and `meta.json` (bound to ckpt sha256 `0fed3e62e5...`). Drop-in compatible with `casmi.analogs_embed`, `casmi.v8_unify.serve_c1_matcher.inject_specembed_c1_candidates`, `scripts/v10_release/build_kaggle_v10.resolve_specembed_pair`, and `scripts/specuni/build_sev2_union_sidecars.py`. [Experiment](experiments/2026-12-04_analogs_specembed-v3-distill.md)

`data/cache/specembed_ann_v3_distill_coconut_lotus_v4h2clean/` (613 MiB total: `embeddings.npy` 207.2 MB + `embeddings_pos.npy` 207.2 MB + `embeddings_neg.npy` 207.2 MB + `keys.parquet` 12.6 MB + `meta.json`, **V**, built 2026-12-05 by `scripts/specworld/build_specembed_v3_distill_index.py`, mlq 32679, 40.55s on RTX 5090, 6.94 GiB peak VRAM, 2.01 GB peak anon): strictly V4 + blind-opaque-H2 zero-exposure (`v4_overlap=0`, `h2_lib_overlap=0`, bound to `h2_embargo_mask_library_open_v2.npy` SHA-256 `43df5992...`, ZERO sealed H2 access, ZERO NIST, ZERO `pc_sids`) `SpecEmbed-ANN v3` (`runs/analogs/specembed_ann_v3/best.pt`, ckpt sha256 `0fed3e62e5...`) L2-normalized FP16 bag embeddings over `404,650` `DistillStore` COCONUT+LOTUS NPs (`2,427,900` dual-pol `20/40/60 eV` `timsTOF` spectra encoded, `scan_gate`-pooled into all-6 `embeddings.npy` sha256 `c756c0cd9e...`, `[M+H]+` `embeddings_pos.npy`, and `[M-H]-` `embeddings_neg.npy` for polarity-matched retrieval). Compatible with `validate_specembed_index_compatibility`. Consumed by `scripts/specworld/eval_graph_completion_v3.py` and `scripts/specworld/eval_gc_v3_donor_coverage.py`. [Experiment](experiments/2026-12-05_specworld_graph-completion-v3.md)

`data/cache/specgen_v4_donor_store_v4clean/` (400 MiB apparent, btrfs reflink clone of `data/tmp/specgen_v4_analog_20261203/donor_store`, **V**, built 2026-12-03 by `scripts/writer/build_specgen_v4_donors.py`, mlq 31607, 33.1s, 3.15 GiB VRAM, 3.21 GiB anon): strictly V4-clean `379,638`-key donor store from `data/library_open_v2` (`0` overlap across all V4 forbidden sets, ZERO NIST, NEVER touches sealed H2) holding pre-tokenized stereo-free SMILES (`donor_tok.npy`, `donor_tok_off.npy`, `donor_len.npy`), exact formulas (`donor_formula.npy`, `donor_mass.npy`), carrier-class ModiFinder peak CSR (`donor_cc_off/mz/w.npy`, `19.15M` peaks), and `SpecEmbed-ANN v2` FP16 embeddings (`donor_emb.npy`, `186 MiB`). Consumed by `casmi.writer.specgen_v4`, `casmi.v10_native.specgen_serve`, and `runs/specgen/v4_analog_maxrl/best.pt`. [Experiments](experiments/2026-12-03_specgen_v4-analog-cond.md), [Blind C3-Gate](experiments/2026-12-03_specgen_v4-blind-c3gate.md)

`data/cache/forward_v6_libopen2_epoch_v1/` (10.6 GiB: `epoch/` 2.9G, `fit-peak-features/` 6.1G, `packed_spectra/` 1.6G, `scan_meta.parquet` 9.4M; **V**, built 2026-12-04 by `scripts/forward_v6/build_libopen2_epoch.py`, `cpujob` mlq 32469, 130.4s wall, 289.4 CPU-s, 3.73 GB peak anon): strictly V4 + blind-H2 zero-exposure (`v4_leak_check=0`, `h2_mask_leak_check=0`, `copy_scan_leak_check=0`, `owner_leak_check=0`, ZERO NIST, NEVER touches sealed H2; bound to `h2_embargo_mask_library_open_v2.npy` SHA-256 `43df5992...` & `library_open_v2/structures.parquet` SHA-256 `d2f5772f...`) Forward positive epoch covering `306,737` unique fragmentable clean molecules (`+77,913` brand-new vs `Forward-v5`, incl. `75,910` `gnps-multiplex_ext` Orbitrap molecules) and `1,766,587` HR singly-charged scans (`102,486` `>=550 Da`, `59,177` `>=650 Da`; `1,241` packed `OmniShape` steps across 2 bucket shapes, `hits=17`, `2.793 GiB` compressed `steps.bin`, `115,997,354` `native14` peak features). Consumed by `scripts/forward_v6/train_v6.py` and `runs/forward/v6_libopen2_zeroce/`. Superseded for alias-clean training by `forward_v6_libopen2_epoch_v2/` (retained until all v1 references are retired). [Experiment](experiments/2026-12-04_forward-v6_libopen2-zeroce.md)

`data/cache/forward_v6_libopen2_epoch_v2/` (10.6 GiB: `epoch/` 2.9G, `fit-peak-features/` 6.1G, `packed_spectra/` 1.6G, `scan_meta.parquet` 9.4M; **V**, built 2026-12-06 by `scripts/forward_v6/build_libopen2_epoch.py` with `filter_clean_libopen2_structures()`, `cpujob` mlq 33507, 112.65s wall, 235.1 CPU-s, 2.42 GB peak anon): strictly V4 + blind-H2 + full `casmi.chem.metric_keys()`/`train_ik14s` opaque-H2 alias-closure zero-exposure (`v4_leak_check=0`, `h2_mask_leak_check=0`, `h2_alias_closure_leak_check=0`, `copy_scan_leak_check=0`, `owner_leak_check=0`, `72,866` opaque-H2 alias keys closed, `27` post-mask alias owners / `365` scans removed vs `epoch_v1`, ZERO NIST, NEVER touches sealed H2; bound to `h2_embargo_mask_library_open_v2.npy` SHA-256 `43df5992...` & `library_open_v2/structures.parquet` SHA-256 `d2f5772f...`) Forward positive epoch covering `306,710` unique fragmentable clean molecules and `1,766,222` HR singly-charged scans (`102,423` `>=550 Da`, `59,136` `>=650 Da`; `1,240` packed `OmniShape` steps across 2 bucket shapes `[1032, 208]`, `hits=17`, `2.792 GiB` compressed `steps.bin`, `115,974,068` `native14` peak features). Consumed by `scripts/forward_v6/train_v6.py` and `runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/`. [Experiment](experiments/2026-12-06_forward-v6_libopen2-zeroce-v2-alias-clean.md)

## AF-Style Flipped Self-Distillation Store (`COCONUT+LOTUS`, `Forward-v5-10xData-ZeroCE`)

`data/cache/distill_coconut_lotus_fwd5_v4clean/` (0.8853 GiB / 907 MiB, **V**, built 2026-12-04 by `scripts/distill/build_coconut_lotus_fwd5.py`, prep `cpujob` mlq 32132 [257.0s, 5.11 GB peak anon], GPU sim mlq 32136 [1,040.0s, 390.5 struct/s, 2,342.8 spec/s, 3.24 GiB peak VRAM]): strictly V4-clean & SpecGen-clean COCONUT+LOTUS natural-product `timsTOF` dual-polarity (`[M+H]+`, `[M-H]-`) × `{20, 40, 60} eV` Top-64 peak corpus simulated with frozen `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`, SHA-256 `186ad0f2...`). Holds `406,094` `status==0` NPs (`100–1200 Da`, `75,903` unique formulas, sorted by `(formula, ik14)`, `v4_blocked_overlap=0`, `specgen_forbidden_overlap=0`, ZERO NIST, ZERO `pc_sids`, NEVER touches sealed H2) and `2,436,564` simulated spectra (`0` NaNs/Infs/empties; sanity gate passed with strictly monotonic precursor survival `20 > 40 > 60 eV`). Files: `top_mz.npy` (`(406094, 6, 64)` float32, SHA-256 `0619d467...`), `top_prob.npy` (`(406094, 6, 64)` float16, SHA-256 `ed816e3b...`), `formula_off.npy` (`(75904,)` int64, SHA-256 `ee710b8c...`), `meta.parquet` (`406,094` rows, SHA-256 `00a458e6...`), and `manifest.json`. Consumed by `casmi.distill.store.DistillStore`, `casmi.distill.isomer_pairs`, `casmi.writer.isorefine.DistilledIsomerBatches`, `scripts/writer/train_isorefine_v1.py`, and `runs/isorefine/v11_distill_real_ls0/best.pt`. [Experiment](experiments/2026-12-03_distill_fwd5-coconut-and-isorefine-v1.md)

## SpecEmbed-ANN v1 Library Cache (`data/library_gnps`)

`data/cache/specembed_ann_v1_library_gnps/` (204 MiB, **V**, built 2026-12-01 by `scripts/v10_release/build_specembed_cache.py`, mlq 31386, 26.07s on RTX 5090): precomputed L2-normalized FP16 `SpecEmbed-ANN v1` (`runs/analogs/specembed_ann_v1/best.pt`) per-key bag embeddings over all 403,932 high-res Zero-NIST keys of `data/library_gnps` (`1,580,540` scans encoded, `<=8` scans/key). Contains `embeddings.npy` (`(403932, 256)` float16, 206.8 MB), `keys.parquet` (`key`, `mol_id`, `rep_lib_row`, `pos_lib_row`, `neg_lib_row`, `has_pos`, `has_neg`, `n_scans_used`, 7.1 MB), and `meta.json` (SHA-256 provenance). Consumed by `casmi.analogs_embed.build_union_rag_hits`, `casmi.v10_native.serve.serve_v10_native`, and the Kaggle `v10-release` bundle.

## Public-board transfer audit

`data/tmp/board_transfer_20261128/` (under 300 KiB) retains the
Kaggle submission list, a 38-row submission registry keyed by
public ID, the CPU scripts `transfer.py` and `stress.py`, and
their digested fit and compatibility reports. The two 2,750-row
weight files, `physical-panel.parquet` and
`absence-sensitivity-panel.parquet`, are W1 sensitivity
scenarios. The scripts bind the signed historical W1 release
tapes and published acquisition projections. The audit grades
the scope of all submission/response matches and is the only
consumer of these weights.
[Board transfer audit](experiments/2026-11-28_ideate-chem_board-panel-transfer.md)

The unmasked membership projection in the same directory
adds `membership.py`, `certify_and_price.py`, a 2,750-owner
`catalogue-certified-owners.parquet`, the 739-owner
`v8-c3-certified-pairs.parquet` and small JSON/log receipts.
The source flags are audit-only. Read the measured-owner
registry, the cached metric-key witness index, the raw
catalogue's known standard keys and the earlier paired
issued-result tape. The forecasts retain the original
candidate mask on each evaluated owner.
[Unmasked catalogue audit](experiments/2026-11-28_ideate-chem_unmasked-catalogue-transfer.md)

`np500_issued.py` reuses the signed final v7-fix slot-fill
reader and the unmasked key join for the independent
NP500 check. It retains 500 owner and role results in
`np500-issued-membership.parquet` with its digest-bound
report `np500-issued-membership.json`. No models rerun.
[Independent issued read](experiments/2026-11-28_ideate-chem_unmasked-catalogue-transfer.md)

## Natural-product diagnostic pair assay

`data/tmp/ideate_chem_20261128/` keeps the no-fit diagnostic pair
reduction (`diagnostic.py`, `summarize.py`, `audit.json`, `pairs.parquet`
and `summary.log`, about 115 KiB). Its 2,256 signed physical and native
loss pair rows are keyed by panel, roster, qid and exact metric-key
endpoints. The reducer reads the original shelf, graph and spectrum
stores in place. The rows retain directional motif votes, matched
foreign owner IDs and exact Forward-v4 and provenance intersections.
[Experiment](experiments/2026-11-28_ideate-chem_diagnostic-pairs.md)

The retained-site pass adds `site.py`, `site_summary.py`,
`site-audit.json`, `site-pairs.parquet` (63 rows) and `site-summary.log`
to this scratch directory (about 42 KiB of new output). It projects
the same pairs, tests standard fragment formulas, and retrieves
copy-closed exact-rival controls using the ceiling audit's existing
reference metadata. [Retained-site assay](experiments/2026-11-28_ideate-chem_retained-site.md)

`iminium.py` adds the in-place alpha-cleavage projection in the
same scratch folder. The output is `iminium-pairs.parquet` with 125
directional pair rows, `iminium-znp.parquet` with 193 labelled
coverage rows and the paired reduction `iminium-summary.log`.
The only labels are the signed keys on the diagnostic panels and
existing clean z_np K48 miss labels.
[Charge-partition assay](experiments/2026-11-28_ideate-chem_iminium-partition.md)

`mass_error.py` adds `mass-error-pairs.parquet` (2,256 pair views),
`mass-error-audit.json` and `mass-error-summary.log`, built by
`mass_error_summary.py`. The artifact uses existing cached formula mass
arrays and raw signed scans, plus a split common-ion anchor check.
[Mass-error assay](experiments/2026-11-28_ideate-chem_mass-error-coherence.md)

The steroid screen adds `steroid.py`, `steroid.log` and
`steroid-pairs.parquet` (three scaffold-coverable pairs) from the
existing graph and acquisition stores and cached standard
drawings. [Steroid screen](experiments/2026-11-28_ideate-chem_steroid-regiochemistry.md)

The glyco/acyl pass adds `loss_ladders.py`, `ladder_summary.py`,
`ladder-pairs.parquet` (127 different graph profiles) and
`ladder-summary.log`. The rows compare graph-addressed cumulative
losses with final-only support and fixed alternative acquisitions,
using the existing drawing cache and signed pair ledger.
[Ordered-loss assay](experiments/2026-11-28_ideate-chem_glyco-acyl-ladders.md)

`fixed_pairs.py` reopens exact endpoint and scan roles already
bound by the diagnostic pair ledger. `ester_chain.py` uses that
reader and the drawn-graph cache, retaining 96 ester-scaffold
rows in `ester-pairs.parquet` and summary counts in `ester.log`.
[Ester allocation assay](experiments/2026-11-28_ideate-chem_ester-chain-allocation.md)

`quinate.py` validates known positional standards from the existing
cache and writes `quinate-pairs.parquet` (one scaffold-conditioned
pair) and `quinate.log` to the diagnostic scratch directory.
[Quinate assay](experiments/2026-11-28_ideate-chem_quinic-ester-position.md)

`diagnostic_union.py` combines the existing vote tapes over the
2,256 frozen pair roles. It saves group-vote signs and common
right/wrong eligibility in `diagnostic-union.parquet`, with class
sensitivity and paired intervals in `diagnostic-union.log`.
[Portfolio assay](experiments/2026-11-28_ideate-chem_diagnostic-union.md)

`ortho.py` uses `fixed_pairs.py` to read aromatic donor geometry
and save seventeen candidate scaffold rows in `ortho-pairs.parquet`,
plus standard checks in `ortho.log`.
[Ortho transfer](experiments/2026-11-28_ideate-chem_ortho-hydrogen-transfer.md)

`methyl_ether.py` saves 131 differently mapped aryl ether
pairs to `methyl-ether-pairs.parquet` and `methyl-ether.log`.
It reads existing graph components and signed raw scans.
[Radical-loss assay](experiments/2026-11-28_ideate-chem_methyl-ether-radicals.md)

`carrier_products.py` projects the same pair owners through cached
neutral fragment formulas and the recorded adduct. Its scratch tape
`carrier-product-pairs.parquet` keeps matched and signed directions,
plus exact Forward-v4 and provenance fields. `carrier-products.log`
holds the paired reduction.
[Carrier product assay](experiments/2026-11-28_ideate-chem_paired-carrier-products.md)

`archived_comparators.py` joins verified Forward-v4.0 parent
archives to 545 frozen chemistry loss pairs. The compact
`archived-comparator-pairs.parquet` and `archived-comparators.log`
retain source margins, prior coverage and existing control results.
[Comparator audit](experiments/2026-11-28_ideate-chem_archived-comparators.md)

`acid_retaining.py` reuses cached connected fragment masks
with up to two cuts. Its scratch tape
`acid-retaining-pairs.parquet` contains 321 S/P-filtered
graph-readable rows and `acid-retaining.log` gives the
elemental and site-specific coverage and directional tests.
[Acid-retaining assay](experiments/2026-11-28_ideate-chem_acid-retaining-ions.md)

## Wide-slate serving qualification

`data/tmp/kaggle_v8_20261128/runtime/` holds the keyed fixed-slate H1
Forward comparison and the 400-query W1 timsTOF capacity witness. The
H1 Parquet profiles each hold 3,072 candidate scores and have a paired
JSON receipt. `prepare_roster.py` projects the frozen W1 pool, formula
order and legacy scores into `w1-wide-nominees.parquet` and ordered
`w1-wide-queries.parquet` (about 6 MiB). `rehearse_wide.py` writes and
counts `w1-wide-pack/` from the shared molecule and spectrum caches for
the Stage 2 rehearsal. The pack contains 200,601 distinct drawings and
1,084 physical scans and occupies 5.2 GiB. Its table contains zero
truth columns. The guarded W1 donor projection is
`w1-wide-library/` (357 MiB). The Stage 2 runner's
`w1-wide-stage2/` contains the signed timing receipt and 204,728
scored rows (17.3 MB Parquet). [Runtime experiment](experiments/2026-11-28_kaggle_wide-slate-runtime.md)

`runtime/t4-private/` contains the private two-T4 benchmark inputs
and receipts. `dataset/wide-fixture.tar.zst` (519 MiB) contains the
counted W1 pack, signed donor arrays, drawings and archived Stage 2
scores. `dataset/wide-source.tar.gz` is a Git archive from the replay
branch (2.8 MiB). The private fixture mount expands that source tree.
`extras/build_notebook.py` signs the fixture and source files and
packages the driver with the existing pinned runtime bootstrap.
`kernel/` is the notebook source and metadata. The notebook reads
the raw W1 scans from the existing `casmi-assets` mount. It verifies
and times two count-balanced query shards and compares their keyed
output with the archived local tape.

`runtime/t4-private/parity-dataset/h1-matched-fixture.tar.zst`
(90 MiB) packages the original H1 counted graph table, acquired
scans, signed donors and the existing 24-query parity roster. The
same-hardware benchmark arms read the same fixture with separate
archived and current source roots. All packed truth flags are false.

`runtime/v5-issuance/` contains the 400-query Writer V5 timing
fixture and proof. `route.parquet` requests the existing W1 wide
bag roster. `5090/v5-issued.parquet` has 6,400 novelty-filtered
offers (176,071 bytes) from `kaggle/writer/c3_v7_infer.py
--v5-issue-cap 16`. Its paired JSON contains phase times and input
digests. The tape is a runtime witness under the shipped writer's
ancestry. [Issuance record](experiments/2026-11-28_kaggle_v5-wide-issuance.md)

Under `runtime/v5-issuance/`, `h1-output-3/` contains the
24-owner physical T4 implementation comparison and scored hash
receipts. `t4-output/` is the failed 400-owner guarded V5 issuance
run and its startup report. `clean-v8-repacked/` holds the corrected
local source archive, notebook and isolated import check. Its model
bundle and route share extents with the original fixture. [Clean V5 runtime record](experiments/2026-11-28_kaggle_active-v8-clean-writer.md)

## SpecWorld supervised generator

`data/tmp/specworld_generator_20261127/prepared/` (1.7 MiB) is the per-query action ledger built by
`scripts/specworld/editor_data.py prepare`. `fit.parquet` names the measured V4 fit owners and their
acquisitions. `menus.parquet` holds 1,024 fit queries and 1,143 blind W1 disjoint,
NP500, and z_np queries, with at most 128 formula-compatible actions per query. Seed graphs and spectra
address the existing V4 packed graph and measured-spectrum stores. Fit-only actions are filtered against
the V4 key embargo. `prepare.json` binds the inputs and files. The generator fit, paired blind evaluation,
and supervised confidence rollout export consume the ledger through a plan that also binds the shared
SpecWorld checkpoint and NP500 acquisition store. [Generator record](experiments/2026-11-27_specworld_generator-v1.md)

`data/tmp/specworld_generator_20261127/guarded_graft/rollouts/` holds the sampled measured offers (783 KiB
Parquet plus manifest) from `scripts/specworld/editor_rollouts.py export`. The manifest binds the checkpoint,
V4 fit and source drawings. The detached rows carry owner, seed slot, product SMILES and metric key, log
probability, exact-key label, and Morgan Tanimoto target. `editor_rollouts.py fit-confidence` consumes each
row group alongside its signed database frontier. [Generator record](experiments/2026-11-27_specworld_generator-v1.md)

`data/tmp/specworld_generator_20261127/guarded_graft/confidence/` holds the trained native judge
checkpoint (33 MiB) and manifest for this rollout export. The checkpoint includes the frozen shared
model weights. [Generator record](experiments/2026-11-27_specworld_generator-v1.md)

## Development ceiling audit

`data/tmp/ceiling_audit_20261128/` (4.1 MiB) holds the four-panel audit of W1 disjoint, NP500, H1 and z_np.
`scripts.ceiling_audit.proposals` writes one row per query in `proposals.parquet` and a small signed
`proposals.json` reduction. `proposal-union.json` binds the exact z_np unions to that query tape.
`scripts.ceiling_audit.bridge` writes the three-panel aligned bond counts in `bridge.parquet` and the
signed `bridge.json` reduction, using the existing Kekulé and drawn-graph caches.
`scripts.ceiling_audit.physics` writes the 10,203 physical scan rows in
`physics-scans.parquet` (1.9 MiB) and `physics.json` (1.2 MiB) with per-adduct and mass-bin intervals.
`scripts.ceiling_audit.identifiability` writes `identifiability_queries.parquet` for 2,571 queries,
`identifiability_pairs.parquet` (553 KiB) keyed by panel, query and measured rival key, and its readout JSON.
`scripts.ceiling_audit.losses` writes H1 and W1 query, rival and attribution tables, replay receipts and
`loss-summary.json` with family intervals by adduct, mass and class, and the W1 pre-C3 OOF comparison.
They reuse the same-formula index, graph cache and physical acquisition stores. The audit record reads these
supports and losses as dev evidence. [Audit record](experiments/2026-11-28_lead_ceiling-audit.md)

## Guarded NP simulator inputs

`data/tmp/simdata_20261124/guard-v2/` (17 MiB) holds an audited exact-key and acquisition embargo for the np500,
novel-z, H1 and W1 dev panels. `fit-scans.npy` and `selection-scans.npy` address the measured corpus spectrum store.
The latter holds only separate internal validation. `outer-keys.parquet` records 18,969 veto keys, and
`synthetic-excluded-keys.parquet` and `measured-keys.parquet` additionally protect downstream data generation.
`scripts/simdata/prepare.py` builds both this guard and `pool-v2/` (16 MiB). The latter keys 391,095 measured-free
COCONUT/LOTUS catalogue representatives by `metric_key` and `isomer_row`; `neutral-mass.npy` indexes the Parquet
rows in ascending theoretical neutral mass. Simulation and mass-restricted GeMS assignment use the same pool.

`compact-fit-v2/` (986 MiB) is the [`compact_fit.py`](../scripts/simdata/compact_fit.py) projection of 103,652
guarded fit and 2,016 internal validation scans to the existing forward resident layout. It binds the corpus scan
order, existing forward refit guard, and joint simulator embargo. `resident-reference-v2/` (340 MiB) and
`window-census-v2.json` are native-reference batch qualification for the same fit. `palette-v2/` (24 KiB) stores
the fit-only bank of 512 neutral products and 128 losses under the WPack2 annotation projection. Its consumer is
the residual emission study. [Guard record](experiments/2026-11-24_simdata_guarded-populations.md) ·
[Fit record](experiments/2026-11-24_simdata_compact-np-fit.md) ·
[Palette record](experiments/2026-11-24_simdata_residual-formula-palette.md)

`residual-geometry-v1/` (142 MiB) stores the disjoint formula support for 42,172 compact structure/adduct views,
bound to the same guarded fit and formula palette. `scripts/simdata/geometry.py` builds the charged ion m/z and
term offsets used by `casmi.forward.residual_resident`. `h1-compact/` is the 4.439 GB H1 read package with 76,600
keyable candidates in 154 complete query bags, reusable compact match plans, and per-structure/adduct ion rows.
`scripts/simdata/compact_eval.py` builds and scores it and `readout.py` aggregates the paired reads and spectrum
fidelity. The older `np500-native/` package covers 303,162 DB candidates in 500 bags, 47.37 GB of expanded
blocks for a matched incumbent forward-v2 replay. The five `np500-compact-*/` packs cover the same rows in 9.84 GB
for acquisition and rearrangement replay. The `clean-z-compact/` pack contains 688 registered held drawings
and 2,173 actual acquisitions in 43.5 MB for truth-only fidelity, with each scan bound to its measured owner.
[Residual support](experiments/2026-11-24_simdata_rearrangement-support.md) ·
[Matched read](experiments/2026-11-24_simdata_matched-forward-read.md)

`gems-c0-mass-v1/` (181 MB) is the precursor-sorted mass index of all 20,122,333 local GeMS C.0 spectra. The
float32 values are original measured m/z, aligned to physical HDF5 `scan-row.npy` and unchanged int8 `charge.npy`.
`scripts/simdata/gems_mass.py` reads only those two source columns. The index supports matched-mass candidate
retrieval when the simulator passes its gate. `gems-mass-window-census.json` holds the 10 ppm pool-to-GeMS counts
by adduct and source charge without materialising the candidate pairs. The scratch script named in the record
is its builder. [Index record](experiments/2026-11-24_simdata_gems-precursor-index.md)

`data/tmp/gems_pl_20261124/calibration-windows-v3/` (11 MiB) holds 4,635 positive single-acquisition cases,
325,311 guarded open structure/adduct hypotheses and a separate mass-compatible truth insertion ledger.
`scripts/gems_pl/windows.py` stages matched calibration inputs from the signed pool and measured scans. The
receipt records scorer training exposures removed by `public_audit.py` and binds the teacher checkpoints. The
older v2 pack (3.4 MiB) records the three-adduct diagnostic. `cached-consensus.json` contains 12 retrospective
closed and truth-masked NP500 reads.

`peak-grounding-v1/` (28 KiB) holds 1,639 distinct formula/acquisition/adduct plausibility reads for the
low-ambiguity positive windows. `scorer-pack-v1/` (224 MiB, `scripts/gems_pl/pack.py`) is the CPU-prefetched
Omni/IsoFormer layout of 4,302 candidate-context rows over 918 distinct recorded acquisition/adduct views. It
uses the shared molecule cache and preserves independent open and closed candidate contexts.
`scorer-pack-v1/edges.npz` (44 KiB) and `count.json` hold shared kinetic geometry counts for 2,692 distinct
molecule/acquisition pairs. `scripts/gems_pl/score_iso.py` uses them to emit `iso-open-closed.parquet`
(95 KiB), one mainline IsoFormer Stage 1B score per contextual hypothesis. `scripts/gems_pl/read_iso.py`
verifies score coverage and writes `iso-open-closed-read.json` (27 KiB), the 30-rule diagnostic covering
361 closed cases and 554 actual open controls. These files supply the
[open and closed calibration read](experiments/2026-11-24_gems-pl_iso-open-closed.md).

[Mass window staging](experiments/2026-11-24_gems-pl_calibration-windows.md) ·
[Cached diagnostic](experiments/2026-11-24_gems-pl_cached-consensus.md) ·
[Grounding](experiments/2026-11-24_gems-pl_peak-grounding.md) · [Scorer pack](experiments/2026-11-24_gems-pl_scorer-pack.md)

`data/tmp/omni_np_20261124/fit-census.json` audits the initial kgroups intersections with the measured
simdata guard and the current W1 acquisitions. `fit-v3/` (4.9 MiB, `scripts/omni_np/fitrows.py`) projects
888,231 fit acquisitions and 86,543 owners onto the shared kgroups member table, with signed exact-key,
registered series, half-core and acquisition-copy vetoes. The member parquet also gives sparse likelihood
repeat counts by owner. The `fit-v1/` and `fit-v2/` receipts document the different cut and mirror coverage
from the earlier projections.
`data/cache/rdkit-2026.03.3/exchange-cut-cores-v1/` (46 MiB after the positive fill) is the append-only
canonical core ledger for distinct spellings that lack legacy reach-cut records. The guarded fit and rival
builders share its values, including explicit unresolvable entries.
`data/tmp/omni_np_20261124/rivals-v1/` (3.4 MiB) holds 248,678 audited real rival rows and their
per-group composition, selected by `scripts/omni_np/rivals.py`. `input-v1/` links those candidates and the
positive fit onto the unchanged shared kmine2 packed rows and carries the immutable fit recipe. The
`geometry-v1/` derived layout holds 3,450,007 shared edge counts and the 858 MiB sequential
buffers for 412,244 missing (drawing, spectrum) pairs, prepared by `scripts/omni_np/edges.py`.
`data/tmp/omni_np_20261124/eval/np500-db/` (64 MiB) reuses the original right and permuted kinetic packs
and subsets their geometry to 303,162 DB rows per view. `eval/h1/` (3.9 GiB) repacks 76,600 candidate rows
for 154 fixed query bags. Seven `eval/z-*/` packs (about 48 GiB) cover the fixed 688 clean-z query bags
and 1,842,040 candidate drawings with a separate exact roster proof in `eval/clean-z-composed.json`.
`scripts/omni_np/evaluate.py` builds these packs for the fixed Omni checkpoint read.
`runs/omni/omni-np/sealed-v1/ema_3209.pt` (26.9 MiB) is the fixed final native Omni EMA.
`data/tmp/omni_np_20261124/read/frozen-backbone.json` binds it to the original fit audit and its tested
IsoFormer frozen-load compatibility. A subsequent exact containment audit found W1 and reserve acquisition
links outside that audit's copy census.
The fixed metric receipts in `data/tmp/omni_np_20261124/read/` (under 100 KiB) bind the NP500, H1, W1
and clean-z results to their exact score files and input rosters. The three late clean-z count tables
add 42.7 MB across their existing packs, with their geometry manifests under `eval/z-other-geometry/`.
[Fit registration](experiments/2026-11-24_omni-np_joint-fit.md) ·
[Fixed panels](experiments/2026-11-24_omni-np_fixed-panels.md)

`data/tmp/omni_engine_a_20261125/heavy-compact-routes/` holds two pilot packed overlays built by
`scripts/omni_np/compact_three_cut.py`. The 29 H1 and 54 NP500 fallback drawings occupy 3.2 and 7.2 MiB.
Each shard maps the baseline row and record digest to a packed replacement with every original path
and one labile route per recovered formula. The signed manifest names the source audit and hashes every
packed file. The overlay validation reopens both shards through PackedStore. No signed fit currently uses them.
[Packed overlay record](experiments/2026-11-25_omni-np_heavy-compact-routes.md)

`data/tmp/omni_engine_a_20261125/heavy-compact-held-sealed/` projects those rows into the H1-K128 and
NP500-K128 native reader. `scripts/omni_np/compact_held_overlay.py` builds immutable read tables, a
bag-row remap and fingerprint aliases with 595 exact recounted physical edge keys and 2,627,331 reused
keys. The 23.82 GiB apparent packed arrays share extents with their base stores. Exclusive usage was
about 35 MiB during validation. Standard no-library scoring is the intended consumer. It needs the
original signed truth/variant metadata for rank reduction.
[Counted read overlays](experiments/2026-11-25_omni-np_heavy-compact-held.md)

`data/tmp/omni_np_v2_20261124/clean-coverage/` (67 MiB) records the containment closure from
`scripts/omni_np/reclose.py`, the 26 vetoed scans, and the coverage masks for 888,205 scans and 86,543 owners.
`clean-geometry/` (458 MiB) supplies 4,082,597 exact candidate–spectrum counts, of which 142,600 required
new counts. `clean-startup/` (6.9 GiB) stores the one-cycle, 3,077-update native archive consumed by
`scripts/omni_np/fresh.py`. The unchanged-stream continuation's two native EMA checkpoints plus their replay
receipt live under `runs/omni/omni-np/v2-continuation/` (55 MiB). They inherit the V1 acquisition exposure.
`runs/omni/omni-np/v2-clean/` (about 164 MiB) contains the three fixed fresh EMAs, durable live state and
archive receipt. Its final native export is `ema_9627.pt` (26.9 MiB) and its external validation receipt is
`data/tmp/omni_np_v2_20261124/clean-frozen-backbone.json`.
The small JSON reports in the V2 root bind the fixed panel reads, both exact W1 nomination comparisons
and the H1 native-channel and same-ion donor analysis from `scripts/omni_np/readout_transfer.py`.
[Fresh fit](experiments/2026-11-24_omni-np_v2-clean-restart.md) ·
[Continuation](experiments/2026-11-24_omni-np_v2-continuation.md)

`data/tmp/omni_np_v3_20261125/fit/` seals the same 86,543 owners with 887,937 allowed spectra and 294
cumulative copy-veto scans. Its signed component map (14.2 MB) binds the physical donor acquisitions.
`matched-donors-mode/pairs.npz` (2.16 MB) holds polarity-verified, same-formula, same-ion positive pairs,
including 898 heavy/minor contexts, 60,229 other public contexts and 15,891 synthetic contexts. It is
produced by `scripts/omni_np/donor_tape.py` and consumed by the native planner. The matched units use the
rank loss only. [V3 registration](experiments/2026-11-25_omni-np_v3-same-ion.md)
`geometry-mode/` holds exact counts for the V3 roster, with 107,199 keys counted and 3,999,561 reused.
`startup-interleaved/` (7.0 GiB) is its 3,154-step native archive with pairs spread throughout each epoch.
`runs/omni/omni-np/v3-matched/` (164 MiB) holds the live state and three native EMAs from
`scripts/omni_np/fresh.py`, including the final `ema_9627.pt` (26.9 MiB).
`data/tmp/omni_np_v3_20261125/frozen-backbone.json` binds the final EMA and its IsoFormer load proof.
The `omni-v3-matched` score channels from `casmi.omni.evaluate` span the seven fixed NP500, H1, W1 and
z_np packs (79 MiB). Signed native, transfer and nomination reads in the V3 experiment directory consume
these scores. The checkpoint is a research artifact after the fixed promotion read.

`data/tmp/omni_np_v4_20261125/corpus/` (39 MiB) holds the V4 signed positive corpus from
`scripts/omni_np/v4_corpus.py`. It binds the 1,601,698 eligible acquisitions, the 1,591,561-acquisition
source-pure donor view, blocked identity and acquisition lists, and retained acquisition-component map.
`data/tmp/omni_np_v4_20261125/mle-plan/` (6.7 GiB) is the 3,072-update compressed native
precursor tape and signed replay schedule. `scripts/omni_np/v4_likelihood.py` plans, packs and consumes it.
The fixed 16,477-update fit uses `runs/omni/omni-np/v4-mle/`. Its terminal EMA and ancestry receipt,
along with the signed precursor plan, are required to initialize the V4 comparative fit.
`data/tmp/omni_np_v4_20261125/rivals/` (13 MiB) binds 1,037,225 rival occurrences published by
`scripts/omni_np/v4_rivals.py`. The sealed `joint/` recipe, 17 MiB `joint-coverage/` policy and 12 MiB
`joint-donors/` archive bind the source-pure roster to the native planner and matched positives.
`joint-geometry/` records 11,602,317 candidate/scan keys, including 5,264,891 staged for residual matching.
The exact-count staging buffers occupy 34.34 GB and are read by `scripts/omni_np/edges.py count`.
`joint-startup/` (9.1 GiB) stores 5,176 packed native joint updates built by
`scripts/omni_np/run.py stage-fit`. The paired eligibility receipts and independent
`joint-plan-audit.json` are required by `scripts/omni_np/fresh.py`. `final-read-after-recovery.sh`
preserves the registered terminal score and signed read commands during the host GPU outage.
`runs/omni/omni-np/v4-joint/` (245 MiB) keeps the native optimizer state and six fixed EMA publications.
The final `ema_15528.pt` (26.9 MiB) has a verified IsoFormer freeze and holdout receipt in
`data/tmp/omni_np_v4_20261125/frozen-backbone.json`. The seven `omni-v4-clean` score channels and
bindings (109.5 MiB) from `casmi.omni.evaluate` feed the fixed native, attribution and nomination reads
in that experiment directory. The terminal EMA is a research artifact after the failed promotion gate.
[V4 experiment](experiments/2026-11-25_omni-np_v4-two-stage.md)

`runs/omni/omni-np/v5-{control,challengers}/` holds one 26.9 MiB terminal EMA per arm,
plus fit receipts and logs from `scripts/omni_np/v5_readout.py`. Both reuse all 5,176
signed joint updates; the two receipts verify 214 bit-identical frozen V4 tensors.
`scripts/omni_np/v5_intensity.py` reuses the 3,072-update V4 positive tape and saves only
the new head alongside the same inherited V4 tensors in its terminal EMA under
`runs/omni/omni-np/v5-intensity/` (26.9 MiB terminal EMA). The registered score names are
`omni-v5-control`, `omni-v5-challengers`, and `omni-v5-intensity` in the seven existing
evaluation packs (329.3 MiB across the scored tables and bindings).
`data/tmp/omni_np_v5_20261125/` (272 KiB on disk) holds the physical-rival and channel
receipts from `scripts/omni_np/{v5_diagnose,v5_evaluate}.py`, and the held-read launcher
and queue receipts. No new structure, fragment or acquisition store is built.
[V5 experiment](experiments/2026-11-25_omni-np_v5-readout-intensity.md)

The 512-wide likelihood capacity fit in `runs/omni/omni-np/wide-mle/` (397 MiB including
the 98.8 MiB terminal EMA and 297.2 MiB optimizer resume state) replays the exact
same signed V4 MLE tape with `scripts/omni_np/v4_likelihood.py`. Its checkpoint config records
the wider parameters and fixed dose. `data/tmp/omni_np_capacity_20261125/` (76 KiB) holds the real-update profile,
fit and score queue receipts, held scoring launcher, and the paired scope summaries from
`scripts/omni_np/capacity_read.py`. The `omni-v4-wide` FP16 score name addresses the existing
evaluation packs. The two missing `omni-v4-mle` H1 and z_np score bindings are produced from the
unchanged control checkpoint.
[Capacity experiment](experiments/2026-11-25_omni-np_capacity-at-dose.md)

`data/tmp/omni_engine_a_20261125/folds/` (13 MiB) is the signed four-fold recipient route from
`scripts/omni_np/engine_a_folds.py`. `routes.parquet` maps all 1,601,698 eligible V4 acquisitions
to normalized key, physical owner, registered copy root and complement fold. `keys.parquet` maps
240,400 keys to their transitive component representative and fold. The manifest binds every input
and certifies zero external holdout overlap and zero key/root crossings. `fold-strata.json`
reports the existing V4 condition strata by that route. The route is a fold assignment for future
out-of-fold teachers.
`peak-weights.json` measures low-intensity weight on the frozen NP500-right and H1 retained scans.
`fragment-fallback.json` joins those panels' native packed fallback flags to V4's fixed likelihood rival pairs.
Their builders and input bindings are in the same experiment directory.
`runs/omni/omni-np/engine-a-frozen/ema_15528.pt` (26.9 MiB) is the fixed score variant from
`scripts/omni_np/engine_a_arm.py`; its binding signs the original terminal V4 tensors and the .5
conserving intensity coefficient. No new weights are fit. The `omni-a-bilateral` scores use the
existing seven packed evaluation tables.
[Engine A experiment](experiments/2026-11-25_omni-np_engine-a-conserved.md)

`data/tmp/omni_engine_a_20261125/heavy-support/` (224 KiB) holds the native-edge-verified NP500/H1
heavy pair support audit from `scripts/omni_np/heavy_support.py`. Its manifest binds the selected raw
acquisitions, native geometry and derived pair, scan and grouped weights. The result is a fixed-pair
coverage read with no new shared structure or spectrum store.
[Heavy fragment support](experiments/2026-11-25_omni-np_heavy-fragment-support.md)

`runs/omni/omni-np/pathways-{early,late}/` stores the two 26.9 MiB terminal EMAs
from `scripts/omni_np/v5_intensity.py --head {early,late}`, preserving the original V4 tensors
and adding the 2,192 fitted pathway weights. The signed optimizer and scan-dose receipts accompany
each model. The 368 KiB prefix `data/tmp/omni_pathways_20261125/` holds profiles, queue receipts,
held results, and the pathway and energy opportunity censuses. The score names `omni-pathways-early` and `omni-pathways-late`
address the existing seven evaluation tables.
[Conditional fragments](experiments/2026-11-25_omni-np_conditional-fragments.md)

`runs/omni/omni-np/engine-a-bright/ema_15528.pt` (26.9 MiB) reuses frozen V4 with the
conserved .5 linear-intensity coefficient and the fixed brightest-unmatched-ion veto.
`scripts/omni_np/engine_a_arm.py --bright` signs the original tensor and score binding.
The 140 KiB prefix `data/tmp/omni_bright_20261125/` holds the launcher, queue receipts,
paired held results, and the exact-R diagnostic. The `omni-a-bright` score uses the same evaluation packs.
[Bright ion absence](experiments/2026-11-25_omni-np_bright-absence.md)



`data/tmp/omni_np_kin2_gap_20261125/` (428 KiB) holds digest-bound training-exposure and paired rank
receipts for the historical Kin2 lineage and sealed V1–V3. `scripts/omni_np/kin2_audit.py` replays the
historical optimizer streams against their saved digests and projects the registered copy graph.
`scripts/omni_np/kin2_read.py` consumes the exact W1 and NP500 rows and stored channels.
`eval/np500-db/{right,perm}/scores/kin2-mle-fp16*` in the fixed Omni-NP evaluation root (26 MiB total)
are the two likelihood-only ancestor reads over 303,162 rows per arm, produced by
`casmi.omni.evaluate score`. [Kin2 gap audit](experiments/2026-11-25_omni-np_kin2-gap.md)

## Unified IsoFormer Stage 3 inputs

The Stage 3 training builder `scripts/iso_unified/lists_s3.py` binds metric keys, physical scans, direct-parent edit products, precursor formula windows, ABSENT targets and nullable evidence. The series-qualified release under `data/tmp/iso_unified_20261124/lists-s3-strict/` has 20,658 bags, 861,758 candidate rows and 54,996 distinct scans. Its 40,893 direct-parent edits pass registered product-series checks. `scripts/iso_unified/switch_pack.py` adds 1.21 GB of physical extents under `switch-pack/` and preserves the original kmine2 row prefix through a reflink. `scripts/iso_unified/geometry.py` seals the 2,313,136 exact candidate–scan counts. The old `lists-s3/` ledger is invalid for training and supplies audit evidence and deterministic prefix count reuse. [Ancestor audit](experiments/2026-11-24_iso-unified_lists-s3-ancestry.md) · [Product series](experiments/2026-11-24_iso-unified_edit-series.md)

`eval/` (45 MiB) stores frozen W1 union-128, NP500 and H1 full and constrained model views. `scripts/iso_unified/evaluate.py` binds original candidate, formula, truth and acquisition identities and reads matched score receipts. NP500 masked pairs share the same rival rows and spectra. `scorer-input-v2/` binds the label-free model rows to counted packed evidence and raw peak counts. `scripts/iso_unified/score.py` stages those inputs and calls the Stage 3 scorer. [Evaluation protocol](experiments/2026-11-24_iso-unified_held-slate.md)

`w1-packed/` (13 GiB) projects 351,632 frozen union nominations into a single counted store through `scripts/iso_unified/pack_w1.py`. It preserves original acquisition IDs, maps every candidate to its source packed drawing, and reuses byte-identical graph aliases and existing edge counts. It supplies whole-query shared Omni/IsoFormer serving and matched Stage 3 evaluation. [Projection](experiments/2026-11-24_iso-unified_w1-packed.md)

`serve/` (1.4 MiB) contains the frozen NP500 K64 physical nominee keys and the original FP16 profile receipts. `RETRACTED.json` marks the 24,787 joint scores and the serving qualification as withdrawn after the Stage 2 padding audit. The sealed candidate keys can be reused for a fresh read. [Serving record](experiments/2026-11-24_iso-unified_serve-shared.md)

`serve/w1-k128-qual.parquet` and its receipt bind 65,416 frozen nominees over 512 counted W1 queries for whole-query K128 profiling. `w1-recovery/` holds the exact 2,750-query reach and loss-stage audit (193 KB). `scripts/iso_unified/w1_recovery.py` replays fixed-budget and append-only nomination and binds catalogue, historical pool and writer witnesses. [K128 profile](experiments/2026-11-24_iso-unified_serve-k128-throughput.md) · [Recovery audit](experiments/2026-11-24_iso-unified_w1-recovery.md)

`w1-pair/` contains four- and five-reader K128 slates and their independent `eval/` and `evidence/` receipts. `scripts/iso_unified/w1_pair.py` reflinks the counted W1 prefix into `shared/` and appends 1.12 GB of cached graph payload. The common store holds 378,611 candidate draws and 926,700 counted instances. Each scorer view retains all 2,750 bags and 351,632 candidate rows at K128. [Paired W1 read](experiments/2026-11-24_iso-unified_w1-pair.md)

`data/tmp/codex_s1_rescue_20261126/` holds a 3.8 MiB W1 nomination ledger and signed equal-K physical amendments, 224 KiB of H1/NP500 primary parent and cutoff audits, and 80 KiB of full-shelf W1 replay. `scripts/iso_unified/s1_rescue.py` and `s1_rescue_held.py` read the original stores and score tapes. `s1_rescue_replay.py` consumes the W1 amendment, sealed parent and frozen C3 actions. The ledgers describe an offline evaluation and carry no new model scores. [Stage-1 rescue record](experiments/2026-11-26_codex-s1-rescue_nomination-autopsy.md)

### W1 ranker feature-family autopsy

`data/tmp/w1_autopsy_20261125/` binds the 351,632 W1 K128 candidates to the
archived `mk` rank matrix and 2,750 query bags. The 7.8 MiB `stage/` contains
the immutable refit plan, exact physical ordinals, query ledger and V2 rank
read. `stage-identity/` (7.8 MiB) extends the read with matching keys from the
signed R4 donor roster. `stage-v3/` (7.9 MiB) adds the matched diagnostic V3
score ranks. `scripts/w1_autopsy/report.py` builds these without copying
structure, acquisition or feature tensors. `refits/` (213 MiB) holds one ordered K128
score vector and fit receipt per 300-round family intervention, built by
`scripts/w1_autopsy/refit.py`. `archive-check.json` proves direct replay of
the three reused boosters. `scripts/w1_autopsy/collect.py` binds those inputs
and writes `family/` (488 KiB) and the complete `family-complete/` (640 KiB)
with the V3 read and both query guards.
`pilot-threaded/` (18 MiB) and `pilot-read/` (196 KiB) keep the
resource probes and interim receipt cited by the refit experiment.
[Cell ledger](experiments/2026-11-25_w1-autopsy_cell-gap.md) ·
[Feature-family refits](experiments/2026-11-25_w1-autopsy_family-refits.md)

`slate-geometry/` (42 MiB) reuses the same stage tables by symlink and keeps
five exact W1 refit score tapes with a family/cell analysis for both copy guards.
`scripts/w1_autopsy/slate_geometry.py` binds the new selectors to the archived
matrix. `forward-complement/` and `forward-complement-sealed/` (264 KiB each)
keep per-query ranks and paired reads over both V3 R4 and native forward
columns and the fixed-score OOF forward mix. `scripts/w1_autopsy/forward_complement.py`
gathers three signed mmap columns at the same 351,632 ordinals and fits no
new model. [Geometry split](experiments/2026-11-25_w1-autopsy_slate-geometry.md) ·
[Forward complement](experiments/2026-11-25_w1-autopsy_forward-complement.md)

`route-evidence/` (44 MiB) links the original signed slate, adds five exact
300-round score tapes and compares their paired rank contribution with the
retrieval-off fit. `scripts/w1_autopsy/route_evidence.py` stages the selectors
and `scripts/w1_autopsy/route_read.py` binds the final read. `donor-edit-alignment/`
(516 KiB) holds the formula-exact witnessed routes, candidate/owner counts,
97 query ranks and two consensus reads from the signed W1 R25 archive.
`scripts/w1_autopsy/donor_edit_alignment.py` uses the shared edit and metric
key caches, and `scripts/w1_autopsy/donor_edit_read.py` reuses the signed
witnesses and existing Morgan values. [Count refits](experiments/2026-11-25_w1-autopsy_route-evidence.md) ·
[Measured donor alignment](experiments/2026-11-25_w1-autopsy_donor-edit-alignment.md)

### IsoFormer Stage 3 kinetic unfreezing

`data/tmp/iso_unfreeze_20261124/projection.json` binds the strict S3 bags and measured member rows
to 13,637 positive fit and 807 formula-disjoint development bags, with a 31-row development-key
veto on fit rivals. `casmi.isoformer.stage3` builds the receipt and reads the original graph and
spectrum stores. `one-epoch-plan.pt` (6.4 MiB) holds 6,846 fit and 404 development native batches, signed
to the strict roster and its edge geometry. `scripts/iso_unfreeze/matched.sh` passes the same plan to the
frozen and unfreeze arms. [Profile protocol](experiments/2026-11-24_iso-unfreeze_matched-bf16-profile.md)

`held/` under the same experiment root stores the fixed np500, W1, H1 and clean-z candidate and
acquisition joins built by `scripts/iso_unfreeze/held.py`. The native graph, spectra and kinetic
geometry arrays are shared by reference. Large source tables use query-intact batches. The stage
manifests bind the original candidate roster and each shard's physical list. The current W1
and H1 scorer views are `held/w1-copy-sharded/` (15 MiB of projected tables and receipts,
350,480 drawings) and `held/h1-formula-sharded/` (3.3 MiB, 76,600 drawings). W1 withholds nine
signed acquisition-copy-linked query sources. H1 binds exact candidate formulas independently
of the physical drawing identifier. The CPU `*-layout.json` receipts hold one native capacity
plan per held panel and at most 20 KiB each.
`runs/isoformer/iso-unfreeze_20261124/{none,top-gnn}/` holds resumable and averaged checkpoints
written by `casmi.isoformer.train` on the fixed plan. `scripts/iso_unfreeze/score_held.sh` reads
both final EMA receipts before submitting a held score. Each scored shard is signed under
`data/tmp/iso_unfreeze_20261124/scores/` for the paired rank read.
[Matched fit and read protocol](experiments/2026-11-24_iso-unfreeze_joint-kinetic-axial.md)

The donor-centred continuation uses `data/tmp/iso_unfreeze_donor_20261125/`. Its
`geometry/` records the 3,124-update donor cycle, shared Stage 3 geometry and exact count
deficit. `count/` stages the 208,896 uncovered physical pairs (1.38 GB mmap) for the
GPU counter. The final `count/edges.npz` and the 3.6 MiB donor plan and 114 MiB
Stage 3 plan in `exact/` feed both co-trainer arms. The Stage 3 plan excludes mapped
molecular and spectrum stores from serialization.
`np500/` binds the same two 43,359-row held views to the clean Omni-NP V2 initializer
and the native Stage 3 bag adapter. Molecular and spectrum arrays are shared by reference.
`np500-scores/` retains four fixed-EMA scored views, their signed receipts and the
per-query exact-key rank read (3.9 MiB) from `donor_held.py` and `held.py`.
[`donor_plan.py` workflow](experiments/2026-11-25_iso-unfreeze_donor-centred-joint.md)

## Guarded Spec2FP inputs

`data/tmp/spec2fp_20261124/population/` (11 MiB) maps 1,626,517 eligible fit scans and 2,540 internal selection scans to the existing isotope-aware WPack2 128-peak acquisition and molecule rows. It stores only physical and archive ordinals, true retained-peak counts and sampling strata. `scripts/spec2fp/population.py` binds the simdata v2 fit and selection artifacts and verifies the analog-ctx exact-key, series and copy exclusions. [Population audit](experiments/2026-11-24_spec2fp_guarded-inputs.md)

`internal-selection/` (43 MiB) adds the 11,355 signed internal scans absent from the shared archive. `scripts/spec2fp/selection.py` builds four-alternative subformula annotations, physical acquisition fields and row locators. Its union with `population/selection.parquet` covers all 13,895 selection scans, with zero fit identity overlap. The Spec2FP calibration and evaluation protocol consumes both stores. [Calibration inputs](experiments/2026-11-24_spec2fp_internal-calibration-inputs.md) · [Reader protocol](experiments/2026-11-24_spec2fp_formula-residual-reader.md)

`resident-fit/` under `data/tmp/spec2fp_20261124/` (1.4 GiB) stores 703,036 measured scans with at most 64 ranked peaks per scan, 247,622 physical target owners, and 4,085 audited contrastive lists. `scripts/spec2fp/pack.py` selects at most three acquisitions per owner and stratum and writes compact arrays for `scripts/spec2fp/train.py`. `data/cache/rdkit-*/spec2fp-morgan1-1024-maccs167/` holds the additional families in SMILES-keyed CSR for training and candidate scoring (50 MiB after the fit pack, 654 MiB after the held panels). Corpus inverse dimensions and shared Morgan r2 are read from their existing stores. [Pack audit](experiments/2026-11-24_spec2fp_resident-fit-pack.md)

`fit-r1/model.pt` (34 MiB) binds the fixed 16,384-update checkpoint to the verified resident pack. Its sibling `fit.json` records the optimizer, actual scan composition and resources. [Fit](experiments/2026-11-24_spec2fp_resident-fit.md)

`eval/` (4.2 GiB total) stores signed bit targets and compact acquisition blocks for the 766 internal identities and the frozen H1, np500, W1 and clean-z rosters. H1 and W1 carry one hypothesis per exact candidate formula and query. np500 stores right and archived permuted blocks for the same candidate list. `np500-shuffle-lanes.json` binds exact physical acquisition boundaries to the np500 pack for the within-acquisition peak association control. `scripts/spec2fp/score.py` consumes these packs and produces per-candidate scores under `scores-{small,large}/` for `scripts/spec2fp/report.py`. [Packs](experiments/2026-11-24_spec2fp_held-roster-packs.md) · [Gates](experiments/2026-11-24_spec2fp_held-ranking-gates.md)

The v2 sidecar under data/tmp/spec2fp_20261124/v2-lists/ (4.1 MiB) adds 58,457 fit-only measured same-formula lists to the 4,085 native hard lists. scripts/spec2fp/v2_lists.py reads signed physical scan and structure roles, uses cached Morgan r2 to order rivals, and writes only existing fit bit-bank ordinals. v2-controls/ (4.1 MiB) binds the measured np500 association audit and a mass-scrambled query grid to the original candidate roster. scripts/spec2fp/v2_controls.py builds it and scripts/spec2fp/score.py reads it. [V2 inputs](experiments/2026-11-24_spec2fp_v2-inputs.md)

The v2 checkpoint (104 MiB) is under data/tmp/spec2fp_20261124/v2-fit/model.pt. It binds the expanded lists and the verified resident bank. v2-scores/ (111 MiB) holds the calibrated scores for the same four signed evaluation candidate files with both np500 perturbation controls, and v2-gates.json holds the paired read against the v1 scorer. [V2 fit](experiments/2026-11-24_spec2fp_v2-fit.md) · [V2 gates](experiments/2026-11-24_spec2fp_v2-held-gates.md)

## Training candidates for the independent judge

`data/aligned/hardneg/v1/rounds/<iteration>/` stores the measured training bags and competing structures that a writer, catalogue search or judge discovered for each bag. `bags.parquet` identifies the target structure and ordered **array positions** in `data/corpus/spectra_store`. A provider's `spec_id` is a separate identifier. `negatives.parquet` retains the physical spelling, competition key, source, producer, rank and any signed judge margin. Its optional native formula records the hypothesis under which the sequence was scored. The chemical formula and graph ID have separate fields. The first round stores the forbidden target keys and physical scans, including registered spectral copies. Each manifest binds its parent, input artifacts and immutable output files.

Read `casmi.hardneg.training_bags` and `training_pairs` at explicit iterations for one true structure and one rival per distinct competition key. Use `observations` to recover every retained origin and drawing. `scripts/hardneg/judge.py` adapts these rows to the graph judge and the c2-rank native per-token `PairTable`. Initial producers are `scripts/hardneg/own.py` (actual c5 own-spectrum draws) and `retrieval.py` (same-formula isomers and v7 structural edits seeded using the labelled training owner). `python -m scripts.hardneg.loop bootstrap` publishes the signed initial sources. Its `propose` command ingests new writer/search discoveries on registered bags and `refresh` accepts an independently scored candidate pool, retaining rivals tied with or above the scored target. Use the corresponding `proposal_binding` or `score_binding` at the producing end to bind weights, data and training snapshot. An attempted generator bag with zero outputs has no observation in a later discovery batch.

`data/tmp/c2rank_20261119/discriminative/fit_v1/` is the signed input for the paired c2 continuation.
It packs 1,024 measured TRAIN bags with 1,024 truths, 14,620 same-formula catalogue rivals and 16,213
own writes. Every list has at least one rival. The selected order comes from the signed retrieval reservoir
and own-write rounds 2/3, with at most 16 keys per origin. The exact drawing keys are joined to
`c2rank_first128_r2_guarded/lexical_fill_v1` publication `63fecd32…fdeef` before selection. All 26 repaired
drawings are eligible in the pre-cap input pool, and four appear in the ordered fit lists with byte-identical
token sequences. `bags.parquet` binds acquisitions, `pairs.parquet` binds origin and spelling indices, and
`sp_tok.npy` with `sp_off.npy` is a compact ordered export of shared literal spelling cache values. The
[builder](../data/tmp/c2rank_20261119/discriminative/fit_rows.py) uses the existing Astra literal cache helper.
`binding.json` records all source and output hashes. Pack build used 2.28 CPU-s and .321 GiB anonymous peak.

The same `discriminative/` directory retains the frozen audit and read bindings, FP32 bucket profile, and the
two final 512-step checkpoints (203 MiB each). Each origin/control/treatment read writes raw finite q on the
1,347,720 archived listed requests within 1,371,319 raw database rows, plus a scalar fused-order export for
935,017 compatible fixed .510 slots. The raw and slot tables are about 18 MiB each per arm.
`*_pairs.parquet` holds 34,466 complete ordered native/donor bag requests and formula-only scores on 5,567
distinct endpoints, using Astra's frozen physical token and acquisition bindings. `control64/` holds the separate
signed internal continuation read of 1,611 physical candidates across 64 bags.
[Continuation, bindings and audit](../scripts/c2rank/discriminative.py) and
[matched reader](../scripts/c2rank/discriminative_read.py) produce these artifacts. Astra's placement runner and
[paired report](../scripts/c2rank/discriminative_report.py) write `result/`, with issued keys, per-query ranks,
C2/C3 crossed cells and formula-cluster mechanism contrasts. The untouched 118-peak FP32 read adds the
same raw and slot tables under `origin118_*`, and `result/quota_precision.json` records the paired quota
and matched-quota read-path effects. `result/calibration/` retains the three CPU-only held-out
scalar exports (54 MiB combined), sealed fold weights and Astra placement.
`result/loss_gradient_probe.json` records CPU loss components and parameter-gradient norms on
two intact fit minibatches at the origin and listwise endpoint. The CPU coverage receipt for the reciprocal-isomer proposal is
[protected_blocker_pair_supply.json](../data/tmp/c2rank_20261119/protected_blocker_pair_supply.json).
It binds 44,252 TRAIN scans, counts class-exposure proxies and gives same-formula and strict
matching support by role and source. [Builder](../scripts/c2rank/blocker_pair_supply.py).
[Peak extents](../data/tmp/c2rank_20261119/protected_blocker_peak_extent.json) compares released
and uncapped source-clean peaks and decoder token lengths. It projects only cap-hit raw scan rows
from competition TRAIN while preserving the corpus cleanup rule.
[Extent builder](../scripts/c2rank/blocker_peak_extent.py).

Inputs to round zero live in `data/tmp/hardneg_20261120/`. The 11,904 allowed bags and 61,503 train-spectrum rows are bound in `own/registry_v2`. The 1,014-bag writer slice occupies 0.34 MiB of retained observations plus 0.58 MiB of physical token and native score bindings in `own/pilot_512`. The W1 search and catalogue input contains 196,938 observations on 11,733 bags. `retrieval/pool.parquet` stores the 15 MiB signed reservoir for independent rescoring, including all candidates retained at its full sampled depth on 1,014 bags. Consumers are `scripts/hardneg/fit_cached.py` and the graph and token judge adapters. The source manifests bind the original contests, checkpoints and veto policy. The v7 search source supplies real training alternatives from seeds selected using the owner fingerprint. Both historical archives injected their positive row after removing the target from nominated alternatives. Their source columns describe training origins and cannot identify which sources would have nominated a target at serving. For c2-rank or physics training, use the stricter formula split in [c2rank/split.json](../data/tmp/hardneg_20261120/c2/draw_split/c2rank/split.json), which also binds the five-fold assignment. It admits 8,542 of the 11,904 bags and 739 of the matched pilot. Reuse stored spelling bytes with the original vocabulary. A spelling new to the native reader is resolved in the optional `hardneg/v1/spellings/literal-v1-<vocab SHA>/` cache by `scripts/hardneg/judge.py`.

Rounds zero and one are materialized under `data/aligned/hardneg/v1/rounds/`, at 8,435,113 and 117,231 bytes. Their manifests bind 207,770 origin observations and 861 selected judge errors respectively. `data/tmp/hardneg_20261120/judge/measured/` holds the immutable fit/split, scored pool, matched random control and usage receipts. [First measured cycle](../data/tmp/hardneg_20261120/judge/measured/RESULT.md)

`scripts/hardneg/curriculum.py prepare` projects those three fits onto the signed c2-rank training embargo. Its `data/tmp/hardneg_20261120/judge/curriculum/v1/` contains 576 original spectrum bags, 6,372 unique physical pairs, their graph SIDs, original token bytes, formula folds and per-arm selection in 1.59 MiB before the native read. The c2-rank Judge consumes the same frozen C2 token terms across all arms. [Selection, model input contract and evaluation](../data/tmp/hardneg_20261120/judge/curriculum/RESULT.md)

Production c2 training proposals live in `data/aligned/hardneg/c2_own/v1/first128/` (14,004,854 bytes). The 128 immutable bag IDs and physical scans map to 65,536 ordered raw paths, chemistry and native-rank tables built by `scripts/hardneg/{c2,c2_ordinals,c2_publish}.py`. Round 2 in the candidate ledger binds the complete native producer and 14,295 allowed negatives. The first physics subset and its per-prefix price live at `data/tmp/hardneg_20261120/physics/first128/` and use the shared molecule-record store, native hypothesis, chemical formula and physical scan IDs. The native Judge side is `data/aligned/hardneg/v1/sides/c2rank_first128_r2_guarded/`, signed by its `side.json`. The earlier `c2rank_first128_r2/` carries a retirement notice. The guarded side excludes the union of 10,435 held identities before training. Its independent catalogue table retains the original nominations and explicitly marks three that were removed after issuance. [Native adversarial store](../data/aligned/hardneg/c2_own/v1/first128/producer.json) · [Physics cohort](../data/tmp/hardneg_20261120/physics/first128/price.json)

`data/aligned/hardneg/v1/sides/c2rank_first128_r2_guarded/lexical_fill_v1/` holds the supplemental native C2 token scores for 26 sulfur rivals and the row map for all 23,399 issued (bag, key) pairs. The 19 signed files and their publication receipt total 1,021,542 bytes. `scripts/hardneg/respell.py` binds alternate spellings to the original first128 decoder trajectories, competition keys and graph IDs. The frozen C2 reader scores those spellings against the original ordered acquisitions and supplied formulas. The c2-rank consumer `scripts.hardneg.fill_read.filled_pair_table(side, side / "lexical_fill_v1", device)` combines the 26 reads with the 23,373 original reads. Of 128 attempted TRAIN bags, 123 contain an issued truth and provide 22,149 rows for listwise training. The five misses remain in the evaluation denominator. SHA-256 of the primary and supplemental native read receipts is `9b422c3549b777240836bc5a68edbafc5725a6197c129dd6ec6de21ba94fdcc7` and `b034ec7891cb6657d2705e6f28eb1e0120b7b7f7ea426671e6afa90e3e5af3f7`, respectively. The publication receipt signs the token bytes, offsets, row map and per-bag results. [Publication and checksums](../data/aligned/hardneg/v1/sides/c2rank_first128_r2_guarded/lexical_fill_v1/publication.json) · [Consumer contract](../data/tmp/hardneg_20261120/judge/INTERFACE.md)

The measured-reference fidelity study in `data/tmp/toys_20261119/astra/challenge_reference_fidelity/` binds 35,100 original two-energy panels and their 196,761 pairwise contests in `reader/`. The first fixed sample retains 160 whole panels. `simulation/` holds f0 step-4737 expected spectra and a 300-ion sensitivity. `fwdv2/` holds 3,006 query- or standard-conditioned spectra from the native fwd-v2 checkpoint, with rendered peaks in its 3.1 MiB `spectra.parquet`. Both use 682 molecule graphs and preserve the 1,945 original-condition and 2,025 query-condition requests. The builders are `reader/bind.py`, `simulation/{prepare,generate,publish}.py` and `fwdv2/run.py`. `reader/{cosine,assay}.py` produces physical scan-level cosines, full-list RR, paired source/CE summaries and Tanimoto-band contributions. [Study and source receipts](../data/tmp/toys_20261119/astra/challenge_reference_fidelity/reader/RESULT.md)

The native full-list simulation is registered under `data/tmp/toys_20261119/astra/challenge_native_sim/`. `binding/roster.parquet` represents the 1,438,979 issued slots on 2,750 queries and `binding/acquisitions.parquet` the 6,759 original ordered acquisitions. The f0 first64 output `f0/64/physical_scores.parquet` (497,121 B) holds 91,832 physical cosines. The two 43,674,752 B `centroid_{mz,amplitude}.npy` arrays use the 85,302 rows of `f0/64/laws.parquet`. Read `f0/source_binding.json` and `f0/receipt.json` for the maintained source and checkpoint. `scripts/toys/native_physical_cosine.py` implements the shared physical reader. `v2_exposure/training/exposure.npz` (1.0 MB) records the original optimizer sampler replay. `v2_exposure/{acquisitions,copy_links,queries,cohorts,rivals,ranked_physical,measured_record_equivalence}.parquet` register the measured selection/copy status and physical rival input identity for every issued list. The 27.1 MB rival table and 18.0 MB physical table preserve the distinction between a trained chemical identity and native input-array parity. Their builders are `v2_exposure/{bind,outcomes,record_equivalence}.py` plus `training/replay.py` and `physical/{bind,permutation}.py` under that directory. They feed the keyed full-denominator rank tables. [Study and schema](../data/tmp/toys_20261119/astra/challenge_native_sim/binding/RESULT.md) · [Exposure and receipts](../data/tmp/toys_20261119/astra/challenge_native_sim/v2_exposure/RESULT.md)

For physics training, `data/aligned/hardneg/physics/v1/first128/binding.json` signs the complete native c2 prefix-128 and prefix-512 rosters (122 supported TRAIN bags each), graph IDs, native conditions, exact acquired views and candidate provenance. `scripts/hardneg/physics.py` builds them against the shared molecule-record store. The separate 64 disjoint TRAIN control formulas are signed by `data/tmp/hardneg_20261120/c2/draw_split/controls/split.json`. The node feeding c2-rank's mined comparison is `data/tmp/hardneg_20261120/judge/curriculum/v1/`, built with `scripts/hardneg/curriculum.py`; its graph rows and paired base/mined/random selection masks bind 6,372 unique pairs on 576 training bags and 2,943 actual spectra. [Complete physics cohorts](../data/aligned/hardneg/physics/v1/first128/binding.json) · [C2-rank training arms](../data/tmp/hardneg_20261120/judge/curriculum/v1/manifest.json)

For the larger physics fit, `data/aligned/hardneg/physics/v1/{fit256,control64}/` holds separate immutable fit and internal validation banks (2,321,282 and 660,619 bytes). `scripts/hardneg/physics_tier.py` assembles supported shared F0 records on 256 of the first 263 registered fit owners and 61 of the fixed 64 control owners. Each cohort preserves all attempted owners and ordered scan conditions. The fragment-bank consumer reads `adaptive/roster.parquet` and its adjacent `usage.json`. [Fit receipt](../data/aligned/hardneg/physics/v1/fit256/binding.json) · [Validation receipt](../data/aligned/hardneg/physics/v1/control64/binding.json)

The first expanded physics fit and independent controls are `data/aligned/hardneg/physics/v1/{fit256,control64}/` (2.32 MB and 0.66 MB). Each `binding.json` signs the complete attempted denominator. `adaptive/roster.parquet` selects the measured candidate/graph/scan rows used by the physics trainer. `scripts/hardneg/physics_tier.py` joins independently replayed raw prefixes to complete physical representations. The first 263 attempts provide 256 trainable bags and 61 of the frozen 64 controls qualify for independent evaluation. [Fit](../data/aligned/hardneg/physics/v1/fit256/binding.json) · [Independent controls](../data/aligned/hardneg/physics/v1/control64/binding.json)

The .510 replay's frozen full-reference entropy index is shared by the H1 and pipefast readers at `data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/w1/entropy_reference/`. It contains 1,508,717 positive and 549,257 negative native high-resolution spectra, 25 files / 2,024,613,362 bytes. The builder `h1/w1/publish_entropy.py` projects the frozen high-resolution reference population from the existing entropy arrays and verifies the shipped W1 structure and spectrum row IDs. Read the per-polarity directories with the released `casmi.analogs` API. H1's molecule fingerprints and graphs use the shared RDKit-versioned `fp_morgan3-4096_ap2048_tt1024` and `molgraph_a9_b3_max128` stores. [Index source and file hashes](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/w1/entropy_reference/complete.json) · [Shared structure stores](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/SHARED_CACHE.json)

## Where to read a per-structure value

| value | definition | read it from | do not |
|---|---|---|---|
| drawn graph: element, H, charge, bonds and type | stereo removed, no tautomer search | DB rows: `data/e2s/pack` `g_atom`/`g_bond` by store row (90.4M). Other structures: `e2s_graphs_drawn_max96` by SMILES. **Superseded** by `graph_drawn_a9_b3_387346d8e26b` (`casmi.structure.graph`, below; built 2026-11-12, every DB row by sid) **V**; old stores stay until their readers migrate (step 5) | parse the database again |
| atom and bond features, 9 + 3 (`molstore.atom_features`) | drawn | `molgraph_a9_b3_max128` (47.3M SMILES) or `molstore_k3_*` `atom_feat`/`bond_feat`. **Superseded** by `graph_drawn_a9_b3_387346d8e26b` (H and charge unclipped; `structure.graph.clipped` gives molgraph's form); `mol_cache()` and the legacy inverse graph cache fill misses from it when the canonical database build is present. With a mounted snapshot, inverse packs covered rows and writes all misses into the writable legacy cache **V** | derive them from pack arrays: hybridisation and conjugation agree on 99.8 % of rows only, and records need RDKit's bond order |
| canonical-tautomer graph | the metric's tautomer | `e2s_graphs_taut_max96` (**removed 2026-11-12**). No reader: E2S reads rows as drawn and `casmi.e2s` has no tautomer path (2026-11-12) | extend it (7-15 ms per row) |
| bond-cleavage fragments (k ≤ 3) and their formulas | drawn graph | `molstore_k3_f8192_*` by SMILES (14.5M) | enumerate again for a row the cache holds. Enumeration is numba over (element, H, bonds): from pack arrays it needs no RDKit |
| skeleton, certificate digest (`casmi.structure.skeleton.skeleton_of`; definition tag `SKELETON = "certificate-v2"` since 2026-11-21: heavy atoms and bonds with every bond to a metal cut, as the standard InChI disconnects them (`casmi.structure.inchi.METAL`), so every structure of one metric key has one skeleton. `certificate-v1` kept metal bonds and split 6 of the 796,000 multi-member key groups of `metric_keys_s14` (26 rows bonded to Na or Au; 0 split under v2, all 1,830,873 rows checked, `data/tmp/cpufast_20261121/prof/verify_skeleton.log`) **V**. No v1 store holds a bond to a metal (graph store and DigestStore: 0 of 100,766,419 rows; corpus, library: 0), so `check_skeleton` reads v1 stores as v2 (`SAME_AS`); recorded by every store of skeletons and checked by every reader: `IsomerStore` (store meta and masks manifest), `Pack`, reach rows' inputs via `kgroups.Reach.check`, `DigestStore`; a mismatch raises) | heavy atoms and bonds, exact; RDKit's ElementGraph hash where a certificate is refused | DB rows: `data/e2s/isomers/skel.npy` (installed 2026-11-12 from the DigestStore; equal to it on all 90.8M rows) **V**, the pack's link to it. Every structure by sid: `casmi.structure.digests.DigestStore`, `graph_drawn_a9_b3_387346d8e26b/digests_793d0874df4c/` (v2 code: a reflink copy of `digests_910c9be1810a/` by `scripts/cpufast/skeleton_v2.py`, which proves no row has a bond to a metal and re-digests 1M rows under the new code; the pack records the new code in `identity.equal_under`; old-code branches keep reading `digests_910c9be1810a/`, built as `digests_35161c1b5981`, renamed when the code digest changed in the unparsable branch only, which no row took) **V**; a tautomeric duplicate's is its representative's (375,584 checked: 0 disagree) **V**. Structures of no DB row: `digests.skeletons(smiles)` (ids by `sids`, appending what the stores lack; the DigestStore is dense by id, so it is digested through the largest id asked, not past it); the 910,192 listed evaluation structures outside the store have sids since 2026-11-12 (job 19897; graph_drawn and DigestStore 91,731,933 rows) **V**; the backlog other paths drew without digests (6,392,172 rows) was digested 2026-11-19 by the streamed `extend` (mlq 21509: 0.196 CPU-h, 129 s, anon peak 0.71 GB; 3,000 sampled skeletons equal `skeleton_digest`; graph_drawn and DigestStore 98,581,719 rows) **V** | parse with RDKit per SMILES and compare with these: a per-SMILES skeleton is `skeleton_digest`, equal by test but not checked against the tag |
| skeleton, RDKit `ElementGraph` hash (blake2b → uint64), **retired** 2026-11-12 | heavy atoms and connectivity; parts tautomers RDKit cannot sanitise alike (3 classes in the masks) | none: `skel_elementgraph.npy` and `masks_elementgraph_20261111/` were deleted 2026-11-12 (lead-approved, after reach 19899/19900 and kgroups 19920 passed on the certificate masks) | read it: no reader is left, and the tag check refuses a store or masks of it |
| metric key (stereo-free, tautomer-canonical InChIKey14) | `chem.metric_key`: 3-6 ms for catalogue rows and truths, 19-36 ms for edit, draw and crossover products, 87 ms for peptide-like rows (mean CPU; 90% of it tautomer enumeration, ~.6 ms a tautomer, up to ~1 s where RDKit's 1,000-tautomer or 1,000-transform limit stops it; `data/tmp/keyfast_20261121/profile_times.parquet`) **V** | `metric_keys_s14` via `chem.metric_keys(smiles, workers)` (S14 array) or `eval.candidates.metric_keys` (DataFrame) (35.0M SMILES); `isomers/key` (3.0M DB rows in shared formula and skeleton classes); the `key` column of corpus, library and decoy tables | call `metric_key` per row over a list (`chem.metric_keys` keys it once, project-wide); key every row where keys are only compared with some targets' or with each other (`chem.keys_sharing`, `chem.key_duplicates`: stored keys read, then only the rows whose text composition and ring count (`structure.composition`) and then skeleton can match are keyed, exactly as keying every row answers); key by a canonical SMILES or another spelling than the one given (not proven exact); cap the enumerator (256 or 500 tautomers changed 74 or 38 of 2,089 limit-reaching keys, and 1 of 2,089 that complete) |
| standard InChIKey14, formula, mono mass | drawn | DB rows: `db/structures.parquet`, `isomers/ik14.npy`. Products: `identities` | |
| identity digest, drawn (`products.database_identities`[0]) and tautomer ([1]) | certificate | drawn, every DB row: `data/tmp/datacore_20261112/digests/identity.npy` (interim) **V**; stable: `DigestStore.identity` (a duplicate's is its own drawing's, equal to its representative's on 3 of 375,599 rows; equal to the interim on every row) **V**. Tautomer: the tautomer-digest store, reach `skeletons/identities_v1` (`reach.read_identities`: row i64, drawn u64, canonical u64; `manifest.json` names the store build; rows of another build, or of none, are refused). Extended lazily, once ever a row, by each rows build for the rows its products' skeletons reach (1,576,991 rows, 28 MB, after the full v6 build); read by the rows builds and by serving (`reach.serve(..., identities=)`, `ServedRows`), which makes a row it lacks once a process. Not made for every row: 3,000 uniform rows take 5.5 ms each (median 0.9, p99 126, max 957), ~140 CPU-h for 90.8M, against ~0.025 CPU-s a served query. Kept in the definition: 3.2% of parts_c owner-list database hits (11,101 of 350,743) and 2.0% of decoy-list hits (1,015 of 50,521) match only as the row's tautomer | `DigestStore.identity` equals reach's stored drawn digest on all 371,482 rows **V** |
| seed graph and cuts (`products.Seed`: atom labels, elements, bonds, attach points; per cut core, substituent, atoms, formula) | drawn, as `products.seed_of` makes it | reach `graphs/structures.arrow` (`products.SeedGraphs`, by `smiles_hash`; 728,756 seed-world and corpus structures since 2026-11-12: 659,737, plus the 69,019 uncut world natural products that `reach extend` added (job 19930), from architect-decode's cuts, `data/tmp/reach_20261111/v7/precut.parquet`) **V** | `seed_of` on a stored SMILES (RDKit, ~2 ms) |
| Morgan r2/2048 bits | `chem.morgan_fingerprints` | DB rows: `isomers/fp.npy` (dense, 90.8M). Guided selection reads physical DB rows through `db_to_row.npy` matched to the DB SHA in `meta.json`. Where that SHA does not match (Kaggle), `kaggle/casmi-morgan-rows-v1` by DB row with a SMILES-hash check. References and uncovered drawings use `morgan2-2048` (47.8M SMILES, 6.3G, 2026-11-21) | call `morgan_fingerprints` on database SMILES |
| inverse fingerprint (count Morgan r3/4096 + AP 2048 + TT 1024) | `inverse.model.fingerprint` | `fp_morgan3-4096_ap2048_tt1024` (113.2M SMILES, 90G, 2026-11-21; append-only, so it grows). Training tables: `decoys/*_fp`, `corpus/fp` (row = table row) | |
| per-spectrum peaks | | `corpus/spectra_store`, `library/spectra_store` (`spectra.SpectrumStore`) | |

## `casmi.structure`: the canonical per-structure layer (data-core, in progress)

| module | what |
|---|---|
| `structure.certify` | canonical certificates (moved from `generate.certify`): identity labels, skeleton certificate, digests |
| `structure.digests` | `skeletons(smiles)`: the skeleton of any structure by its sid, checked against the tag. `batch_digests`/`graph_digests`: skeleton and drawn-identity digests of CSR drawn graphs in numba; flags rows for RDKit (refused, unfoldable H; the caller adds radicals, isotopes, other bond types). `rdkit_digests(smiles, refused)`: the RDKit fallback, never re-running a certificate search known refused (refused rows cost 78 ms with it, ~0.4 without). `DigestStore` / `build` (`python -m casmi.structure.digests build`): per sid skeleton, identity, route; append-only (`meta.json` the commit record and the skeleton tag; `extend` refuses a store of another tag). `sids(smiles)`: structure ids, appending what graph_drawn lacks and digesting the store through the largest id returned (`DigestStore.extend(upto)`; ids are positions, so every row below it too, none past it). `extend` streams: one chunk of 262,144 rows read by row range, digested (radicals parsed in one forkserver pool) and committed before the next, so memory is a chunk's, not the backlog's, and an interrupted extend resumes at its last commit. `python -m casmi.structure.digests extend --workers 8`: the whole backlog, measured under `usage.Scope` |
| `structure.composition` | `composition_rings(smiles)`: heavy-atom composition (u64 digest) and skeleton ring count read from the SMILES text by a numba scan (~.3 us a structure; after kaggle fa8e6557's tokenizer), unknown where the text leaves them so; the key gate's first stage |
| `structure.skeleton` | `skeleton_of`, `skeleton_digest` (moved from `generate.products`, which re-exports them) and `elementgraph_hash` (the old `isomers._skeleton`: RDKit's hash, the certificate's fallback for a refused graph); `SKELETON` (the definition tag) and `check_skeleton` |
| `structure.graph` | `drawn_graph` (molgraph's 9 + 3 features, H and charge exact, RDKit bond order) and `graph_cache`: `graph_drawn_a9_b3_<digest>`, a CSRCache whose rows 0..90,821,722 are the isomer-store rows in order (`build`; `database.json` records the store build); other structures append after. Built 2026-11-12: 36 GB, 2.375G atoms, 2.551G bonds, 26,715,861 rows copied from molgraph, 0 without a graph, 100k sampled rows equal to `drawn_graph` (0 wrong), 27 min wall on 8 workers **V** |
| `molstore.record_from_graph` | a shared-store record from a drawn graph without RDKit; equal to `process_smiles` (test pinned to featuriser digest `901c868be249`, whose records the store `b370d7adc364` holds: `molstore.SAME_RECORDS`) |

Measurements behind it (2026-11-12, `data/tmp/datacore_20261112/`): table fingerprint stores are 48 % covered by
the keyed fp cache (corpus 98.5 %, decoys 86.9 %, hard 59.2 %, mined 47.1 %, foreign 40.8 %, generated 28.6 %); DB
rows: 29.4 % in molgraph, 21.2 % in the fp cache; no DB row has an atom with H > 4, 1,922 have |charge| > 2 (molgraph
clips them), 4 have explicit H atoms, 1.67 % have > 64 atoms, 56,064 are radical.

## `data/cache/rdkit-2026.03.3/` (`casmi.cache`: append-only, keyed by SMILES, shared by every run)

CSR caches hold `index/*.parquet` (smiles, row; one part per commit, named by its first row) plus `<column>.bin` and offsets, and `keys/<rows>/` (since 2026-11-19, `casmi.cache.KeyIndex`): the index's keys as a sorted 128-bit BLAKE2b hash, `hash.npy` u64 (sorted), `check.npy` u64, `row.npy` i64, 24 B a key, over the first `rows` rows (`keys.json`: rows, the cache's generation, hash name). `CSRCache.found` binary-searches the memory-mapped hash and joins only the parts committed since (an append merges a tail of >= 2^21 rows, `KEY_TAIL`), so a lookup's memory is the query's: the R1 path (324,191 SMILES) went from +3.2 / +2.6 / +9.8 GB anon (molgraph 47.8M / fp 38.2M / graph_drawn 98.6M rows; the streaming join it replaces) to +0.12 / +0.13 / +0.14 GB, the same rows; graph_drawn 0.9 s warm, 2.0-2.4 s with the key files evicted (7-13 s on a machine swapping, against the join's 8.1 s), molgraph 0.85 s, fp 0.72 s (`data/tmp/cache_index_20261119/`) **V**. Built 2026-11-19 for the six caches below with an index (`python -m casmi.cache keys ROOT...`; 509 CPU-s, 406 s wall at 8 workers; 6.4 GB on disk: graph_drawn 2.3G, molgraph 1.1G, e2s_graphs 0.93G, fp 0.88G, morgan2 0.82G, molstore 0.39G). A builder task is one parquet row group; a batch of 2^24 keys takes ~1.6 GB anon with 8 workers (fp rebuild: 82 CPU-s, outputs equal) **V**; a batched build keeps one version on disk between batches. An append that crosses `KEY_TAIL` rewrites the whole key index under the cache's lock (graph_drawn ~2.4 GB, ~10 s). Derived data: deleting `keys/` loses nothing (lookups fall back to the join over every part; the next append rebuilds it, ~3 min for graph_drawn). Value caches are parquet parts of
(key, values). A lookup (`cached_values`) reads the parts one record batch (2^18 rows) at a time, so its memory is the found rows plus one batch; membership is the wanted keys' sorted 64-bit hashes, binary-searched per batch, with an exact check on the found rows. 67k wanted metric keys of 20M cached: +3.3 GB / 2.1 s (anti and semi joins over every part) became +0.49 GB / 5.8 s; 1M of the 71M identities: OOM at 10 GB became +0.61 GB / 18 s; same rows (2026-11-20, `data/tmp/rethink_20261120/`) **V**. On the 244k-SMILES identities lookup, the earlier join used 12.5 GB anon and 46 CPU-s. The batch reader used 1.8 GB and 25 CPU-s for the same rows (`data/tmp/gnps_ext_20261120/scripts/cache_profile.py`) **V**. A key that more than one part holds is read once, from the oldest part (callers join on the key).

| path | size | rows, key | contents | builder | consumers | status |
|---|---|---|---|---|---|---|
| `molstore_k3_f8192_b370d7adc364` | 438G (excl 365G) on 11-12; 478G exclusive on 2026-11-18 | 14.47M SMILES **V** | Graph: `atom_feat` (A,9) i8, `bonds` (B,2) i16, `bond_feat` (B,3) i8. Fragments: `frag_lo/hi` u64 atom masks, `frag_cuts` i8, `frag_cut_bonds` (F,3) i16, `frag_formula` i32 → per-molecule `formulas` (U,16) i16, `formula_mass` f64. `status` i8 (0 ok 14.15M, 1 truncated 324k, 2 unusable 864). Drawn. 771 fragments and 279 per-molecule formulas per molecule **V** | `molstore.mol_cache().rows()` (CSRCache, `process_smiles`: RDKit parse and features, numba enumeration; ~1-5 ms per row) **V** | forward/score `candidate_store`, v4_data, v4_budget, rag_eval; e2s/kgroups (extends it through `kgroups.records`, ≤ 8 workers; no private store since 2026-11-12); scripts/fcp/prepare **I** | current; keep (lead, 2026-11-21: a dense or sequential read is about 30x cheaper than rebuilding, `data/tmp/omniscale_20261121/appendbench/`). Full layout (`GROUPS`, fragments stored; 26.75M rows, 828 GB apparent in the computed columns): the compute-on-read compaction was verified bitwise but not swapped (2026-11-23, docs/experiments/2026-11-22_maint_molstore-compute-on-read.md: stored reads win for molecules above about 35 atoms, serve's np500 included); no `hydrogens.bin.partial` remains. Append only, never renumber: manifests pin its row numbers (`v4_data`/`v4_budget` `cache_generation`, fsynth `fragment_generation`). Bytes: formulas 129G, frag_hi 89G (sampled 3.3 % nonzero: 1.3 % of molecules have > 64 atoms) **V**, frag_lo 89G, cut_bonds 67G, frag_formula 45G, formula_mass 32G |
| `molstore_k3_f8192_b370d7adc364` (append, 2026-11-19) | +31,480 records (index part `000016777932`) | 2017 NP world SMILES (`mmp_20261109` world, 324,191) the store lacked | the same records | `mol_cache().rows` in toy-holders R3 (`data/tmp/toys_20261119/holders/fragments/score.py`; 176.8 CPU-s, 10.4 GB anon, all in `rows`) | toy-holders R3 | current |
| `molstore_k3_f8192_b370d7adc364` (frozen F synthesis input) | +16,235 records, about 794 MiB column data | Missing exact drawn structures among the 39,334 usable A′ prior drawings | Existing graph and fragment representation | `python -m casmi.one.fsynth --rows ROWS.npy --prepare-fragments PLAN.npz --workers 4`; 79.85 CPU-s and 2.23 GiB anon including lookup | Frozen F synthetic-data reader via `--fragment-plan` | current, append to the shared store |
| `molstore_k3_f8192_b370d7adc364` (append, 2026-11-19) | +~20G | +~840k SMILES (16.86M rows in `frag_off.bin` at 16:41 the same day, with other agents' appends) | the same records, for the same-formula store-bucket rivals of the toy-discriminate D/S/P truths the cache lacked | `mol_cache().rows(smiles, workers=8)` in `scripts/toys/discriminate/prepare.py` (branch toy-discriminate; [retired](maintenance.md#retired-code-november-21) on main) | the toy's fragment pack (`data/tmp/toys_20261119/discriminate/pack`); any later reader of those rows | current; rows are part of the store above, not a separate store |
| `molstore_k3_f8192_b370d7adc364` (listed placebo append) | +19,365,261 B with index | 578 exact archive-only f0 drawings, rows 17,957,727–17,958,304 | same shared fragment record; index part `000017957727` | `scripts.rerank.placebo recover-fragments` with the existing cache, 22.10 scoped CPU-s and .691 GiB scope anon | listed and insertion donor scorers; declared numerical controls in the listed placebo | part of the existing store |
| `molstore_k3_f8192_b370d7adc364` (physics roster append) | +2.366 GB | 65,921 distinct drawn SMILES, base rows [17,958,316, 18,024,237) | Existing capped layout, assembled from registered drawn graphs. 64,189 complete at the base cap, 1,732 extended below | `scripts/physics/fragment_recovery.py append` using `mol_cache().rows` | shared molstore readers, c2 physics roster | current |
| `molstore_k3_f8192_b370d7adc364/overflow_k3_v1` | 14.406 GB | 41,481 capped base drawings from the c2 listed truth-formula roster, keyed by exact SMILES and mapped to stable base row | 458,884,978 additional three-cut masks, cut bonds and formula IDs, plus suffix-only formula CSR; `base_generation` binds the row IDs to the parent cache | `scripts/physics/fragment_recovery.py profile` and `upgrade`, from registered drawn graph arrays | `casmi.e2s.fragment_overflow.ExactFragmentStore`, `scripts/physics/{c2_roster,fragment_bank,cap_truth}.py` | current, opt-in depth-three read |
| `molstore_k3_f8192_b370d7adc364/heavy_3cut_v1` | Lazy, no initial build. Per row 44 B plus zstd of 27 B per fragment and 40 B per unique formula (≤ 536 KiB raw at 8192 fragments) | Only touched status-1 base rows, keyed by parent generation, row and selection recipe | Selected three-cut fragment and formula columns. Graphs remain in the parent. `recipe.json` binds code, limits and layout. 256 lock buckets, atomic row replacement and checked headers and payloads | `Heavy3CutMolStore(mol_cache(), persistent=True)` on first access, reusing matching `overflow_k3_v1` suffixes where available | `scripts/v33/train_joint_v33.py --persistent-heavy-overlay` | opt-in host training and panel evaluation with prefetch. Incompatible recipes or generations fail closed. Rebuild by removing this derived directory only after all its readers have stopped |
| `molstore_k3_f8192_901c868be249` | symlink | | → b370 | perf-integrate worktree digest | | stale alias |
| `molgraph_a9_b3_max128` | 20G | 47.34M SMILES **V** | Byte record per structure: n, m, atom_feat (n×9 u8), bonds (m×2 u8), bond_feat (m×3 u8). Empty when unparsable, > 128 atoms or bad element. Drawn **V** | `molgraph.graph_cache()` (`encode`) **V** | inverse train (`MoleculeData`), ranking, score; scripts/inverse_architecture **I** | current. The same featurisation as molstore `atom_feat`/`bond_feat` |
| `molgraph_a9_b3_max128` (append, 2026-11-12) | +166M (~465 B a record) | +356,085 SMILES; 47,699,868 rows after it (`off.bin`) **V** | the same records, for the reach_20261111 universe structures (canonical form) the store lacked | `graph_cache().rows(smiles, workers=4)` in decode `kcount.py prep` (job 19850, 0.07 CPU-h) **V** | decode reach count (`data/tmp/decode_20261112`: skeleton and frame keys per universe row) **I** | current; rows are part of the store above, not a separate store |
| `molgraph_a9_b3_max128` (append, 2026-11-19) | +87,066 records | 2017 NP world SMILES the store lacked | the same records | `CSRCache.rows` in toy-holders R1 (`data/tmp/toys_20261119/holders/inverse/run.py`, 8 workers, 52 s wall with the fp append) | toy-holders R1 (inverse world embeddings) | current |
| `graph_drawn_a9_b3_387346d8e26b` (append, 2026-11-18) | store 38G after it | +3,743,163 rows between reads at 21:2x and after the job (other appenders not excluded); 96,344,942 rows after it **V** | the canonical spellings of `data/aligned/cands_holdout` (the drawings the writer reads) | `graph_cache().rows(smiles, workers=8)` in `python -m casmi.one.fread prepare` (job 21354: 615 CPU-s, 102 s wall, anon peak 6.9 GB) **V** | `casmi.one.fread` read workers (records built from the graphs, not stored) **I** | current; rows are part of the store, not a separate store |
| `runs/one/forward/f0/holdout_bucket/` | 652M **V** | rows.parquet: cands_holdout table rows less 2 dropped queries (t, qid, ik14, is_true, graph row, supported, spec_id list); instances.npz: (graph row, spec_id) pairs sorted; spectra/: PackedSpectra of the 3,436 query spectra | F (f0 step 4737, EMA) per instance in ll_<shard>.npz; scores/f_ll.parquet (qid, ik14, score: sum of log p(spectrum | structure) over the query's spectra, null unscored); scores/f.json (step, label, dropped queries, unscored counts, prepare and read reports) | `python -m casmi.one.fread prepare / read / finish` | K1 (agents/objective, DESIGN.md section 6) **I** | current; labelled not clean (5 warm-up draws of 4 hold-out-adjacent molecules) |
| `runs/one/forward/f0/step4737/last.pt` | 627M **V** | f0's checkpoint at step 4737 (model, EMA, optimiser, recipe) | a frozen copy of f0's last.pt before the released chain (21293) moves it | `cp` 2026-11-18 23:48 | K1's F read and its fill (`fread read --run runs/one/forward/f0/step4737`) **I** | current; keep while K1's F row is cited |
| `runs/one/forward/f0/holdout_fill/` | small | the 199 rows of the 172 candidates the store first left unspelled (132 still unspelled after novel-trunk's `score respell`, drawn by `fread.respell`; 40 spelled by the store) | as holdout_bucket, restricted (`prepare --only`); `fread fill` writes its scores into holdout_bucket's f_ll.parquet and records it in f.json `fills` | `python -m casmi.one.fread prepare --only / read / finish / fill` | K1 **I** | current |
| `inverse_store/` (`casmi.inverse.store`, since 2026-11-21) | 13.4 GB for S0 below | one directory per part, named by kind and the first 20 hex digits of its content key (input files by path, size and mtime, the code computing it, the recipe); built atomically under a lock | `spectra-<key>`: the eligible spectra of the training store under a spectrum recipe (min_peaks, max_abs_ppm, high_res_only, max_peaks, cross_peaks): top-`max_peaks` peaks (mz f64, intensity f32), base peak, cross-head queries, 20 B compact annotations of every peak and precursor against its structure's formula. `mols<source>-<key>`: rows of one structure table (`inverse.train.TABLES`): fingerprint CSR, graph records, fragments (low atom-mask word, cut count; high word for > 64 atoms) | `python -m casmi.inverse.store --config RUN.json [--set ...] --workers 4` (CPU only). S0 of inverse2 (`data/tmp/inverse2_20261121/refit/s0-split-only/inverse-prepared-v2/config.json`), 2026-11-21: 898 CPU-s scoped, 11.7 min wall, 9.8 GB peak memory; spectra-86b51004 4.45 GB (2,012,534 spectra, 444 worker CPU-s), mols0 (structures, all 274,194 rows) 0.84 GB, mols1 (formula decoys, all 2,362,101 rows) 8.0 GB (fragment masks 4.4 GB), mols2 (foreign, validation owners' 11,583) 0.04 GB, mols3 (hard, 23,305) 0.09 GB **V** | `inverse.train` (`store_parts`, `batch_stores`; loaded onto the GPU by `inverse.collate`), `inverse.bench` | current. Shared by every arm whose batches have the same contents (S0 and S1 read the same parts); the owned decoy tables hold the rows of the structures a run trains or ranks them for, so another split or another set of sampled kinds builds those parts anew. Stale parts (other keys) can be deleted at any time |
| `table_arrays_<ELEMENTS>_molgraph_a9_b3_max128.<gen>` | 1.6G | one subdirectory per training table version | per table row: metric-key hash, formula, graph row, atoms | `inverse.train.table_arrays` (`cache.file_arrays`) **V** | inverse/train only | current |
| `fp_morgan3-4096_ap2048_tt1024` | 32G | 38.00M SMILES **V** | CSR `idx` u16, `val` u8, `off` | `inverse.data.fp_cache()` **V** | inverse score, ranking; studies p3; scripts/inverse_architecture **I** | current (inverse/W1) |
| `fp_morgan3-4096_ap2048_tt1024` (append, 2026-11-19) | +219,443 rows | 2017 NP world SMILES the cache lacked | the same rows | `fp_cache().rows` in toy-holders R1 (as above) | toy-holders R1 | current |
| `morgan2-2048` | 3.9G | 35.20M SMILES **V** | CSR on-bit indices u16 | `chem.morgan_cache()` **V** | analogs, transductive, studies/loss_budget, scripts v13, dreams **I** | current. Duplicates `isomers/fp.npy` for DB rows |
| `writer_asdrawn_rdkit_v1` (2026-12-11) | 3,067,404 B | 33,814 distinct missing as-drawn graph certificates from 34,454 eligible Direct slots **V** | ValueStore keyed by full element, H, charge, valence, aromaticity, degree and bonds. Stereo-free RDKit canonical spelling, atom order and status | [canonical_spelling._property](../scripts/discovery/canonical/canonical_spelling.py) from MolStore tensors, job 37816 **V** | [V5 spelling comparison](experiments/2026-12-11_discovery_canonical-spelling.md) | current. 405 additional verified fixed points reused from legacy writer properties. No metric-key or tautomer substitution |
| `e2s_graphs_drawn_max96` | 4.9G | 28.99M SMILES **V** | `status` u8; `atom` (A,3) i8 = element, H, charge; `bond` (B,3) u8 = i<j, type. Drawn, stereo removed | `e2s.graphs.graph_cache()` (the only reading since 2026-11-12, `graphs.READING`); CLI `python -m casmi.e2s.graphs` **V** | `Graphs()` in e2s/data, score, regions, wrongs; coupling `mol_tensors` **V** | current. A projection of molgraph (H capped at 4 and charge clipped to ±2 there) |
| `e2s_graphs_drawn_max96` (append, 2026-11-18) | +1.4G (6.3G after) | +8,277,621 SMILES; 37,269,256 rows after it **V** | the same records, for `wpack2`'s canonical molecule spellings and prior rows the cache lacked (98.8 % of them; status ok 8,646,891 of the pack's, too_large 190) | `python -m casmi.one.graphs build` (`Graphs().rows`, 8 forkserver workers; 395 s, scope 0.66 CPU-h, anon peak 6.2 GiB) **V** | `casmi.one` (through `data/one/graphs`) | current; rows are part of the store above. Extended rather than `graph_drawn_a9_b3` because that store's appended rows are keyed by sid and the pack's spellings are not DB rows; both read the same drawn values |
| `e2s_graphs_drawn_max96` (append 2, 2026-11-18) | +0.5G (6.8G after) | +3,456,485 SMILES; 40,725,741 rows after it **V** | the same records, for the canonical-drawing spellings of `cands_s1` (+40,716) and `cands_holdout` (+3,415,769) that the cache lacked | `python -m casmi.one.score cands --lists s1|holdout` (branch `gen`) (`Graphs().rows`, 8 workers) **V** | `casmi.one.score` (branch `gen`; through `data/one/score/<lists>/rows.npy`) | current; rows are part of the store above |
| `e2s_graphs_taut_max96` | 3.7G | 20.88M SMILES committed (offsets hold 20.98M: an interrupted append, truncated by the next one) **V** | as drawn, but the canonical tautomer | none since 2026-11-12: the canonical path was removed from `casmi.e2s` **V** | none **V** | **removed 2026-11-12** (lead; listed in `data/tmp/archive/deleted_2026-11-12.txt`) |
| `metric_keys_s14` | 1.7G (index parquet 0.44G, `key.bin` 0.47G, key index 0.76G; ~49 B a key) | 35,010,995 SMILES (2026-11-21) **V** | `CSRCache`, one S14 column `key` (b"" where RDKit gives none), by the SMILES exactly as given | `chem.MetricKeys` (`chem.metric_keys`; `eval.candidates.metric_keys` and `e2s.isomers.metric_keys_of` read through it). Missing keys are computed outside the lock in a pool of single-SMILES-list tasks (64 a task, completion order) and committed every 2^17 rows (`CSRCache.add`). Seeded from `metric_keys_nostereo` by `scripts/keyfast/migrate.py` (345 CPU-s, anon peak 2.1 GB; every one of its 35,013,191 rows read back equal); old cache equal to `metric_key` on 100,000 random rows, store equal to it on 147,646 adversarial SMILES (`data/tmp/keyfast_20261121/parity*.json`) **V** | every metric-key caller (as `metric_keys_nostereo` below, plus forward reference and rag_eval). `v32.input.CachedMetricKeys` reads the indexed prefix on the host for v33 serving and training export, with exact local computation on misses | current |
| `tmp/makefast_eval_20261128/*-metric-keys*.json` | under 1 KiB per receipt | exact SMILES order of each prepared candidate tape | `casmi.eval.pool_keys` records the candidate Parquet digest, RDKit version, shared `metric_keys_s14` generation, ordered S14 key digest and cold/warm cost | `--verify` checks a receipt with cache-only lookups. New z_np blind proposal manifests bind both drawing orders through the same helper. [Preparation record](experiments/2026-11-28_makefast-eval_pool-key-preparation.md) | current |
| `metric_keys_issuer_s14_f8a53e4b1b473415` under the RDKit-version cache root | grows with use, one S14 result plus its index per drawing | literal SMILES from the frozen v7-fix final issuer's shortlists | `FrozenIssuerKeys` uses `StructureValues` to store the pinned frozen chemistry's keys, including failed parses. The issuer chemistry retains input stereochemistry through parsing into tautomer canonicalisation. | Opt-in `casmi.aligned.frozen_issuer_keys.use_shared_issuer_keys` loads by path in the frozen process. The generation and source digests bind its receipt. | current |
| `skeletons_certificate-v2` | ~30 B a SMILES | grows with use (2026-11-21: new) | `CSRCache` (`chem.StructureValues`), one u64 column `skeleton` (`skeleton_digest`; 0 where RDKit cannot read the SMILES), by the SMILES exactly as given | `chem.Skeletons` (`chem.skeletons`): computed in 4,096-SMILES tasks, committed as `metric_keys_s14` is | `chem.keys_sharing`, `chem.key_duplicates` (only the rows the text stage leaves, and the targets) | current. Structures with a sid have their skeleton in the DigestStore too; this one holds the candidates nobody draws a graph for. A new `SKELETON` names a new store |
| `metric_keys_nostereo` | 351M | 19.35M SMILES **V** | (smiles, key) | `eval.candidates.metric_keys` (`cached_values`) **V** | most-shared cache: data/{decoys,foreign,hard,generated}, eval candidates and pool, inverse/exclusions, forward v4_data and reference, generate pipeline, editprior, reach, e2s regions and isomers, scripts **I** | superseded 2026-11-21 by `metric_keys_s14` (its rows copied; a rerun of `scripts/keyfast/migrate.py` copies rows added since). Delete once no branch reads it |
| `metric_keys_nostereo`, molstore (append, 2026-11-17) | not measured | keys of c2's top 100 written structures a query (2,750 evaluation queries) and molstore records of ~126k written structures (`candidate_store`: 277,232 good, 11,468 and 2 in the other statuses over the union) **V** | the same records, for written structures the stores lacked | `data/tmp/aligned_20261116/agents/open-set/prep.py` (1.0 CPU-h, 8 workers) **V** | the open-set union's forward scores | current; rows are part of the stores above |
| `identities` | 1.4G | 71.04M SMILES **V** | (smiles, ik14, formula, mono) | `generate.pipeline.IDENTITY_CACHE` **V** | generate guided, couple; studies partspec_admit; denovo/bench **I** | current |
| `corpus_structure_info_v1` | 6.5M | 255,396 SMILES (corpus training SMILES and every GNPS/MassBank spelling a library build has seen) **V** | (smiles, formula, mass, charge, n_heavy, canonical); all null where RDKit cannot parse or an element is outside `chem.ELEMENTS` | `corpus.INFO_CACHE` through `corpus.build_structures` (`cached_values`; first fill in the 2026-11-20 GNPS build) **V** | `corpus` main, `library_build` (new structures of every release) **V** | current; `_v1` follows `_structure_info` and `ELEMENTS`. Replaces the RDKit pool `build_structures` ran on every build (HMDB's open defect: 195 CPU-s a run) |
| `smiles_of_inchi` | 16K | 180 InChIs **V** | (inchi, smiles): RDKit `MolFromInchi`/`MolToSmiles`, null if unreadable | `gnps.INCHI_CACHE` (`gnps.read_release`, records with an InChI and no SMILES) **V** | `casmi.data.gnps` **V** | current |
| `metric_keys_nostereo`, `identities`, `np_score_rdkit` (appends, 2026-11-20) | `np_score_rdkit` 504,653 rows after | +243,664 GNPS SMILES (metric keys, 800 s at 8 workers); identities of the same; NP scores of 140,960 new GNPS keys' representatives | the same rows | gnps-ext census (`data/tmp/gnps_ext_20261120/scripts/census.py`) | `casmi.data.gnps`, `library_build --gnps`; census | current |
| `edit_products_d3bcd99ef80a` | | 3.86M (edit, seed) tasks at seeding, growing **V** | products list | `generate.pipeline.EDIT_CACHE`, keyed by `edits.py` alone (a product depends on the seed, `edits.py` and the RDKit version this directory carries; `chem` only gives edit masses) | generate, guided, denovo/bench, roster edits **I** | current (from branch `roster`). Seeded from `659dae6b4fb3` (hard links) and `35c3c894454e`, the old `edits.py` + `chem.py` keys: `edits.py` is unchanged since aff8afd and `chem.py` only gained functions; 3,000 random tasks of each recompute identically |
| `edit_products_659dae6b4fb3` (+ alias `_4580…`), `edit_products_35c3c894454e` | 56M+ | 1.55M, 2.3M tasks **V** | products list | `EDIT_CACHE` under the old key (`edits.py` + `chem.py`) | main before the roster merge | superseded by `d3bcd99ef80a`, which holds both |
| `couplings_2ad0af43291b` | 73M | 4.53M tasks **V** | coupled SMILES | `generate.couple` | couple, studies/parts_coupling **I** | current |
| `hydrolysis_11c0c43a7547`, `role_sites_11c0c43a7547` | 21M | 645k, 340k **V** | cuts, sites | `generate.couple` | | **stale** code hash (current `_CODE` is `2ad0…`) **I** |
| `part_identities` | 5M | 334k **V** | (smiles, formula, mono) | `generate.couple` | couple | a subset of what `identities` holds |
| `isomers_8f475a3f6d78` / `isomers_43f778b8f254` | 4M / 92M | 1k / 47k seeds **V** | products, ops, spans | `generate.repair.ISOMER_CACHE` | repair, studies/repair_gate | 8f47 current; **43f7 stale** **I** |
| `observe_parts_338e2498bcfc` | 36M | 1,248,230 SMILES (corpus structures, np-ex DB windows; +338,668 toy-prior confusable rivals, 2026-11-19) **V** | per structure: aglycone SMARTS family, sugar units, aglycone, Murcko scaffold, generic scaffold, decorations and their formulas, ring count, acyclic flag | `studies.observe.annotate` (`cached_values`; 650 CPU-s at 6 workers, anon peak 1.8 GB) **V** | toy-observe scripts (`scripts/toys/observe/{measured,npex}.py`), toy-prior `scripts/toys/prior/panels.py` **V** | current; hash covers the annotation code |
| `np_score_rdkit` | 5.7M | 363,693 SMILES (toy-prior panel truths and confusable rivals) **V** | RDKit Contrib NP_Score (Ertl, `publicnp.model.gz`), one float per structure; the store's `np_likeness` is COCONUT's value and NaN outside COCONUT, so it cannot be used as a structure score | `studies.prior.np_scores` (`cached_values`; 77 CPU-s, anon 1.1 GB) **V** | `scripts/toys/prior/npscore.py` **V** | current |

The npneg fit's fixed audited rival list is in
`data/tmp/npneg_20261124/slots.npz` (20 MiB). Each slot stores the source
and table row for a training owner. `scripts/inverse2/npneg/prepare.py`
builds the list for the S1-P split using ordinary decoys, formula-pooled
hard NP rivals and owned same-formula generated rows. The training config
binds the plan's digest. `casmi.inverse.store` packs its training and
validation rows into the existing `inverse_store`, reusing the S1 owner and
spectrum parts and copying ordinary decoy fragments from the full part.
The new parts are `mols1-a401487cbfb9102a76f5` (1,175,286 ordinary rows,
3.31 GiB), `mols2-c2b3f8c2a8d0e8e1d39d` (11,363 foreign validation rows,
37 MiB), `mols3-d6658cce885eb42fa3cd` (47,802 hard rows, 215 MiB) and
`mols5-107e1a45f54adf834589` (260,866 generated rows, 1.06 GiB).
The npneg continuation consumes those parts. The [experiment record](experiments/2026-11-24_npneg_served-rivals.md)
binds the composition and exact-key checks.
Its two frozen roster maps in `data/tmp/npneg_20261124/eval/maps/` hold
26 MiB of fingerprint and graph row indices for np500 DB and W1 dev.
`scripts/inverse2/npneg/evaluate.py map` builds them on CPU and the three
continuation score leases verify the roster digests and cache generations.
`scripts/inverse2/npneg/evaluate.py pack` copies those same cache records
in ascending row order before GPU admission. In
`data/tmp/hwopt_npneg_20261124/packed/`, np500 holds 303,162 candidates
and 500 queries (304 MiB), and W1 holds 1,371,319 candidates (1,499 MiB).
The pack includes candidate-order row maps, compact CSR fingerprints
and graphs, and the identity and acquisition projections. Its manifest
binds the frozen roster, row map and query table. The score reader maps
these arrays read-only, so checkpoints share one pack. This is the
derived lease input for the [scoring experiment](experiments/2026-11-24_hwopt_npneg-compact-lease.md).
`scripts/inverse2/npneg/evaluate.py pack-pairs` builds optional pair tapes under the evaluation output's
`pair-tapes/<panel>/<recipe-key>/`. The W1 tape at `data/tmp/hwopt_npneg_capture_20261124/cli/pair-tapes/w1/`
uses 1.66 GiB for 3,374,453 spectrum–molecule pairs. It stores the native annotation and spectrum-ID
plan, ring-part offsets, and the positions, masks and statistics of 36,685,701 matched fragment cells.
`evaluate.py score` reuses the tape across checkpoints with an identical peak and fragment recipe.
The key binds the compact pack, spectrum store and scoring source. See the
[paired benchmark](experiments/2026-11-24_hwopt_npneg-capture-ab.md).
The completed npneg receipts, score tables and ranker artefacts are in
`data/tmp/npneg_20261124/` (288 MiB including the plan and maps).
`scripts/inverse2/npneg/evaluate.py` wrote the three arms' scores over
303,162 np500 DB rows and 1,371,319 W1 rows each, the family-fold model and
OOF outputs, and the np500/W1 per-query RR tables and intervals.
`scripts/inverse2/npneg/blockers.py` wrote the source-stratified W1 blocker
diagnostic. The packed scoring matrix and binned booster inputs were removed
after the read. The trained 955-step final EMA is kept at
`runs/inverse/npneg-served-rivals/ema-final.pt` (145 MiB).

## `data/e2s/` (E2S stores; `casmi.e2s` package)

| path | size | rows, key | contents | builder | consumers | status |
|---|---|---|---|---|---|---|
| `isomers` | 32G (excl 24.8G) | 90,821,723 DB rows of 91.05M (dropped: 212k > 96 atoms, 15k unparsable), 2,925,791 formula groups by mass **V** | `fp` (N,32) u64 Morgan r2/2048 (22G); `skel` u64 certificate skeleton (`structure.skeleton`, tag `certificate-v1` in `meta.json`; `describe` 2 since 2026-11-12, `skeleton_installed` records the swap; the ElementGraph array it replaced was deleted 2026-11-12); `ident` u32; `ik14` S14; `key_rows`/`key` (3.05M metric keys); `flags`, `atoms`, `np_likeness`; `smiles_heap`/`off` (DB SMILES as drawn); `db_row`/`db_to_row`; strata; `anchors/` (corpus by mol id); `masks/splits/` (certificate masks since 2026-11-12: blocked 1,632,314, skels 1,590,445; the manifest carries the tag; the ElementGraph masks were deleted 2026-11-12) **V** | `python -m casmi.e2s.isomers map\|index\|keys\|write\|anchors\|masks\|stats` (scripts/e2s/isomers_submit.sh). `map` runs `describe` per DB row (parse, formula, Morgan, skeleton) **V** | `IsomerStore` in pack, slices, kgroups, wrongs, generate/reach (9 sites), scripts/e2s **I** | current; `build a8aca4…`. **Fix at next store rebuild:** `ident`/`key_rows` are of the ElementGraph identity classes; under certificate-v1 4 pairs of rows are one metric key each but 2 identities (8 rows, groups C18H12N4O and C18H12N4O2; keys OEEMCZMNAPGGNY, TXCYMKNFGGWHCK, XKMWVBVOQZNCOM, YNCKYSCTGVAOHI; rows 32661968/32662086, 32662088/32662240, 37652557/37652610, 37652676/37653091; one side of each draws an imine `[H]`, which ElementGraph kept). No split, no other merge (job 19925, `data/tmp/datacore_20261112/ident_diff.json`). Deferred (lead, 2026-11-12): fixing it reorders 2 groups, so the build id and every store-row index (pack, masks, anchors, DigestStore, reach, kgroups, slices) would follow; an in-place patch breaks `group_rep`'s representatives-first range |
| `kgroups` | 38G (packed 36G, spectra 1.6G; built 2026-11-12, job 19920, on reach v6 and certificate-v1 masks) | 1,322,367 packed records; 262,318 members, 20,000 list groups, 1,202,578 candidates: every member truth and list candidate, one record per distinct SMILES; `spectra/` the members' spectra | `members.parquet`, `cands.parquet`, `packed/` (`kpack.PackedStore`: molstore records re-laid for the ragged loader, formulas sorted by mass, plus pair codes), `spectra/` (`kpack.PackedSpectra`), `build.json`; `smiles.parquet` (18.7M; row i64, smiles: every packed record's SMILES in record order, 1,322,367 rows, all distinct) and `smiles.json` (its report), recovered 2026-11-19 **V** | `python -m casmi.e2s.kgroups --out data/e2s/kgroups` (mlq; CPU-h written in predictions before queueing, ≤ 8 workers). Records come from `molstore_k3_*` (`mol_cache`, extended through `kgroups.records`); `kpack.pack_store` re-lays them. `smiles.parquet`: `build` writes it since 2026-11-19; for this build `python -m casmi.e2s.kgroups --out data/e2s/kgroups --recover-smiles` (`recover_smiles`: each packed record's mol_cache rows by equal graph arrays (`kpack.source_rows`, the 15,255,345 rows committed when packed/ was written), 1,315,806 records one row, 6,561 two or three spellings (aromatic/Kekulé, with/without stereo), decided by provenance: member truths as `build` spells them, database candidates by a stored row of their formula and key, drawings stereo-free RDKit writing (447,419 one-spelling drawings: 0 with stereo); 0 left ambiguous, 0 missing; sample of 5,000: 1,012 member and 100 truth-drawing metric keys equal the corpus key, 5 drawn candidates equal their listed key, 2,356 database candidates are a stored row of their key; 110 CPU-s, 5.4 min wall on a loaded machine, anon peak 3.1 GiB, of which ~2.7 GiB is `metric_keys`' join over the 20.5M-row key cache) **V** | the fragment-kinetics trainer (`casmi.e2s.kpack` `RaggedCollator`); `smiles.parquet`: the c2-rank head tables (`c2tables/v1/kgroups5k`, the c2 writer's reads of kgroups lists) | current; rebuild when reach, the masks or the splits change (`Reach.check` binds them). `packed/` is a layout of molstore rows for this build's row order, not a second featurisation |
| `kgroups_all` | 53M since 2026-11-22 (`packed/` and `spectra/` deleted, lead-approved: tier 0 is `kgroups` exactly, and the 14,480 further lists' records are only read by the withdrawn omni-all run; manifests, `s2.parquet` and `smiles.parquet` kept; rebuild with the command at right); was 57G (packed 55G, spectra 1.6G; built 2026-11-16, job 20857, 3,485 s wall, 1,890 CPU-s, anon peak 21.2 GiB; on reach v6 (`--reach-version 6`) and certificate-v1 masks) | 2,039,541 packed records; 262,318 members, all 34,480 eligible list groups (tiers 20,000 + 14,480), 170,854 list members, 2,072,933 candidates | as `kgroups`, plus `s2.parquet` (a byte copy of `ksel/s2.parquet`, sha256 553e5d20…: `ktrain.held_groups` reads S2 as written and raises if the copies differ) | `python -m casmi.e2s.kgroups --out data/e2s/kgroups_all --all-eligible --reach-version 6`. Featurised 469,555 records into `molstore_k3_*`; `smiles.parquet` (27M; row, smiles: every packed record's SMILES in record order, 2,039,541 rows) and `smiles.json`, recovered 2026-11-20 by `python -m casmi.e2s.kgroups --out data/e2s/kgroups_all --recover-smiles` (all 2,039,541 exact, 0 ambiguous, 0 missing; 7,978 records of several spellings decided by provenance; sample of 5,000: 659 member and 144 truth-drawing keys equal the corpus key, 3 drawn candidates their listed key, 2,504 database candidates a stored row of their key; 310 CPU-s, anon peak 1.6 GiB) **V** | omni trainer (`--groups data/e2s/kgroups_all`); `smiles.parquet`: the series guard's re-keying of list rows (`ktrain.list_keys`) | current. Tier 0 is `kgroups` exactly: members, the 20,000 lists (row for row), S2 and memo, spectra/ and packed/ rows 0..1,322,366 (offsets and every array's prefix) equal (`data/tmp/kgroups_all_20261116/verify.json`), so every count keyed by those rows (rung 1/2 edges, kin's read index) holds for it; the 14,480 further lists draw from their own stream (`kgroups.tier_streams`) |
| `kmine` (2026-11-20) | 1.4G since 2026-11-22: `packed/` (106G) deleted, lead-approved; manifests, `lists_r0`, `edges_m1*` and `order.npy` kept; regenerate from `mine3` (m1-s-inputs record, 2026-11-22 section) | 4,090,180 packed records: kgroups' 1,322,367 plus 2,767,813 same-formula pool negatives drawn for omni's importance-weighted lists (draw `data/tmp/omniscale_20261120/mine3`); universe 3,865,296 rows **V** (spot check: 2,002 appended rows against the shared cache, 500 kgroups rows against kgroups); appended rows put in group order 2026-11-21 (`mine reorder`, rows id f38457cb, `order.npy` the permutation; tables built before must be re-rowed: `mine.retable`) | kgroups' layout: `packed` (kgroups' records reflinked plus the appended ones), `pool.parquet`, `universe.parquet`, `store.json`; groups, members, cands and build.json kgroups'; `spectra`, smiles links to kgroups' | `python -m casmi.omni.mine store` (store12: 15.4 min, gather 448 GiB logical / 127 GB physical read for 68.6 GiB needed, anon peak 4.17 GB at a 4.2G cap; `kpack.append_store`) | omni's phase-2 lists (`--groups data/e2s/kmine --mined ...`): m1 (`lists_r0`) | m1's store, kept for its reads. Its generated stratum is reach's at a fixed .43 of the mass, not serving's, so `mine lists` refuses it (2026-11-21); m2 draws anew (`kmine2`) |
| `acq/kgroups` (2026-11-20) | 105M | 2,184,776 x 25 u16: per spectrum of kgroups' pack (1,895,548 kept; zeros elsewhere) its source-store peaks at or above each of 25 relative intensities 1e-6..1 (4 a decade; `DegradedSpectra`'s float32 compare) **V** | `curve.npy`, `acquire.json` (source pack, store, grid) | `python -m casmi.omni.acquire --spectra data/e2s/kgroups/spectra --out data/e2s/acq/kgroups` (226 s wall at CPUWeight idle, 132 CPU-s, memory peak 1.4 GB with page cache) | the omni trainer's acquisition augmentation (`--acquire`, `casmi.omni.acquire`): a variant's raw count for spectra the pack cut, and the matched prior's cap calibration | current. Replaces `floors128` (the static floor pack; removed with `casmi.omni.floors`) |
| `omni/edges_kinetics_all.npz` | 812M (built 2026-11-16, job 20882, 409 s wall, anon peak 10.7 GiB) | 67,626,809 (row, spectrum) instances of `kgroups_all`, keyed `row << 32 \| spectrum`: `edges_kinetics.npz`'s 39,709,432 plus 27,917,377 counted for the 14,480 further lists | as `kgroups/edges.npz` (kinetics emission, isotope rows), plus `.json` (base, counts, widest 13) | `python -m casmi.omni.train prepare --emission kinetics --groups data/e2s/kgroups_all --edges-base data/e2s/omni/edges_kinetics.npz --edges data/e2s/omni/edges_kinetics_all.npz` (counts only the keys the base lacks) at `gpumatch.TRIM` 4 | omni trainer on `kgroups_all` | current. TRIM 2 tripped once in the top-up (one window, two distinct rows in the 1e-6 Da widening, both invalid in that column: no count changed), and at TRIM 4 `kin_counts` (kgroups, ksel) and 3M sampled `edges_kinetics.npz` instances recount bitwise equal (`data/tmp/kgroups_all_20261116/trim_diag.json`) |
| `omni/w1-rest` | 17G (packed 17G, spectra 192M; built 2026-11-20, 3,343 s) | 562,728 rows of 2,571 queries (562,212 scored; 487 rows without a record): every shortlist row outside `omni/w1`'s truth-formula table, read through each query's current spectra (6,362; 2.47 per query), 1,423,180 (row, spectrum) instances **V** | as `omni/w1`: `table.parquet`, `queries.parquet`, `packed/`, `spectra/`, `edges.npz` + `count.json` (1.03e9 pairs, widest 20), `build.json` (input hashes), `scores/{omni-kin2,kin2ch}{,_channels}.parquet` + `.json` | `python -m casmi.omni.evaluate build --all-formulas --complement data/e2s/omni/w1 --out data/e2s/omni/w1-rest`, then `evaluate score` (GPU, mlq) | `scripts/omni/readout.py` (`OMNI_TABLES`: the all-formula omni read) | current; `packed/` is kept so a new omni checkpoint scores without the hour's rebuild |
| `omni/w1-fix` | 1.3G (packed 1.1G, spectra 187M; built 2026-11-20, 28 s) | 21,909 rows of 376 queries (21,393 scored): the rows of `omni/w1` and `omni/w1-rest` that were read through spectra other than their query's current set. The truth-formula W1 table predates the spectrum-filter fix, so 49 queries' truth-formula rows were read through fewer spectra than the rest of their lists **V** | as `omni/w1-rest` | `python -m casmi.omni.evaluate build --all-formulas --complement data/e2s/omni/w1 --complement data/e2s/omni/w1-rest --out data/e2s/omni/w1-fix` (`complement()` leaves out only rows scored through the same spectra; commit 907cea2), then `evaluate score` | `scripts/omni/readout.py` (`OMNI_TABLES`, last: takes precedence over both); the W1 precision tables (`omni/w1/scores/omni-kin2-{fp32,bf16,fp16}*`) predate it, so precision reads anti-join its qids | current |
| `npft/v1/packed` (compact since 2026-11-21) | 20G apparent, all exclusive since `packed.full` was deleted (2026-11-21) | 1,335,451 molecules **V** | the full npft store (`packed.full`, deleted 2026-11-21) as a compact store (`kpack.compact_store`, commit `feat(kpack): compact molecule stores`): a `PackedStore` whose fragments and formulas are a `casmi.fragpart` part (`fragpart.json`: format 1; cut bonds int8, formulas uint8, fragment formulas uint16; high words for the 5,887 molecules of more than 64 atoms only, 15.8M of 857M fragments), 21.1 GB. Producer `casmi.molstore.process_smiles` at featuriser digest `b370d7adc364`, order `enumeration`, K 3: re-enumerated equal on 2,300 sampled molecules (308 wide) in pack_store's formula order. Every fragment and formula column of every molecule gathered from both stores is byte-identical (37.1 GB compared, `verify.log`) **V**. Built in 195 s, 78 CPU-s, peak RSS 3.1 GB; verified in 2,028 s, 449 CPU-s, anon peak 2.7 GB (`compact.log`, `verify.log`, `convert.py` beside it) | `kpack.compact_store` (built as `data/tmp/omni2_20261121/fragpart/npft_compact`, moved here by npchem; `convert.py` and its logs stay in that directory) | npchem's npft arms (f1's 1,500 stored steps rebuilt on it are byte-identical to the old snapshot's live collation: compare.json all_identical, npchem 2026-11-21) **V** | current; no full store is kept, so an append rebuilds one (`pack_store`) and compacts it again (the in-place writers refuse a compact store) |
| `kgroups/edges.npz` | planned (trainer step 2; not built until the lead approves `ktrain prepare`) | one entry per (store row, spectrum) instance the trainer can read, keyed `row << 32 \| spectrum` | `keys` (sorted u64), `edges` (per-instance match-edge totals, the packer's `edges` cost), `widest` / `hits` (the widest match window) | `python -m casmi.e2s.ktrain prepare` (`count_universe`, GPU, `gpumatch.count_edges`) | `ktrain.CostTables` (packing plans of both arms) | per-structure-and-spectrum value, computed once; rebuild with kgroups |
| `ksel` | planned (trainer step 2; not built until the lead approves) | S1: ksel's queries (e180 and other) with their lists; S2: 1,000 held-out kgroups list groups (`ksel.draw_held`, seed 0) and their members; memo: 1,000 R training members | `queries.parquet` (qid, mol_id, e180, formula, own spectra, donors: up to 6 of {mol_id, ik14, spectra}, none of the truth's structure, window_n), `lists.parquet` (qid, row, kind truth/slice/generated/window, is_true, ik14), `s2.parquet`, `memo.parquet` (mol_id, group, spectra), `packed/` + `spectra/` (kpack, S1's rows only), `edges.npz` (as kgroups'), `build.json` | `python -m casmi.e2s.ksel` (CPU) | `casmi.e2s.ktrain` (`Reader`; `held_groups`: S2 trains in no arm, and its structures, by key or store row, are dropped from every training list), `casmi.e2s.kread` | read set of the step-2 trainer; rebuild with kgroups |
| `pack` | 15G (excl 0: reflinked into e2s_serve rehearsals) | the store's rows; graphs for the 90,446,124 representatives **V** | links to the isomer store's per-row arrays (`ident` linked 2026-11-12: a row's representative, for serving's identity matching), `identity` (u64, each row's drawn identity digest, copied from the DigestStore; `meta.json` `identity.code` is the digests' code, which `Pack` checks; equal to `products.digests` on 4,000 sampled rows) **V**, plus `g_atom` (A,3) i8, `g_bond` (B,3) u8 and `g_status`, in drawn form (`graph_digest 6c7ae5…`); `meta.json` carries the skeleton tag, which `Pack` checks **V** | `python -m casmi.e2s.pack graphs\|assemble` (0.26 ms per row, ~7 CPU-h) **V** | `generate.reach` serving (`ServedRows`: `skel`, `ident`, `identity` (the drawn digest, `DigestStore.identity`'s), `smiles` for a tautomer the store lacks); its slice-scorer stack was retired (`data/tmp/archive/e2s-slice-scorer-2026-11-12.tgz`); `tests/test_e2s_pack` **I** | current; kept for a serving cascade |
| `membership/corpus` | **removed 2026-11-18** (6.2G arrays; lead, refused tautomer form) | 274,194 corpus molecules, 2.18M spectra **V** | per-molecule atoms and fragments on the **tautomer** graph (`tautomer: true`); per-spectrum peak and fragment matches, alternatives **V** | `python -m casmi.e2s.membership build` ([retired](maintenance.md#retired-code-november-21)): 318 s × 12 workers ≈ 1.1 CPU-h **V** | its own module only (`coverage`, `discriminate`) **I** | tautomer form, against the drawn decision; **refused** by `MembershipStore` since 2026-11-12 (tautomer form, no recorded reading): rebuild as drawn if needed |
| `seeds` | 1.9G | 2,187,858 library spectra **V** | ms-entropy flash index (positive/negative) | `python -m casmi.e2s.seeds build` **I** | the serving cascade's generation stage (reach seeds; `seeds.analog_seeds`); e2s/serve and kaggle/e2s/build retired 2026-11-12 **I** | current |
| `top_analogs` | 6M | 3 parts **V** | owner analog lists | no builder in the repo (`/var/tmp/e2s_top_scratch`) **I** | none in the repo | retired staged-judge pipeline (lead.md) **I** |

## `data/roster/` (the served roster; `casmi.roster` package, branch `roster`)

This is one candidate object for every population: training bags, the Enveda and NP series panels, the internal
eval (`eval_lists/v1`) and the local Kaggle rehearsal. Each population is built the way serving builds its pool.
Design and parity table: `data/tmp/roster_20261120/DESIGN.md`. A bag's catalogue roster is two row ranges of the
isomer store (its ±10 ppm window and its truth formula), and its one-edit products a range of seeds per edit; no
(bag, row) pair is materialised. The pairs total 1.35G (training bag, formula identity) and 2.93G (bag, window row).
There is no top-500 cut.

**Training negatives (lead's decision, 2026-11-20).** A training negative may be a guard-held structure: the
structure only, never its spectra. The default exclusion is `TRAIN_EXCLUDE = EMBARGO | C3_ABSENT`. The reason: a
hidden test truth is a catalogue row that nobody can exclude from training negatives, because nobody knows it. A
panel truth is treated the same way. Excluding it would flatter self-mined models on the panels. What stays
withheld from training is the held compounds' spectra and analogue scans: no guard-held or eval-held scan enters a
training bag (`build.train_bags`), and guard-held molecules are no bag's truth. `HELD_EXCLUDE = GUARD | EMBARGO |
LEGACY | C3_ABSENT` reproduces the earlier rule (`Roster.sampler(scope, exclude=HELD_EXCLUDE)`).

**Guard.** Since v2, GUARD and the training bags bind `held_panels.CLEAN_SERIES`: series guard v2 plus the
WFSR/Tübingen whole-source overlay. EMBARGO binds bench's confirmation embargo (`casmi.bench.build.CONFIRMATION`):
the Zenodo Enveda-180 panel and H1 (`splits/panel_policy_fresh.parquet`), their keys and every row of their
formulas, positives and negatives alike.

**Panels.** Since v2 the panels are served as bench serves them, the way the Kaggle notebook serves the test (agreed
with bench, 2026-11-20). `mass` is the recorded raw precursor (`query_masses`), with no truth-centred
substitution. The library is bench's serving reference
(`tmp/bench_20261120/refit/whole-source-v2/serving-reference`): the W1 corpus store less CLEAN_SERIES and the
Zenodo embargo; its withheld owners leave the library-only structures too. That gives C1 0 of 2,000 on both panels.
`lib_other_any` keeps the unmasked exposure as a diagnostic: np 1,212 and enveda 2 bags have the owner elsewhere
in the library.

| path | size | rows, key | contents | builder | consumers | status |
|---|---|---|---|---|---|---|
| `roster/v2/queries.parquet` | 25M | 307,080 bags: train 299,930 (250,358 owners, 1,752,885 scans), enveda 2,000, np 2,000, eval 2,750, test 400; `qid` 0..n-1 **V** | Per bag: scans (corpus store rows; test: `test/spectra_store` rows); lib, domain, mode (positive, negative or mixed); served `query_mass` and the window centre `mass` (`mass_shift`, `mass_perturbed`). Only training bags of libraries other than enveda-180 and enveda-np-examples get truth × (1 + e), e an enveda-180 bag error, unless their precursor is > 10 ppm off (123,839). Panels and the test keep the raw precursor (np: 72 truths fall outside the window). Eval copies the served pool's mass (`data/eval_v2g`; its masses come from the pre-subsample scan lists, median shift 0, 6-10% > 1 ppm). Window groups and rows (inclusive); truth formula group and row ranges; `truth_row` and `truth_status`; `truth_in_window`. `lib_other` / `truth_in_library` is C1 as the population's serving sees it: train reads the library less guard- and eval-held scans, eval reads `eval_library`, panels read bench's serving reference, test reads the library less the records its scans copy. `lib_other_any` counts every library scan of the owner outside the bag. `cls`: eval's own; panels and test C1 (in the served library), C2 (catalogued), C3. Also `legacy_heldout`, `rehearsal_copy`, `kgroup` / `kgroup_held`. Training bags are owner × lib × domain over high-res scans, excluding CLEAN_SERIES scans, confirmation-embargo owners and eval-held scans (C1 query scans and mirror copies: 2,621). Against v1, the clean guard removes 7,579 training bags (80,785 scans) and 16 scans from 8 more; 1,874 owners leave **V** | `python -m casmi.roster.build core --out data/roster/v2 --workers 4` (nice 19). Measured: 225 CPU-s, anon peak 1.65 GB **V** | `casmi.roster.Roster` (`queries`, `catalogue`, `sampler`, `library_rows`) | current; isomer build `a8aca4…` (checked on open) |
| `roster/v2/roles.npy` | 174M | 90,821,723 u16, one per isomer row; each bit set on every row of an identity **V** | Bits: GUARD 15,346 rows; EMBARGO 522,291 (252 formulas); MEASURED 238,911; PANEL_TRUTH 7,597; LEGACY 3,975; C3_ABSENT 1,247; LIBRARY 259,405; LIBRARY_TRAIN 240,952; C2_PRIOR 8,450,952; LIBRARY_EVAL 255,625; LIBRARY_PANEL 241,330 (`casmi.roster` constants) **V** | core stage | samplers (default `TRAIN_EXCLUDE`), `Catalogue.in_library` (per population: LIBRARY_TRAIN, LIBRARY_EVAL, LIBRARY_PANEL; the rehearsal LIBRARY) | labels and exclusions, not model input |
| `roster/v2/library.parquet` | 0.6M | 16,630 library-only structures (no DB row shares their ik14), by mass **V** | lib_mol_id, key, smiles, formula, mono, group, ident_row, sid, guard, legacy, panel_withheld, in_prior | core stage | `Roster.library_rows` | current |
| `roster/v2/test/` | 7M | 1,213 rehearsal scans, 400 bags **V** | `casmi.data.test_set.convert` output, plus `copies.parquet` (scan, lib_row): the library record each scan copies (all 1,213, all of the truth's owner) | core stage | test bags | current |
| `roster/v2/writes/c2-served/` | 19M | 667,927 writes on 4,216 bags **V** | `rows.parquet` (qid, source, smiles, sid, metric_key, write_logp, rank, cond_scans, listed, group, ident_row, in_window, in_truth_formula, is_truth, in_prior) and `exposure.parquet` (qid, exposure scan/spectra/structure/analogue/unseen, scans_trained, nn) of the served c2 (`runs/aligned/c2/best.pt`, no hold-out). Sources: eval_lists v1 written rows (482,217); hardneg c2_own first128 + add_0128_1024 at the truth formula (943 of 1,024 bags placed on v2's bags); bench Enveda pilot (15,719); `test_rehearsal` (49,731 on all 400 bags: `roster/sources/test-c2-served-v1`, mlq 22433, the Kaggle writer release over the W1 ranking at its served top-1 formula). Exposure: training, pilot and **398 of 400 rehearsal bags are `scan`**: the visible test's scans copy library records the served c2 trained on, so rehearsal writes (truth among them in 376 of 400) are in-sample. Eval: structure 1,596, analogue 601, unseen 545, scan 3 **V** | `python -m casmi.roster.build writes --out data/roster/v2 --workers 4`. Measured: 534 CPU-s, anon peak 1.27 GB **V** | `Roster.writes` | in-sample only; an out-of-fold writer adds `writes/<name>/` with the same code |
| `roster/v2/provenance/` | 314M | Frozen per-candidate provenance of the held panels' bags: `enveda.parquet` 18,805,499 rows (2,000 bags), `np.parquet` 9,386,635 (2,000 bags; 72 truths outside the window, one bag with an empty window); `manifest.json` sha256 `4f0072cc…` **V** | One row per (bag, identity): a catalogue identity is its representative row (`cat_row`), anything else its standard InChIKey14 (`ik14`), as served generation and the library-only rule dedupe. Columns qid, local (the panel's query id), cat_row, ik14, metric_key (outside the catalogue always; catalogue rows only where the store stores one), sid and smiles (outside the catalogue only), group, `origins` bits (CATALOGUE 1, EDIT 2, WRITE 4, LIBRARY 8: an identity the served library holds), `origin` (first by precedence: catalogue, edit_product, served_write, library_only), edit_name / seed_ik14 / n_routes / edit_generator (the best route, `Roster.generated`), write_source / write_rank / write_logp / write_generator (the best-ranked write; writer@checkpoint sha), is_truth (catalogue row, or outside it the truth's metric key), in_window, in_truth_formula. `queries.parquet`: per bag cls, lib_other_any, truth_row, truth_in_window, query_mass, mass, window, truth_metric, served c2 exposure. Writes are kept only from a writer whose exposure on the bag is structure/analogue/unseen: the served c2 trained on a scan of every one of the 4,000 panel bags, so its 15,719 pilot writes are dropped. **Edit columns are null in this build** (`manifest.json` `complete: false`); rebuilt when the edits stage publishes **V** | `python -m casmi.roster.build provenance --out data/roster/v2 --workers 4` (idle scope). Measured: 257 CPU-s, anon peak 1.25 GB **V** | `casmi.roster.build.bag_provenance`; bench's guarded recall@K by origin | catalogue + library build; superseded by the edits build |
| `roster/v2/edits/` | 7.3G | One-edit products of every bag's served generation: 57,672,790 products (1,167,596 in the database, 1,166,358 catalogued), 61,768,822 (edit, seed, product) routes over 466,488 seeds and 38 edits, serving 326,735,851 (bag, seed, edit) routes; 4,308 eval C3 seed exclusions **V** | `seeds.parquet` (466,488 COCONUT/LOTUS database rows by mass, provenance, `seed_row`); `route_off.npy` + `route_product.npy`, the full route table as CSR over (edit, seed); per product, memory-mapped: `product_ik14`, `product_mono`, `product_group`, `product_cat_row` (catalogue identity of its database key), `product_in_db`, `product_smiles.u8` + `product_smiles_end.npy`; `c3_excluded.parquet` (eval C3 seeds served drops) | `python -m casmi.roster.build edits --out data/roster/v2 --workers 4`, through the shared `EDIT_CACHE` (`edit_products_d3bcd99ef80a`) / `IDENTITY_CACHE`. Measured: 7.9 CPU-h over two runs (the first stopped at edit 33 under the host memory rule and resumed from its parts); the second run's anon peak 5.92 GB under a 6 GB cap **V** | `Roster.edit_routes` (route table), `edit_products` (served `generate`), `generated` (served pool, per ik14) | current |
| `roster/v1/` | 223M | 314,659 bags | v1: series guard v2 only, the Zenodo embargo only, panels on truth-centred masses read against the whole library (np C1 1,212), default exclusion GUARD\|EMBARGO\|LEGACY\|C3_ABSENT. Writes: 620,137 rows on 3,826 bags, eval exposure structure 1,596, analogue 601, unseen 545, scan 3 | `python -m casmi.roster.build core\|writes --out data/roster/v1` at e9ce1f3 | none | superseded by v2 |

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
| `data/tmp/codex_writer_pmi_20261126/fit.npz` | 76 MiB | 2,048 fit + 128 development writer queries, 8 canonical roles each and 5,351 signed physical scans **V** | immutable dense tokens, formulas and evidence, physical scan/owner and candidate-row witnesses, formula-disjoint split; sibling `admission.json` binds the V4 copy/series embargo and canonical `kgroups5k` token cache | `python -m scripts.aligned.pmi_margin_pack --out .../admission.json --bundle .../fit.npz` (CPU 26970, 29.26 CPU-s, 1.04 GB anon) | `scripts/aligned/pmi_margin_fit.py` | experiment fit for the frozen parent-null writer |
| `data/tmp/codex_writer_pmi_20261126/v2/fit.npz` | 9.3 MiB | 256 fit and 16 development NP writer queries, 782 scans **V** | cached canonical truth, its measured NP peer, one signed NP catalogue rival and one exact direct switch per query. The admission receipt binds the shared series screen and zero key overlap under the parent/outer guards. No analog context enters either acquisition in a pair. | `python -m scripts.aligned.pmi_margin_np --out .../v2` (CPU 27059, 13.27 scoped CPU-s, 0.88 GiB anon) | `scripts.aligned.pmi_margin_fit.py --objective v2` | paired spectrum rejection with a frozen formula null |
| `data/tmp/codex_writer_pmi_20261126/v2/{run,run-graphed,eval,fixed-c3,c3-parts}` | 517 + 743 + 82 + 2.1 + 52 MiB | matched 28-update profiles, graph-parity audit and 64-step writer, locked held score tapes, fixed C3 scores and two verified 256-draw halves **V** | profile, step-64 fit reports and data receipts cited from the v2 experiment record | native writer scorers and `scripts.aligned.pmi_margin_{fit,c3_half}` | completed negative treatment with the original guard and C3 seed banks |
| `data/tmp/codex_writer_pmi_20261126/v2/w1-prior.parquet` | 2.7 MiB | 215,091 canonical drawings from the W1 disjoint 1,713-query window **V** | formula-only logp under writer v4 24k, shared by both arms. The JSON binds the W1 window, writer weights, and candidate files. | `scripts.aligned.pmi_margin_w1_prior` (GPU 27092, 114 lease-s, 1.5 GiB VRAM) | same module, `--parent ... --treatment ... --out ...` | frozen-PMI score on the exact comparison window |
| `data/tmp/codex_writer_pmi_20261126/frozen-rank` | 50 MiB | 1,088 certified fit roles, two 24,787-role NP500 K64 slates and 58,120 fixed generated roles **V** | signed per-token support/contradiction features with original writer weight and physical candidate bindings, plus held ranks and weights in `read.json` | `scripts.aligned.pmi_frozen_rank --stage features` (GPU 27124, 174 lease-s, 3.2 GiB VRAM) | same module, `--stage read` (CPU 27129) | rank-only scorer with source portfolio archives shared by digest |
| `data/tmp/codex_writer_pmi_20261126/{run,c3-parts,eval,fixed-c3}` | 743 + 60 + 83 + 2.1 MiB | Guarded Writer-PMI checkpoint (step 640), bound step-28 continuation, native held score tapes, fixed C3 scores, and both 256-draw first halves with shared seed banks | `run/fit.json`, `run/profile.json`, `run/report.json`, `c3-parts/*/*_summary.json`, and per-panel score receipts in the experiment record | `scripts.aligned.pmi_margin_{fit,c3,c3_half}` and native writer scorers | held experiment. The final draw halves were cancelled and no 512-draw treatment tape exists |
| `wpack` formula index (`f_*.npy`, `prior_f.npy`, `m_f.npy`, `prior_key.npy`, `m_key.npy`, `index.json`, inside `data/aligned/wpack`) | 0.2G | the pack's 8,378,423 prior rows grouped by their 493,353 distinct formulas (ascending mass), each molecule's formula in that order (264,202 of 266,527 have one), and u64 ids of the prior rows' InChIKey14 and the molecules' metric keys **V** | `casmi.aligned.pack.FormulaIndex` | `python -m casmi.aligned.pack index` (31 s, 0.01 CPU-h, peak RSS 1.9 GiB) **V** | `casmi.aligned.wdata.Lists` (a truth's rivals: same-formula rows, rows of formulas within 5 ppm) | current; rebuild with the pack |
| `synth` | 8.2G | per pack prior row (8,378,423) x 2 drawn conditions: the 64 most probable fwd-v2 ions. 2,358,885 rows simulated so far (a uniform sample: rows run in random order), 6,019,332 pending **V** | `ion_mz` f32 (n,2,64), `ion_logp` f16, the present conditions alone as `c_ion_mz`, `c_ion_logp`, `c_at` (1.9 GB: what the loader reads, pre-read into the page cache), `cond_adduct`/`cond_ce`/`cond_pmz` (the exact ion m/z; the loader adds a measured template's precursor error), `adduct_line` (adducts,2: each adduct's ion m/z as a line in the neutral mass, written 2026-11-17 from `SpectrumStore().adducts` and checked against `cond_pmz`), `ok`, `present` (n,2), `state` (resume record), `build.json` | `python -m casmi.aligned.synth build --minutes 11` through mlq, resumable slices (closing alone: `--minutes 0`, CPU, 56 s); fidelity `synth real` | `casmi.aligned.wdata.SynthStore` (the writer's synthesised rows, `wtrain --recipe '{"synth": ...}'`) | partial; more slices only if the synth arm earns them |
| `wpack2` | 7.4G | as `wpack` (1,873,102 spectra, 266,527 molecules), prior 8,380,876 rows: the corpus's 8,378,423 usable rows, then 2,453 catalogued query truths (`prior_added.parquet`: 536 e180 C2, 40 + 113 np C1/C2, 136 + 774 pub C1/C2, 292 + 562 S1 e180/other; 1,546 flagged natural products), 383,442 natural products in all **V** | `wpack` with the query truths the competition's database holds as formula-only prior rows (their canonical spelling; no measured spectrum of theirs trains; C3 truths stay out), and its formula index | `python -m casmi.aligned.pack build` then `index` (2026-11-17: 153 s, 0.17 CPU-h, 8 workers, anon peak 5.9 GiB; index 23 s) **V** | `casmi.aligned.wtrain`, `score`, `synth` (the default pack) | current; the evaluation aligned with the competition. `wpack` remains for runs through b1 and is removable once nothing reads it |
| `synth2` | 13G | per `wpack2` prior row (8,380,876) x 2 drawn conditions: the 64 most probable fwd-v2 ions; 8,380,605 simulated (48,329 from fragments of at most 2 cuts), 271 without a usable graph, 0 pending **V** | as `synth`, whole; `cond_energies` f32 (n,2,6) every collision energy of each condition (26% stepped; `cond_ce` is its first column; 402 MB, memory-mapped, read under `WriterConfig.energies` > 1) | `python -m casmi.aligned.synth build --minutes 11` through mlq (jobs 21035, 21036, 21045: 2.86M + 2.35M + 3.17M rows, 1,963 s wall, 526 GPU-s) **V**; `cond_energies` added 2026-11-18 by `synth conditions` (the seed's draw again, CPU, < 1 min; asserted equal to the stored `cond_adduct`, `cond_ce`, `cond_pmz`) | `casmi.aligned.wdata.SynthStore` (`wtrain --recipe '{"synth": "data/aligned/synth2"}'`) | current |
| `w1pool.parquet` | 0.1M | 2,750 evaluation queries (1 without a pool) **V** | per query of W1's served pool (`data/eval_v2g/pool.parquet` row sources, `ranked_v3frag_g_s2` order): rows, made rows (generated or guided), truth's rank in the pool and among made rows, truth present as a row that was not made | `python -m casmi.aligned.reads pool` (8 s) **V** | `casmi.aligned.reads reach` (the generator control and the truths outside W1's pool) | current |
| `holdouts/novel_z.parquet` (+ `novel_z.json`, the build's report) | 0.5M | 54,600 rows **V**; sha256 0dd228c5...d1f0c6 (v3, 2026-11-18, after red team 2; v2 e7f07c05... and v1 2800713d... were never trained under): 1,647 held-out `structure`s (961 series-absent cell-R molecules, `cell` z, and 686 sharing a half-core with one, `z_mate`; 779 NP-like; all absent from `data/e2s/isomers` under the metric key; `db_skel` > 0 for 71: the store holds a row of their formula and heavy-atom skeleton under another key; 375 `acyclic`; `nn_train`, the largest Morgan r2 Tanimoto to a training molecule under the hold-out, `train_skel`, a training molecule of their heavy-atom skeleton at another hydrogen count, and `series_train` = nn_train >= .9 or train_skel: 277, 40 of cell z; `nn_prior` from novel-eval), 34 `twin`s (30 `skeleton`: pack molecules of a structure's formula and skeleton under another key, i.e. hydrogen-shift tautomers no InChI option merges and chain double-bond isomers; 4 `spectrum`: a training spectrum at cosine >= .99 to a held one, with a precursor within .01 Da and the same peak count, greedy within .01 Da on the pack's sqrt weights; 66 held spectra matched, the rest by skeleton twins), 62 `prior_variant` keys (prior rows of a structure's or twin's formula and skeleton) and 52,857 `synth_near` keys (prior rows, catalogued truths included, above min(.6, the structure's nn_train) Morgan r2 Tanimoto to a structure, or .6 to a twin; .63% of prior rows; 38,301 at a fixed .6) | per row: key (as the pack's `prior_key`), kind, mol_id, cell, np_like, lib, absent, db_skel, acyclic, nn_train, train_skel, series_train, nn_prior, of (the structure a twin or variant is of), why, sim. A writer run under it (`wtrain --recipe '{"holdout": ...}'`, `casmi.aligned.pack.WriterPack(holdout=)`) drops the structures' and twins' spectra from training (5,154 of 1,863,357, .28%) and their molecules from `train`, drops their S1 queries from selection (2), never draws their prior rows or the variants (formula-only, synthesised, a list's truth or rival), and draws `synth_near` rows without their synthesised spectra; every state and `best.pt` records the digest and a resume, branch or init under another is refused (`wtrain.starting_states`); reach parts and reports and score reports record the step and the digest the read checkpoint trained under | `python -m casmi.aligned.holdout build --column hold_z` (109 s wall, 271 CPU-s, anon peak 5.1 GB) from novel-eval's `cells` and `wpack2` | `casmi.aligned.wtrain`, `wdata.Batches`/`Lists`/`SynthRows`/`Templates`; the read: `casmi.aligned.reach --set holdout`, `casmi.aligned.score cands/run --lists holdout`, `casmi.aligned.holdout read` (pools z_np, z_other, z_series, z_mate; headline z_np and z_other with `clean` = a rival and `db_skel` 0) | current; the standing hold-out of the series-absent regime: every writer design read on it trains under it |
| `synth2-f0a1` | 13G (apparent; every array a copy of `synth2`'s shape) | `synth2` with 39,445 of its rows, the A′ `synth_near` rows under `novel_z` v3 (below sim .9, no skeleton of a held structure or twin), resynthesised by F (f0 step 4737, as e180 timsTOF): 39,334 written (78,668 conditions), 111 without a drawn graph made absent **V** | as `synth`; `fsynth.json` (run, step, the hold-out digest, states, cosine to the fwd-v2 source: median .81), `fsynth_rows.parquet` (row, state, cond, cos, written) | `python -m casmi.one.fsynth --run runs/one/forward/f0/step4737` (job 21453: 117 s, 59 GPU-s, scope CPU 202 s, anon peak 4.5 GiB) **V** | `casmi.aligned.wdata.SynthStore` under `holdouts/novel_z_a1` only (`holdout.bound_store`) | A′ read KILL 2026-11-19 (`data/tmp/aligned_20261116/predictions.md`, A′ outcome). **Deleted 2026-11-19**; rebuild with the builder (117 s) if a higher-dose arm is ever approved |
| `holdouts/novel_z_a1.parquet` (+ `novel_z_a1.relaxes.json`) | 0.2M | `novel_z` v3 with 39,334 `synth_near` keys restored (sha256 64f3f85d...; relaxes 0dd228c5...) **V** | as `novel_z`; the sidecar records the parent, the restored count, why, and the synthesised store it binds (`synth2-f0a1`) | `casmi.aligned.holdout.relax` via `data/tmp/basin_20261119/a1/a1_finish.py` (job 21454: 33 s, anon peak 0.9 GiB) **V** | `wdata.Batches`/`Lists` (refuse any other store) for run `runs/aligned/ab/novel-z-a1` | A′ only; KILL 2026-11-19 |
| `cands_holdout` | 283M | 4,983,624 rows, 3,868,993 candidates (3,868,892 spelled; 101 database rivals, no truth, have no spelling: 90 charge-separated drawings with a charged atom the vocabulary has no token of in every form of their metric key ([CH-] 27, [n-] 24, [O+] 14, ...), 10 radicals, 1 of 164 tokens > MAX_LEN 162; 120 rows over 99 queries, read level with the truth): the whole `data/e2s/isomers` same-formula bucket of each held-out read query plus its truth, which the store lacks (`casmi.aligned.holdout.queries`: 1,424 queries); every structure spelled from `casmi.chem.canonical_drawing`, so the truth (its library's drawing) and its rivals (the database's) are drawn alike | as `cands_w1` with the canonical spelling alone, plus `table.parquet` (qid, ik14, is_true, member, row, bucket, w1); `build.json` records the hold-out file's sha256 (0dd228c5..., v3) and `drawing: true`; table.parquet sha256 45c79a56...; cands.parquet 46a4a80b... as built, e4e75e2f... after three `respell`s (`build.json` `respells`: 40 of the 172 unspelled spelled from the database's drawing where the canonical drawing needs a token the vocabulary lacks; 2 whose bond directions `stereo_free` had kept; 29 in an uncharged or resonance form of the same metric key, `casmi.chem.neutral_drawings`; every other spelling byte for byte as built) | `python -m casmi.aligned.score cands --lists holdout --workers 4` (2,127 s wall at a load of ~80, 2.17 CPU-h, anon peak 3.1 GB; the drawing is most of it); `python -m casmi.aligned.score respell --lists holdout` (seconds) | `casmi.aligned.score run --lists holdout` (writer_canon over whole buckets; refuses a build of another hold-out), `casmi.aligned.holdout read` | current, of v3 |

## `data/decoys/` (training tables of the inverse model and E2S lists)

| path | size | rows | contents | builder | consumers | status |
|---|---|---|---|---|---|---|
| `decoys.parquet` + `fp/` | 54M + 1.8G | 2.36M **V** | formula, key, smiles, source; CSR inverse fingerprint per table row | `python -m casmi.data.decoys`; `casmi.inverse.data` main **I** | inverse train `TABLES`/`FP_STORES`, v4_data, e2s isomers `--decoys`, scripts **I** | current |
| `foreign.parquet` + `foreign_fp/` | 113M + 2.8G | 4.32M **V** | mol_id, formula, key, smiles | `casmi.data.foreign` | inverse train, e2s regions, isomers | current |
| `hard.parquet` + `hard_fp/` | 191M + 5.8G | 8.55M **V** | + tanimoto | `casmi.data.hard` | inverse train, e2s regions, isomers | current |
| `mined.parquet` + `mined_fp/` + `mined_owners` | 316M + 8.8G | 12.76M **V** | + score, rank | **no builder in the tree** (`casmi.data.mined` is cited but absent) **I** | inverse train, exclusions, e2s regions, isomers | current; not reproducible |
| `generated.parquet` + `generated_fp/` + owners | 79M + 2.7G | 3.53M **V** | + tanimoto, same_formula, edit_name | `casmi.data.generated` | none (scripts/datacore/measure0 archived in `data/tmp/archive/datacore-skeleton-switch-2026-11-12.tgz`; e2s/slices' generated rows retired 2026-11-12: kgroups reads reach v6) | v4 generator; superseded by reach |
| `generated_far.parquet` + `_fp/` + owners | 109M + 3.7G | 4.68M **V** | + far | `casmi.data.generated --far 128` | inverse train, exclusions | current |
| `switch1.parquet` + `switch1_fp/` + `_owners` + `.json` | 35M + 1.1G | 1,447,308 **V** | mol_id, formula, key (null unless it could equal a corpus or excluded structure's), smiles, same_formula, edit_name "switch", wl_hash: 6 uniform one-2-switch products of each S1-P (s1-novel-z) training structure (241,225 owners with rows, 241,205 of them with all 6; 3,501 the grammar refuses); the 688 yardstick z truths, their one-switch neighbourhoods and the 684,676 round candidates excluded by graph hash and by key. Veto masks (1,980 rows) and the arm manifest: `data/tmp/inverse_editft_20261123/veto/masks/` | `python -m casmi.data.switch_decoys` (job 24492: 947 s on 4 workers, anon peak 3.3 GB; also writes the bit head's targets) | inverse train `switch_decoys` (SWITCH) | current, for S1-P-split runs only (its exclusions are the z set's) |
| `reach/splits` | 16G | 728,756 seed structures (all 702,487 seed-world rows), 702k world rows, 42 cut parts, 274,194 owners **V** | `graphs/structures.arrow` (2.4G; `encode_structures`' form since 2026-11-12: core/sub/formula dictionary-encoded, read from Arrow buffers by `products.SeedGraphs` with no RDKit; `subs.parquet` removed, the generator's `substituents.parquet` replaces it), `cuts/` (273M; part 41 holds the 69,019 uncut world NPs. Their cuts were read from `data/tmp/reach_20261111/v7/precut.parquet`, which holds architect-decode's `onemiss_20261112/out/uncut_cuts.parquet` (smiles, key, core, sub; sha256 82618d41…). On a uniform sample of 2,000, these equal `products.cuts` of the stored SMILES in key and in cut order (`v7/check_precut.py`). `extend` refuses cuts that differ from the stored ones. The graphs manifest lists the extension), `skeletons/` (`identities_v1/`, reach's store-row identity cache; the old skeletons stage's `db.npy`, `blocked.npy`, `mismatch.parquet` and `manifest.json` (706 MB, unread since the skeleton switch: reach and kgroups read `store.skel` and `store.blocked_skeletons()`) were deleted 2026-11-12, with the lead's approval, after reach rows 19899/19900 and kgroups 19920 passed), `owners_r.parquet`, `world.parquet`, `pool.npy`/`pool_sim.npy`/`far.npy` (owner × seed-world index, f32 sims), `far_sim.npy` (274,194 × 8 f64: each far seed's Tanimoto to its owner, NaN past the end; 20 s, `reach._far_sims`), `deleted.parquet`. Rows: `parts` (v5, 361M), `parts_5000`, `parts_wcl` (v5 wide_cond_lift, 896M), `parts_wcl_1000`, `parts_c` (v6, decision C: work budget, exact masks and truth; job 19878, parts 0-10, 380M; tables sealed in `parts_c/sealed/`, 45,056 owners, 11.97M rows) **V**, `parts_v3` (v3, superseded), `parts` (v6 full, after the skeleton switch: job 19899, 67 parts, 2.3G, 1,003 s wall on 8 workers, owners' CPU 1.23 CPU-h (store rows' digests not timed; since then `rows` times them in the workers and logs workers' CPU-h and peak RSS from inside them), peak 6.7 GiB main, workers' peak not measured; parts 0-10 equal `parts_c` row for row). Sealed tables in the splits root (job 19900, 2026-11-12 18:31; `manifest.json` holds each table's sha256, re-checked): 274,194 owners, 72.86M rows, 4.19M self rows, 24.72M decoy rows **V**. `parts_v7` (v7, adopted 2026-11-12: all 64 near seeds of the pool, lists at 300; job 19934, 67 parts; 6.1G with the tables; 1,342 s wall on 8 workers; workers 2.20 CPU-h (owners 1.73, store rows' digests 0.43 for 811,720 rows, now in `identities_v1`, which holds 2,388,711), main 0.15; peak 7.1 GiB main, 2.8 GiB largest worker). Its tables are sealed in `parts_v7/sealed/` (job 19935; manifest `inputs.version` 7, sha256s re-checked): 274,194 owners, 78.90M rows, 4.19M self rows, 34.04M decoy rows, in a database .032 of rows **V** | `python -m casmi.generate.reach seeds\|cuts\|graphs\|rows\|deleted\|seal` (`rows` writes `far_sim.npy` if absent; the `skeletons` stage was removed with the skeleton switch) **V** | e2s/kgroups `REACH`, e2s/kdraw (`SeedGraphs`), scripts/e2s/tautomer_check **I** | current (e2s-reach). v4/v5 `parts*`, `parts_wcl*`, `parts_5000`, `parts_v3` and `parts_c` are superseded by the sealed full v6 tables. The root's v6 tables serve trainer step 2, and the v7 tables in `parts_v7/sealed/` follow them. Serving entry point: `reach.serve` (`ServedRows`, `stored_seeds`, `seeds_of`), tests/models/test_generate_reach.py |

The `*_fp` directories hold the same fingerprint definition as `fp_morgan3-4096_ap2048_tt1024`, in table-row order
(25.8G including `corpus/fp`). The keyed cache holds 48 % of their 36.5M rows (measured 2026-11-12, `data/tmp/datacore_20261112/coverage.json`).

## `data/molstore/` (standalone `MolStore`s in fixed row order; `molstore.build_store`, CLI `python -m casmi.molstore`)

| path | size (excl) | rows | consumers | status |
|---|---|---|---|---|
| `corpus` | 7.5G | corpus structures by mol id **I** | forward train (`TrainConfig.molstore`), bench, rag, reference; e2s kgroups (`training_spectra`) | current: fwd-v2 training store |
| `fcp_dev` | 6.0G | FCP dev candidates | forward/rag_eval `dev` set, scripts/fcp, weight_space **I** | frozen FCP; mtime 10-09 |

These hold the same records as `molstore_k3_*` for the same SMILES. The FCP protocol needs file-hash-stable
stores (maintenance.md), which is why they are separate.

## Corpus, library, database, splits

| path | size | rows, key | contents | builder | consumers |
|---|---|---|---|---|---|
| `db/structures.parquet` | 2.5G | 91,048,415, one per standard ik14, sorted by mass **V** | ik14, smiles, formula, mono, source flags, cid, PubChem counts, coconut_id, np_likeness | `casmi.data.structure_db` | candidates, generate, e2s/isomers, denovo, data/*, kaggle/build_assets **I** |
| `db/drawing_variants.parquet` | 35.4 MiB | 805,663 COCONUT/ChEBI drawings with source spellings distinct from their standard-key primary representatives, sorted by computed neutral mass **V** | source ik14, physical and primary SMILES, neutral formula/mass, exact source accessions, input SHA in footer | `casmi.data.structure_db --data data --variants-only` or standard full ingest | `casmi.data.catalogue_variants.DrawingVariants.window` resolves exact competition keys in precursor windows **V** |
| `tmp/aligned_20261116/agents/collection-prior/taxa.parquet` (scratch-derived) | 21M | 479,944, one per ik14 (any structure with a LOTUS or COCONUT organism or a COCONUT collection) | ik14; `species`, `genus`, `family`, `coll` (sorted unique string lists). LOTUS taxonomy (species falls back to `organism_name`) plus COCONUT `organisms`, whose genus is the first capitalised word and whose family is LOTUS's most frequent family for that genus; COCONUT `collections`. Coverage: genus 188,967 (12,450 genera), family 181,103, species 73,382 distinct strings (~20% are subspecies or author variants), collections 479,690 | `agents/collection-prior/taxa.py` (from `raw/lotus/260413_frozen_metadata.csv.gz`, `raw/coconut/coconut_csv-10-2026.csv`) | collection-prior's analysis (ABLATIONS 2026-11-18); nothing in `src/`. The store's `coconut_organisms`, `lotus_organisms`, `coconut_collections` are only counts |
| `db/pc_sids.parquet`, `curated_flags.parquet` | 845M, 3M | 91.03M **V** | ik14 → pc_sids; curated flags | structure_db, `casmi.data.curated` | kaggle kernel (flags) **I** |
| `corpus/structures.parquet` | 12M | 274,194 by mol_id **V** | mol_id, **key** (metric key), smiles, formula, mass, charge, n_heavy, train_ik14s, libs | `python -m casmi.data.corpus` | about 60 modules **I** |
| `corpus/spectra.parquet`, `spectra_store/` | 2.3G, 3.2G | 2,184,776 spectra by spec_id **V** | metadata; mz, intensity, peak_off, ce (`SpectrumStore`) | `casmi.data.corpus` | about 100 call sites (`spectra.CORPUS`) **I** |
| `corpus/fp` | 196M | corpus rows | inverse fingerprint CSR | `casmi.inverse.data` main | inverse train, studies/p3 |
| `library/` | 3.2G (excl 30M since 2026-11-19: its store arrays share extents with `corpus/spectra_store` by FIDEDUPERANGE, contents verified by sha256; the 2026-11-12 "reflinked with corpus" no longer held, excl was 3.17G) | 274,340 structures; corpus + 3,082 MassBank-ext spectra **V** | same layout as the corpus | `casmi.data.library_build`. A rebuild with the 2026-11-20 builder differs: its `copies` step (an added spectrum that copies a corpus row under any structure, `mirrors` rule, short spectra included) keeps 3,015 of the 3,082 MassBank-ext spectra (measured in the `library_gnps` build, where MassBank comes first and no later release can remove its rows), and `corpus.identities` breaks representative ties by spelling (it followed row order) | analogs, submit, rehearsal, eval/library, e2s/seeds, kaggle **I** |
| `library/mirrors/` | 65M | 2,187,858 library-store rows (`group`); 207,443 copy pairs (`a`, `b`, `dmz`, `icos`, `n`, `dprec`, `same_mode`) **V** | acquisition copies across and within libraries: equal peak count n >= 4, every sorted m/z within 1 mDa, intensity cosine >= .99, same mode, precursor within 1.5 Da; `group` is each row's connected component (smallest row). 286,543 rows (13.1%) in 126,898 groups. Directory keyed by the rule's constants and the store's `mz.npy` size and mtime (`file_arrays`), so a store rebuild invalidates it. Processed copies (a subset of the other's peaks) are not in it | `python -m casmi.data.mirrors` (2026-11-19: 3.8 CPU-s, anon peak 0.54 GiB) | `casmi.data.mirrors.Mirrors.copies`; `scripts/mirror/*` (ABLATIONS `mirror-audit`). Not yet read by splits, eval/library or analogs: the audit's recommended exclusion |
| `library_hmdb/` | deleted 2026-11-19 | built and measured, not adopted, deleted: `library/` row for row plus 243 HMDB-copy spectra (`hmdb-mona_ext` 130, `hmdb-massbank_ext` 113) on 113 structures, 1 of them new; 1 first-reference structure; ceiling 53 unreferenced metric keys, 30 NIST-only (ABLATIONS 2026-11-19 HMDB) | `library.json` format 3 (`high_res_required` count; HMDB, structures and MoNA input digests) | `python -m casmi.data.library_build --hmdb --out data/library_hmdb --workers 8` (`casmi.data.hmdb`; 2026-11-19: 336 CPU-s, 122 s wall, anon peak 2.5 GiB). Defect (fixed 2026-11-20, gnps-ext): 195 CPU-s of it was `corpus.build_structures`' RDKit pool recomputing metric keys and parses the caches hold; it now reads `metric_keys_nostereo` and `corpus_structure_info_v1` | none |
| `library_gnps/` | 3.5G (excl 3.47G: not deduplicated against `corpus/spectra_store`) | 410,188 structures (135,994 new), 2,557,862 spectra: the corpus row for row, then 373,086 added (`gnps-multiplex_ext` 369,859, `massbank_ext` 3,015, `gnps_ext` 212; 18.17M added peaks) **V** | `library/` layout; `spectra.parquet` holds `accession`, `store_row`; `library.json` format 3 with every GNPS file's url/sha256/bytes and the filter counts (records 1,210,857 -> admissible 1,115,087 -> precursor_consistent 1,050,467 -> not_duplicate 375,943 -> not a copy 373,086) **V** | `python -m casmi.data.library_build --gnps --out data/library_gnps --workers 8` (`casmi.data.gnps`; 2026-11-20: 333 CPU-s, 146 s wall, anon peak 8.7 GiB, deterministic: two builds byte-identical) **V**. Open defect: the peak is ~4 GiB above the bytes needed (the caller's record frame with its peaks, held through `additions`, and polars copies of the 73-chunk frame; trace `data/tmp/gnps_ext_20261120/logs/mem_build3.jsonl`). Fixed on the way: `cached_values`' whole-cache join (14.7 -> 10.1 GiB) and `duplicates`' all-pairs join (-> 8.7) | gnps-ext measurement (`data/tmp/gnps_ext_20261120/{match,harm,rescore}`; its analog indexes were scratch, deleted); evaluation panels through `library.panel_withheld` | measured, not adopted (ABLATIONS `gnps-ext`); kept while Astra's panel issuers may evaluate against it; delete when they do not |
| `splits/panel_gnps_fresh.parquet` | 14K | 6 spectra (accessions), 2 metric keys (JQLHUXQOTDLSQY, XIYOOLMAXQZEPW), MSnLib Orbitrap; sha256 75e3a066959bb75f… **V** | accession, key, library, plus Astra's selection columns (qid, family, eligibility flags); a receipt with hashes and families is Astra's to register | frozen by Astra (codex c8af77e8) from gnps-ext's `census/records.parquet`; a larger panel may follow under its own file | `casmi.data.library.panel_withheld(panel, spectra, root, n_min=1)` -> (mol ids, store rows): the keys' mol ids and rows, the accessions' rows, the rows copying one of the panel's own spectra (`spectra`, a store of them: `mirrors.copies_in`) under any structure, closed under copying (`copies_of`); refuses `spectra=None` unless `root` holds every panel accession. For `exclusions` or an `eval_library` mask; serving keeps them. A store of this panel's spectra (cleaned as the corpus cleans): `data/tmp/gnps_ext_20261120/panel/spectra_store` (`scripts/panel_store.py`, 37 CPU-s, 3.7 GB RSS). Both keys are relabels: the build drops the panel spectra as copies, and with `spectra` both `library/` and `library_gnps/` withhold the 6 `pluskal_ms2` rows carrying their peaks under other keys (spec_id 2035857/2035858/2035861/2035863, 2044376/2044377; `panel/withheld.json`) **V** |
| `splits/` (+ `splits_{npf0-4,npv,npall,rf,rf2,v1}`) | < 1M each | queries, folds | | `casmi.data.splits`; the variants have no builder in the tree | `splits/` is core; the variants are passed only by `--set splits=` **I** |
| `raw/gnps2/<LIB>/` | 4.3G | 98 GNPS library MGF exports (external.gnps2.org/gnpslibrary, 2026-11-20; GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB has none), 2,091,737 records, each with `SOURCE.json` (url, utc, bytes, sha256) **V** | MGF | downloaded by gnps-ext (`data/tmp/gnps_ext_20261120/fetch.log`) | `casmi.data.gnps` (`RAW`, `library_files`, `receipts`; `LIBRARIES` holds the admit/refuse decision of each) |
| `raw/` | 31G | source downloads (PubChem 23G, MoNA, COCONUT…); `raw/hmdb/msms_experimental/hmdb_experimental_msms_spectra.zip` (88.6M, HMDB 5.0 2023-07-01, 65,030 XML, sha256 78fd0ff6…, downloaded by the user 2026-11-19) | | `casmi.data.*` downloaders | builders; the HMDB zip: `casmi.data.hmdb` |
| `raw/gems/` | 11G | GeMS (HF `roman-bushuiev/GeMS`, MIT; unlabelled MS/MS from MassIVE): `GeMS_A1_DreaMS_rand500k.hdf5` 2.2G (500,000 spectra, 128 peaks, DreaMS embeddings), `GeMS_A1_DreaMS_rand50k.hdf5` 0.2G, `GeMS_C/GeMS_C.0.hdf5` 9.3G (20,122,333 spectra, 60 peaks; one of ten shards; re-downloadable in ~15 min, delete first if space is needed), `massive_metadata.tsv` 18M (instrument, species per MassIVE dataset) **V** | precursor_mz, charge, RT, accuracy estimate, lsh, name (MSV id + run), spectrum (n, 2, peaks); no adduct, energy or polarity | `curl -C -` from the dataset's `data/` tree (2026-11-17); no h5py in the venv: `data/tmp/aligned_20261116/agents/self-train/h5conv.sh` (h5dump to raw arrays) | the feasibility read of 2026-11-17 (ABLATIONS); nothing in `src/` |
| `denovo/corpus` | 10.5G | v13 de novo corpus: corpus.parquet, fps, embed, vocab **V** | | `python -m casmi.denovo.corpus` | the writer prior (aligned pack, holdout, synth, novelty), hardneg **I**. Built for v13; mtime 10-11 |

`data/tmp/probes_20261120/gems-hits.parquet` (84 KiB) is the best scan match per (eval query, admitted
MassIVE dataset) before copy-dataset exclusion. It stores cosine, corpus spectrum row, GeMS shard and
its row. The copy witness list and input stamps are in `gems.json`. `scripts.probes.gems --rescore` uses
both files to rebuild `gems-taxonomy.parquet` (6.3 KiB, one row per hit query and taxonomic rank)
without opening either shard. The [coverage and taxonomy probe](experiments/2026-11-20_legacy_ideation-probe-8-gems-coverage-and-organism-tags.md)
uses these artifacts.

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
| `models/ranker_s2o_omnikin2` | 11.5M | ship candidate for stage 2 with omni channels (`scripts/omni/readout.py ship --omni omni-kin2 S2o`): arm S2o's five formula-fold LambdaRank boosters, a managed `casmi.ranker_artifact` ensemble (contract, manifest, per-fold digests; receipt over the readout's candidate table, omni-kin2's channel tables, the fold map and the recipe). The served stage 2's 141 features plus 43 from omni-kin2 (`runs/omni/ladder/omni-kin2/ema_2822.pt`) channels. `serve.json` lists the feature order, the raw omni columns and the release's late +2q fusion; `casmi.rank.predict` reproduces the OOF scores exactly | kaggle (ship track component 2) | candidate (ABLATIONS 2026-11-20 omni-full) |
| `models/ranker_s2o_nbl_omnikin2` | 12M | S2o's C2-aware twin (`scripts/omni/readout.py ship --omni omni-kin2 S2o-nbL`): the same recipe, folds and receipt as `ranker_s2o_omnikin2`, with stage 2's 25 analogue features (ana_*) replaced by their neighbour-only twins (anb_*: `casmi.analogs.analog_features(withhold_own=True)`, each candidate scored against its query's analogs other than its own structure; training table `data/tmp/omnifull_20261120/anb.parquet`). 184 features; `serve.json` adds the neighbour-analogue input spec. `casmi.rank.predict` reproduces the OOF scores exactly. Parity table for every dev shortlist row: `data/tmp/omnifull_20261120/ship/parity_nbl_dev.parquet` (98M; omni and anb columns, served/OOF/+2q scores) | kaggle (bundle swap for S2o) | candidate (ABLATIONS 2026-11-21 omni-full, C2-aware analogue read) |
| `external/ms-pred/` | 122M | git clone of github.com/coleygroup/ms-pred at e2fc3a95022b (2026-11-02); untrusted code, read only, never imported or run; no checkpoints or NIST data | [ms-pred-code-2026-11](papers/ms-pred-code-2026-11.md) | reference copy (2026-11-19) |
| `kaggle/casmi-writer-c2` | 208M | a writer release (`kaggle/build_assets.py --writer casmi-writer-c2 --run runs/aligned/c2 --weight 2`): `run/best.pt` (c2, step 3,000), `src` (the committed source that reads it), `w1.py`, `casmi-writer.json` (checkpoint sha256, the stage's arguments), `casmi-release.json` (sha256 and size of each file). Uploaded as the private Kaggle dataset `marvintmb/casmi-writer-c2` (version 2: the release the fused submission ran from; later policies are staged under other slugs so this one stays what was scored) | kernel `marvintmb/casmi-w1-writer` (`kaggle/writer/`), beside W1's own `casmi-assets` and `casmi-overlay-v10-guided` | release provenance |
| `kaggle/casmi-writer-c2-tail` | 208M | the tail probe's writer release (`--writer casmi-writer-c2-tail --run runs/aligned/c2 --weight 1 --stage policy=tail`, head 4f9762d/0082e32: rows W1 answers with by the scorer's key left out); private Kaggle dataset `marvintmb/casmi-writer-c2-tail` v1, kernel `casmi-w1-writer` v2. The pre-fix staging (never uploaded) is kept beside it as `casmi-writer-c2-tail.previous-*` | kernel `marvintmb/casmi-w1-writer` | release provenance |
| `kaggle/casmi-writer-c2-insert` | 208M | the interleave policy's writer release (insert 50, bias -0.5, head bae393f): private Kaggle dataset `marvintmb/casmi-writer-c2-insert` v2, kernel `casmi-w1-writer` v4 (insert branch f13f5d1), submission 58583159 (public .510) | kernel `marvintmb/casmi-w1-writer` | release provenance |
| `kaggle/casmi-writer-c2-insert-probe-nphead` | 208M | leaderboard probe staged from the .510 release (`--writer casmi-writer-c2-insert-probe-nphead --frozen-writer data/kaggle/casmi-writer-c2-insert --probe np_head`): identical `src` and checkpoint; header `probe: np_head` makes `w1.py` keep the .510 answers only where the issued head is a COCONUT/LOTUS candidate row. Kernel directory `tmp/kaggle_20261120/kernel-probe-nphead` (the v4 kernel script). Uploaded privately; kernel `casmi-w1-writer-probe` v1 pushed 2026-11-20 22:29 UTC, submitted as 58645536; its output is in `tmp/kaggle_20261120/probe_out/` | ABLATIONS.md 2026-11-20 (the public board as an instrument) | current |
| `kaggle/casmi-writer-c2-insert-probes` | 208M | the .510 release cloned for probes and seam variants (`--writer casmi-writer-c2-insert-probes --frozen-writer data/kaggle/casmi-writer-c2-insert --commit-queries 40`): identical `src` and checkpoint; current `w1.py` (`--probe`: query masks, placeholder row masks, truncation); header `commit_queries` cuts the kernel's commit run to the first 40 visible molecules, pinned to the visible test's sha256 (the scoring rerun answers all). Uploaded 2026-11-21 | ABLATIONS.md 2026-11-20 (board probes for the hidden population) | current |
| `kaggle/casmi-morgan-rows-v1` | 4.6G (4,737,648,086 B: `gaps.bin` 4.19G, `hash.npy` 364M, `count.npy` 182M, `block_start.npy` 178K) | Morgan r2/2048 bits of every one of the 91,048,415 `db/structures.parquet` rows, by DB row (format `morgan-rows-v1`, `casmi.generate.morgan_rows`): per row its on-bit count (u16) and the FNV-1a-32 hash of its SMILES as drawn (u32); the on-bits as gap bytes (255 escapes a u16), with a byte offset every 4,096 rows. 226,692 rows the isomer store lacks were computed (212k over 96 atoms, 15k unparsable: zero bits); the rest are `isomers/fp.npy` through `db_to_row`. A read takes the touched blocks, merged where under 16 MiB apart, and vouches for a row only where the caller's SMILES hash matches, so a database of another SHA but the same order (Kaggle's copy) reads exactly and a mismatched row falls back to the Morgan cache. Built by `python -m casmi.generate.morgan_rows build` (1,990 s wall, anon peak 1.53 GB); `verify` checks a random sample against `_morgan_chunk` | `casmi.generate.guided.catalogue_fingerprints` (guided seed selection, when the isomer store's DB SHA does not match), staged by `kaggle/build_assets.py` (`MORGAN_ROWS_FILES`) at `data/e2s/morgan_rows` | staged; not uploaded (servefast, next RC) |
| `kaggle/casmi-isomers-morgan2` | 23.6G (`fp.npy` 23,250,361,216 B, `db_to_row.npy` 364,193,788 B, `meta.json`; extents shared with `e2s/isomers`, `casmi.disk clone`, so 0 B extra on disk) | The isomer store's packed Morgan r2/2048 bits (90,821,723 rows) and physical-DB-row map, as the frozen W1 tree's `generate.guided.catalogue_fingerprints` reads them at `data/e2s/isomers` (bound to DB sha a5ae36bc). `manifest.json` (sha256 6c84bee1...) holds each file's sha256 and bytes. Gated 2026-11-23: 2,050,195 rows (a seeded mass-stratified 20k plus every row of the 16-molecule e2e cut's pool and guided windows at 20 ppm) byte-equal to the frozen tree's `_morgan_chunk`, 0 mismatches (`data/tmp/maint_20261123/catalogue/gate_isomers.json`) | the kernel's guided seed selection (kaggle stages it) | staged; not uploaded (maint, docs/experiments/2026-11-23_maint_kaggle-offline-catalogue.md) |
| `kaggle_env/venv` | 7.4G | a venv of the Kaggle kernel image's packages (`kaggle/image-requirements.txt`: torch 2.10.0+cu128, numpy 2.0.2, ...), synced back to its built set on each use | `scripts/kaggle/kaggle_env.sh`, for `scripts/kaggle/preflight.py`, and for `local_e2e.sh` inside an mlq job given VENV (from a shell, an e2e builds its own under its scratch, linked from uv's cache) (docs/maintenance.md, Release staging) | current; rebuilt when the requirements' hash changes |
| `kaggle/casmi-probe-top1`, `kaggle/casmi-probe-rows-not-pubchem` | <1K | probe datasets (`--probe-release SLUG --probe NAME`): `casmi-probe.json` naming the probe the kernel passes to `w1.py`. Kernel directories `tmp/kaggle_20261120/kernel-probe-{top1,rows-not-pubchem}` (main's kernel script with the probe and reduced-commit paths). `casmi-probe-rows-not-pubchem` uploaded and submitted (58641629); `casmi-probe-top1` not uploaded | ABLATIONS.md 2026-11-20 (board probes for the hidden population) | current |
| `tmp/kaggle_20261120` | <10M | kaggle agent: `power/` (`scripts/kaggle/lb_power.py`: paired power of the 133-molecule board, transfer fit of 23 public arms, candidate and probe forecasts); `rehearsal/` (`scripts/kaggle/rehearsal_score.py`: the 400 visible molecules' truths recovered from Enveda-180 records, every archived T4 commit output scored per molecule); `population/` (`scripts/kaggle/population_probes.py`: probe predictions under a zero stratum and a ranking deficit, top1-to-absent-share map; `floor_probe.{json,parquet}` from `scripts/kaggle/floor_probe.py`: per-query scan-minimum masks and the floor probe's sizing; `posterior.json` from `scripts/kaggle/population_posterior.py --np-head 0.390`: the joint (a, RR_a, RR_p, w) posterior from the .510, rows_not_pubchem and np_head reads, untied, tied, gap profile, NP-head sensitivity and the floor probe's posterior predictive); `probe_checks/` (`scripts/kaggle/probe_checks.py`: the masks on the exact .510 eval lists and the visible test); `kernel-probe-*/`; `probe_out_rows_not_pubchem/` (that kernel's commit output: log, the 40-molecule submission, the stage's kept tables; checked by `scripts/kaggle/probe_parity.py`) | ABLATIONS.md 2026-11-20 (the public board as an instrument) | current |
| `tmp/release_features_20261211/report.json` | 49,795 B | `python -m scripts.discovery.release_features` binds visible v8 writer rows for 400, older full slots for 40, v13 H1 engine traces for 8 and historical W1 offers for 845. Aggregate grade-free source coverage, bounds, drift and score checks. | [Release feature diagnostic](experiments/2026-12-11_discovery_release-features.md) | archived |
| `tmp/kaggle_v8_20261128` | 1.4M archived comparisons | Active-v7 score autopsy. `remote/` holds issued-answer metrics for the 16 declared visible IDs, paired with v7-fix; built with `scripts/kaggle/rehearsal_score.py` and the cached visible truth keys. `standalone_readers.json` binds the existing H1 K128 and NP500 K64 score tapes and fixed candidates. `forecast/` holds the 2,750-query chemistry weights and conditional forecast for the archived .498→.510 pair, built by `scripts/kaggle/board_forecast.py`. `protocol_panel/` holds the 400 visible acquisition rows, 2,750 paired W1 protocol rows and their host-median/placeholder weights, plus the instrument-matched gate receipt, built by `scripts/kaggle/protocol_panel.py`. `h1/` is scratch for the 154-query serving replay. | [Active-v7 autopsy](experiments/2026-11-28_kaggle_active-v7-board-autopsy.md) | current |
| `tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8` | 1.2 GiB guarded manifest bundle, 760 MiB transport | `scripts/kaggle/stage_clean_v5.py` binds the plateau checkpoint, clean fit roles, guarded donor bank and context, and indexed public formulas. The benchmark tape has 400 W1 query IDs and 1,084 raw scan indices. `kaggle/writer/clean_v5_issuance.py` writes K16 offers, query roster, formula prompts, donor IDs and per-stage receipts. `kaggle/writer/clean_v5_canonical.py` binds issued candidates and acquisition context to conditional, prior and PMI scores. `guard-preflight/` exports the 123-feature W1 full fit and its fixed NP500 shelf diagnostic. `guard-inputs/` binds the two official NP500 physical rosters. `chemistry-reach.json` binds the 881-query weighted proposal read. | [Clean Writer V5 serving record](experiments/2026-11-28_kaggle_active-v8-clean-writer.md) | current |
| `tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8/noprov-*` | 12 MiB parent, 6.1 MiB sparse W1 | `scripts/specworld/clean_writer_noprov_parent.py` exports five historical W1 K128 boosters, fold floors, shared NP500 right floors and prediction tapes. `scripts/specworld/clean_writer_noprov_sparse.py` scores the unchanged folds with K16 appended on 1,713 W1 IDs. The sibling sparse guard and held receipts bind the 154 H1 and 500 NP500 IDs and their physical reader tapes. | [No-provenance fallback record](experiments/2026-11-28_kaggle_active-v8-noprov.md) | current |
| `tmp/kaggle_v8_20261128/v7fix-append/` | 154 H1 queries, 78,460 extended drawings | `scripts/kaggle/v7fix_clean_append.py` binds the native .518 Stage-2 source, full historical pool, guarded clean K16 and archived Forward peak tape. `h1-exact/` retains the plan, reader and issued-control parity, and paired RR receipt. The frozen cache mirror shares extents with the archived H1 cache. The sibling W1 proposal ceiling uses the native archival held-fold shortlist. | [Frozen incumbent append record](experiments/2026-11-28_kaggle_active-v8-v7fix-append.md) | current |
| `tmp/kaggle_v8_20261128/v7fix-slotfill-append/` | 154 H1 owners, two 500-owner NP500 lanes, 739 W1 C3 owners. The NP500 ranking and score tapes occupy 1.11 GiB. Frozen cache mirrors share extents. | `scripts/kaggle/v7fix_clean_slotfill_h1.py` binds the H1 acquisition order, native ranking, cached C2 likelihoods, and clean K16. `kaggle/writer/v7fix_clean_slotfill.py` shares the native C2 pass and reads the added drawings with the frozen slot-fill readers. `np500-blind/` binds the official right and permutation bags without labels. `v7fix_np500_blind_ranker.py` issues both native parent rankings from one physical-bag pass. `v7fix_slotfill_np500.py` binds the two disclosed score tapes to the relative guard. `w1-c3/` binds 10,948,659 archived candidate rows and 9,729 whole-pool-novel offers. `w1-full-acquisition/` contains label-free acquisition identities for all 2,750 W1 owners, verified against the archived scan order. | [Frozen slot-fill append record](experiments/2026-11-28_kaggle_active-v8-v7fix-slotfill-append.md) | current |
| `kaggle/casmi-t4-qualification` | 5.2G | gpufast's T4 serving qualification (`kaggle/build_assets.py --qualification casmi-t4-qualification --spec data/tmp/gpufast_20261120/t4-serving/sm75-preflight/spec-rehearsal-pinned.json --runner 8188e0d --bench 2d4fa1f --pin omni128=982efda omni512=982efda f0=f2cf390`): the runner and its neighbours, `bench/scripts/bench`, each arm's source (`sources/`), pack, checkpoint, reference and spectra (`arms/`), under `casmi-t4-qualification.json` relative to itself; provenance in `casmi-t4-provenance.json`. The two Omni panels each carry the same 1.59 GB `packed` store. Not uploaded | ABLATIONS.md 2026-11-21 (np_head read and posterior) | staged |
| `tmp/kaggle_20261121` | <10M | kaggle agent: `omni_audit/` (a kernel-like tree for the S2o omni hook and its traced runs: `strace-2c227bf.txt` for the pack-and-score hook, `strace.txt` for the serve hook); `omni_hook/` (`scripts/kaggle/omni_hook_parity.py`: the hook's channels on 120 eval queries against omni-full's archived read, `compare*.json`); `qual_isolated/` (each qualification arm run alone from the staged copy on the local GPU with FP16 forced: `local_arm.py`, `run.sh`, traces and receipts) | ABLATIONS.md 2026-11-21 (np_head read and posterior) | current |
| `tmp/aligned_20261116/submit` | 0.4G | the fused submission's scratch: `local_eval.py` (the served fusion, the written lists and the insert on the evaluation queries), `check_sub.py`, `dry.sh`; `eval_bf16`, `eval_fp16` (c2's likelihood of every contested shortlist row through `casmi.aligned.serve`, jobs 21065/21068); `w_*` (written lists, jobs 21085-21088); `i_*` (insert gate, jobs 21095-21107: `rows.parquet`, `written.parquet`, `answers.parquet`); `check/` (the visible test's served shortlist, 200k rows: private Kaggle dataset `marvintmb/casmi-writer-check`, which makes a kernel run a check of the stage alone); `t4_check/`, `t4_full/` (kernel outputs) | ABLATIONS.md 2026-11-17 (the fused submission; the insert gate) | scratch; `check/` is the source of a Kaggle dataset |
| `tmp/aligned_20261116/agents/submit2` | ~0.1G | submit2's checks of the writer kernel: `kout_latest/` (v1 kernel output), `verify_kernel.py` (frozen W1 re-derives the kernel's files; drawings; scorer vs stereo-free key; tail clashes), `stage_replay.py` + `compare_replay.py` (`replay_fp16`, `replay_bf16`: the c2 stage replayed locally on v1's ranking, job 21201), `tail_replay/` (the fixed tail stage on v1's ranking, job 21195), `tail_local.py` (+ .parquet: the tail probe's local RR per cell), `tree/`, `stage_src_c2/` (writable copies of the frozen W1 and c2 release sources), `kout_tail/` (v2 kernel output) | ABLATIONS.md 2026-11-18 (the fused LB score; the tail probe) | scratch |

To stage an accelerated copy of the frozen W1 overlay for the .510 writer
kernel, use `kaggle/build_assets.py --overlay SLUG --frozen-w1 SOURCE --base BASE`.
From a Git worktree, pass `--data-root ../../data` to read and stage in the shared data directory.
It copies the released score and ranker entry points and checkpoints, then
replaces the cache and guided readers. Include `data/e2s/isomers/meta.json`,
`data/e2s/isomers/db_to_row.npy` and `data/e2s/isomers/fp.npy` together under
`--data` to enable mapped guided selection. They total about 23 GB. For
inverse graph reuse, stage the existing drawn cache's `database.json`, graph
columns, offsets and index at their existing `data/cache/rdkit-*/graph_drawn_*`
paths. The kernel symlinks them to mounted inputs. The legacy inverse
cache under `data/cache/rdkit-*/molgraph_a9_b3_max128` remains writable.
Use the same base and writer releases as the frozen source. The output is
`data/kaggle/SLUG` and carries the standard release receipt. Its size depends
on the selected store files. The locally staged
`data/kaggle/casmi-overlay-v10-guided-fp-pipefast` occupies 23,829,487,949
bytes including the copied source and frozen models. Its three existing
guided fingerprint assets total 23,614,556,346 bytes. The overlay builder
requires all three and checks their database SHA-256 before release.
The staged reader reproduced every seed field on the frozen 40-query panel.
[Staged guided read](../data/tmp/pipefast_20261120/guided-staged-fingerprints.json)

For the same frozen-v4 overlay, `--entropy-reference PATH` stages Astra's
existing `h1/w1/entropy_reference` projection under
`data/analog_reference/`. The 2,024,623,209 bytes include the projection
and completion receipt. The builder checks the base release receipt,
the frozen spectrum loader and analog search implementation, and all
payload digests. The .510 notebook checks the pins and index control
files and links the projection at the original
`data/test/work/analog_index` path. The local
`data/kaggle/casmi-overlay-v10-guided-entropy-pipefast` contains that
projection and the original packed guided fingerprints
(25,854,111,430 bytes total). Its frozen search reproduced all 1,000
analog rows on the 40-query panel. This overlay is staged locally.
[Mounted analog replay](../data/tmp/pipefast_20261120/entropy-staged-parity.json)

The frozen library timing uses
`data/tmp/pipefast_20261120/library-fresh-numba-paired/` as a same-host
compiler cache (1,059,046 bytes). The driver
`profile_frozen_library.py` builds it with the archived 40-query library
call and reopens it in a fresh process with the same source and host ABI.
[Library compiler-cache replay](../data/tmp/pipefast_20261120/library-restored-split.json)

The inverse catalogue export stages at `data/kaggle/casmi-inverse-catalogue-v1`.
Built 2026-11-23 (all 92 row groups, 105.8 GB, manifest sha256
`d52f708b7f562da9de26d5d2a0f50ed1a4183703885c8ce2c4db1604706a50a4`), gated
byte-equal to the frozen W1 featurisers on 344,472 rows
(docs/experiments/2026-11-23_maint_kaggle-offline-catalogue.md).
Its input is the 91,048,415-row released `structures.parquet` with SHA-256
`a5ae36bc9e97b1330c4ce2033bacbef40f5d1c9670847147defe83042a18f16d`.
`scripts/pipefast/build_inverse_catalogue.py` reads the registered shared
count-fingerprint and legacy inverse graph caches without extending them. It
runs as three steps: `map` (one sorted merge of the database's SMILES hashes
with each cache's key index), `shard` (one queue item a row group) and `seal`.
It exports their exact records in parquet row-group order, as uint16
fingerprint indices, uint8 fingerprint counts and graph bytes, and int64
offsets. Drawings the caches lack are computed by the tree on PYTHONPATH (the
frozen W1 overlay; the manifest records its featurisers' sha256). On
2026-11-23 the caches held all 91,048,415 rows. One shared BLAKE2b-128 index
maps exact SMILES to payload rows. Morgan r2/2048 records ship as no shard:
with the catalogue mounted, the reader unpacks them from the isomer store
(`kaggle/casmi-isomers-morgan2`) by database row. During a build, `.building`
holds individually sealed shards.
The complete manifest records the catalogue hash, format, RDKit version,
shard sizes and SHA-256 receipts. A full bundle is provisionally 75–125 GB.

Stage the frozen W1 overlay with `--inverse-catalogue PATH`, then attach the
bundle as a separate Kaggle input. This pins the manifest digest against the
released database receipt. The kernel checks the pin and payload layout.
Payload SHA-256 receipts are produced offline, and the online reader trusts
the mounted Kaggle dataset version for those bytes. On both cache types the
mounted records fill the original sorted append slots in the writable local
cache. That preserves candidate block packing across cold starts and guided
additions. Off-catalogue drawings continue through the existing producers.
Build continuation is mlq 22076. The separate two-shard rehearsal
`data/tmp/pipefast_20261120/inverse-catalogue-final-pilot` has 32,768 rows
and occupies 30.46 MB. The paired overlay is
`data/kaggle/casmi-overlay-v10-guided-inverse-pilot` (214.95 MB).
`scripts/pipefast/package_inverse_catalogue.py` stages the upload at
`data/kaggle/casmi-inverse-catalogue-v1-upload`. It groups two shards
per ZIP and puts the key index in a separate ZIP, with the unchanged
manifest alongside. The 48 data entries fit the Kaggle top-level
file limit. The two-shard pilot compressed from 30.46 MB to 11.68 MB
and all archived files preserved their exact paths and SHA-256
receipts. Kaggle version 1 of the private
[`marvintmb/casmi-inverse-catalogue-v1`](https://www.kaggle.com/datasets/marvintmb/casmi-inverse-catalogue-v1)
is the transport pilot. Its downloaded manifest and all 16 expanded
payload files matched their SHA-256 receipts. The runtime accepts the
ZIP-stem directories that Kaggle adds to the mount.

After the full issued-list gate, `scripts/pipefast/publish_inverse_catalogue.py`
publishes the 91M-row version and the separate private
`casmi-overlay-v10-guided-inverse-catalogue` that pins its manifest.
The release validates Kaggle's full expanded file inventory before
publishing the overlay. The local Kaggle entry point is staged at
`data/tmp/pipefast_20261120/catalogue-t4-kernel/` and binds the
frozen .510 writer release. Jobs 22086–22088 gate publisher 22091.
The full bundle and T4 parity are pending. Bulk package 22087 and
publisher 22091 are held while the reader is evaluated for Kaggle's
GCS FUSE access pattern. The local catalogue remains the source of
the built records. The published Kaggle catalogue has a different
file SHA-256 and row-group layout. The ordered SMILES and mass
streams matched across all 91,048,415 rows. A release can reuse
the existing chemistry by absolute catalogue row once both file
identities and that ordinal proof are pinned.

The mount and layout experiments are in
`data/tmp/pipefast_20261120/{kaggle-mount-probe,mount-census}/`.
The private CPU notebook reads the existing assets and writes only
timing and identity receipts. It measured 224 MB/s for the first
sequential read, 2.05 MB/s for 1 MiB scattered reads, and .047 MB/s
for random 4 KiB pages. A separate coalesced read reached 89 MB/s
at 32 MiB and 131 MB/s at 64 MiB. The sampled compact inverse FP
codec retained every feature index and count. These measurements
price query-independent mass tiles with prebuilt graphs and a compact
FP representation. T4 end-to-end gather parity remains open.
[Mount I/O](../data/tmp/pipefast_20261120/kaggle-mount-probe/output/mount-probe.json) · [Tile projection](../data/tmp/pipefast_20261120/mount-census/tile-budget.json)

`kaggle/build_assets.py --writer SLUG --frozen-writer SOURCE --data-root ../../data`
clones the original writer source, checkpoint and policy with the compiler
archive launcher. For a writer-only Kaggle check, set
`"export_writer_compiler": true` in its `casmi-ranked.json` marker to export
`writer/compiler/{casmi-writer-compiler.json,writer-compiler.bin}` under
the kernel output. Those two files form a separate optional mount for
the full notebook. The manifest binds the archive to the writer source,
its runtime path, weights, Torch and Triton builds, and GPU. The 5090 rehearsal
archive is 94 MB. The staged `data/kaggle/casmi-writer-c2-insert-pipefast`
writer is 208 MiB. The staged `data/kaggle/casmi-writer-check-pipefast`
copies the 200,000 W1 rows from the existing 400-query writer check
(6.0 MB) and opts in to export. Build the T4 archive with the same pinned
image using the [staged writer-only kernel](../data/tmp/pipefast_20261120/writer-cache/t4-kernel).
[Measured archive replay](../ABLATIONS.md)

## `data/tmp/` topics over ~5 GB (scratch; `excl` = btrfs exclusive)

The physics recovery receipts are in `data/tmp/physics_20261119/fragment_recovery`
(~3 MB). `fragment_recovery.py` writes the exact drawing inventory, affected truth
rows, and shared-cache append receipts. `cap_truth.py` writes matched peak support
for the 96 affected truth rows. `c2_roster.py` writes
`data/tmp/physics_20261119/c2_roster_recovered` (9.4 MB, 1,382,499 fixed pairs);
`fragment_bank.py` consumes that roster with the recovered row and status bindings.

| topic | excl | what | read by current code | status |
|---|---|---|---|---|
| `toys_20261119/discriminate` | 0.4G (`pack/` 5.7G deleted 2026-11-20 by lead; it rebuilds in about 9 min) | toy T-B (ABLATIONS `toy-discriminate`): `pack/` 5.7G (per-candidate k <= 3 fragment pack of 1.09M list candidates: graph arrays, `frag_lo/hi` atom masks, `frag_cuts`, `frag_heavy` (heavy-formula id in its group dictionary), `frag_h`, `dict_keys/off`, `group_ids`; built by `prepare.py` from `molstore_k3`), `lists`/`cands`/`rivals`/`queries` parquet, `peaks.npz`, `views.npz`, `runs/` (result, test reads, scores, residuals), `baselines.parquet`, `NOTES.md` | `scripts/toys/discriminate/*` only | scratch; `pack/` can be deleted once no T-B follow-up reads it (rebuild: `prepare.py`, ~9 min) |
| `recall_20261121` | 601M | recall line (ABLATIONS `recall`, closed 2026-11-21); every catalogue.npy deleted after the reads: `b0/` B0's guarded A0 read over enveda+np full roster v2 before edit products (`read.json`, `read_per_bag.parquet`, `vs_bench.json`, `other.npy`, `spectra.npy`, `manifest.json`); `b0_gpu/` the make-fast after-cost run's inputs, `other.npy`, `spectra.npy` and `manifest.json` (timings); `compare_b0_gpu.json`, `b0_gpu_diff_rows.npy` (rows differing bitwise from B0), `b0_vs_after_window_ranks.parquet`, `pair_parity_cpu.json`, `pair_parity_cuda.json`, `pair_parity_cuda_compiled.json`, `rerun_chunks/` (positions, compare.json); `edits_sample/` the 40-bag CPU read over today's rosters with edit products (`edits_per_bag.parquet`, `read_outrankers.parquet`, `routes.parquet`); `w1_gen_dilution.parquet`; `c3_trace_bench_v3.parquet`, `c3_edit_reach.parquet`; `DESIGN.md`, `REDTEAM.md` | `casmi.inverse.embed read`, `scripts/recall/*` | scratch, small: keep until the lead merges or drops branch `recall` |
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
   `certificate-v2` since 2026-11-21, which v1 stores read as: `isomers/skel`, its masks, the pack, reach rows, `DigestStore`,
   `skeletons_certificate-v2` by SMILES), and the only one computed (omni-full's `chem.heavy_skeleton` string, a second
   definition, was folded into it 2026-11-21):
   evaluation's truth labels (`eval.candidates.label_truth`) read it by structure id (`structure.digests.skeletons`);
   `generate.repair` and the studies compute it per structure (`skeleton_digest`/`skeleton_of`). The RDKit
   ElementGraph string, the prefilter before (2026-11-12), split tautomers drawn with a hydrogen atom of their own
   and is gone; ElementGraph survives only as the certificate's fallback for a refused graph and in
   `studies.mmp_reach.graph` (marked fragments, a different object). Its stored uint64 hash was deleted.
4. **Metric key**: `metric_keys_s14` (and the superseded `metric_keys_nostereo`), `isomers/key`, the `key` column of corpus, decoy and library tables, and
   private `structure_keys.parquet` files (`forward.reference`).
5. **Morgan r2/2048**: `isomers/fp.npy` (all DB rows), `casmi-morgan-rows-v1` (all DB rows, compact, derived from it), `morgan2-2048`, private `structure_morgan.npy`, and uncached
   calls.
6. **Inverse fingerprint**: `fp_morgan3…` cache and the per-table `*_fp` stores.
7. **Fragment records**: `molstore_k3_*`, `data/molstore/{corpus,fcp_dev}` (`e3/molstore` and membership removed 2026-11-18)
   (tautomer form).
8. **Formula and mass**: `identities`, `part_identities`, molstore per-molecule `formulas`, isomer group formulas, and
   the DB columns.

## Removed 2026-11-21

The lead approved the "ready" set of the 2026-11-21 survey (`data/tmp/handoff_20261121/cleanup.md`), once a check of
what inside data/tmp still reads it was done. Every directory and its listed size is in
`data/tmp/archive/deleted_2026-11-21.txt`. data/tmp went from 3,303 to 3,286 GiB used. The listed total is 40.6G, but
much of it was reflinked extents shared with kept files (`poe_release_20261107` with `data/kaggle/casmi-poe-assets-20261107`).
- Deleted whole: 71 data/tmp directories, 14.5G, that are cited nowhere. The largest are kin_speed_20261115,
  omni_fast_20261116, action_evidence_20261016_v1, inverse_architecture_packed_resume_v1 and fast_20261113.
- Stripped of bulky files: 193 directories, 26.1G. Kept: json, md, txt and code, files under 2 MB, and every path cited
  in ABLATIONS.md, docs/, predictions files or code on any branch.
- The check moved 11 of the survey's "cited nowhere" directories from delete to strip. Code on main reads them, for
  example `tests/models/test_inverse_atom_masks.py`, which reads `inverse_architecture_fast_v3/profile_snapshot`, and
  `casmi.data.generated`'s `gen_decoys` work directory.
- Kept whole: `data_survey_20261108`, whose parquets the toys line reads, and 17 strip candidates read by code in
  directories touched in the last 3 days. Among the 17 are anatomy_20261120 (omni-full, writer, ranker),
  insert_20261119 and mirror_20261120 (toys), and kaggle_dry (aligned).
- runs/forward/fcp_ctl and fcp_query: the 100 intermediate `eval_*_{ema,raw}.pt` (2.7 GB). Kept: best.pt, last.pt, and
  step 2960's pair, which the 2026-11-06 P4 entry in ABLATIONS.md compares against.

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

The same directory holds `panel_support.parquet` (1,096 graph-question query rows and 328 paired endpoints, full DB/library and actually compared rival counts), `popularity_standardized.parquet` (frozen-arm scores matched to clean z_np spectrum multiplicity, weight coverage and effective sample size), and `panel_coverage_usage.json`. Combined size 26 kB. `scripts/toys/panel_coverage.py` ([retired](maintenance.md#retired-code-november-21)) builds these from the saved ranks, library table and isomer/anchor indexes. The four toy reports use them to qualify the observable fraction and the transfer to less measured truths.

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

The [f0 step-4737 evidence](../data/eval_lists/v1/f0_step4737) joins to the manifest on `(qid, drawing_id)`. Its `scores.parquet` gives the number of native acquisitions requested, the number scored and the sum of their log likelihoods. A missing acquisition makes the sum null. The table `view_ll.parquet` maps graph SID and corpus spectrum row to the individual log likelihood and its archive origin. Acquisition input signatures, learned condition/noise vectors and the checkpoint binding accompany it. The five published files occupy 51.6 MiB, with 1,817,476 drawing/bag rows and 4,420,017 usable drawing/acquisition likelihoods. Graph encodings were reused within the run. Future encoders can use the registered fragments and spectrum inputs or retrieve exact scalar likelihoods for the same checkpoint and acquisitions. The [placement evaluation](../data/tmp/toys_20261119/astra/challenge_f0_placement/evaluation) stores the actual top-25 competition keys, paired query outcomes and formula-cluster uncertainty. The [compiler cache receipt](../data/cache/torchinductor_f0_step4737/astra_f0_compiler_cache.json) identifies reusable compilation products. [Score builder](../scripts/toys/challenge_f0_score.py) · [Placement evaluator](../scripts/toys/challenge_f0_evaluate.py)

The [stored-positive blocker ledger](../data/tmp/f0_nocap_20261120/scores.parquet)
(501,848 bytes) covers 24,591 exact graph SID and corpus scan pairs from the
signed physics W1 blocker request. It records the native capped step-4737
score and its archive origin, the paired capped and full stored-positive
scores, and the paired delta applied to the native baseline. Views up to
128 peaks reuse the same score in both arms. Longer views use a common
512-peak wire. Stored scans with 512 peaks carry the corpus boundary flag.
The experiment's `read.py` builds the ledger through `casmi.one.fread` and
the published acquisition cache, with no new structure or spectrum store.
Physics consumes it for aggregation and censoring. The directory retains
the preparation, timing and qualification receipts and the score inputs
used for publication.
[Builder](../data/tmp/f0_nocap_20261120/read.py) ·
[Binding and parity](../data/tmp/f0_nocap_20261120/publish.json)

Frozen f0 executable cache under `data/cache/torchinductor_f0_step4737/aoti/`. Two serialized
Dynamo executables (`.ptd`, 54.2 MiB total) cover the 24- and 40-atom wire buckets.
They store compiler products and guards. Readers supply the step-4737 EMA and acquisition
lookup tables with symbolic lengths. The key binds checkpoint, source, wire layout, acquisition
width, precision, CUDA device class and Torch/Triton versions. The builder is
`benchmark_f0_read.py gpu --build-package` in a queued GPU job, using inputs from its
CPU `prepare` phase. The consumer is the shared challenge f0 scorer and wrappers that call it.
The 64- and 96-atom buckets use the original compile path after the numerical gate rejected
their packages. The experimental export and larger Dynamo archives were discarded.
[Package builder and replay profiler](../scripts/toys/benchmark_f0_read.py) ·
[Package consumer](../scripts/toys/challenge_f0_score.py) ·
[Build and replay evidence](experiments/2026-11-19_legacy_frozen-f0-read-latency.md)

Tracked `casmi.one.fread` uses raw wire executables in the same cache directory.
They take the original wire fields and run acquisition, peak noise and likelihood in
the same BF16 forward. Four verified archives for 24, 40, 64 and 96 atoms occupy
87.5 MiB. The 24- and 40-atom variants retain the original `read_fn` signature
and parameter flags. Their filenames end in `-raw-direct-7197ec8b3fd7662a.ptd`.
The other two end in `-raw-5c4cb158bf61213e.ptd`. The raw compiler entry point
and flags enter the key alongside the model, wire and runtime binding above.
Read jobs supply the verified step-4737 EMA parameters and rebuild CUDA graphs
for the buckets they encounter. The archives use the registered f0 Inductor cache.
An explicitly configured alternate cache or a missing archive uses the ordinary
compiler. The builder stages candidates with
`benchmark_f0_fread.py build` and promotes passing buckets with `verify --publish`.
[Builder and verifier](../scripts/toys/benchmark_f0_fread.py) ·
[Runtime](../src/casmi/models/one/fread_runtime.py) ·
[Paired evidence](experiments/2026-11-20_legacy_frozen-f0-tracked-fread-integration.md)

The tracked lookup reader adds one 24-atom Dynamo archive (19.7 MiB) to the same
directory. It takes the existing acquisition table interface. Challenge readers
use their checkout's model sources. Jobs 22022, 22025 and 22026 validated the
raw and lookup aliases for the prospective merge sources. The approved names
share file storage through hard links. A changed binding selects a fresh key.
[Source-binding receipt](../data/tmp/f0_fread_integration_20261120/merged/bindings.json) ·
[Lookup profiler](../scripts/toys/benchmark_f0_read.py)

The centred-f0 lookup executable family uses `data/cache/torchinductor_f0_step4737/aoti/*-fixed-lookup-*.ptd`.
Four archives (82.13 MiB) cover the 24/40/64/96-atom buckets for the immutable
step-4737 snapshot. They take an external EMA, slot lookup and cached
acquisition/noise values, with 4,684,030 active view slots plus a sentinel
and 11,666 acquisition rows. The key includes model and wire sources,
table capacities, precision, Torch thread count and the runtime ABI.
The builder runs `benchmark_f0_centre.py gpu build` in the queue and the
paired `gpu verify --publish` replays the original frontier before admission.
These four archives are historical and keyed to the snapshot sources. The
checkout reader requires a separately qualified checkout binding. Active
view capacity includes replayed controls.
[Builder and verifier](../scripts/toys/benchmark_f0_centre.py) ·
[Paired evidence and price](experiments/2026-11-20_legacy_centred-f0-fixed-lookup-packages.md)

The checkout-native fixed lookup archives occupy 104.95 MiB in the same
directory and end in `-fixed-lookup-7748c8ceda6e66e5.ptd`. The four shape
buckets share the step-4737 EMA and bind 4,684,030 active view slots plus
one sentinel and up to 16,384 acquisition rows. The builder is
`benchmark_f0_centre.py gpu build`, with published admission by the paired
`gpu verify --publish` on the original 145,260 physical views from 21750.
`challenge_f0_score.gpu` uses these archives automatically when the
source-keyed files and table capacities match. Explicit backend choices
remain available. `casmi.one.fread` shares the same collation and wire
execution and retains its raw inference packages.
[Qualification and breakdown](experiments/2026-11-20_legacy_one-native-frozen-f-execution-path.md)

For structure exposure in the writer prior, [the original normalized keys](../data/tmp/v13/execution_root_v4/arrays/keys.npy) cover all 8,383,807 original corpus rows in order (`S14`, 117,373,426 bytes, SHA-256 `922013dfab43244ee496981ccf9b7ff488ae5416b7b8d5bbe5276db9aae628cc`). The frozen builder `casmi.denovo.data.prepare_keys` used `casmi.chem.metric_key` on each non-excluded source spelling, with blanks for excluded or failed rows. The source `data/denovo/corpus/corpus.parquet` has SHA-256 `5d85231e82859be88a2c398ee18ef3d56709c083029688b4437c5673b6bab2db`. Apply the recorded row exclusions before appending the separate `wpack2/prior_added.parquet` entries. The writer-origin study uses this mapping to distinguish a real negative membership from an unnormalized alias. [Frozen builder](../data/tmp/v13/execution_root_v4/source/src/casmi/denovo/data.py)

The [alternate writer A′ evidence](../data/eval_lists/v1/q_aprime_step15000) stores sequence log probabilities in nats for the exact canonical drawing and native bag at 1,098,864 distinct `(qid, drawing_id)` pairs. `scores.parquet` has UInt32 identifiers and a nullable Float64 score, 1,097,904 finite pairs, 8,101,992 bytes, SHA-256 `f1825f1ec0069aad9a025aaa16a45a651d059c1d348781f2893d814c709466df`. The 16,185-byte [binding](../data/eval_lists/v1/q_aprime_step15000/binding.json) identifies the checkpoint, CE handling, exact support, compiler/native parity and resource costs. Consumers are the c2 ranker, scorer-origin comparison and prospective write issuer. [Scorer](../scripts/toys/challenge_cross_q_score.py) · [Origin evaluator](../scripts/toys/challenge_cross_q_eval.py) · [Training membership](../scripts/toys/challenge_cross_q_exposure.py)

The [CASMI 2022 confirmation manifest](../data/splits/panel_policy_fresh.parquet) is an internal, evaluation-only panel of 156 c2-unexposed metric keys on 145 formulas, with 2,022 raw-matched acquisitions. It occupies 766,810 bytes, SHA-256 `ee50321daddbc123fa9a99c7e1a47b5a8e11b40e936087aa26a1248cddc36537`. The query membership, normalized collision energies, six native adducts and 22 dependency digests are in the [panel receipt](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/panel.json). The consumer is the prospective .510 placement check. Raw spectra have their own open licence. The organizer’s publicly released answer key and the label-bearing joined file have no separate redistribution licence. [Rights by source](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/external_sources/PROVENANCE.md) · [Organizer link correction](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/external_sources/PROVENANCE_ADDENDUM.md)

The [Enveda-180 external panel](../data/splits/panel_enveda_ext_frozen.parquet) is an internal, evaluation-only panel of 110 metric keys on 109 formulas, with 450 timsTOF spectra in the hidden test's adducts. Each spectrum's release peaks are embedded in the file. It occupies 126,631 bytes, SHA-256 `36e61d184bb2d7cc8ae1785b61437c55f6b028a1ea03f5647a85c869f854441a`; the sorted key list hashes to `c4f9230dfe1ee56d498c32a0e0759d4308411de3ce2747ce3717a02dd4f89d30`. It was frozen on 2026-11-20 before any model scored it.
- **Origin:** Astra's physically verified unexposed Enveda Zenodo subset (CC BY 4.0).
- **Exclusions:** development truth keys and formulas, including the `s2_window` decision harness.
- **Negative exposure:** 79 keys appear as wrong candidates in decoy, F0 or c2 training tables (`negative_exposures`); 31 never do.
- **Catalogue:** 107 keys are in the catalogue and 3 are absent. None is in COCONUT or LOTUS.
- **Peak density:** the release was filtered at about 1% of base peak, so spectra have a median of 18 peaks against the hidden test's 230.

[Builder](../scripts/macro/panel_enveda_freeze.py) · [Receipt with input digests](../data/tmp/macro_20261120/panels/enveda_ext_freeze.json) · [Exposure screen](../data/tmp/macro_20261120/panels/enveda_ext_screen.parquet)

The [CASMI 2016/2017 exposure screen](../data/tmp/macro_20261120/panels/casmi1617_screen.parquet) covers 188 CASMI 2016 and 170 CASMI 2017 answer keys. The downloads are in `data/raw/casmi_hist/`. Its [summary](../data/tmp/macro_20261120/panels/casmi1617_summary.json) leaves 0 and 4 c2/F0/dev-unexposed keys. It was built by the [screen script](../scripts/macro/panel_casmi1617_screen.py).

The [H2 frozen zero-exposure holdout suite](../data/splits/h2_frozen_20261127/manifest.json) is a **strictly zero-shot-only** 3-stratum external holdout of **507 unique tautomer-canonical metric keys** (`1,929` spectra, `all_keys_sha256: 503433d29828b7e42f61d1e86b9c1d8bf426043e0e0f47bef400ca1d78b8bbff`, `~124 MB` total including 10-ppm DB candidates) built on 2026-11-27 (`scripts/fwd_cascade/build_h2_holdout.py`, `mlq 27734`) with verified `0` overlap against all `274,494` exposed keys (`corpus` 274,194, `library` 274,340, `wpack`/`wpack2` 266,527, `W1` 2,750, `NP500` 500, `H1` 154):
- **`H2-EnvedaExt` (`110` keys, `450` timsTOF spectra, `108` families):** from `panel_enveda_ext_frozen.parquet` (`107` C2 / `3` C3, `0` NP-DB, `102` `syn<=5`, `38` neg, `7` Na+); note `79/110` appeared as negatives in legacy decoy tables (`31/110` have `0` negative exposure).
- **`H2-ExtZeroCE` (`97` keys, `156` Orbitrap/QTOF `0%`-CE spectra, `77` families):** `gnps_ext` CC0-1.0 no-CE (`52`), `MassSpecGym[test+val]` strict `metric_key` zero-exposure (`25`), and `CASMI-2017` strict positive-unexposed (`20`; `4` also unexposed to legacy c2/F0 negatives per `casmi1617_screen`), with `77` C2 / `20` C3, `22` heavy `>=550 Da`, `35` NP-DB.
- **`H2-MultiplexHeavy` (`300` keys, `1,323` CC0-1.0 Orbitrap spectra, `151` families):** stratified from `library_gnps` `gnps-multiplex_ext` (`200` PubChem C2 + `100` novel C3, `150` heavy `>=550 Da`, `113` `[M+Na]+`, `10` NP-DB, `173` `syn<=5`).
- Includes competition-schema `test_native.parquet` and `test_ce_masked.parquet` (100% null CE), plus CPU-built 10-ppm `candidates_db.parquet` (`3,113,683` rows, `119.7 MB`, exact `metric_key` `is_true`, `curated_flags`, zero `pc_sids`) and `candidates_k128.parquet` (`2.97 MB`). Consumers: zero-shot evaluation of `E2E v10.2`, `Forward-v4`, `TreeCross-v7b`, `Writer v4/v5`, and `Stage2-v5.3+`. [Record](experiments/2026-11-27_lead_h1-autopsy-and-h2-freeze.md)

The [complete .510 order](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/release_order.parquet) stores metric identity, original source, physical representative ID and 1-based slot across all 2,750 bags (25.9 MiB). All 68,725 issued positions match the original release. [Placement API and builder](../scripts/toys/challenge_safe_placement.py) · [Frozen constraints and result tables](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/CONTRACT.md)

### Independent challenger reads, 2026-11-20

All paths below are relative to `data/tmp/toys_20261119/astra/`. These receipts and projected query outcomes are used by `CHALLENGE.md` and the corresponding ABLATIONS entry.

| Directory | Rows, builder, approximate size |
|---|---|
| `challenge_editor_menu/` | `retrieved_starts.parquet` stores the 16,549 original K1 donor occurrences and their cached Tanimoto values. `per_query.parquet` covers all 685 held-out queries, empty repair menus, exact reach and incumbent overlap. `witnesses.tsv` identifies the two incremental keys. The directory’s `read.py` joins the K1 and BOND2 archives with the registered fingerprints, about 200 KiB total. |
| `challenge_information/physical/` | A normalized peak matrix (640,510,498 B) for the 380,421 selected library rows and their 39,556,286 peaks, plus 665,185 unique pair scores in distances.parquet (9.73 MiB). Local physical.py, evaluate.py and two-view read. event_outcomes.parquet, target_pairs.parquet and rates.tsv feed the information and source-transport study. Total about 662 MiB. |
| `challenge_information/transport/` | 2,750 query-level windows, .510 actual ranks and availability, central and extreme 24-anchor weights and measured-panel transport by source/class. Local read.py, public.py and companion builders. Approximately 0.5 MiB, used by the information study. |
| `challenge_f0_placement/displacement/placebo/` | Per-edge donor assignments, 69,018 physical F inputs, 28,893 conditional-q inputs and matched null/alternative comparisons. Shared source script scripts/toys/challenge_placebo_score.py; lookup and analysis in q_prior/. About 134 MiB across ledgers, numerics and physical arrays. Consumers include the listed-candidate and write-placement studies. |
| `challenge_sparse_copies/census/` | 112,638 B row table and 121,683 B pair table of sparse served-library spectra matching another identity. The local read.py projects the library v1 mirror ledger; consumed by the copy-aware validation and top-reference exposure studies. |
| `challenge_c2_510/` | 1,428 C2 exact ranks from the full .510 order and 2,749 historical query weights for each public-score witness (64 KiB outcomes, 20 KiB witness table). Local read.py and transport.py. Consumed by the C2 opportunity study. |
| `challenge_c2_510/placement/discriminative/retuned/` | `read.py` pairs fixed-slot MRR for the three retuned arms on 1,750 positive-weight historical queries. The independent challenge uses the twelve formula-clustered contrasts in `receipt.json` (about 4 KiB). |
| `challenge_c2_510/placement/discriminative/paired_refresh/swap/` | `prepare.py` binds 1,949 historical same-formula pairs on intact bags and 610 pairs with matched single scans. A further 58 near pairs relax acquisition matching. The registered classes are in `classes/owners.parquet` (19 KiB) and pairwise Morgan similarities in `similarity/`. `score.py` reads the four directional spectrum–drawing combinations with the frozen origin, MLE and listwise writers. `summarize.py` reports formula-weighted assignment, individual wins and margins. The independent challenge and c2-rank consume the frozen outputs. |
| `challenge_c2_510/placement/discriminative/paired_refresh/` | Protected measured TRAIN reciprocal controls and the shared mining input. `guard_causes/named_count.py` joins signed writer bags, protected formulas and scan-copy components into 7,889 ordered bags and 2,979 same-formula pairs. `select_pairs.py --named` signs the formula-disjoint choices. `natural/read.py` counts archived companion nominations. `tranche/build.py --named` binds 128 mining owners. `singletons/bind.py` binds the matched acquisitions, 512 fit and 98 continuation-control pairs in `singletons/pairs.parquet` (106 KiB). Consumers are the c2-rank and W1 inverse blocker studies and the independent challenge. About 2 MiB including sensitivity ledgers and receipts. |
| `challenge_decoder_mass/` | Per-query table of 688 original A draw batches joined to nine D1 traversal scores per target (32 KiB). Local read.py. Consumed by the writer probability audit. |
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

### Issued-list rerank study

The [rerank study](experiments/2026-11-19_legacy_issued-list-ranking-budget-and-reader.md) retains its small
reproduction and result files under `data/tmp/rerank_20261119/`. No new per-structure or per-spectrum store.
The allocation reads the existing manifest, issued orders, DB, corpus-anchor and cached Morgan arrays. The
readers use released all-formula c2 likelihoods, the f0 step-4737 sidecar, legacy W1 forward/inverse evidence
from the headroom serving table, and the W1 library score table. `inputs.sha256` (1,456 bytes) binds the
input receipts, archives, score tables and store metadata.

| File | Scope | Size | Builder and consumers |
| --- | --- | ---: | --- |
| `allocation_queries.parquet` | 8,250 arm/query rows, W1, weight-2 and shipped25 including misses; original rank, top blocker key and chemistry, formula and one-blocker oracles | 138,414 B | `scripts.rerank.allocate`; both readers, loss attribution |
| `allocation.csv`, `rivals.csv`, `allocation_usage.json` | 79 arm/source/class/tier and 484 blocker strata; one CPU resource receipt | 69,064 B | `scripts.rerank.allocate`; ablation tables |
| `reader_queries.parquet`, `reader.csv`, `reader_usage.json` | 2,750 W1 issued-list bags; 702 summary rows; coefficients, coverage and resources for 32 conditional-logit fits | 254,699 B | `scripts.rerank.reader`; hierarchical controls and ablation tables |
| `hierarchical_queries.parquet`, `hierarchical.csv`, `hierarchical_usage.json` | 2,750 bags; 540 summary rows; coefficients and resources for 24 fits | 198,809 B | `scripts.rerank.hierarchical`; ablation tables |

### Denovo reach and protected admission

`data/tmp/denovo_20261119/` contains the preregistered D0/D1 predictions and D0 replay results.
D0's `per_query.parquet` contains 2,750 native issued pairs, the exact full-pool availability
flag, writer coverage, issued list length, and RR for each reserve/scorer (85,341 B).
`result.json` holds source and policy aggregates and resource receipts (49,275 B).
`scripts/denovo/admission.py` ([retired](maintenance.md#retired-code-november-21)) reads eval_lists/v1, the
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

The provenance follow-up under the same experiment uses the existing DreaMS shards and spectrum IDs in
`data/tmp/dreams_20261108/emb`. It reads selected acquisition rows and does not extend that embedding cache.
`scripts.rerank.source_bar` replays the archived within-origin coefficients and consumes the 24-moment public
response inventory. Its `source_bar.csv`, `source_bar_public_bounds.csv`, and `source_bar_usage.json` are
112,009 B together. They store the eight-AUC × four-scale grid, aggregate results by cell, and 64 compatible
public-mixture ranges. `scripts.rerank.source_probe` evaluates five heads across source and formula folds.
`source_probe_queries.parquet` has one row per issued-list query with out-of-fold RR and held-out origin quality.
It is 288,774 B. The associated `source_probe_quality.csv`, `source_probe_rr.csv`,
`source_probe_public_bounds.csv` and `source_probe_usage.json` summarize the per-method reads and 40 fits.
Consumers for both studies are the [follow-up ablation record](experiments/2026-11-20_legacy_confidence-gated-insertion-against-actual-510.md).

The listed placebo read under `data/tmp/rerank_20261119/listed_placebo/` extends the usable f0 evidence to
matched donor acquisitions while preserving the published v1 native manifest. The matcher and GPU writer
are Astra's shared `inventory.py` and `scripts/toys/challenge_placebo_score.py`, bound by
`scorer_inputs.sha256` (preparation) and `scorer_run_inputs.sha256` (scoring).
`scripts.rerank.placebo` builds the explicit endpoint/donor ledgers and reads the shared kernel outputs.
Consumers are the listed-blocker ablation, the insertion placebo and later compatible f0 readers.

| Contents | Rows and binding | Bytes |
| --- | --- | ---: |
| `edges.parquet`, `bags.parquet`, `f_requests.parquet` | 12,870 plain-W1 blocker edges, 69,349 donor bags, deduplicated score requests including numerical controls | 1,255,143 |
| `fragment_recovery.parquet`, `fragment_native_controls.parquet` | 578 shared molstore rows, 12 native parity checks | 4,670 |
| `library_views.parquet` | 164,438 endpoint/bag rows with W1 entropy features and explicit missing reference evidence | 288,859 |
| `scoring/f_results.parquet` | 145,260 keyed f0 view scores including retained controls | 676,091 |
| `scoring/f/spectra/`, `scoring/f/acquisition.pt`, `scoring/f/corpus_scan_ids.npy` | 12,195 ordered donor/control scans, peak features and step-4737 encodings; reused through Astra's shared scorer | 76,127,372 |
| `paired_margins.parquet`, `summary.csv`, `uncertainty.csv`, `structure_controls.csv` | 56,157 measured edge/reader/assay pairs, grouped contrasts, uncertainty and invariant provenance/count margins | 894,268 |
| `*_usage.json`, `scoring/{prepare-f,gpu}.json`, `scoring/f/prepare.json`, `mlq_job.txt` and scorer receipts | CPU, GPU, checkpoint and numerical receipts; job 21750 | under 12 KiB |

`scripts.rerank.mix24` adds `exact_mix24.csv` (28,879 B, 216 witness/arm outcomes) and a 665 B resource
receipt to `data/tmp/rerank_20261119/`. It consumes the two frozen reader ledgers and the exact 24-anchor
vectors in Astra's `mix24/witnesses.parquet`. `scripts.rerank.provenance_placebo` adds the
`within_origin_placebo*` summaries and receipts (86,035 B total), joining the listed panel and Astra's
insertion q/F outputs by their declared physical keys. The consumer is the
[exact mix and within-provenance ablation](experiments/2026-11-20_legacy_confidence-gated-insertion-against-actual-510.md).
`exact_mix24_placebo_inputs.sha256` binds the external reads and local reader/edge ledgers.

### Physics placement support

`data/tmp/physics_20261119/placement_support/` retains the diagnostic for the 4,872
same-formula metric-key crossings in Astra's .510 placement loss ledger. It holds
`crossings.parquet` (266,351 B, per-edge support mass and fragment-table count margin),
`summary.tsv` (10,253 B, source and Tanimoto breakdown), `f_margin.tsv` (5,980 B,
source and native F margin sign), and `usage.json` (2,730 B, bindings and resources).
`placement_support_first/usage.json` is the first run's resource comparison. Builder
[scripts/physics/placement_support.py](../scripts/physics/placement_support.py) reads
the archived chemistry ledger, eval_lists/v1 acquisitions, the shared spectrum store,
and registered molstore records. The ABLATIONS entry consumes these files. No
fragment or spectrum store was extended.

`data/tmp/physics_20261119/matched_panel/` retains the prospective S2 assignment
panel of 7,138 same-formula member/scan pairs. `pairs.parquet` (226,924 B) binds
physical spectrum positions and packed fragment rows to the distinct endpoint keys
and registered Morgan distances. `summary.tsv` (287 B) counts source, CE and
similarity support. `usage.json` (1,591 B) records source table bindings and resource
measurements. `matched_panel_first/usage.json` preserves the original resource
measurement. [Builder](../scripts/physics/matched_panel.py) projects ksel's S2 member
IDs, kgroups rosters and conditions, the registered mirror groups and the anchor
fingerprints. The physics assignment evaluation and the ABLATIONS entry consume
these files.

`scripts.rerank.requirement_curve` adds `calibrated_requirement.csv` (120 AUC/panel rows), its CPU
receipt and the system Matplotlib plot (139,725 B together) to `data/tmp/rerank_20261119/`. It reuses the
frozen within-origin scores and exact mix24 witnesses. `scripts.rerank.source_probe --calibration-only`
adds `source_calibration.csv`, `source_calibration_bins.csv` and `source_calibration_usage.json`
(766,614 B total) for pooled, per-source and mix24 reliability of the archived heads and homolog
sensitivity. The [calibration ablation](experiments/2026-11-19_toy-synth_the-f-world-search-and-verification-against-a.md)
consumes both output sets. The original per-query ledgers keep their existing bindings.

`data/tmp/physics_20261119/placebo_support/` joins the rerank listed-blocker and
Astra insertion ledgers to native fragment support and each ledger's primary exact
same-formula donor F. `edges.parquet` (797,342 B) represents 16,271 same-formula
edges keyed by ledger and edge ID. `support.tsv` (16,096 B) groups support and
allocated judge loss by band and origin, `support_by_source.tsv` (34,519 B)
adds source, and `exact_donor.tsv` (2,163 B) records common-support margins.
`usage.json` (3,843 B) binds inputs and resources. Builder
[scripts/physics/placebo_support.py](../scripts/physics/placebo_support.py) reads
the frozen ledgers, eval_lists/v1, registered native spectra and molstore, and the
earlier physics insertion audit. Its consumers are the physics judge design and
ABLATIONS readout.

`scripts.rerank.catalogue_c3` audits the 1,146 original C3 queries against the unmasked current isomer-store
build, using the existing positive anchor map and certificate shortlist plus competition-key cache. It writes
`catalogue_c3.parquet`, `catalogue_c3_ranks.csv`, `catalogue_c3_placebo.csv` and `catalogue_c3_usage.json`
under `data/tmp/rerank_20261119/` (129,141 B together). The
[static C3 membership ablation](experiments/2026-11-19_legacy_physics-support-and-exact-donor-f-on-both-placebo-ledgers.md) consumes them.
Original C3 labels describe simulated catalogue absence. The evaluation harness removes truth-equivalent
catalogue rows for those queries. The unmasked audit is diagnostic data. Reintroducing its truth hits
during evaluation would leak masked answers. [C3 split](../src/casmi/core/data/splits.py) ·
[Candidate mask](../src/casmi/core/eval/candidates.py)

### Cached rank and LSE comparisons

`data/tmp/cached_rerank_20261120/` holds the [cluster rerank receipt](../data/tmp/cached_rerank_20261120/cluster.json)
and `cluster_queries.parquet` (5,500 query/roster rows), the
[LSE edge receipt](../data/tmp/cached_rerank_20261120/lse.json) and
`lse_edges.parquet` (7,138 cached exact-donor edges), and the
[matched fixed-bank receipt](../data/tmp/cached_rerank_20261120/fixed_lse.json)
with `fixed_{arithmetic,lse}_rr.parquet` (2,750 query rows per arm).
The builders [cluster_hedge.py](../scripts/rerank/cluster_hedge.py) and
[f0_lse.py](../scripts/rerank/f0_lse.py) read registered fingerprints and
existing physical score ledgers. The outputs back the cached ranking
tests in ABLATIONS. The judge's matched baseline, raw and centred input
schema is the original frontier feature table.

`data/tmp/judge_analog_20261119/{eval64,eval128}/` adds the matched cap
banks with 509,462 / 600,889 peak rows (about 14.4 / 17.0 MB including
offsets and recipes). Both preserve the original donor and condition
files by reference. [Builder](../scripts/rerank/analog_repack.py) ·
[Run receipt](../data/tmp/judge_analog_20261119/peak_caps.json)

The c2-rank consumer path `data/tmp/f0_centre_20261119/features.parquet`
points to `frontier/features.parquet`. Job 21852 publishes that table from
the validated 21840 physical scores.

The published frontier feature file is 12.04 MB (1,382,499 PairTable rows);
`centres.parquet` is 2.70 MB (129,640 graph/formula/adduct rows).
[Publication receipt](../data/tmp/f0_centre_20261119/frontier/publish.json) ·
[Fixed-slot replay](../data/tmp/f0_centre_20261119/frontier/read.json)

The [aggregate audit](../data/tmp/f0_centre_20261119/aggregate_audit.json)
records disjoint reuse from the four step-4737 physical score ledgers,
remaining requests by bucket and frontier proxy errors. The
[bounded peak audit](../data/tmp/f0_centre_20261119/aggregate_peak_bound.json)
counts exact m/z/condition groups on the existing acquisition pack.
[Builder](../scripts/rerank/f0_aggregate_audit.py).

`data/tmp/physics_20261119/assignment/` is the typed measured assignment
pack (about 350 MiB). `pairs.parquet` maps 25,963 measured quartets to
deduplicated physical drawing/acquisition instances. `instance_key.npy`
stores packed kgroups row and physical corpus spectrum ID. `contact.npy`
stores fp16 typed fragment contacts; `query.npy` holds shared observed
peak features, and `inst_off.npy`, `scan_off.npy`, `dense_scan.npy` and
`spectrum_row.npy` bind their ranges. Builder and consumer
[scripts/physics/assignment.py](../scripts/physics/assignment.py) use kgroups
and the registered S2 assignment panel. Resource and input receipt is
`usage.json`.

`data/tmp/physics_20261119/synthetic_support/` is the CPU condition inventory
of 18,803 eligible measured training quartets against wpack2's prior key index
and synth2's condition arrays. `pairs.parquet` preserves prior row lookups and
condition state, `summary.tsv` gives coverage counts and `usage.json` binds
resources and archive inputs. [Builder](../scripts/physics/synthetic_support.py)
uses the canonical prior-key encoding from the aligned checkout. The physics
synthetic-arm design and ABLATIONS consume the inventory.

`data/tmp/physics_20261119/base_requests/` binds the 22,071 exact S2
physical scoring requests for c2-rank's frozen baseline, including the
registered kgroups drawing and corpus spectrum-row ID. `requests.parquet`
and `usage.json` are consumed by the exact-scan base comparison. Builder
[scripts/physics/base_requests.py](../scripts/physics/base_requests.py).

`data/tmp/physics_20261119/c2_roster/` binds all 1,382,499 existing c2-rank
eval rows to the current shared molstore generation and the token reader's
ordered acquisition IDs. `roster.parquet` is the row/scan adapter input,
`coverage.tsv` records the missing and truncated strata, and `usage.json`
binds source hashes and resources. Builder
[scripts/physics/c2_roster.py](../scripts/physics/c2_roster.py). The
[external-arm exporter](../scripts/physics/export_arm.py) maps exact
physical view scores back to c2-rank's query/drawing IDs, retaining missing
outputs when any requested scan is unsupported.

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
`data/tmp/physics_20261119/fragment_profile/` is the representative measured
sparse fragment bank for 7,977 frozen c2 eval drawing/bag rows. It stores
10,613,647 exact mass-matched edges and 3,444,429 referenced graph-fragment
tokens (about 490 MiB total). `pairs.parquet` fixes the pair IDs, `views.parquet`
fixes the physical graph and scan requests, `*.npy` holds shared query data
and offsets, and the four `*.bin` streams hold fragment and ion-edge arrays.
`build.json` binds source, schema, scale and resources. Builder
[scripts/physics/fragment_bank.py](../scripts/physics/fragment_bank.py)
uses the registered molstore generation, roster, and native corpus scans.
The sparse judge and resource-sizing analysis consume the bank.

`data/tmp/physics_20261119/measured_r1/` holds the signed Astra training-side
fragment coverage by source, producer and record status, plus its input and
usage receipt (~5 KB). Builder `scripts/physics/measured_side.py` verifies
candidate and graph IDs against the original side and binds shared molstore
rows. The physics Judge uses this coverage to price preparation of the
production c2 training side.

`data/tmp/physics_20261119/measured_prefix{128,512}/` contains the exact
bindings of Astra's signed first128 native candidate rosters to
`data/aligned/hardneg/v1/sides/c2rank_first128_r2/joint/cands`. Both include
122 fit bags. Builder `scripts/physics/measured_side.py --prefix`; consumer
`scripts/physics/train_joint.py` uses the signed candidate row positions.
`measured_prefix128/bank/` is the complete measured physics input
(86 MB, 1,700 pairs and 9,060 physical views), built by
`scripts/physics/fragment_bank.py`. The 512 side keeps only its bound
1,712-row roster and receipt (~80 KB). `measured_prefix_spelling.json`
records the exact spelling coverage lookup for both rosters.

`data/tmp/physics_20261119/synth2_drawings/` (~0.19 MB) binds 1,091 exact
`data/aligned/synth2` prior rows to raw DB rows, drawn graph SIDs, graph
byte digests, exact SMILES and shared molstore rows. Builder
`scripts/physics/synthetic_drawings.py` uses the simulator's DB and drawn
graph maps. Its append added 955 shared molstore records at
[18,026,683, 18,027,638), with 39.15 MB of column data. Existing cache
readers can reuse those records.

`data/tmp/physics_20261119/synth2_roster/` contains the embargoed 512-list
pretraining roster (1,818 pairs), with up to three distinct same-formula
rivals per synthetic truth. Its compatible sparse fragment bank takes
about 52 MB. Built by `scripts/physics/synthetic_roster.py` and
`scripts/physics/fragment_bank.py`, consumed by the shared Judge trainer.

`scripts/macro/relatives.py` writes `data/tmp/macro_20261120/relatives/`. `relations.parquet` (31,863,899 B)
has one row per candidate–relative pair: the 11 nearest measured library structures by Morgan r2/2048 Tanimoto for
each of 82,117 eval_lists v1 candidates, with plain, shift-augmented and placebo entropy similarities to the query
and an own-key flag. `cands.parquet` (9,419,394 B) aggregates those to per-candidate scores, with the candidate's
own key kept (`dep`) and removed (`rel`). `build.json` (527 B) is the CPU receipt. `scripts/macro/relatives_read.py`
writes `read.json` (16,061 B): coverage, relation-band tables, pairwise wins and the cross-fitted arms by class. The
inputs are eval_lists v1, the spectra store, the eval-protocol split masks, `Mirrors` and the Morgan cache. The
[relatives ablation](experiments/2026-11-20_legacy_macro-relatives-measured-spectra-on-the-510-lists.md)
and `docs/macro-2026-11-20.md` §2 consume them.

`scripts/macro/d0_c2.py` writes `data/tmp/macro_20261120/d0/` (6.0 MB). `c2side/` holds the c2 read inputs for
Astra's 160 frozen reference-fidelity panels: `pairs.parquet` (12,980 B; one singleton bag per panel query scan),
`bags.parquet` (2,186 B), `cands/` (44,097 B; 2,025 (scan, structure) pairs under the panel formula) and
`spell.json` (818 B). `tok.npy` (393,332 B) and `tok_off.npy` (16,336 B) are the production bf16 per-token
conditional and prior NLLs, with receipt `read.json` (721 B). `c2side32/` links the same inputs and holds the full fp32
read (`tok.npy` 786,536 B, `tok_off.npy`, `read.json` 737 B). `c2_cond/`, `c2_pmi/`, `c2_cond32/` and `c2_pmi32/`
each hold Astra's assay outputs with c2's score in place of the simulated cosine, under `all/`, `query_unexposed/`,
`query_and_truth_unexposed/` and `all_unexposed/` (c2 training-pack membership). `assay.json` (32,980 B) gathers the
combined-energy band rows, the bf16−fp32 differences and the exposure shares. `support.json` (160 B) counts W1
stage-2 support. The inputs are Astra's `challenge_reference_fidelity/reader/` contests and `f0_blind_l8/`, the
production c2 checkpoint, `data/aligned/wpack2` and `data/eval_lists/v1`. The
[D0 ablation](experiments/2026-11-20_legacy_macro-d0-c2-on-astra-s-reference-fidelity-panels.md) and
`docs/macro-2026-11-20.md` §3-§4 consume them.

`scripts/macro/a1_probe.py` writes `data/tmp/macro_20261120/a1/probe.json` (4,523 B): the known-first reordering
simulated on `data/eval_lists/v1` by class under the native judge, the registered .484 stand-in, the solved
absent share and gross absent credit under each RR assumption, and C3 RR by nearest-library band. Its inputs are
`data/eval_lists/v1/{rows,queries}.parquet` and Astra's `challenge_native_sim/binding/joint_incumbents_2750/queried.parquet` (W1 and .510 issued ranks). The
[A1 ablation](experiments/2026-11-20_legacy_macro-a1-known-first-simulated-like-for-like.md)
and `docs/macro-2026-11-20.md` §1a consume it.

`data/tmp/physics_20261119/measured_guarded{128,512}/` supersedes the
`measured_prefix{128,512}/` spelling bindings. It uses Astra's signed
guarded R2 joint candidate store. The 128-attempt bank hardlinks the
original evidence after verifying its ordered physical rows and peak
coordinates. Use the guarded receipt and candidate store for training.

`data/tmp/physics_20261119/d11_f_teacher/` is the frozen F scalar teacher
input/output for denovo D11. `scripts/physics/f_teacher.py` verifies
denovo's signed branch and view plan, excludes D10 formulas/physical scans
and uses the guarded R2 drawings. The prepared stage holds 1,520 exact
graph/scan keys, 380 reused molstore drawings, 304 packed corpus scans,
and input receipts (~0.4 MB). The score stage exports one unrounded
native likelihood per requested `(graph_sid, spectrum_row)`, with null
for unread views and a checkpoint/request/score receipt. Denovo's
`value_teacher_labels.py` aggregates only complete own/donor contrasts.

`data/tmp/physics_20261119/axial_price.json` (~1 KB) records candidate-peak
cell counts and largest complete lists for the guarded measured and
synthetic banks. It reads only their existing offsets and pair keys.
The pooled/axial experiment uses it to set whole-list batch budgets.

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

### Guarded spectral-analog reader

`data/tmp/analog_ctx_20261124/coverage/` holds the per-query top-25 distinct-key donor ledgers and `coverage.json` for np500, clean_z and H1, including the z_np subset. Each ledger retains physical query and library rows, entropy and modified cosine similarity, matched peak counts, exact and measured mass differences, and the query–donor Morgan radius audit. `scripts/analog_ctx/coverage.py` reuses the serving entropy index and binds the simdata v2 outer-key and acquisition embargo. The files occupy 1.9 MiB. [Coverage record](experiments/2026-11-24_analog-ctx_guarded-coverage.md)

`data/tmp/analog_ctx_20261124/localization/` contains 6,486 fixed truth–rival records and the localization receipt (376 KiB). `scripts/analog_ctx/localization.py` reads the donor ledgers and existing K3 fragment cache to compare formula-compatible and atom-aligned fragment support. [Localization record](experiments/2026-11-24_analog-ctx_mapped-fragments.md)

`data/tmp/analog_ctx_20261124/training-refs/` (2.9 MiB) binds 4,096 guarded public measured owners, 65,168 same-formula candidate slots and 32,504 donor pairs. `scripts/analog_ctx/train_refs.py` uses the simdata v2 physical fit rows and the npneg served-composition candidate plan. `training-pack/` (436 MiB, builder `scripts/analog_ctx/prepare.py`) addresses the same lists and only four donors per query, with typed padded atom neighborhoods, candidate–donor atom correspondences, and physical peak alignments. It reads the registered drawn-graph and Morgan stores and records exact exclusions and file hashes. `scripts/analog_ctx/train.py` consumes the pack. [Roster record](experiments/2026-11-24_analog-ctx_neural-training-roster.md) · [Preparation record](experiments/2026-11-24_analog-ctx_neural-context-pack.md)

`data/tmp/analog_ctx_20261124/eval/{np500,np500-perm,h1,w1}/` are staging packs for 303,162 / 303,162 / 76,600 / 1,371,319 frozen candidate rows (1.3 / 1.2 / .34 / 6.0 GiB). `scripts/analog_ctx/eval_pack.py` builds their signed graph, atom correspondence and spectral arrays. Each pack carries its physical donor and candidate ledgers. `scripts/analog_ctx/score.py` consumes those arrays and emits one residual score per physical candidate. [Evaluation pack record](experiments/2026-11-24_analog-ctx_guarded-evaluation-pack.md)

`data/tmp/analog_ctx_20261124/fit/` stores one 69,496-byte run checkpoint and its fit receipt. `scores/` holds 2,054,243 neural candidate scores and control columns across the four frozen packs (44 MiB). `gate.json` and `peak-attribution.json` bind the guarded donor and baseline files and the score receipt. `scripts/analog_ctx/{report,attribution}.py` are the CPU readers. [Training record](experiments/2026-11-24_analog-ctx_listwise-fit.md) · [Held-out gate](experiments/2026-11-24_analog-ctx_held-out-gate.md) · [Peak attribution](experiments/2026-11-24_analog-ctx_peak-attribution.md)

`data/tmp/iso_rag_20261124/c1-fit/` (2.3 MiB) and `c1-w1/` (668 KiB) hold candidate-conditioned
C1 opportunity censuses for 20,658 strict Stage 3 fit and 2,750 W1 union bags. Each holds the audited
`pairs.parquet` of native bag, candidate, query scan and reference row, physical containment witnesses,
and a receipt binding the guard, roles and source slate. `scripts/iso_rag/c1_census.py` builds the
diagnostic. Blind spectral retrieval must choose the actual reference roster. [Opportunity census](experiments/2026-11-24_iso-rag_c1-reference-coverage.md)

`c1-w1-cross-adduct/` (880 KiB) holds the same W1 bag/candidate schema under a same-polarity,
carrier-adjusted 20 mDa neutral-precursor comparison, with its freshly replayed containment
copy ledger. [Cross-adduct census](experiments/2026-11-24_iso-rag_c1-cross-adduct-opportunity.md)

`data/tmp/iso_rag_20261124/selection/` (492 KiB) contains 358 selection and 358 calibration owners,
1,923 issued acquisitions, replayed copy witnesses, the full reserved physical/key veto, all 2,417
inherited fit candidate veto rows, and the native shape reuse census. `scripts/iso_rag/selection.py`
builds the signed role inputs for future independent Stage 3 scoring and calibration.
[Independent roster record](experiments/2026-11-24_iso-rag_independent-selection.md)

The production `eval-np500-k128-input/` (2.4 MiB) and `eval-h1-k128-input/`
(1.1 MiB) bind the existing guarded donor tables to the native candidate,
graph and acquisition rows, including present and ABSENT twins. The corresponding
`eval-np500-k128-sidecar/` (34 MiB) and `eval-h1-k128-sidecar/` (17 MiB) carry
sparse peak alignments and candidate/donor features for 975 bags with 83,678
rows and 308 bags with 38,540 rows, respectively. `clean-z-stage/` (4.4 MiB)
binds 68,104 candidates to seven native views, with a signed 738-query
denominator and 685 verified scoreable queries. `clean-z-sidecars/` (24 MiB)
holds the seven matching donor-evidence packs. Exact identity is disabled in all
three panel families. `scripts/iso_rag/stage_eval.py` and
`scripts/iso_rag/stage_clean_z.py` stage inputs. `scripts/iso_rag/pack.py`
assembles the typed payloads consumed by IsoFormer Stage 3 `score-bags`.
[Production inputs](experiments/2026-11-24_iso-rag_production-inputs.md) · [Native sidecars](experiments/2026-11-24_iso-rag_native-sidecars.md)

`eval-w1-window-count/` (4 KiB) records the exact independent precursor-window
geometry for the W1 lane, used to allocate the streamed retrieval workload.
[W1 window count](experiments/2026-11-24_iso-rag_production-inputs.md)

`fit-input/` (6.3 MiB) contains 82,616 donor slots for the strict Stage 3
slate, two contained-copy ledgers and the signed three-bag fit exclusion.
`fit-sidecar/` (363 MiB) assembles peak and pair evidence on those 20,658
native bag slots and 861,758 candidate rows. It binds the fit exclusion
digest. Build with `scripts/iso_rag/stage_fit.py` and `scripts/iso_rag/pack.py`.
Use the signed exclusion with both paired Stage 3 training commands.
[Fit input and containment](experiments/2026-11-24_iso-rag_production-inputs.md) · [Fit sidecar](experiments/2026-11-24_iso-rag_native-sidecars.md)

`fit-impact/` (60 KiB) holds the signed 2,750-query W1 denominator
and the source-level and scored-acquisition quarantine flags. It
also binds the corresponding fit and held copy witnesses and attestations
that all 39 witnessed reserve scans are outside both issued roles.
`scripts/iso_rag/fit_impact.py` builds it for exposure-qualified Stage 3
reporting and any backbone refit that reuses these outer panels.
[Inherited exposure flags](experiments/2026-11-24_iso-rag_production-inputs.md#signed-inherited-exposure-flags)

`eval-w1-input/` (12 MiB) holds the signed 2,750-bag union-128
input with 351,632 candidates, 10,917 guarded donor slots and
1,963 raw and carrier-aware copy witnesses. Its matching
`eval-w1-sidecar/` (117 MiB) supplies 215,948 aligned native peak
positions. One bag has no nominees and stays in the denominator.
Build with `scripts/iso_rag/stage_eval.py` and `scripts/iso_rag/pack.py`.
The native Stage 3 score path consumes the sidecar and the signed
input's native read table.
[W1 input](experiments/2026-11-24_iso-rag_production-inputs.md) · [W1 sidecar](experiments/2026-11-24_iso-rag_native-sidecars.md#w1-sidecar-and-output-verification)

`held-roster/` (1.9 MiB) freezes 358 selection and 358 calibration
owners and their constructed present/ABSENT twins. `held-native/`
(1.9 GiB) contains 42,223 native graph rows, 1,923 physical scans,
86,733 candidate rows and 119,175 counted graph/acquisition keys.
`held-reference/` (176 KiB) binds 2,860 guarded blind slots by owner.
`held-library-input/` (96 KiB) binds those donors to the two native
views. `held-sidecar/` (34 MiB) contains their 110,625 aligned peak
positions with identity disabled. Builders are
`scripts/iso_rag/{held_roster,held_geometry,held_donors,pack}.py`.
Use `score-bags --bag-lane` and `scripts.iso_rag.held_read` for separate
selection and absence calibration under the constructed pair protocol.
[Native held record](experiments/2026-11-24_iso-rag_held-native.md)

`shift-audit.json` (16 KiB) binds the signed production arrays to
invariant, shifted-only and mixed-acquisition coverage across W1
C2/C3, np500, clean-z and H1 mass bands. Build with
`scripts/iso_rag/shift_audit.py`.
[Shifted alignment audit](experiments/2026-11-24_iso-rag_shifted-support.md)

`source-structures/` (111 MiB) holds source accessions, drawings and
standard and corrected keys from six structure release families,
with October and November COCONUT and both LIPID MAPS views.
`source-spectra-fast/` (23 MiB) and `source-spectra-hmdb/` (676 KiB)
bind normalized acquisition metadata, allowed origin and corpus
copy checks. Builders are `scripts/iso_rag/{source_structures,source_spectra}.py`.
New raw inputs are the COCONUT November CSV lite ZIP (190 MiB),
MassSpecGym v1 TSV (251 MiB), the dated LIPID MAPS CC0 structure TSV
(7.6 MiB) and its CC BY experimental standards JSON (15 MiB).
The source manifests bind their exact paths, versions and bytes.

`open-source-c3/` (428 KiB) holds the first DB and source-projection
read. `open-source-c3-exact/` (432 KiB) holds the formula-independent
final read. The `source_audit.py` builder signs 1,504 panel queries,
32,015 exact source witnesses, global standard-key coverage and
panel counts under the declared source unions. The earlier read
supplies the signed standard DB projection reused by the final read.
`open-source-c3-refcheck/` (40 KiB) contains the `source_refcheck.py`
copy-screen receipts, 67 targeted W1 records, and the links and groups
binding them to held and serving acquisitions.
[Open-source coverage record](experiments/2026-11-24_iso-rag_open-source-c3.md)

`data/tmp/iso_rag_20261125/h1-adduct-physics/` (4.0 MiB) binds the
154 frozen H1 owner ranks and 995,899 native edge counts in `slate/`,
exact peak selection and annotations for 1,997 acquisitions in `peaks/`,
and paired truth and same-formula rival edge masks in `edges/` and
`edges-tight/`. Builders are
`scripts/iso_rag/h1_{slate,peak,edge}_physics.py`. The two
`mechanisms*.json` reports join the masks on physical peak ordinals via
`scripts/iso_rag/h1_physics_report.py`. These are evaluation artifacts.
[H1 physics record](experiments/2026-11-25_iso-rag_h1-adduct-physics.md)

`data/tmp/iso_rag_20261125/catalogue-variant-*/` holds the initial
exact witness (20 KiB), deferred witness (28 KiB), complete cold index
(35.4 MiB) and complete-index exact window verification (16 KiB).
`catalogue-variant-cost.json` (4 KiB) records the source collision
census. `catalogue-variant-canonical.json` binds logical row parity
to the production sidecar. The builder reuses the shared
`corpus_structure_info_v1` store (44 MiB after appending 845,042
worktree descriptor rows, recorded in `catalogue-descriptor-reuse.json`).
[Catalogue preservation record](experiments/2026-11-25_iso-rag_catalogue-variant-preservation.md)

The live candidate CLI opens the matching catalogue companion and
assigns a release-local physical drawing handle. The drawing's own
provenance and exact key flow into the candidate ledger, and library
matching for drawing variants uses exact identity.
`data/tmp/iso_rag_20261125/variant-nomination/` (24 KiB) seals 26
alternate candidates on the guarded 204-qid z_np production mass
window replay. Build with `scripts.iso_rag.catalogue_variant_nomination`.
[Variant nomination record](experiments/2026-11-25_iso-rag_catalogue-variant-nomination.md)

`data/tmp/iso_rag_20261125/carrier-product/` holds the shared strict
IsoFormer A/B epoch plan (6.4 MiB, 13,635 fit and 807 validation
owners) and `gate-input.json` (22 KiB) binding the H1 and NP500
fixed context, native count geometry and raw spectrum offsets.
Both arms reuse the same V2 frozen backbone and fit copy
exclusions. `fit-control/` and `fit-carrier/` hold the final
EMA, optimizer state and run logs (142 MiB each). `scores/`
holds the eight fixed context score tables and their receipts
(7.0 MiB, 326,636 physical scored rows). `gate.json` and the
H1/NP500 per-query tables (128 KiB total) bind the matched
metric-key ranks and the NP500 acquisition permutation.
Use `scripts/iso_rag/carrier_product.sh` for staging and
`scripts.iso_rag.carrier_product_gate` for the read.
[Matched carrier-product record](experiments/2026-11-25_iso-rag_carrier-product-matched.md)

`data/tmp/iso_rag_20261125/live-serving/` contains the blind
H1 runtime profile (154 bags, 19,703 candidates, 8.9 MiB of
local sidecar and roster files). Its `native/` view links the
existing counted geometry and provides the exact formula
roster. `scripts/iso_rag/live_profile.py` binds the archived
hybrid ledger, physical raw stores and per-bucket FP16
check. The staged local Kaggle shadow overlay (200 MiB) in
`kaggle/` uses the same V2 weights and live producer. At
runtime the frozen S2o hybrid search writes `analogs.parquet`,
`analog-queries.parquet`, and `analog-input.json` under its
existing work path. `casmi.isoformer.library_live` reads that
receipt and packs the guarded evidence just for retained
Stage 3 nominees. The runner deletes the temporary donor
sidecar after scoring.

`data/tmp/iso_rag_20261125/wide-donors/` (2.7 GiB) seals the
R25/W4 producer check. `live/` contains the H1 adapter output
for 154 queries and 19,703 candidates. `h1-k128-sidecar/`,
`np500-k128-sidecar/`, and `clean-z-sidecars/` cover 308,
975 and 685 offline bags, with input ledgers in sibling
directories. The H1 R4 control uses the same physical inputs
and current empty-bag policy. Build with
`scripts/iso_rag/live_profile.py prepare --donor-width 25`,
the eval stagers and `scripts.iso_rag.pack`. Stage 3 requires
the candidate-conditioned donor readout for the signed v2
bundle. `donor_present.npy` binds scalar-only donor availability.
Peak geometry and exact evidence use the first four slots.
[Wide donor record](experiments/2026-11-25_iso-rag_wide-donor-sidecar.md)

`fit-sidecar/` holds 20,658 fit bags and 861,758 candidates
(1.64 GB of arrays). `w1-sidecar/` has 2,750 bags and 351,632
candidates (633 MB). `held-sidecar/` keeps 1,432 bags and
86,733 candidates (162 MB). The sibling inputs bind each of
the original native stores. Rebuild with `stage_fit`,
`stage_eval`, and the `held_donors` retrieve and attach commands
under `scripts.iso_rag`, using `--donor-width 25` at retrieval.
`fit-input/blocked-fit-bags.parquet` retains the three blocked
fit bags, and `fit-impact/w1-query-flags.parquet` supplies the
broader 14-owner quarantine. The fit and held receipts record
zero issued-lane copy witnesses and zero held donor conflicts
under the combined copy closure.
[Production pack record](experiments/2026-11-25_iso-rag_wide-donor-materialize.md)

`data/tmp/iso_rag_20261125/v4-preflight/` contains the
R4/R25 strict-fit views and held R25 mask bound to the
Omni V4 copy embargo. The 2.1 GiB logical array directory
shares extents with the original signed packs. It certifies
six excluded fit bags, two held ledger slots sharing one
vetoed donor, native fit and validation geometry, all
existing eval lanes and a separate S2 counted-pair census.
Build with `scripts.iso_rag.v4_preflight`. The W1 comparison
uses the same 2,736-query quarantine as the wide packs.

`data/tmp/iso_rag_20261125/donor-signal-audit/` (104 KiB) holds
the same-slot Flash⁴ and ModCos⁴ donor weighting audit and
per-bag RR@25 results for W1, H1 and np500. Reproduce it
with `scripts.iso_rag.donor_signal_audit`.
[V4 and donor audit record](experiments/2026-11-25_iso-rag_v4-preflight-donor-completeness.md)

`data/tmp/iso_rag_20261125/v4-flash-sidecars/` contains 24
signed v3 fit/eval packs with a raw Flash-Entropy scalar and
a literal candidate/donor metric-key mask for 12 paired
R4/R25 views. Its 3.3 GiB logical size shares extents
with the original alignment and pair arrays. Build with
`scripts.iso_rag.flash_sidecars` and read with
`--library-flash-analog`. The fit views bind the same
six exclusions as `v4-preflight/`. The W1 source receipt
records which aligned Flash scores are available at the
selected physical rows.
[Flash readout record](experiments/2026-11-25_iso-rag_v4-flash-analog-readout.md)

`data/tmp/iso_rag_20261125/v4-counted-donor-plan/` holds
the shared Omni V4 Stage 3 optimizer input. Build it with
`scripts.iso_rag.v4_counted_plan`. The native S2 and S3 plans
are 29.1 and 119.4 MB. The projected R4 and R25 Flash fit views
bring the tree to 2.1 GiB logical, with unchanged arrays shared
by reflink. The planner partitions the native ordinary S2
archive at the inherited 500 formula groups, removes training
rivals that carry their corrected keys, and verifies exact edge
counts across both epochs. The strict S3 packs and the two
Flash fit views also withhold inherited validation identities.
The receipt binds the 15,528-step Omni V4 backbone, the existing
six fit exclusions, both projected Flash manifests and the two
native plans. The consumer is signed `casmi.isoformer.train_s3`
with 9,576 fixed updates. Independent selection and calibration
still use the signed outer packs.
[Counted plan record](experiments/2026-11-25_iso-rag_v4-counted-donor-plan.md)

`data/tmp/iso_rag_20261125/e2e-full-scan-c1-overlay/` contains
the signed retrospective W1 exact-scan replay built by
`scripts.iso_rag.c1_multiscan`. Its `exact-features.parquet`
is 38.6 kB with 1,056 scored native candidate rows indexed by bag,
corrected key and graph row. It provides three comparison values
with explicit nulls for absent measurements. The report binds the
copy closure, donor inputs and E2E v1 score receipt. It is diagnostic
input for the native E2E library comparator.
[Full-scan C1 record](experiments/2026-11-25_iso-rag_e2e-full-scan-c1.md)


`data/tmp/iso_rag_20261125/e2e-library-topology/w1-r25/topology/`
is a 51 MiB diagnostic companion to a reflink of the signed W1
R25 library pack. Build it with `scripts.iso_rag.topology_sidecar`.
Its candidate arrays index the 351,632 native parent candidate
rows and the four physical peak-aligned slots. Two per-peak
arrays qualify 113 carrier-corrected neutral shifts in the
guarded W1 pilot. Exact scores cover 921 candidates and use
all independently admitted scans for their fixed exact owners.
`LibrarySidecar.open(..., topology=True)` checks the parent
manifest, companion outputs and shape contracts before the E2E
head can read it. The fit path rejects its diagnostic purpose.
[Native topology record](experiments/2026-11-25_iso-rag_e2e-library-topology.md)


`data/tmp/iso_rag_20261125/e2e-wide-topology/w1-r25/topology/`
is the 2.6 MiB sparse R25 diagnostic companion for the same W1
parent, built by `scripts.iso_rag.topology_wide`. Its signed
`site_keys.npy` indexes the candidate ordinal and physical
donor rank for 597 MCS rows. `ion_keys.npy` indexes bag,
acquisition, native peak and physical donor rank for 18,538
alignments. The existing full-scan comparator stays byte-identical.
The native E2E reader gathers at most two certified slots per
candidate in this pack and rejects it for fitting.
[Sparse R25 record](experiments/2026-11-25_iso-rag_e2e-wide-topology.md)


`data/tmp/iso_rag_20261125/e2e-topology-lanes/` holds four
reflinked native R25 parents with sparse `topology/` companions
built by `scripts.iso_rag.topology_wide --lane`. The new arrays
total 20.4 MiB across `fit`, `held`, `np500-k128` and `h1-k128`.
Fit binds the counted Stage 3 plan, inherited-validation veto and
blocked bags, then samples 768 acquisitions among realized fit
rows in the first 2,400 updates. Held and transfer companions
cover all shared acquisitions and signed native variants. Each
companion uses explicit missing full-scan exact masks and retains
its existing base evidence. Native train and score paths consume
the nested receipt with the opt-in `library_topology` flag.
[Independent topology builds](experiments/2026-11-25_iso-rag_e2e-topology-lanes.md)


`data/tmp/iso_rag_20261125/e2e-topology-w1-full/w1-r25/`
reflinks the approved W1 parent and adds a 33.0 MiB native
topology companion for all 2,736 copy-qualified bags.
`scripts.iso_rag.topology_w1_full` builds and verifies four
contiguous acquisition shards under `e2e-topology-w1-full/shards/`.
The final topology manifest binds those receipts and 22,304
candidate–donor site rows. Full-scan exact masks are missing
to match the other independent topology companions.
[Full W1 topology record](experiments/2026-11-25_iso-rag_e2e-topology-w1-full.md)


`data/tmp/iso_rag_20261125/e2e-route-gradient-dose/` binds
four 16-group native V4 replays to the independent sparse R25
companions (112 KiB total). Each JSON receipt records the sampled physical
bags, the native edge counts, the signed retained intensity with
event variation, the multi-edge ceiling and the analytic/native
gradient checks. Build with `scripts.iso_rag.route_dose --lane`.
[Route-gradient dose record](experiments/2026-11-25_iso-rag_e2e-route-gradient-dose.md)


`data/tmp/iso_rag_20261125/e2e-route-throughput/` holds the
105 MiB signed route-profile `geometry.pt` archive of 64
native dose cases, its `geometry.json` receipt, the fit
site-support ceiling, and `cuda.json` with post-emission
timings and operator attribution. Build the CPU archive with
`scripts.iso_rag.route_profile_inputs`. Replay it by trusted
SHA using `scripts.iso_rag.route_profile_cuda --blocks 4 --repeats 2` under mlq.
[Route-throughput record](experiments/2026-11-25_iso-rag_e2e-route-throughput.md)

`data/tmp/iso_rag_20261125/e2e-staged-routes/` holds the signed
113 MiB `counted-geometry.pt` replay of 64 native batches and
its geometry and CUDA receipts. Build using
`scripts.iso_rag.route_profile_inputs --stage` and replay by
digest using `scripts.iso_rag.route_profile_staged`. Production
training, evaluation and serving stage the formula CSR from
each finalized native batch without a persistent route cache.
[Staged route record](experiments/2026-11-25_iso-rag_e2e-staged-routes.md)

`data/tmp/codex_e2e_perf_20261126/replay.pt` holds a 220 MiB
snapshot of eight consecutive native IsoFormer-E2E v7 joint S2/S3
training draws, with signed active rows, edge counts, and library
evidence. Build and consume it through
`scripts.iso_unfreeze.joint_step_perf`. The digest receipt binds
the v7 config, data order, and fit sidecar.
[Training replay protocol](experiments/2026-11-26_codex-perf_e2e-step.md)

[Live serving record](experiments/2026-11-25_iso-rag_live-shifted-donor-serving.md)

### Reference reader inputs (`data/libmatch/`, `casmi.libmatch`, branch `libmatch`)

- `store/k128/` (1.7 GB; `python -m casmi.libmatch.store`, `file_arrays` keyed on the library store's `mz.npy`):
  per row of `data/library/spectra_store` (corpus rows first), the top 128 peaks by intensity re-sorted by m/z
  (`mz` f32, `inten` f16 scaled to max 1), `n`, `accurate` (any third decimal), `mode`, `adduct`, `domain`, `lib`,
  `precursor`, `ce_unit` (0 unknown, 1 eV, 2 NCE, 3 V), `ce_lo`/`ce_hi`, `mol_id`. 43 CPU-s, 3.3 GB anon peak.
- `lists/` (`python -m casmi.libmatch.lists {train,bench,np-series} [--provenance drop|keep|rivals]`): CSR lists
  of query bag x candidate keys x reference store rows (`q_off q_rows c_off c_key r_off r_rows label meta.parquet
  report.json`; `c_key` is `lists.structures()` key id). `train_v2` (91 MB): 136,204 lists from library anchors
  outside bench v3 dev truths, `held_panels`, the Enveda panel and fresh embargoes (59.6 CPU-s, 8.7 GB anon peak).
  `bench_{rivals,drop}_v2`: the 2,750 bench v3 dev queries under the served mask (`usable_served.npy`, 2.1 MB: the
  `eval_library` mask of bench v3). `np-series_{drop,rivals}_v2`: the 2,000 guard-clean np-series queries.
  `{bench,np-series}_keep_v2`: the same queries with the query's collection kept for every candidate (the only
  lists where a truth has same-collection references; calibration input). `{np,enveda}-series_rivals_served_v2`:
  the served condition (guard spectra and keys withheld; all C2).
- `control/v1/` (4.5 MB; `python -m casmi.libmatch.control`): the pair-feature LightGBM (`model.txt`), its scores
  on the evaluation lists (`<list>.parquet`: li, ci with -1 the null row, gbm, rule, ef_max, count) and `read/`.
- `reader/v1/` (`python -m casmi.libmatch.train fit`): checkpoint, `model.pt`, `train_log.json`, raw logits per
  evaluation list (`<list>.parquet`: li, ci, logit), `read/` (`python -m casmi.libmatch.read`). The `*_keep_v2`
  logits were scored on CPU in fp32 (`train score --device cpu --names ...`); the rest on GPU in bf16 (CPU vs GPU
  on np-series rivals: correlation .998, median absolute difference .02 at logit sd 5.1).
- `calib/v1/` (`python -m casmi.libmatch.calib`): per list, the reference conditions of every candidate
  (`<list>_cond.parquet`: li, ci, truth, n_ref, n_same, tier, ce5, sim_all, sim_matched, sim_cross over all query
  scans x kept references), the fitted LLR grid (`llr_table.parquet`), fused bench reads (`<list>_rr.parquet`) and
  `read.json`. 100 CPU-s for the conditions, 70 s for the read.
- `xpanel/v1/` (`python -m casmi.libmatch.xpanel --baseline`): the guarded cross-collection near-isomer panel.
  `queries.parquet` (qid, key, lib, adduct, row: one spectrum per guard key x collection x [M+H]+/[M-H]-),
  `refs.parquet` (qid, side truth/rival, key, lib, row, tanimoto), `report.json` with the entropy baseline. 30 CPU-s.

Consumers: `casmi.libmatch.read`, `casmi.libmatch.calib`, `casmi.libmatch.xpanel` (ABLATIONS 2026-11-20 libmatch
entry).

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
The [centred f0 scoring adapter](../scripts/rerank/f0_centre_score.py)
now takes preparation code and the physical ledger reader from the merged
checkout. The GPU phase uses f0fast's checkout-mode executor and verifies
that its model sources agree byte-for-byte with the merged model. The
registered step-4737 checkpoint SHA remains the data binding. Each phase
receipt records the imported model source paths. The old snapshot is
historical data.

### Per-spectrum score retention for centred f0

Keep the frontier's `groups.parquet` (2.05 MB),
`f_requests_all.parquet` (1.10 MB), and `scoring/f_results.parquet`
(2.37 MB) with its `scoring/gpu.json` parity receipt. The first table
maps the exact formula/adduct groups to physical `(sid, spectrum_row)`
pairs. The next two hold cached and newly read scalars, respectively.
The verified background loader joins them on the physical key and
prefers the earlier bound scalar when both are available. Together they
retain all 408,033 readable frontier background scores. The public
feature table and `centres.parquet` are derived summaries.

Keep the same per-spectrum key and checkpoint binding for any later
full-bank cache slices. Arithmetic, temperature-specific log-mean-exp
and future reweighting can all read the same scalars. The cached
[fixed-bank comparison](../data/tmp/cached_rerank_20261120/fixed_lse.json)
reused them for beta 1 with no scoring rerun.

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
F prediction and scoped cost. The earlier all-pairs variant is in `all_pair_preflight.json`. The builder is `scripts/denovo/steering_preflight.py` ([retired](maintenance.md#retired-code-november-21)).
`guide.parquet` (1.6 MiB) binds 564 spectrum/formula rows, the 200 T-D fresh
restart rows, and 323,328 sparse transitions, action tokens and soft scores.
`guide.json` gives capacity, vocabulary, SHA-256 and scoped cost. Builder
`scripts/denovo/steering_plan.py` ([retired](maintenance.md#retired-code-november-21)) uses the registered L2 and holdout F scores,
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
reads A on CPU. `scripts/denovo/crossed_bags_sensitivity.py` ([retired](maintenance.md#retired-code-november-21)) produces
`sensitivity.json` (3.8 KiB), with checkpoint receipts and score-margin
direction by T-C rival role. Consumers are the D10 ablation and value-head plan.

`data/tmp/denovo_value_20261120/` records signed guarded first128 R2 native
candidate branch support. `branches.parquet` holds 512 path divergences and
D10 formula eligibility; `preflight.json` binds the published physical side
and reports support. `prepared_only.json` is the preliminary c5-only witness and
`overlap.json` the exact D10 identity/formula/scan check. Builder is
`scripts/denovo/value_branches.py` ([retired](maintenance.md#retired-code-november-21)). It reuses guarded candidate token offsets and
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
`scripts/denovo/value_teacher_labels.py` ([retired](maintenance.md#retired-code-november-21)) binds the returned F scores and
derives crossed terminal targets. `scripts/denovo/value_rollouts.py` ([retired](maintenance.md#retired-code-november-21)) writes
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
`catalogue_c3.parquet` and the checked-out `scripts.rerank.catalogue_c3`
membership reader. The reader uses the shared isomer index,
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

D22 adds `data/tmp/denovo_precision_20261120/d22/`, with paired
`cuda_positions.{json,tsv}` and `positions.{json,tsv}` (about 32 KiB
allocated). `scripts/denovo/path_positions.py` reuses the signed D17
path and T-D acquisition inputs, comparing common-memory BF16 and FP32
decoders on CPU and CUDA. The CUDA receipt binds job 22028's reference
gate and event timing. Consumer is the production precision qualification
discussion. No historical q artefacts are regenerated here.

D22's `cross_device.json` (~1.5 KiB) joins the two saved per-position
traces on precision, scored token index and token ID. It records dense
and incremental CPU-to-CUDA scalar gaps on the one matched path. The
builder is a projected Polars join and grouped sum over the outputs of
`path_positions.py`. D22 consumes it without a model reread.

D7's `fixture.parquet` and `fixture.json` in
`data/tmp/denovo_parity_20261119/` bind its 18 ordered raw token
trajectories, formula counts, 75 physical scans and masked/unmasked CPU
FP32 path references. They also record the historical D1 BF16 CUDA
teacher totals. `scripts/denovo/parity_fixture.py` joins the existing
holdout, wpack2 and archived position data. Consumer is f0fast's writer
precision qualification. It is separate from the D12 crossed-path fixture and
serves as evaluation evidence only.

D23's blinded tape at `data/tmp/writer_a_baseline_20261120/` (~43 MiB)
contains the 524 request rows, 512 actual raw paths and incremental
log probabilities per bag, and the decode and resource receipts.
`scripts/denovo/writer_baseline.py` uses the frozen yardstick's request
and membership tables to make the label-free input, then reads the
writer A checkpoint and the existing corpus spectrum store. No
ranker consumed the tape. The stopped CPU preparation populated the
shared `data/cache/rdkit-*/writer_lexical_tape/` cache (5.6 MiB) with
raw drawing to canonical drawing, elements and skeleton certificates
using `td_keys.normalize` via `casmi.cache.cached_values`. Those records
are reusable by future writers.

D24 lives under `data/tmp/denovo_edit_miss_20261120/` (7.2 MiB).
`scripts/denovo/edit_miss_benchmark.py` binds 138 historical C3 .510
misses to the frozen writer yardstick. `queries.parquet`,
`parents.parquet`, and `blocked.parquet` hold blind bags, 2,180 allowed
physical parent drawings, and the exact .510 key membership.
`initial_graphs/` and `continuation_graphs/` are cached supplemental
seed arrays for the supplied drawings missing from the shared graph
pack. `edits.parquet` holds 39,396 case/key proposals with exact SMILES,
parent, edit wave, and proposer priority. `seal.json` binds the inputs,
`readout.parquet` and `curve.tsv` hold evaluation-only labels and
source-formula summaries, and `result.json` binds the outputs and
the cached-score capacity. The edit evaluator and lead consume the
results. The existing `judge_edit_drawings/` operation cache now
holds 748 KiB across the original pilot and D24.

D25 uses `data/tmp/denovo_edit_net_20261120/` (~90 MiB). The
`edit_net.py` stages freeze the 73,562 exact edit pairs and 36,217
eligible alternatives, 68,375 issued top-25 incumbent pairs, the native
physical scans and Astra policy. `seed_graphs/` caches the previously
unregistered parent cuts and graphs. `fread/` holds signed requests,
registered graph-to-fragment rows and the step-4737 output of 22064.
`refresh/fread/` holds the exact archive positions refreshed by 22070
with the same runtime. Both reuse the existing signed spectrum pack.
`f0.parquet` and `incumbent_f0.parquet` contain the accepted complete
bag scores with missingness, sealed by `gather_f.json`. `issue.json`,
`issued25.parquet`, `paired.parquet`, and `d24_f0_ranks.parquet` hold
evaluation results and proposal diagnostics. The paired truth ledger is
evaluator-only. D25 and Astra's placement comparison consume these files.

`data/tmp/denovo_provider_inventory_20261120/PROVIDERS.md` (~11 KiB)
is the static de novo provider inventory handed to Astra for the future
masked ABI. It records the source and rebuild conditions for candidates,
seeds, hints, scores and metadata. The worktree's tracked
[provider inventory](history/denovo-provider-inventory-2026-11-20.md)
is the source. No prospective data or model read produced this artifact.

`data/tmp/denovo_joint_triage_20261120/` holds the D26 CPU triage.
`scripts/denovo/joint_triage.py` reuses D24's exact capped edit slate
and D25's bound F0 score view. `scores.parquet` holds 3,213
query/drawing rows with v3_frag inverse evidence and same-drawing
F0. `result.json` binds the inverse checkpoint and records
coverage, top-5/top-25 and resource accounting. The files serve
the development-only edit verifier decision.

D27's `data/tmp/denovo_wave1_reach_20261120/` holds the exact
original D14 wave-one replay on the 96 far dev misses. The
`scripts/denovo/wave1_reach.py` builder uses the D24 cohort and
D14 parent selection. `parents.parquet` and `queries.parquet` bind
761 eligible exact parents and their blind bags. `seed_graphs/`
caches missing parent cuts and graphs. `edits.parquet` records the
ordered unique novel edits. `result.json` binds them and counts
exact truth keys at each predeclared cutoff. D27 and the lead use
the readout to decide whether this proposal path warrants a judge.

`data/tmp/physics_20261119/{synth2_roster,control64_prefix128}/cands/`
holds exact literal spelling bytes and whole-list lexical eligibility
for the two declared sides (under 0.2 MB combined). It is packed by
`scripts/physics/literal_side.py` from the registered hard-negative
literal cache. `control64_prefix128/bank/` holds the same canonical
61 control lists' physical evidence, 861 pairs and 4,323 views (~47 MB).
The paired protocol config and CPU price are in
`data/tmp/physics_20261119/axial_first/`. The shared Judge consumes
these candidate, evidence and split receipts.

`data/tmp/physics_20261119/axial_first/fit_cpu/` holds the two matched
CPU-trained Judge states, 861 scores per arm, and training receipt
(~0.62 MB). `control_read/` contains 64 paired control RR/top1 rows
and support/uncertainty summaries. Builders `scripts/physics/train_joint.py`
and `scripts/physics/read_control.py`; consumed by the axial comparison
and its ABLATIONS entry.

`data/tmp/physics_20261119/d11_f_teacher_guarded/` is the final D11
scalar teacher release. Its receipt binds both exclusion sources, the
D10 guard and the final donor plan. It hardlinks the original 1,520
score rows. The old `d11_f_teacher/` release path is held as lineage.
Use the guarded path in denovo's `value_teacher_labels.py`.

`data/tmp/physics_20261119/alignment_first/` holds the matched
aligned/sham/token-only Judge on the signed control64 roster. It contains
the frozen config and price, CPU fit states and scores (~0.86 MB), exact
all-64 and common-support ranks under `vs_*/`, and the origin × Tanimoto
table under `bands/`. Builders `scripts/physics/train_joint.py`,
`scripts/physics/read_control.py` and `scripts/physics/control_bands.py`.
The latter filled 752 missing exact drawings in the shared
`morgan2-2048` cache.

`data/tmp/physics_20261119/peak_cap_first/` holds the frozen config,
two CPU-trained pooled Judge states, and 861 identical drawing keys
with scores per arm (~0.60 MiB total). Both arms read the same existing
fragment banks. Builders are `scripts/physics/train_joint.py` for the
fit and receipts, `scripts/physics/read_control.py` for the exact 64
matched rank rows under `control_read/`, and
`scripts/physics/control_bands.py --peak-cap` for the origin and
Tanimoto read under `bands/`. The exposure receipt joins the truth
pair's supported view IDs to scan lengths. Consumers are the peak-cap
ABLATIONS entry and the unified Judge.

`data/tmp/physics_20261119/peak_cap_fit256/` holds the signed adaptive
fit bank (256 physical lists, 3,616 drawings, 18,298 views, ~179 MiB)
and its exact literal side (254 supported complete lists).
`scripts/physics/fragment_bank.py --reuse-views` reused 9,060 physical
views from `measured_guarded128/bank` by molstore drawing row and
corpus scan under matching store generations and physical coordinates.
`scripts/physics/literal_side.py` used the shared literal spelling
cache. The expanded cap comparison consumed these with the prior
control bank and uses the same scoring and read builders as
`peak_cap_first/`. The folder contains matching cap64/cap128 states,
config, price, and control receipts linked from ABLATIONS.

`data/tmp/physics_20261119/no_caps_scope/` holds the 10,749 frozen
W1 blocker edge rows, their 24,591 distinct issued drawing/physical
scan requests, and the step-4737 coverage, baseline RR and projected
peak-work receipt. Builder `scripts/physics/no_caps_scope.py`.
It reads integrate2's audited cohort, the signed release archives
and the native spectrum offsets without repeating fragment matching.
Consumers are the full stored-peak likelihood comparison and its
ABLATIONS entry.

`data/tmp/physics_20261119/molecule_first/` holds the graph-only
control on the original signed alignment comparison (~2.8 MiB).
`fit_cpu/molecule_summary.npz` stores one 216-float summary per
2,890 registered molstore rows, ordered by physical row. The fitting
receipt binds the three source banks and rosters. Builders
`scripts/physics/train_joint.py` (`molecule_compare`),
`scripts/physics/read_control.py --reference-fit` and
`scripts/physics/control_bands.py --molecule-reference`. Consumers are
the graph-only control and the residual Judge design gate.

`data/tmp/physics_20261119/floor_n0/` stores the hypothetical
1%-of-base cutoff exposure per native scan and query for the 400
visible placeholder and 2,750 eval queries, plus affected reader work
and cost anchors. Builder `scripts/physics/floor_probe.py`; consumer
the N0 robustness pricing entry. It holds no perturbed model scores.

`data/tmp/physics_20261119/slot_scope/` binds the 922,852
compatible movable residual Judge rows of job 22034 in exact
incumbent order to the aligned table, signed formula folds and
existing molstore rows. The roster and receipt occupy ~17.7 MiB.
`slot_peak_{profile,direct_profile,connected_profile}/` each hold a
24-query, 9,798-row candidate peak-coverage profile (~0.23 MiB
each). Builders `scripts/physics/slot_scope.py` and
`scripts/physics/slot_peak_contacts.py`. The eight numeric outputs
are uniform and intensity-midrank coverage for the four ion-family
indicators. Readers gather `(qid,drawing_id)` against the same
five-fold residual placement harness.

`data/tmp/physics_20261119/slot_peak_contacts/` publishes the
same eight coverage columns for all 922,852 signed movable
candidates (19.75 MB). `usage.json` binds the physical sources, row
counts and reused profile, and `validation.json` confirms exact key
order and finite scores. This is the input to
`scripts/c2rank/placement_train.py --contacts`.

The coverage folder also retains `replay_contrast.json`, a copy of
the native-weighted paired coverage/zero comparisons from c2-rank's
full-roster replay of job 22042.

`data/tmp/physics_20261119/full_peak_{first,fit256}/` holds the
paired pooled 128/all-stored fragment-peak fits on the same 61
readable protected controls. The directories occupy ~210 MiB
and ~268 MiB. `fragment_bank.py --all-stored-peaks --reuse-views`
reuses existing exact drawing/scan edges and recomputes only newly
admitted peak matches. The 122-list measured and control bank
expansions are in `full_peak_first/`; the second 254-list fit
reuses that control bank. Each directory stores the matched config,
price, model states, scores, edge receipts, paired control ranks,
and origin/Tanimoto cells. Consumers are `train_joint.py` mode
`full_peak_compare`, `read_control.py`, and
`control_bands.py --full-peak`.

The [c2 full-peak inventory](history/c2-full-peak-inventory-2026-11-20.json)
is a 9.1 KB aggregate receipt over the wpack2 role rows, 2,750 native eval
bags and signed 1,024-bag continuation fit. It contains count distributions,
quota losses, input hashes and measured CPU/memory, with no duplicated
per-spectrum records. Builder
[scripts/physics/c2_peak_inventory.py](../scripts/physics/c2_peak_inventory.py)
reads registered physical offsets and bound rows. Consumer
[full-peak c2 encoder plan](history/c2-full-peak-plan-2026-11-20.md).

The c2 graft input receipts are under
[data/tmp/physics_20261119/c2_peak_graft/](../data/tmp/physics_20261119/c2_peak_graft).
The stored and raw policies each bind the admitted fit population and all
2,750 native eval bags to ordered physical scan IDs. Their per-bag
`{fit,eval}_peak_extent.parquet` files carry full and released-support counts
and a strict more-than-half loss flag. The raw policy adds a sparse
`raw_peak_tails.npz` extension (8,265,946 bytes) of the existing corpus
spectrum store. It stores only the missing cleaned m/z and intensity records
for 1,312 checked at-limit scans, with empty tails for rows whose full clean
count equals 512. The original top-512 m/z and intensity arrays reproduce
exactly before a tail is admitted. No peak records are copied for other rows.
[Builder and reader](../scripts/physics/c2_peak_inputs.py) ·
[Raw input receipt](../data/tmp/physics_20261119/c2_peak_graft/input_raw/peak_input.json) ·
[Stored input receipt](../data/tmp/physics_20261119/c2_peak_graft/input_stored/peak_input.json).

The c2 [intensity mark receipt](../data/tmp/physics_20261119/c2_full_peak/peak_marks.json)
stores the normalized mark log ratios, acquisition context labels,
signed TRAIN and raw-tail bindings, and repeat calibration metrics for the
all-peak/capped graft comparison. Its two tables (Pluskal/Orbitrap and pooled
Pluskal) share their measured support. Unknown contexts contribute neutral
log odds. The JSON is about 7 KiB and stores no per-peak or per-molecule
arrays. The builder
[scripts/physics/c2_peak_marks.py](../scripts/physics/c2_peak_marks.py)
reads protected-panel-filtered fit rows, projected corpus acquisition metadata
and the sparse raw restoration. The c2 full-peak adapter consumes it.

The c2 graft experiment's
[parity receipt](../data/tmp/physics_20261119/c2_peak_graft/input_raw/parity.json)
also binds the two prepared host caches. `fit_batches.pt` (26 MiB,
1,017 bags and 31,626 candidate paths) and `profile_batches.pt` (1.3 MiB,
three actual batches) contain compatibility writer annotations, grouped
canonical tokens and ordered physical scan IDs. Builder and consumer
`scripts/physics/c2_peak_train.py` reuses the discriminative cohort and
separate registered raw tails. The prepared caches do not duplicate
the all-clean peak payload.

In the registered c2 graft input directory, the full and released-support
arms add two `.pt` adapter checkpoints (~2.0 MB each), two fit receipts,
two exact 935,017-row slot exports (~18.7 MB each) and two read receipts.
Both score 1,347,720 canonical paths on the original c2 spelling banks.
`scripts/physics/c2_peak_train.py` binds and builds them. Its profile
receipts record the fitted path and device budgets. The
[placement export](../data/tmp/physics_20261119/c2_peak_graft/input_raw/placement)
is ~39 MB including the combined score frame, Astra's issued lists
and full per-query ranks, the paired comparison and confidence intervals.
`scripts/physics/c2_peak_placement.py` builds it using Astra's issuer.
Consumers are the c2 encoder ablation and the native .510 gate.
The [Occam .510 experiment bundle](../data/tmp/occam_20261120) occupies about 396 MiB. `costs.json` records the two log penalties learned from the protected c2 draw-split TRAIN truth bags after the external-panel key and formula veto. `features.parquet` (39 MiB) stores broad, penalized and one-cut exact-H support for 935,017 compatible fixed-slot representatives (883,210 finite) keyed by query and physical drawing. It reads the signed .510 release lists, native acquisitions and the current k3 molstore. [Feature builder](../scripts/probes/occam.py) · [Prior receipt](../data/tmp/occam_20261120/costs.json)

The [rank driver](../scripts/probes/occam_rank.py) binds the same candidates to archived W1 features in `rank-inputs.parquet` (81 MiB) and the W1 query folds in `folds.parquet`. `s{1,2}-{base,occam}/` holds the four five-fold LightGBM ensembles and their receipts, with corresponding held-out scores in `*-oof.parquet`. `slot-scores.parquet` (129 MiB) contains eight arms of exact query/drawing/metric-key scores on common support for Astra's placement runner. `placement/` holds its outputs on all 2,750 lists. The gate receipt binds the source weights, exported scores and per-query scoring outputs to this development-only ablation. [Replay](../data/tmp/occam_20261120/PLAN.md) · [Gate receipt](../data/tmp/occam_20261120/gate.json)

The Occam bundle's C2 blocker read adds about 60 KiB. `c2-blocker-events.parquet` records 1,062 first-place flips keyed by comparison and query, the exact wrong first's drawing and the share of annotated sqrt intensity that needs permissive explanations. `c2-blocker-summary.tsv` counts firsts by mechanism and native-weight support. The [builder](../data/tmp/occam_20261120/c2-blockers.py) joins saved features, Astra's signed roster and issued outputs. The [receipt](../data/tmp/occam_20261120/c2-blocker-receipt.json) binds the inputs for the mechanism check in ABLATIONS.md.

The Occam missing-support audit adds about 668 KiB. `missing-support-rows.parquet` records the 51,807 compatible null-feature rows keyed by query, metric identity and exact drawing, with the recovered reason and incumbent rank. [Builder](../data/tmp/occam_20261120/missing-support.py) · [Input binding, rank parity and breakdown](../data/tmp/occam_20261120/missing-support.json)

### Issued C2 blockers on historical .510 and external H1

[The issued blocker ledger](../data/tmp/toys_20261119/astra/challenge_c2_510/placement/discriminative/blockers/all_issued/edges.parquet) has 1,588 rows (330,571 B), keyed by panel, query and higher issued rank. It covers 341 historical wrong-head queries and 70 H1 queries with a correct identity at ranks 2–25. The joint builder `characterize.py` reads the historical and reconstructed H1 ledgers and the chemical and archive attachments in the same directory. Rows retain issued and correct structures, formulas, reference and catalogue evidence, graph relationship and fingerprint similarities, the attached physical score values and rival-minus-truth standardized margins. The [RR shares](../data/tmp/toys_20261119/astra/challenge_c2_510/placement/discriminative/blockers/all_issued/shares.tsv) and [oracle scoreboard](../data/tmp/toys_20261119/astra/challenge_c2_510/placement/discriminative/blockers/all_issued/oracles.tsv) are consumed by the C2 training objective study. The chemical reader reuses the common graph and Morgan stores and retains one-cut digests for 1,964 eligible physical drawings in [cut_sides.parquet](../data/tmp/toys_20261119/astra/challenge_c2_510/placement/discriminative/blockers/all_issued/chem/cut_sides.parquet) (452,656 B). The [report and receipts](../data/tmp/toys_20261119/astra/challenge_c2_510/placement/discriminative/blockers/all_issued/RESULT.md) give source versions, row counts, output sizes and resource use.

### Transfer of the stage-two ranker and c2 fusion to H1

The [stage-transfer audit](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/RESULT.md) joins the 154 external H1 and 1,428 historical C2 frozen stage ledgers. In the linked directory, `turnover/owners.parquet` holds all 1,582 owner trajectories through issuance. `components/comparison_edges.parquet` holds 31,732 stage/owner/slot comparisons for the 105 external and 372 historical final failures with midrank truths or omitted shortlist survivors. Builders and field definitions are in the two subdirectories. `stage1_evidence` contains the matched rank-25 endpoints and raw paired NP annotation inputs. `h1_features` holds 5,357 stage-two higher-rival comparisons on the 105 focal owners plus five recovered heads, per-feature estimates, per-family bounds, 26 feature-exchange controls and 154 forward-neutralization ranks. `historical_features` contains 4,613 comparable higher-rival pairs, exact held-out-fold features and contributions, boundary TreeSHAP, masked-feature checks and 1,428 forward-neutralization ranks. Root-level `head_margins.parquet` holds the stage-one leader and strongest wrong score on 926 correct leaders, while `starting_rank_cells.tsv` and `preservation.tsv` retain the adjustment and earlier-rank price. These are evidence for the C2 ranking objective. Per-read receipts bind sources, output sizes or hashes, compute and memory. The [candidate-specific NP fill](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/h1_features/fill_np.json) reads 50 distinct drawings through the registered shared NP-score store, adding one 36-row part (2,199 B). The complete audit directory is approximately 32 MB.

The [combined issued blocker ledger](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/missed_blockers/all_blockers.parquet) contains 3,238 physical comparisons (269,777 B). The 35 H1 and 31 historical missed shortlist survivors add 1,650 distinct submitted query–rank pairs to the 1,588 midrank comparisons. The builder `transfer/missed_blockers/combine.py` joins the signed endpoints, frozen/current reference and catalogue witnesses, elemental and one-cut comparisons and the prior midrank ledger. `chem/cut_sides.parquet` (351,406 B) retains the newly required drawn graph cut digests alongside the registered midrank cache. The [build report](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/missed_blockers/RESULT.md) uses these rows, native and uniform weighted shares in `cohorts.tsv` (77,197 B), and the 128 protected TRAIN trajectories in `mined_owner_stages.parquet`.
### Inverse encoder yardstick (genrank's stage-0 rounds)

`data/tmp/inverse_yardstick_20261123/cache/` (202 MiB, plus `featcache/`: 1.2 GiB reflinked from gen's beam cache)
holds the encoder-independent part of genrank's stage 0 (`data/tmp/gen_20261122/far/adraw/stage0/`), built once by
`scripts/inverse2/yardstick/build.py` (job 24245, 96 s, 1.03 GB, 4 workers). It covers the 684,700 round rows of 668
rounds (`rows.parquet`: guide-free columns, query index, noisy rungs). `child.npz` and `diff.npz` are the rows'
switch-fingerprint bits and signed edit bits as CSR, from RDKit once per each of 887,300 distinct structures.
`flips.npy` holds the bit flip rates. Also in the cache:
- probe.py's 118,396 training structures with bits and bit frequencies, and its 738 S1-P-never-trained structures;
- the 344 eval queries' spectra and their truths' bits;
- the inverse's candidate table over the round rows (684,681);
- the 688 z truths, for the leakage check.

`manifest.json` binds the inputs' sha256 and the switch/beam code (gen 291e6a61). Consumer:
`scripts/inverse2/yardstick/yardstick.py run` (one GPU job per encoder, outputs in `runs/<name>/`). It reads
`featcache/` as `CASMI_CACHE_ROOT`. Record: docs/experiments/2026-11-23_inverse2_inverse-yardstick.md.

## Candidate scorer bench

`data/bench/v3/` (330 MiB) packs 2,750 historical queries with 1,496,054 physical
W1/actual-write rows and 8,345 guarded TRAIN bags with 579,972 natural
formula-prior nominations. It uses 50,003 distinct original spectra.
`peaks/` holds the shared float64 uncapped release m/z and intensity
arrays with CSR offsets and source-row pointers. The hard-linked raw
payload includes 515 unused scans from the first build. `{dev,train}/`
holds query and acquisition metadata, formula codes, metric keys,
graph and existing score pointers, and available incumbent scores in
memory-mapped columns. `read_cache_v2/` stores fixed per-query incumbent
RR, the physical-to-query/key projections and graph extents from the
shared CSR store. All arrays and sources carry hashes in their local
bindings. [Builder](../src/casmi/pipeline/bench/build.py) ·
[Reader](../src/casmi/pipeline/bench/__main__.py) ·
[Usage and split contract](bench.md).

`data/bench/series-guard/wfsr-tuebingen-v2` is the extra whole-source
guard used by `casmi.data.held_panels.CLEAN_SERIES` for new clean
refits. It binds all 1,289 release metric keys, 622 additional
measured direct Morgan r2/2048 analogue keys at Tanimoto ≥ .70,
and 8,989 physical serving copy rows. The published owner table
and exact scan joins add 80,731 corpus scans to the existing series
guard. `identity-formulas.parquet` carries 1,161 source formula or alias
strings for exact identity lookup. It has no training mask role. The
separate Zenodo formula embargo remains in each eligible recipe.
The historical `SERIES` guard resolves to its original masks.
[Guard implementation](../src/casmi/core/data/held_panels.py) ·
[Publication and pricing builder](../scripts/bench/publish_whole_source_guard.py) ·
[Whole-source manifest](../data/bench/series-guard/wfsr-tuebingen-v2/manifest.json)

`data/bench/fresh/v1/{fresh-massbank,fresh-enveda}.parquet` holds signed
prospective identities, exact catalogue witnesses, source accession,
instrument, adduct, energy and uncapped release peaks. MassBank has
75 keys and 1,075 scans. Enveda has 102 keys and 330 scans. Together their
manifest files are about 318 KiB. `{massbank,enveda}-input/` holds
the standard serving input and per-query reference exclusions bound
to `data/library` (about 1 MiB combined). The original identity manifests and
`answers.parquet` are evaluator inputs. [Panel builder](../scripts/bench/panel.py) ·
[Blind input preparation](../scripts/bench/prepare.py) ·
[Manifest and hashes](../data/bench/fresh/v1/manifest.json).

`data/tmp/bench_20261120/` retains the exposure audit, build receipts,
parity and fit/read latency records used in ABLATIONS. Its run folders
hold just the small ridge weights, paired query RR and measurements.
[Audit](../data/tmp/bench_20261120/audit.json) ·
[Timed scorer](../src/casmi/bench/example.py).

The whole-collection proposal uses existing GNPS census and copy
tables. `data/tmp/bench_20261120/primary_collection_census.{py,tsv}`
(~24 KiB) retain the source, eligible identity and training-collateral
census and scoped CPU receipt. These are eligibility projections
from the registered source metadata. [Primary panel plan](bench.md#primary-development-proposal)

`data/tmp/bench_20261120/shift_support.{py,json}` (17 KiB total)
records acquisition, novelty and physical candidate-width distributions
for all 1,428 historical C2 bags, the unlabeled competition acquisition
support and the Enveda confirmation release peak counts. The builder
projects registered archive columns and reads the existing peak offsets
and novelty sidecar. The report includes the scoped compute receipt.
The panel protocol consumes the aggregates. [Support comparison](bench.md#measured-support-by-factor)

`data/bench/{enveda-series,np-series}/v1` freezes two development
populations of 2,000 query owners each. `queries.parquet` stores key,
formula, scaffold, acquisition and catalogue witness metadata.
`scans.parquet` binds the physical corpus ordinal and original
release `spec_id`. The acquisition counts are 8,434 and 15,439.
The per-panel proposal masks are kept to audit collateral.
`input-v1` is about 70 MiB for each arm, and contains the full
release peak input `blind.parquet`, its owner map, and a converted
serving input. It also holds the per-panel sparse-copy comparison.
`prior-v1` and `catalogue-v1` bind all formula windows and their
structure-only comparator in less than .5 MiB per arm. [Enveda
builder](../scripts/bench/series.py) ·
[Chemistry builder](../scripts/bench/series_np.py) ·
[Input builder](../scripts/bench/series_input.py) ·
[Roster binding](../scripts/bench/series_roster.py) ·
[Prior reader](../scripts/bench/series_prior.py)

Start at [the shared training guard](../data/bench/series-guard/v2/README.md)
for either panel. The v2 base uses Morgan radius 2, 2,048-bit
Tanimoto and specific scaffolds. It holds about 2 MiB of measured
structure and reference exclusions. Its README names the two
processed-copy overlays and the `weights-v3` additions. Apply all
of them. The `weights-v3` receipt also records writer-fit accounting,
obscurity weights and chemical-neighbourhood clusters. The panel-local
v1 directories are construction records. Enveda v1 `held-corpus.parquet`
records the held-formula corpus. NP v1 `held-corpus.parquet` records the
earlier scaffold veto.

`data/aligned/wpack2/spectra.parquet:spec_id` stores a zero-based
physical row in `data/corpus/spectra_store/meta.parquet`. It joins
the shared guard and overlays on their `spectrum_row` column. The
guard's `spec_id` column stores the release identifier from that
metadata row. It joins release records by release ID. Attach a
row index to the frozen metadata before filtering to check both
the release ID and `mol_id` for each physical join. The signed
writer-fit audit uses this mapping for 173,278 of 1,863,357 scans.
[Structural guard](../scripts/bench/series_neighbourhood.py) ·
[Processed-copy audit](../scripts/bench/series_copies.py) ·
[Weight builder](../scripts/bench/series_weights.py) ·
[Guard supplement and fit audit](../scripts/bench/series_weights_overlay.py) ·
[Signed active report](../data/bench/series-guard/weights-v3/report.json)


`data/bench/series-guard/board-sensitivity-v1/` binds development
weights for the 1,488 NP-series bags and 2,750 historical eval
archive bags. It is under .15 MiB. The builder joins archived
.510 and historical prior reads, then projects the calibrated
C2 chemistry cells onto the guarded NP-series covariates.
Development readers join `panel-weights.parquet` by `panel_qid`.
The calibration receipt records input digests, covered mass,
outputs and CPU cost. [Builder, receipt and scoring contract](../data/bench/series-guard/board-sensitivity-v1/README.md)

`data/bench/series-guard/wfsr-tuebingen-v2` is the extra whole-source
guard used by `casmi.data.held_panels.CLEAN_SERIES` for new clean
refits. It binds all 1,289 release metric keys, 622 additional
measured direct Morgan r2/2048 analogue keys at Tanimoto ≥ .70,
and 8,989 physical serving copy rows. The published owner table
and exact scan joins add 80,731 corpus scans to the existing series
guard. `identity-formulas.parquet` carries 1,161 source formula or alias
strings for exact identity lookup. It has no training mask role. The
separate Zenodo formula embargo remains in each eligible recipe.
The historical `SERIES` guard resolves to its original masks.
[Guard implementation](../src/casmi/core/data/held_panels.py) ·
[Publication and pricing builder](../scripts/bench/publish_whole_source_guard.py) ·
[Whole-source manifest](../data/bench/series-guard/wfsr-tuebingen-v2/manifest.json)

The clean inverse restart under `data/tmp/bench_20261120/refit/whole-source-v2`
uses a signed NVMe `inverse-spool-v1` of LZ4-compressed flat native
training buffers. Parts seal contiguous update ranges starting at the
verified step-239 cursor. Each buffer has shape, recipe, physical split
and file bindings and the first 192 updates have full byte controls.
The growing manifest and immutable prefix snapshots support later
leases while staged parts continue to publish. Training takes available
batches in native order and checkpoints at a staging boundary if the
next part is still building. Expect about 37.6 GB for the full spool.
Keep its receipts and remove the compressed payloads after the fit.
Only the code at git tag `inverse-staged-replay` (the last main commit
with staged inverse batches) reads the spool: its builder
(`scripts/bench/stage_inverse_batches.py`), CPU delivery profile
(`scripts/bench/profile_inverse_loader.py`) and the lease replay
`scripts/bench/refit_inverse_run.py verify-inputs`, which checks the
signed guarded-w1-whole-source-v2 fit against it. On main that mode
refuses and prints how to run it from a worktree of the tag
(`git worktree add .worktrees/inverse-staged-replay inverse-staged-replay`).
Main's trainer collates batches on the GPU, and a new fit proves its
inputs in `<run>/inputs.jsonl` (`casmi.input_digest`) instead of a spool.

The child `selection/` cache contains 83 native validation buffers
for 2,544 spectra and 301,031 candidate rows, .314 GB compressed. A
sealed configuration pins its manifest digest and binds the ordered
candidate and batch plan to the training split. The continuation used
the same buffers at the late EMA checkpoints (at the tag above). Retain the manifest and
byte-parity receipt with the training-spool receipts when removing
payloads. [Selection cache](../data/tmp/bench_20261120/refit/whole-source-v2/inverse-spool-v1/selection/manifest.json)

`data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/off-formula-sample`
freezes 2,067,467 physical roster-v2 rows for the catalogue-only recall
estimate. `queries.parquet` binds each bag's population size, sample
size, log inclusion probability, query IDs and slice in the 8.27 MB
`isomer_rows.npy` array. The sample addresses other-formula
representatives in each measured mass window and is uniform within a
query. [Builder](../scripts/bench/refit_window_sample.py) ·
[Sample manifest](../data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/off-formula-sample/manifest.json)

`data/bench/series-guard/confirmation-v1` (39 KiB) registers the holdback for
shipping selection within the two existing arms. The joint family map
closes the `weights-v3` components with exact key, scaffold, registered
spectral copy and processed-copy links, and direct measured Morgan
radius 2, 2,048-bit Tanimoto at least .70. The closure covers 3,809
families and keeps the 256 native or Omni pilot-linked families in
development. The private random draw stratifies whole families by arm
support and modal instrument and NP database membership. Confirmation
has 900 families, 450 in each arm, with 450 Enveda bags and 512 chemistry
bags. The remaining 2,909 families use five joint outer folds.
[Builder](../scripts/bench/series_confirmation.py) ·
[Aggregate manifest](../data/bench/series-guard/confirmation-v1/manifest.json)

The evaluator verifies the manifest hashes and reads `members.parquet`
with `arm`, `panel_qid`, `molecule_id`, `cluster`, `role` and `outer_fold`.
The clean held-panel driver requires a private raw output directory and
binds this confirmation manifest before opening model outputs.
The dev fold is 0–4 and the confirmation fold is null. Keep the member
map, random seed and per-family confirmation outputs with the evaluator.
Design decisions use development data and receive
confirmation aggregates only after the proposed fit and policy are bound.
Both arms have earlier catalogue-only summaries and retrospective dc2
reads and calibration. The receipt records their coverage. The external
Zenodo embargo remains separate.

`data/tmp/bench_20261120/incumbent-reference-v1` binds a 2.2 MB
mask and shared packaged entropy index to the native W1 released
corpus. `incumbent_price` holds blind candidate–scan counts.
`series-work-v1.json` (3 KiB) records aggregate physical drawing,
scan, model-visible condition and stored-peak counts for both signed
known-formula windows and the cap-500 proxy. The builder verifies
the catalogue and native acquisition receipts without reading model
scores. Bench and GpuFast use it to price reusable forward emission
and irreducible observed-scan work. [Builder](../scripts/bench/series_work.py) ·
[Work census](../data/tmp/bench_20261120/series-work-v1.json)

`data/tmp/bench_20261120/wfsr_tuebingen_audit` (3.3 MiB) binds published
stocks or native scan metadata, whole-source keys and formulas, and
physical copy exclusions for WFSR and Tübingen. It includes all 7,973
uploaded spectra, including truth-ineligible records with copy evidence.
`held-reference-scans.parquet` marks 8,989 physical serving rows and
`exposure-manifest.json` prices candidate checkpoint lineage. The
Tübingen stock-to-scan assignment and cross-label flags still need
adjudication before publication as a confirmation panel. [Independent collection study](bench.md#independent-cross-domain-arm)
· [Builders and receipts](../data/tmp/bench_20261120/wfsr_tuebingen_audit)

`data/tmp/bench_20261120/zenodo-audit` (44 KiB) checks the separate
Zenodo confirmation by physical spectrum and every model role that
could read protected keys or formulas. The prepared inverse and F
population receipts pass. Archived inverse, F, writer and KIN2/Omni
have formula exposure. [Population and role checks](../data/tmp/bench_20261120/zenodo-audit/receipt.json) ·
[Checkpoint bindings](../data/tmp/bench_20261120/zenodo-audit/bindings.json)

`incumbent/{enveda-series,np-series}` stores the phased shortlist
replay, including native masked analogue hits, stage-one lists,
stage-two and forward features, c2 scores and sampled drawings,
issued order and scheduler/phase receipts. Complete stage roots
carry input, output and runtime digests. Inverse, forward and
teacher phases spool frozen host batches and remove each payload
after the signed scores land. Their receipts keep batch profiles
and acquisition bindings. The native writer result includes
`writer` and `prior` for its readable shortlist and written rows.
`catalogue-q/q-and-prior.parquet` projects exact drawing matches
into the arm's catalogue binding, with `q` and `q_prior` keyed by
`(qid, isomer_row)`. [Blinded price
builder](../scripts/bench/incumbent_price.py) ·
[Reference adapter](../scripts/bench/incumbent_reference.py) ·
[Native batch builder](../scripts/bench/incumbent_blocks.py) ·
[Forward staging](../scripts/bench/incumbent_forward.py) ·
[Writer staging](../scripts/bench/incumbent_writer.py) ·
[Catalogue projection](../scripts/bench/incumbent_projection.py) ·
[Replay launcher](../scripts/bench/incumbent_run.sh)

After both ends of every contiguous tranche are signed, the
arm's `incumbent-v1` directory combines issued lists, physical
slots, per-query stage outcomes and catalogue q/q_prior. The
frozen exposure diagnostic uses `incumbent-pilot-v1` and binds
the first 128 native query IDs in each arm. Its `query-map.parquet`
maps serving qids to panel qids via `molecule_id`. The
manifest points to each native shortlist, F, stage-two and writer
receipt. It keeps the full candidate and forward stores in place.
The slot table records the native issuer's `scorer_key` and the
benchmark's stereo-free `metric_key` in the original issue
order. The publication includes chemical-cluster paired intervals.
[Arm publisher](../scripts/bench/incumbent_publish.py)

`data/tmp/bench_20261120/refit/reference` binds one Boolean mask
per native W1 reference spectrum for ranker donor library and analogue
features, plus the eligible high-resolution library-owner list. The
masks are 2.18 MB each and reuse the released masked entropy index.
They add the historical donor exclusions and external confirmation
embargo. The donor's own owner is excluded for C2/C3 analogue searches.
Frozen physical donor slices are staged under `refit/rank`.
Each inverse slice stages native batches, scan and annotation arrays,
and exact candidate order before the GPU read. The CPU feature
assembler streams signed inverse, library and analogue scores back
into roster order and binds the one donor fold map.
[Reference builder](../scripts/bench/refit_reference.py) ·
[Inverse batch builder](../scripts/bench/refit_inverse_scores.py) ·
[CPU publisher](../scripts/bench/refit_evidence.py)

`data/tmp/bench_20261120/refit/inverse-prepared-v2` is the 42 MiB
guarded W1 inverse input. It pins the physical train and selection
lists, candidate-negative masks, the native recipe and the isolated
source snapshot. `refit/batch-work` holds temporary packed inverse
payloads and per-lease receipts when the clean fit's donor evidence
is issued. `refit/inverse-prepared-v3` aliases the same data and recipe,
with its final condition-query source change independently signed.
`guarded-forward-v2` is the 6.7 MiB forward fit binding,
with independent fit and selection row ordinals and the signed
confirmation embargo. Forward donor staging reuses the shared
graph and fragment store, then writes out-of-fold readout rows
and the five portable readout heads under `refit/rank/forward-scores`.
The held-panel CPU bridge under `refit/panel` binds the original
masked observation and reference manifests to every stage and
accepts signed clean scores in exact physical row order.
[Inverse input builder](../scripts/bench/refit_inverse.py) ·
[Inverse fit controller](../scripts/bench/refit_inverse_run.py) ·
[Inverse-driven ranker controller](../scripts/bench/refit_rank_run.py) ·
[Forward fit builder](../src/casmi/models/forward/refit.py) ·
[Forward donor scorer](../scripts/bench/refit_forward_scores.py) ·
[Full W1 stage-two controller](../scripts/bench/refit_forward_run.py) ·
[Clean held-panel driver](../scripts/bench/refit_panel_drive.py)

`data/roster/v2/scores/guarded-w1-inverse-ema-v1` holds the clean
W1 inverse on all truth-formula representatives for 4,000 held
queries. `rows.parquet` contains 7,603,921 physical rows and six
native score channels in 291.49 MB. `top64.parquet` contains
225,967 rows in 5.69 MB, ordered within each query by descending
`joint_mean` and ascending `isomer_row`. Use `(qid,isomer_row)`
in roster v2 or `(pop,input_qid,isomer_row)` from native panel
input. `local` addresses the panel answer rows. The manifest pins
the strict-negative fit, staged score parts and their qualification.
The hard-rival sampler and paired panel readers consume this release.
[Catalogue builder](../scripts/bench/refit_catalogue_inverse.py) ·
[Release manifest](../data/roster/v2/scores/guarded-w1-inverse-ema-v1/manifest.json)

`data/roster/v2/scores/guarded-w1-inverse-ema-off-formula-v1` binds the
same six scores to a frozen 10% draw from each query's catalogue mass
window after removing its truth formula. It has 2,067,467 scored rows
in 79.82 MB, 229,757 sampled top64 rows in 5.69 MB and a 4,000-query
weight sidecar in 85.24 kB. The row join is shared with the truth-formula
release. The sidecar records stratum size, draw size and inclusion
weight. The evaluator consumes both scores under the development role.
`held-catalogue-inverse/catalogue-recall-dev` in the whole-source refit
work directory holds the aggregate recall manifest and the private
9,114-row, 93.23 kB per-query report.
[Sample scorer manifest](../data/roster/v2/scores/guarded-w1-inverse-ema-off-formula-v1/manifest.json) ·
[Recall builder](../scripts/bench/refit_window_recall.py)

`data/bench/guarded-forward-compact-v1` stores 8.62 GB of native-order
compact records for the guarded F fit and selection populations.
`owner_rows.npy` and `scan_rows.npy` map the 247,433 owner rows and
1,665,885 spectrum rows to the original stores. The resident loader
keeps the molecule and selected acquisition values on device and sends
batch descriptors during fitting. `content-seal.json` binds the
verified file identities and digests. `admission.json` binds the
native parity and timed train-and-selection receipt to the loaded
source and the step-271 checkpoint used in the packed matcher proof.
The earlier four-hit admission is archived under
`data/tmp/bench_20261120/refit/whole-source-v2`. The same work directory
holds the CPU window census and the six native batch references
(about 488 MB) used to qualify the packed matcher.
[Compact builder](../src/casmi/models/forward/resident_data.py) ·
[Admission builder](../scripts/bench/refit_forward_resident_profile.py)

`data/tmp/bench_20261120/oof-plan/census.json` is the
count-only released corpus census for the cross-fit price.
It records distinct owners, acquisition bags, capped scans
and the counts of native formula or mass windows. It reads
the signed joint guard, external confirmation membership and
immutable isomer offsets. `oof-plan/census.py` reproduces the
counts. The files use under 10 kB. [Cross-fit proposal](bench-crossfit.md)

`data/bench/series-guard/formula-overlap-v1` contains 4,000 rows
keyed by `(arm,qid)` with retained writer fit scan and owner counts
per formula. The roughly 30 kB ledger binds the active series guard,
corpus, writer pack and panel manifests. The catalogue reader uses
`formula_shared` as an evaluation stratum. `existing-scores.json`
records development-only strata from the frozen priors and clean
inverse release. [Builder](../scripts/bench/series_formula_overlap.py)

`data/tmp/bench_20261120/key_fill/plan` is the 656 MiB signed worklist
for the full historical W1-formula C2 pool. `done/` records durable
appends to the existing literal cache. `data/bench/full_c2_keys/v1`
contains 12,108,031 increasing `uint32` pool ordinals and aligned
`S14` metric keys, 217.95 MB across the two arrays. An empty entry
represents a resolved keyless drawing and occurs on 24 physical
rows. The binding includes the unchanged pool and query digests,
the source cache part hashes and the complete fill receipt.
The historical full-pool builder can link this projection with
the uncapped V3 peak arrays and add approximately 266 MB of
candidate metadata and stage-one evidence. Its optional graph
fallback reuses the legacy inverse cache. [Projection receipt](../data/bench/full_c2_keys/v1/binding.json) ·
[Key builder](../scripts/bench/key_fill.py) ·
[Historical full-pool builder](../src/casmi/bench/full_pool.py)

`data/tmp/bench_20261120/key_price/` (~1.1 MiB) holds the 10,193-drawing
sample's 7,930 initial misses, four native phase timings, exact
allocator and rule-pruning parity, and bounded worker receipts. The
pinned RDKit transform source is a profiling input. The benchmark
records use the existing metric key and graph caches for the hit
audit. Sample and native profiler (`scripts/bench/key_price.py`, removed after `ff571cdb4a` with the finished old-cache
measurements) ·
[Worker comparison](../scripts/bench/key_topology.py).

The whole-source refit work directory's private `matched-inverse/`
binds the historical C2 query bags and truth-formula physical rows to
the omni-full candidate counts. NP is 113 bags and 1,169,666 raw
drawings. The e180 census covers 517 bags and 3,629,276 drawings.
The census receives the eval pool, inverse support and frozen bench
scope. It uses the existing metric-key projection and literal cache.
The score controller reads the sealed inverse runtime and EMA
checkpoint. The readout holds one paired RR row per query, a
bootstrap aggregate and source hashes. Retain the result receipts
and per-query RR. Retire native block payloads after scoring.

`data/tmp/np_gap_20261121` contains the matched NP gap audit.
`series-analyzed.parquet` has 1,488 development rows and
`bench-analyzed.parquet` has 113 historical C2 rows. They bind
f844f216's saved score rows, exact IsomerStore representative
support, training-positive formula counts and source metadata.
`decomposition.json` records the paired drawing controls,
standardizations and support. The held pilot and QTOF swap
have separate inputs, per-query metrics and aggregate receipts.
The directory retains the builders and score manifests.

The [matched bench-v3 pub C2 inverse release](../data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/pub/README.md)
contains 769 guarded query bags and 7,207,792 truth-formula
candidate drawings from the historical eval support. About 750 MiB
includes the original row ordinals and projected metric keys,
four signed f844f216 EMA 4805 score parts, the historical comparator
projection, and the paired per-query catalogue and all-keys MRR@25
readouts for prior2. The census, scorer and summary builders are
adjacent to the release receipt.

The [full guarded bench-v3 pub C2 inverse release](../data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/pub-full/README.md)
includes all 779 bags and 7,256,130 physical truth-formula rows on
prior2's pool ordinals. Five score shards total about 164 MiB. Join
them on `qid` and `ordinal`. Its receipt binds the exact scans, sealed
fit exclusions, prior2 sidecars, the four existing matched score
parts and the one supplemental f844f216 EMA 4805 read. The coverage
table retains six empty candidate sets and three further truth misses.

`data/bench/v3/np-membership-v1` is the signed truth-side metadata
sidecar for the 2,750 development bags, keyed by query and truth owner.
It contains the COCONUT-or-LOTUS flag, source digests, pool/class counts,
and a builder receipt. The canonical scorer report and custom v3 readers
use it for within-stratum summaries. Build with
`python -m casmi.bench.membership DATA`.

`data/tmp/gate_20261120/` (about 104 MB) holds the write-gate study (`casmi.gate`, ABLATIONS 2026-11-20 "Write
gate"). `run2/` and `run3/` hold held-out log P per bench v3 dev row for each variant (`scores_*.npy`, row-aligned
to the pack, NaN outside the release's ordered rows), per-query RR/gate/NLL (`per_query.parquet`), contrasts,
coefficients and prevalence reads (`result.json`), EM/oracle prior reads (`run2/adapt.json`) and official
`casmi.bench` reads (`run2/bench_*`). Built by `python -m casmi.gate.run` and `python -m casmi.gate.adapt` from
`data/bench/v3` and `data/eval_lists/v1/rows.parquet`. The consumer is `casmi.gate.scorer:load`.
[Result](../data/tmp/gate_20261120/RESULT.md)

`data/tmp/writer_20261120/` (about 150 MB) holds the absent-truth study (`casmi.absent`, ABLATIONS 2026-11-20
"writer, absent-truth system"):
- `reach_v3/`: the v3 dev C3 reach ceiling, built by `python -m casmi.absent.v3`.
  - `reach.parquet`: per (qid, source), the best direct, one-edit and two-edit rank, the one-edit hit's seed,
    product and edit, and the metric-key and derivative flags. Written by the pre-rename code, so the one-edit
    edit name is in `edit_name`; the current code calls it `edit1_name`.
  - `summary.json`: reach@k by pool and by pool × nn_lib band, and the unions.
  - `truths_novelty.parquet`: per C3 truth, `train_nn`/`prior_nn` from `aligned/novelty.parquet`, the Murcko and
    generic scaffold counts among wpack2 training molecules, and the BRICS fragment exposure (`n_frags`,
    `frags_seen`, `min_frag_train`).
  - `train_scaffolds.parquet` and `train_brics_counts.parquet`: the training molecules' scaffolds and BRICS
    fragment counts. Built by `scaffold_exposure.py` and `fragment_exposure.py` in the directory.
- `reach_np/`: the np-series reach with the truth deleted and with the whole series deleted (`seeds.parquet`,
  `reach.parquet`, `summary.json`), built by `python -m casmi.absent.npseries`.
- `place/`: the placement study, built by `python -m casmi.absent.place` (`--hybrid-only` re-reads `slot_fill`).
  - `scores_*.npy`: held-out log P per bench v3 dev row for each variant, row-aligned to the pack, NaN outside the
    release's ordered rows.
  - `scores_hybrid_*.npy`: the release's values refilled in each model's hypothesis order.
  - `per_query.parquet`, `result.json` and `hybrid.json`: the per-query reads and the contrasts.
- `decomp.py` and `decomp.parquet`: single-score and z-fusion RR on hypothesis-only lists.
- `reach_np/seeds_{truth,series}.parquet`: each regime's analogue seeds, persisted before the edit stage and reused
  on a rerun.
- `place/shift.json`: the uniform channel shift read in whole slots (`shift.py`).
- `reach_novel/`: the series-absent reach on the novel_z hold-out (1,424 queries), built by
  `python -m casmi.absent.novel`.
  - `truths.parquet`: per query, the held structure, pool, clean flag, lib, np_like, nn_train and ik14.
  - `seeds.parquet`: A's archived 512 draws (`az`), plus `seeds_lib.parquet`, the library analogues with every held
    structure and twin withheld from the index (`lib`).
  - `reach.parquet` and `summary.json`: reach by source, pool and clean, and the unions.
  - `distance.parquet`, `fragments.parquet` (each truth's unseen BRICS fragments) and `recombine.parquet`, by
    `novel_distance.py`, `novel_fragments.py` and `novel_recombine.py`.
  - `crossover.parquet`: per query, x1@{10,64,512} (truth = a join of single-cut pieces of A's draws),
    `pairs512` (formula-matched pairs) and `n_pieces`, with A's direct and two-edit flags. Built by
    `novel_crossover.py`.
- `xover/`: the crossover proposer read on clean z (`casmi.absent.crossover`).
  - `proposals.parquet` and `build.json`: A's distinct draws plus up to 20,000 crossover products per query in
    donor order (qid, ik14, smiles, source, rank, key_hi, key_lo, is_true).
  - `proposals_<N>.parquet`: the scored cap, less the bucket's members.
  - `cands_<N>/`: its candidate store (`aligned.score cands --lists proposals`).
  - `a_<N>/` and `f_<N>/`: A's and F's scores.
  - `read_<N>.{parquet,json}`: the read.
  - `f_queries.parquet`: the hold-out F read's (qid, spec_id), from `runs/one/forward/f0/holdout_bucket/rows.parquet`.
- `place_v2/`: the slot-fill placement read after the s_gap and coverage fixes, built by
  `python -m casmi.absent.place` (variants `indep`, `indep_noa`, `indep_nof0`). It holds the same file kinds as
  `place/`.
  - `weights_<variant>.json`: the serving scorer (`casmi.absent.slotfill.Weights`), fitted on every dev query by
    `python -m casmi.absent.place --fit <variant>`. `weights_indep.json` is the ship candidate and reads F0 and A′.
  - `fit_<variant>.json`: that fit's l2, coefficients and model-against-serve parity.
- `place_v3/`: `place_v2` refitted with the serve path's A′ and prior filling the archived gaps (`--gaps
  serve_parity/gaps.parquet`), all five variants under both splits, plus `weights_<variant>.json` and
  `fit_<variant>.json` for `indep`, `indep_noa` and `indep_nof0`. `weights_indep.json` replaces `place_v2`'s as
  the ship candidate.
- `f0_step4737.pt` (258 MB): F0's EMA weights alone, from `runs/one/forward/f0/step4737/last.pt` (sha256 `ade3f2e6…`),
  written by `python -m casmi.one.fserve export`. They are what a slot-fill release ships as `f0/f0.pt`.
- `serve_parity/`: the slot fill's inputs read through the serve path, to compare with the archived offline
  evidence.
  - `parity.py`: A′ and c2's prior through `casmi.aligned.serve.likelihoods`. It writes
    `{aprime,c2}_{bf16,fp16}.parquet` (qid, drawing_id, writer[, prior]), `rows.parquet` (the pairs and their
    canonical spellings) and `spell/`. `compare.py` writes `compare.json`.
  - `f0.py`: F0 through `casmi.one.fserve` for the dev queries with qid % 6 == 0. `f0_work/` holds the packed
    spectra and `instances.npz` (molecule-cache row, spectrum). `f0_table.parquet` is the per-row table (cache row,
    supported, spec_id, archived score, n_views). `f0_ll_{bf16,fp16}.npy` hold the instance log-likelihoods,
    `f0_filled_*.npy` the dev slot fills, and `f0_{prepare,gpu,margins,compare}.json` the reports.
  - `f0_tree/` (about 10 GB, disposable): the notebook's layout. `src-writer/` is a copy of the worktree's `src/`
    (`f0.py` re-syncs it on every run), so `casmi.cache.ROOT` is `f0_tree/`. `data/cache/…/molstore_*` is the fresh
    molecule cache holding the 304,179 structures' records, featurised there.
  - `fit_coverage.py`: the fit evidence's A′, prior and F0 gaps against serving coverage (`coverage.json`,
    `missing.parquet`; with the gaps file, `coverage_filled.json`).
  - `gaps.parquet`: the serve path's bf16 A′ and c2 prior (qid, drawing_id, a, prior) on the rows the archived
    tables lack, written by `compare.py`. `python -m casmi.absent.place --gaps` reads it.
  - `diag_steps.py`, `diag_steps.log`, `diag_mem.log`: the replay that found the prepare's OOM (ABLATIONS).

`data/tmp/librival_20261121/frozen/` holds the frozen libmatch GBM diagnostic on
omni-full's bench-v3 S2o-nbL shortlist. `per_query.parquet` has 11,000 rows, one per
query, roster scope and c2-fusion state, with expected tie RR, reference support and
NP literature strata (about 75 KiB). `frozen.json` holds paired cell results, input and
code hashes and resource usage (about 104 KiB). The librival ABLATIONS result consumes
these tables. [Builder](../scripts/librival/frozen.py).

`data/tmp/librival_20261121/continuous/` binds the cross-collection
same-identity versus measured-isomer LR experiment. The opportunity
tables contain 259,318 guarded training pairs and 36,997 benchmark
pairs (3.1 MiB). The evidence directory retains the model and
acquisition support, 9,483 query/key LR scores and the separately
scan-guarded fit table (768 KiB). The three ranker arms hold immutable
fold receipts, fold boosters and 1,371,319 aligned OOF scores each
(about 22 MiB per arm). The xpanel directory holds common-support and
matched per-key errors and the receipt (28 KiB). The paired report and
11,000 query/scope/fusion rows occupy about 290 KiB. The paired
reader and omni-full's fusion experiment consume the benchmark
scores. [Opportunity builder](../scripts/librival/opportunities.py) ·
[LR learner](../scripts/librival/likelihood.py) ·
[Fit guard](../scripts/librival/guarded_inputs.py) ·
[Held confirmation](../scripts/librival/xpanel.py) ·
[Ranker fit](../scripts/librival/refit.py) ·
[Paired reader](../scripts/librival/paired.py).

The same run's `eligibility_audit.json` records the metric-key versus standard-ik14
guard cross-check on 679,638 fit rows (under 1 KiB), consumed by ABLATIONS.

`data/tmp/librival_20261121/continuous/external_guarded.json` stores the
paired C1/C2/C3 comparisons against omni-full's held-negative
S2o-nbL vector, by pool, fusion and shortlist scope (about 16 KiB).
[Reader](../scripts/librival/guarded_compare.py).

`data/tmp/librival_20261121/hard_blockers/` contains the reference-blind
top-48 nomination join, its guard and source receipt, and 67,917 matched
training pair rows (about 1.1 MiB). The hard run uses this table for its
LR fit and the previous benchmark opportunity table for evaluation.
`data/tmp/librival_20261121/hard/` retains the resulting LR weights,
guarded and evaluation evidence, the LR ranker fold artifacts, and
paired RR. Its LIB and masked controls link to the first continuous
run. The `types/` result adds Bayes factors for both LR variants to
31 fixed NP C2 non-truth keys and 40 NP C1 truth keys (about 20 KiB).
The closing ABLATIONS entry consumes these files.
[Miner](../scripts/librival/hard_blockers.py) ·
[Type reader](../scripts/librival/rival_types.py).

The hard directory's `prior_lr_pair.json` holds direct paired deltas
against the original continuous LR on the same 11,000 query/scope/fusion
rows, with both input digests and resource readings (under 8 KiB).

`data/tmp/prior2_20261121/series_start.json` is the 10 KiB prior2
baseline receipt. It holds development-only aggregates for the static
priors and guarded inverse on the NP and Enveda series truth-formula
catalogue rosters, with archive signatures and compute use. Its consumer
is the prior2 M1 ABLATIONS entry. [Reader](../scripts/prior2/series_start.py).

`data/tmp/prior2_20261121/v3_np_start.json` is the 3 KiB matched
bench-v3 NP C2 baseline receipt. It binds the signed strict bench
inverse and eval_v2g pool ordinals to prior/inverse aggregates on
known and all-row truth-formula scopes. [Reader](../scripts/prior2/v3_np_start.py).

`data/tmp/prior2_20261121/donors-v1/` is the 8.5 MiB donor census.
`lotus-census.parquet` holds linked land-plant reports with indexed
formulas, keyed by standard key, formula, taxon and reference.
`measurement-census.parquet` holds independent roster-v2 owner/source
records from MassBank, RIKEN and Enveda-180. `formula-support.parquet`
counts eligible catalogue representatives per formula group before the
additional family veto. The signed receipt records source and copy
counts. The training admission consumes these as preliminary inputs.
[Builder](../scripts/prior2/census.py) ·
[Receipt](../data/tmp/prior2_20261121/donors-v1/census.json).

`data/tmp/prior2_20261121/admitted-v1/` is the 4.0 MiB positive
admission release. It stores LOTUS and MassBank/RIKEN cases by
catalogue representative and formula, a per-row veto ledger, and
the signed held skeleton, packed Morgan and multicycle-core arrays
used for fitting controls. The builder can add held drawings
missing from the packed digest store to the shared
`held_skeleton_certificate-v1` cache keyed by drawing using the
same registered certificate. [Builder](../scripts/prior2/admit.py) ·
[Receipt](../data/tmp/prior2_20261121/admitted-v1/admission.json).

`data/tmp/prior2_20261121/choices-v1/` stores 6.8 MiB of guarded
sampled fit sets and complete held-source choice sets, represented
as isomer rows plus offsets, formula groups and observation weights.
`model-v1/` stores the 33 KiB calibrated two-head coefficient
artifact, fit and panel receipts. It scores each packed r2/2048
candidate with one formula-conditional log utility per head.
[Choice sets](../scripts/prior2/choice_sets.py) · [Fit](../scripts/prior2/train.py) ·
[Scoring](../src/casmi/prior2/choice.py).

`model-v1/legacy.scores/` holds 139 MB of signed candidate
utilities for the legacy panel ablation. Each partition is
keyed by qid and physical eval_v2g pool ordinal, with one
column per prior head. Rows cover the signed matched NP
truth-formula slice and the full pub C2 truth-formula slice.
The panel receipt binds the input release, model and each
part's bytes. [Reader](../scripts/prior2/legacy_read.py) ·
[Receipt](../data/tmp/prior2_20261121/model-v1/legacy.json).

`data/tmp/prior2_20261121/model-v1/librival.json` holds the fixed NP
C2 librival pair diagnostic. It joins librival's frozen metric keys
to the signed prior2 ordinal scores and reports pair preferences and
obscurity across aliases. [Reader](../scripts/prior2/librival_handoff.py).

`data/tmp/prior2_20261121/fusion-v2/` holds the guarded NP
cross-fit. Its fold and veto tables bind the matched v3 NP C2
and reserved NP-series dev truth families, including other
members of their measured kgroups. The four per-query tables
cover v3 known-only, v3 all rows, NP-series catalogue rows,
and the frozen 31 librival C2 pairs. The fit receipt binds
those tables, input signatures, calibration and fit support.
[Builder](../scripts/prior2/fuse.py) ·
[Fold receipt](../data/tmp/prior2_20261121/fusion-v2/freeze.json) ·
[Fit receipt](../data/tmp/prior2_20261121/fusion-v2/result.json).

### SetRank frozen arbitration and training supply

`data/tmp/setrank_20261124/` holds three CPU receipts totaling under
200 KiB. `oracle.json` is the cold four-panel run with the H1 row binding.
`corrected-oracle.json` supersedes the np500, clean-z and W1 summaries.
`supply.json` binds the 20k/40k recipient and kgroups5k exact-key counts,
including guard-v2 fit and selection exposure. The builders are
`scripts.setrank.audit` and `scripts.setrank.supply`. Structural reads
reuse the isomer fingerprint arrays, shared Morgan cache, the existing
`murcko_stereo_free_v1` cache, and the shared metric-key cache. The receipts
hold aggregate scores and counts. No unique training pack resulted.
[Oracle record](experiments/2026-11-24_setrank_archived-oracle.md) ·
[Recipient supply](experiments/2026-11-24_setrank_recipient-supply.md)

The follow-up setrank CPU receipts use the same scratch root.
`cache-qualification.json` binds the updated reader qualification
and the four-panel overlap census. The two current W1 parquet files
hold 2,750 acquisition-bound queries and 175,824 keyed nominees
(~6.6 MiB combined). `w1-current.json` records score, row and
acquisition digests. The builder is `scripts.setrank.current_w1`.
`iso1b-current/` contains the per-source proposal slices for the
frozen comparative reader. Its collector is
`scripts.setrank.current_iso`.
[Qualification](experiments/2026-11-24_setrank_cache-qualification.md) ·
[Current roster](experiments/2026-11-24_setrank_current-w1-roster.md)

`w1-folds.json` binds the current W1 queries and candidates to the
five group-held fit, calibration and test counts and rival-veto audit.

`w1-union.json` and `w1-union-top128-diagnostic.parquet`
record the multi-reader W1 nomination replay (~13 MiB total).
The parquet contains 351,632 metric-key-deduplicated physical
nominees and their packed store rows. `score` is the negative
union rank for downstream proposal ordering. `kin2` carries
the original raw score. `scripts.setrank.union_w1` builds both
files from current Kin2 scores and bound archive channels.
[Multi-reader nomination](experiments/2026-11-24_setrank_multi-reader-nomination.md)

The completed frozen 1B read adds `current.parquet` (175,824
verified nominees, 8.6 MiB), `read.json`, and the three immutable
`*-scores.parquet` source exports (~16 MiB). The receipt binds
the original proposals, sources, scorer snapshot and checkpoint.
[Frozen 1B read](experiments/2026-11-24_setrank_iso1b-current-read.md)

`data/tmp/setrank_20261124/cv/` holds the guarded five-fold read
(about 136 MiB). `scripts.setrank.prep_cv` writes the packed feature
arrays and query/slot sidecars for 500 np500 and 2,750 W1 queries,
and the shared-channel packs for 491 np500 and 154 held H1 queries.
It reuses the same fingerprint and scaffold stores. The H1 transfer
guard binds the local scan arrays and both transfer packs.
`scripts.setrank.fit_cv` writes row/set fold logits with one extra
omission column. `scripts.setrank.read_cv` reads those logits and
sidecars, fits the CPU controls and held calibration, and saves the
three `*-read.json` receipts. Class flags are confined to the W1
decision read. The `prep-*.json` files list the original inputs.
[Guarded five-fold record](experiments/2026-11-24_setrank_guarded-fivefold.md)

### Formula-conditioned C3 search

`data/tmp/c3_search_20261124/inputs/` binds the 738 clean-z and 500 np500 query bags. The composite key is
`(panel, qid)`. Clean-z spectrum rows index the corpus store. The np500 rows index the frozen external np-series
input store. `queries.parquet` contains acquisition rows and the observed formula. `truths.parquet` is the scored
roster with one measured drawing and metric key per query, used only by the audit and readout.
`guard_keys.parquet` and `guard_rows.npy` hold the keyed seed embargo and physical reference scan veto.
The manifest and stage receipts bind the guard, tables, and spectra. `scripts/editsearch/c3_inputs.py` builds
these inputs and the same-formula catalogue, lossless writer, and two analogue seed lanes. The panel and
catalogue outputs are 3.0 MiB before analogue and writer slates. The seed tables preserve target/source formula
and metric key, and analogues carry the winning spectrum row on each side.

`scripts/editsearch/c3_audit.py` builds exact one- and two-edit witnesses. `scripts/editsearch/c3_beam.py` produces
bounded per-round candidate tables and prewarms the shared inverse and forward graph caches. Its per-panel
inverse packs hold the native spectrum–candidate tensors and the checked physical row mapping.
`scripts/editsearch/c3_score.py` and `c3_read.py` read the frozen
round tables for target-formula scoring and metric-key issuance. The staged driver is
`scripts/editsearch/c3_benchmark.sh`. The [registered search](experiments/2026-11-24_c3-search_switch-guided-beam.md)
defines the scoring, resource and candidate caps.

The closed benchmark retains 93 MiB, including the input manifests, per-route witnesses, round candidates,
the 315,916-row sealed target-formula table, its writer spellings, score columns, and paired per-query ranks.
`benchmark/receipts/` preserves the CPU pack digests and GPU scope log after the transient inverse packs
were reclaimed. `benchmark/read/` contains the shared guarded cut-forward, switch and writer read.
`benchmark/read_omni/` contains the independent 500-query read using the guarded Omni checkpoint.

### Formula-complement C3 crossover

`data/cache/rdkit-*/c3-evolve-bridge-graphs-v1/` is a `casmi.cache.ValueStore` keyed by exact SMILES.
Its nullable binary records contain neutral Kekulé sparse bonds, oriented bridge-side masks and
elemental counts and small rooted fragment certificates. `casmi.absent.evolve.prepare_parents`
extends the append-only store for the unique eligible parent drawings. The first 1,238-query pass
left 30 MiB on disk. The decomposition excludes labelled truth structures from search inputs.

`data/tmp/c3_evolve_20261124/` reuses the signed C3 panels and keeps the source certification,
frozen 306,925-row direct/beam reference, previous guarded pointwise scores and the np500 baseline
anchor IDs. `round1.parquet` holds 109,683 exact-formula offspring across the fixed queries, carrying
the distinct donor keys. `support_round1/` holds exact per-query reach and links the earlier C3
witness files. `stage*/` contains temporary verifier preparations and new score tables. The driver
is `scripts/editsearch/c3_evolve_benchmark.sh`. [Protocol](experiments/2026-11-24_c3-evolve_fragment-complement-selection.md)

`round2_clean_z.parquet` contains 65,931 continuation rows for clean-z. `support_round2_clean_z/`
and `read_round1_clean_z/` preserve the final exact ceiling and the completed ranked comparison.
`receipts/` retains the prepared-pack digests and GPU scope measurements. Native temporary inverse
and IsoFormer arrays are reproducible from the sealed stage input tables.

`witness_round1/` holds the 1,238-query same-drawing bridge proof and its evidence receipt. Its
builder `scripts/editsearch/c3_evolve_witness.py` reads the fixed parent cache, intersects rooted
complement signatures and verifies rebuilt metric keys. Truth fragments exist only inside the
audit workers. The retained table contains query IDs, counts and witness donor keys.

### Edit proposer supervision and zero-delta benchmark

`data/cache/rdkit-*/edit_kekule_bond_order_v1/` is a CSR layer keyed
by exact drawing. It stores neutral Kekulé bond-order rows in the
shared drawn-graph bond order, with empty rows for unsupported
neutral graphs. The atoms and adjacency endpoints remain in
`casmi.structure.graph.graph_cache`. `scripts.editproposer.features`
builds and consumes the layer. The first measured and held packs
occupy about 256 KiB of cache.

`data/tmp/edit_proposer_20261124/` holds the edit-proposer receipts.
`source-pairs.parquet` lists 2,592 directed candidate pairs from the
existing switch and matched-pair archives. `guard/` records the joint
key and series exclusions and `copies/` records the independent
processed-copy screen. They bind 1,344 eligible measured owners and
10,093 fit scans. `witness-actions.*` binds the exact switch replay on
61 held parent pairs. The witness and truth inputs are used by
evaluation, and the blind pack uses signed query and parent tables.

`train/` stores 1,209 exact labelled directed cases, packed inputs
and the receipt (23 MiB). `held/` stores 3,031 same-formula z_np
parent rows with complete legal action menus and acquisition controls
(150 MiB). The respective builders are `scripts.editproposer.pack`
and `scripts.editproposer.held`. The GPU trainer and evaluator
read these packs. The prepared arrays reuse the shared peak and
fragment kernels and retain query-conditioned features.
[Supervision record](experiments/2026-11-24_edit-proposer_site-supervision.md) ·
[Matched fit record](experiments/2026-11-24_edit-proposer_guarded-zero-delta.md)

The exact negative audit and mask retain the pre-mask training pack
as evidence and bind six audited action removals in `train-clean/`.
`clean-action-audit.json` certifies the masked pack before training.
The corrected artifacts are `fit-clean/` (two checkpoints, 0.7 MiB),
`scores-clean/` (three legal-action logit arrays, 90 MiB), and
`read-clean/` (metric-key-unique outputs and paired read).
`localization-audit.json` records parent-local exact action ranks.
The learner and evaluator consume the sealed data; superseded early
checkpoints are outside the final read.

### Guarded C3 writer feedback

`data/tmp/c3_iterate_20261124/v2-admission.json` binds the writer carrier-bank admission audit.
`data/tmp/c3_iterate_20261124/lossless-sealed/{parents.parquet,parents.json,proximity.json}` binds the
guarded lossless feedback pilot on the 738 clean-z and 500 np500 queries. The parquet holds up to
one writer and one verifier parent per query and is keyed by (panel, qid, lane). It is built and
read by `scripts/editsearch/c3_feedback.py` and consumes the signed C3 and score ledgers. The
receipt and payload total about 150 KiB. [Protocol](experiments/2026-11-24_c3-iterate_guarded-feedback.md)

`data/tmp/c3_iterate_20261124/measured-context/{context.npz,context.json}` binds all 738
signed clean-z bags to the measured Iso-RAG context in the lossless writer's peak order.
`scripts/editsearch/c3_feedback_context.py` prepares it and opens matched inputs for the three
decode lanes. The fourth slot is reserved for feedback. The bundle is 25 MiB.

`data/tmp/c3_iterate_20261125/verifier-admission.json` (10 KiB) binds the completed 9,627-step
fresh Omni-V2 and guarded cut verifier to the 204-bag z_np prompt.
`data/tmp/c3_iterate_20261125/preference-source-audit/audit.json` binds the independent
signed Stage 3 preference-fit source census. The builder is
`scripts/editsearch/c3_preference_pack.py audit`. The same module stages and attaches fit rewards
into the resident `packed.npz` and `pack.json` used by `scripts/editsearch/c3_preference.py`.

The held runner `scripts/editsearch/c3_feedback_run.sh` writes each signed token tape,
exact-drawing ledger, scorer stage, common independent score table and paired read below
its experiment output directory. Each tape for the initial z_np comparison holds at most
51,968 attempts. `scripts/editsearch/c3_feedback_loop.py` binds all draw and parent stages.
`scripts/editsearch/c3_feedback_verify.py` builds the native graph/count packs and scores
the exact drawing union. The evaluator `scripts/editsearch/c3_feedback_eval.py` opens the
official truths only after its label-free stage has signed the comparison.

`data/tmp/c3_iterate_20261125/geometry-profile.json` records the capacity-only replay of
8,096 historical C3 writer drawings through the new native verifier CPU geometry path.
The payload was temporary. No held labels or scores entered the capacity read.

### C3 parent depth and mixed writer context

`data/tmp/c3_neighbor_widen_20261125/` (3.7 MiB) seals the signed W1 K16 and K32 physical
parent prefixes, bounded bridge and edit nominations, and paired W1 reach over 470 masked
queries. The builders are `scripts/editsearch/c3_neighbor_widen_inputs.py` and
`scripts/editsearch/c3_neighbor_widen.py`. The latter consumes the signed slates and the fixed
K8 control for its labelled read. [Depth record](experiments/2026-11-25_c3-iterate_neighbor-widen.md)

`data/tmp/c3_mixed_parent_20261125/fit-closed/` (26 MiB) contains measured and catalogue-order
slot arrays for 16,628 guarded writer fit bags and 2,376 selection bags, plus physical acquisitions,
carrier contributors and catalogue-row lineage. `scripts/editsearch/c3_mixed_pack.py` builds the
slot tape and `casmi.aligned.parent_context.ParentFit` reads it for native writer batches.
`held-pmi-closed/` (9.1 MiB) and `held-catalogue-order-closed/` (8.9 MiB) bind historical PMI diagnostics and guarded catalogue-order controls for the same 738 clean-z query bags. `scripts/editsearch/c3_mixed_held.py` builds and opens these
parents alongside the existing lossless query evidence. [Pack record](experiments/2026-11-25_c3-iterate_mixed-parent-pack.md)

`data/tmp/c3_parent_pmi_20261125/fit/` (5.8 MiB plus immutable links) is the measured-only
native lossless PMI writer fit. It binds the owner/copy complement of 19,004 fit and local
selection recipients and the outer C3 guard. The builder is
`scripts/editsearch/c3_parent_pmi_fit.py`. `score-inputs/` (426 MiB) is the proposal-only
native plate of 456,916 recipient and 9,222 held query-drawing pairs with unique canonical
tokens and lossless physical acquisition features. `scripts/editsearch/c3_parent_pmi_score.py`
builds it and projects the pinned final writer into exact catalogue ranks for the mixed writer.
[PMI experiment](experiments/2026-11-25_c3-iterate_pmi-retriever.md)

`data/tmp/c3_parent_pmi_20261125/full-copy/` is the active PMI rebuild. It holds
`recipients/` (26 MiB, 18,997 bags), `fit/` (5.8 MiB plus shared arrays), and
`score-inputs/` (422 MiB, 465,186 candidate pairs). The same builders use the updated
writer pack with its full V3 embargo and seal the unchanged held clean-z roster.
`base-rebuild-parity.json` in the parent directory measures the transition from the old recipients.
[Rebuilt complement record](experiments/2026-11-25_c3-iterate_pmi-retriever.md)

`data/tmp/c3_w1_inject_20261125/` holds the W1 control and bridge/edit replacement slates
(`stage/`, 15 MiB), paired truth-support read (`support/`, 40 KiB) and shared counted geometry
(`geometry/`, 397 MiB exclusive with the incumbent graph prefix reflinked). The builders are
`scripts/editsearch/c3_w1_inject.py` and `scripts/editsearch/c3_w1_inject_score.py`. The latter
consumes the signed geometry only with a checkpoint-specific Stage 3 permutation admission.
[Injection experiment](experiments/2026-11-25_c3-iterate_w1-beam-injection.md)

`data/tmp/c3_w1_absent_replay_20261125/` seals the pre-injection, no-RAG Stage 3 v2 routing
probability on the 2,750 signed W1 bags (`gate/`, 44 KiB). Its separate late `read/` (108 KiB)
binds the exact archived beam effect and nested ABSENT policies, retaining off-cohort bounds.
Both are built by `scripts/editsearch/c3_w1_gate_replay.py`.
[ABSENT experiment](experiments/2026-11-25_c3-iterate_w1-absent-replay.md)

`data/tmp/c3_w1_live_beam_20261125/` contains the all-W1 label-free nomination profile
(`profile/`, 1.3 MiB), the exact batched top-20% replay (`profile-batched-20/`), its
comparison receipt (`batch-parity.json`) and the sampled cost attribution (`hotpath.pstats`).
`scripts/editsearch/c3_w1_live_profile.py` invokes `casmi.absent.live_beam` on signed live
inputs. `score-stage/` (344 MiB exclusive) seals exact native geometry and reusable whole-bag
scores for the matched 550-request policy. `support-with-reuse/` (44 KiB) is the separate late
key and RR-bound read. `score/` (2.5 MiB) seals the 345 fresh native score bags and count suffix.
`read/` (48 KiB) and `budget-curve.json` contain the full late W1 read and nested CPU costs.
`scripts/editsearch/c3_w1_live_score.py` builds and consumes those score plans.
[Live CPU experiment](experiments/2026-11-25_c3-iterate_w1-live-beam.md) ·
[W1 net-lift experiment](experiments/2026-11-25_c3-iterate_w1-live-score.md)

The same directory holds the 137-request worker-count comparison. `profile-batched-05/`
and `profile-batched-05-w2/` (196 KiB each) are the four- and two-worker CPU profiles from
`scripts/editsearch/c3_w1_live_profile.py`. `kaggle-gate05-workers.json` binds their ordered
proposal parity and held-only coverage to the frozen 550-request reference.
[Worker-count experiment](experiments/2026-11-25_c3-iterate_w1-kaggle-budget.md)

## Separate Stage 3 posterior diagnostics

`data/tmp/bayes_posterior_20261125/` keeps the signed CPU comparisons over
frozen Stage 3 V2 score tapes (912 KiB). `beam/` holds the five-fold family-OOF
source-mass rank read for the original 550 requests. `mixed/` and
`mixed-raw-gauge/` retain the post-beam odds, inner price and raw catalogue
gauge reread for the same 532 changed contexts. `prior/` and
`prior-weighted/` hold the exact W1, H1 and NP500 standalone ranks and
cross-panel transfer veto ledger. `wider/` verifies the exact-key
support of the 1,100 archived requests, including the unscored extension.
The matching readers are under `scripts/bayes_posterior/`. They reference
existing score and structure archives without duplicating candidate tensors.
[Posterior evaluation](experiments/2026-11-25_bayes-posterior_w1-mixed-evidence.md)

`data/tmp/c3_w1_served_founders_20261125/` holds the served-only founder ablation.
`profile/` (176 KiB) binds the 137 frozen W1 requests and 2,584 issued proposals.
`read.json` is the separate late key support comparison against the exact full-founder
reference. `scripts/editsearch/c3_w1_live_profile.py --served-only` and
`scripts/editsearch/c3_w1_served_read.py` build the results.
[Served founder experiment](experiments/2026-11-25_c3-iterate_w1-served-founders.md)

`data/tmp/iso_kaggle_20261125/served-only-beam-rendezvous/cached/` (3.3 MiB)
holds the archived-runtime replay of the same 137 W1 requests. `incumbent.parquet`
projects the signed issued ranking to the gate and `spectral.parquet` points to
the guarded treatment. `shadow/` contains the retained input manifest and 17,024
mixed slot rows. The experiment's `replay.py` extracts the source and runs
`casmi.absent.kaggle_beam --served-only` using the shared key cache. The release's
shadow uses the same reader with the live incumbent and signed first-four donors.
[Archive qualification](experiments/2026-11-25_iso-kaggle_served-only-beam-rendezvous.md)

`data/tmp/foundations_20261125/msg-structure-audit/` (80 KiB) contains 431
blind z_np mass-window structure nominees, the late exact support join and
3,454 per-query MSG release and train-fold exposure flags across W1,
NP500 and z_np. `scripts/foundations/msg_audit.py` uses the existing
metadata-only MSG structure ledger and sealed production query masses.
[Result](experiments/2026-11-25_foundations_msg-structure-audit.md)

`data/tmp/c3_macro_20261125/` holds the guarded macro study. `slates/` (436 KiB)
seals 470 masked W1 and 738 clean-z query bags with served structural founders and
a precursor-derived clean-z formula. `baseline/`, `terminal/`, `macro/`, and
`exchange/` are independent exact drawing tapes, totalling about 1.8 MiB.
`bank/` (1.3 MiB) seals 29,144 distinct typed rooted motifs harvested from the
guarded measured-only fit. `read-*/` holds the late exact-support comparisons.
`autopsy*/` contains retrospective certificate reports with no persisted held
motif templates. The builders are `scripts/editsearch/c3_macro_inputs.py`,
`c3_macro_benchmark.py`, `c3_macro_bank.py`, and `c3_macro_autopsy.py`.
[Autopsy](experiments/2026-11-25_c3-iterate_macro-autopsy.md) ·
[Local operators](experiments/2026-11-25_c3-iterate_macro-edits.md) ·
[Rooted exchange](experiments/2026-11-25_c3-iterate_macro-rooted-swap.md)

`data/tmp/c3_formula_20261125/diagnosis/` binds 738 clean-z physical bags to
their 10 ppm guarded formula and recorded adducts. `stage/` (1.3 MiB) stores
the blind formula menu, per-scan precursor hypotheses and guarded catalogue
formula inventory. `charge-read/` (188 KiB) stores the late first-reason and
mass compatibility audit. The builder is `scripts/editsearch/c3_formula_diagnose.py`.
`decomposition/stage-bounded/` (41 MiB) holds the frozen 10 and 30 ppm formula
menus for the same 738 bags. `decomposition/read-bounded/` (56 KiB) holds
late formula ranks, composition eligibility and mass support. Build both
with `scripts/editsearch/c3_formula_decomposition.py`. These are evaluation
artifacts and carry no structure seeds or training inputs.
[Formula replay](experiments/2026-11-25_c3-iterate_formula-failures.md) ·
[Open decomposition](experiments/2026-11-25_c3-iterate_formula-decomposition.md)

`data/tmp/c3_open_catalogue_20261125/final/` (2.1 MiB) binds 1,208 physical
bags and 276,455 formula-window rows to the current native isomer and drawing
variant indexes and eight allowed structure source families. It holds the
prelabel formula windows, the exact-key witness join and panel coverage.
Build with `scripts/editsearch/c3_open_catalogue_audit.py` using the signed
source normalization ledgers. The result is an evaluation census.
`raw-omitted/` (40 KiB) binds the 226,692 raw database rows omitted by the
native map to the 534 z_other queries and records the Enveda owner overlap
for all three panels. Build with `scripts/editsearch/c3_open_catalogue_omissions.py`.
[Catalogue census](experiments/2026-11-25_c3-iterate_open-catalogue.md)

`data/tmp/c3_formula_rank_20261125/` holds the formula score and blind candidate
read for 738 sealed clean-z bags. `stage/` (1.8 MiB) binds 35,755 native
formula hypotheses and the physical foreign-peak pairing. `loss/stage/`
(2.5 MiB) preserves those scores and adds the conditional loss and guarded
reserve arms. Each corresponding `read/` stores the late formula ranks and
family paired intervals. Build with `scripts/editsearch/c3_formula_rank.py`.
`structures/` (836 KiB) stores the fixed K25 drawing arms, one-formula beam
output and direct MassSpecGym and drawing-variant nominees. `structure-read/`
joins exact keys after issuance. `loss/structures/` (864 KiB) and
`loss/structure-read/` (52 KiB) hold the fixed-budget five-formula replay,
reusing the original direct tape. Build with `scripts/editsearch/c3_formula_reach.py`.
These ledgers are evaluation artifacts.
[Formula evidence](experiments/2026-11-25_c3-iterate_formula-ms2-rank.md) ·
[Loss graph](experiments/2026-11-25_c3-iterate_formula-loss-graph.md) ·
[Structure reach](experiments/2026-11-25_c3-iterate_formula-c3-reach.md)

`data/tmp/c3_formula_fit_20261125/` holds the guarded fitted formula posterior.
`roster/` (340 KiB) binds 6,000 fit and 1,500 selection owners to 19,858
physical scans. `features/` (84 MiB) seals the 20 ppm native formula menu
and 588,369 right-spectrum / 61,766 paired hypotheses, with labels stored
only for fit and selection. `drift/features/` adds the rescaled evidence
to the unchanged base tape. Its 110 MiB parent also holds the refitted model
and late ranks. `fit/`, `balanced/` and `mixture/` hold fixed selection
and score receipts. `precursor-peak/` (28 KiB) binds the retained centroid
census. Builders are `scripts/editsearch/c3_formula_fit_{inputs,features,read}.py`.
[Fit roster](experiments/2026-11-25_c3-iterate_formula-fit-roster.md) ·
[Posterior](experiments/2026-11-25_c3-iterate_formula-posterior.md) ·
[Shared drift](experiments/2026-11-25_c3-iterate_formula-shared-drift.md)
`competition/` (102 MiB) extends the same features with six per-peak
window-relative statistics and stores the refitted models and late read.
The producer streams likelihood blocks without retaining a peak-by-formula
file. Consumers are the fitted formula reader and clean-z evaluation.
[Window-relative evidence](experiments/2026-11-25_c3-iterate_formula-full-window-competition.md)
`isotopes/` (94 MiB) extends the base tape with precursor and fragment isotope
evidence and contains the refit and late ranks. Build with
`scripts/editsearch/c3_formula_isotope.py` and the existing formula reader.
`data/tmp/c3_formula_isotopes_20261125/census.json` binds the spacing census
from the 2,282 physical held scans, built by `scripts/editsearch/c3_isotope_census.py`.
[Isotope evidence](experiments/2026-11-25_c3-iterate_formula-isotopes.md)

`data/tmp/c3_site_20261125/` (816 KiB) holds the signed guarded K16
spectral donor projection, blind fitted five-formula proposal menus, atom
and shuffled route slates, exact-support witnesses and the held-only read.
Build with `scripts/editsearch/c3_site_benchmark.py` and
`scripts/editsearch/c3_site_support_audit.py`. These are research artifacts
consumed by the site comparison and historical beam diagnosis.
[Site posterior](experiments/2026-11-25_c3-iterate_site-posterior.md)

`data/tmp/c3_formula_portfolio_20261125/archive/` (520 KiB) combines
the fixed K25 guarded K1 slate with up to five distinct candidates from
each fixed-menu site arm. The signed output and held read are built by
`scripts/editsearch/c3_formula_site_archive.py`.
[Fixed-width replay](experiments/2026-11-25_c3-iterate_formula-site-archive.md)
`part{0,1,2,3}/`, `slate/` and `read/` under the same root hold about
2.4 MiB of research ledgers for 738 queries. The manifest binds 3,680
formula plans, the two-hop/bridge candidate geometry across three views,
fixed K25 issues and held-only reach. Build and read with
`scripts/editsearch/c3_formula_site_portfolio.py`.
[Two-hop portfolio](experiments/2026-11-25_c3-iterate_formula-site-portfolio.md)

`data/tmp/c3_site_distance_20261125/final/` (64 KiB) holds exact local
edit support for the issued K16 donor roster and the actual truth-formula
portfolio founder attempts. Build with
`scripts/editsearch/c3_site_distance.py` from the sealed candidate and
archive receipts. The late diagnostic exports no truth drawings.
[Founder distance](experiments/2026-11-25_c3-iterate_site-distance.md)

`data/tmp/c3_k5_founders_20261125/` holds the corrected continuation and
matched per-formula founder experiments. `scaffold-ranks/` (156 KiB) contains
3,698 K4 rows from the guarded K16-to-Morgan transfer. The `neutral-catalogue/`
and `neutral-scaffold/` proposal and held-read directories total about 1.9 MiB.
The neutral-hop trace binds the archived five strict same-formula intermediate
cases. `pmi-prepared/` (27 MiB) holds signed raw-acquisition evidence and
22,447 physical catalogue pairs for the fixed 3k measured EMA. Builders are
`scripts/editsearch/c3_k5_scaffold.py`, `c3_k5_pmi.py`,
`c3_formula_site_portfolio.py` and `c3_site_distance.py` in the same directory.
The scorer's `pmi-ranks/` (700 KiB) contains 3,697 signed K4 rows and the
copy-closed eligible catalogue. `neutral-pmi/` (996 KiB) holds the paired
proposal, exact K25 and founder-distance ledgers. The partial-checkpoint
receipts are experimental.
[Corrected portfolio](experiments/2026-11-25_c3-iterate_k5-founder-continuation.md) ·
[Partial PMI](experiments/2026-11-25_c3-iterate_k5-partial-pmi.md)

`data/tmp/foundations_20261125/stage3-bag-capacity/` holds the Stage 3
capacity and K16 prototype receipts. The final `native-geometry/`
ledger (13 MiB) gives one selected pivot and native/full-catalogue
formula capacity per corrected V4 key. It also has 128 native sample
bags, 2,048 candidate rows and a signed count reuse/missing partition.
`scripts/foundations/stage3_capacity.py` reads the existing V4 fit,
rival and joint-geometry receipts without creating a new packed store.
[Capacity read](experiments/2026-11-25_foundations_stage3-bag-capacity.md)

### Full-slate W1 C3 writer qualification

`data/tmp/c3_open_20261126/w1/` holds the 550 label-free ABSENT routes, the measured 20 ppm formula posterior,
2,741 blind and 550 supplied-formula prompts, two 24k v4 token tapes, exact-formula proposal ledgers and the late
formula and pool read (17 MiB). [The writer driver](../scripts/aligned/w1_c3_writer.py) builds route, plans, tapes
and formula-checked spellings. The existing fitted formula predictor builds the bound formula rank table.
`issuance/full-read/` joins sealed single-key slot policies to the frozen 1,371,319-row W1 stage2 + legacy 2q
parent, with strict/full, disjoint and class outcomes. The [issue reader](../scripts/editsearch/c3_w1_writer_issue.py)
builds the nomination receipts and full-slate outcomes (the containing `issuance/` tree is about 2.4 MiB).
`w1-lineage/` (24 KiB) has an independent precursor, donor and training ancestry replay. These evaluation
artifacts carry no fit inputs or deployment configuration.
[W1 writer read](experiments/2026-11-26_codex-c3-open_w1-writer-issuance.md)

`data/tmp/c3_open_20261126/z_np/` holds the equal-budget archived allocations and a physically bound blind
five-formula run over 203 active and 204 total z_np bags. Its `blind_v4/` subdirectory holds 1,015 sealed prompts,
103,936 generated sequences, canonical proposal ranks, and the late truth-key read (about 20 MiB).
[The blind writer driver](../scripts/aligned/z_np_c3_writer.py) builds the plans and ranks, and the
grouped sampler in `z_np/tail.py` completes the remaining formula ranks. `z_refine/` holds the same-panel
256+256 continuation and donor-core experiment with parent plans, decode tapes, and exact-key readouts (25 MiB).
Its [driver](../data/tmp/c3_open_20261126/z_refine/refine.py) reuses the signed acquisition and the shared
structure annotation cache. Both are evaluation-only.
[Formula and donor allocation](experiments/2026-11-26_codex-c3-open_z-np-branch-replay.md) ·
[Continuation and donor cores](experiments/2026-11-26_codex-c3-open_z-np-v4-refinement.md)

The W1 family-held-out follow-up under `data/tmp/c3_open_20261126/` stores novel-key features and the
signed request tape in `oof_features/` (876 KiB), matched teacher-forced writer scores in `oof_q/` (2.8 MiB),
and acquisition-only guard decisions and incumbent parity in `oof_h1/` (40 KiB). The OOF action and score
tape is `oof_final/` (828 KiB). The independent full-slate reconstruction is in `oof_verify/` (88 KiB).
The builders are [runtime features](../scripts/editsearch/c3_w1_oof_features.py),
[writer score reads](../scripts/editsearch/c3_w1_oof_writer_scores.py), and
[family-held-out placement](../scripts/editsearch/c3_w1_oof_placement.py).
[Placement experiment](experiments/2026-11-26_codex-c3-open_w1-c3-oof-placement.md)

### Local Kaggle C3 serving qualification

`data/tmp/kaggle_c3_live_20261126/` holds the local serving package and its
qualification evidence. `package-v3/` contains 472 bound payload files
(1,058,377,747 bytes), including the exact analog_v4_24k writer, the 608 MiB
measured fit-only donor projection, the no-library ABSENT router, the fitted
formula model, and the aggregate placement coefficients. The package builder is
`scripts/kaggle/c3_stage_bundle.py`. The derived local kernel and legacy mounts
are built by `scripts/kaggle/c3_stage_rehearsal.py`; their file and package
bindings are in `active-v5/composition.json`.

`lineage/analog_v4_24k_release.json` binds the guarded fit and writer checkpoint.
`scripts/aligned/write_c3_v4_release_receipt.py` builds the release inventory.
`lineage/package-v3-audit.json` verifies the local package files and matches the
12 donor projection source files to the audited release. The `router/`,
`writer/`, `placement/`, `h1/`, and `rehearsal/` directories hold evaluation-only
receipts and comparisons. The serving package carries no evaluation rows or
proposal tapes.
[Serving qualification](experiments/2026-11-26_kaggle-c3-live_qualification.md)

### Frozen C3 proposal reranking

`data/tmp/c3_rerank_20261126/pool/` binds 77,086 existing writer candidates
and the raw acquisition rosters for NP500, clean_z and strict routed W1
(2.9 MiB). [Pool admission](../scripts/c3_rerank/pool.py) projects the
existing archives. [Exposure admission](../scripts/c3_rerank/exposure.py)
binds the fixed reader checkpoints and panel vetoes.
`native/` (6.7 GiB) contains 251,253 physical candidate–scan pairs with
shared-cache graphs, acquisition tables, count replay and CountFP.
[Native staging](../scripts/c3_rerank/native.py) builds it once for
[Omni and E2E scoring](../scripts/c3_rerank/score.py).
`report/` contains the exact slot-order and family-paired W1 comparisons
plus the per-query C3 union ranks. [Experiment and receipts](experiments/2026-11-26_codex-c3-rerank_frozen-proposals.md)

### Blind clean-z neural formula portfolio

`data/tmp/c3_neural_portfolio_20261125/portfolio/` (1.3 MiB) binds the
same 738 physical query bags to the fitted and precursor-only formula
menus and to exact catalogue, variant and structure-only MassSpecGym
candidates. It carries K128 slot ranks and a shared writer request plan.
`support/` (24 KiB) is its separate exact-key read. The
`prompts/` lossless tape (127 MiB) uses V3 copy-closed measured donor
slots and native peak evidence recomputed for 3,816 query/formula pairs.
`geometry/` (1.1 GiB) holds one graph and acquisition store plus pending
edge geometry for 72,065 graph-scan pairs over 42,915 native candidate
rows. Identical candidate order for the same query shares a native
scorer bag. The builders and readers are
`scripts/editsearch/c3_neural_{portfolio,writer,score}.py`.
[Nomination](experiments/2026-11-25_c3-iterate_neural-formula-catalogue.md)
· [Writer](experiments/2026-11-25_c3-iterate_neural-formula-writer.md)
· [Scorer](experiments/2026-11-25_c3-iterate_neural-formula-scorer.md).

`inference/` under the same experiment root holds the fitted scores
and posterior over 71,477 distinct query/formula hypotheses, regenerated
by `scripts/editsearch/c3_formula_predict.py` from raw measurements.
`inference-portfolio/` binds those outputs to the byte-identical
K128 candidate and writer request replay. The two parity receipts sit
beside the directories.
[Prediction parity](experiments/2026-11-25_c3-iterate_formula-live-parity.md).

`writer-verify/read/writer-funnel.parquet` under the same root is the late
per-query attribution for the two matched writer policies. It records
formula allocation, exact raw generation, nomination, finite score and
stable Top-25 rank for truths outside the frozen direct alternatives.

`data/tmp/c3_neural_synth_20261125/` holds the opt-in writer v3 replay of
the same 738 queries and 330,800 physical draws. The admission binds the
writer and native teacher evidence, including the retrospective compact
store digest manifest. The raw token tape is about 53 MiB. Geometry
extends the measured writer's shared packed graph rows and reuses counted
graph/scan pairs and scores for identical ordered bags. The paired read in
`compare/` is built by `scripts/editsearch/c3_neural_synth.py`; the full
chain runs through `scripts/editsearch/c3_neural_synth_run.sh`.
[Synthetic writer experiment](experiments/2026-11-25_c3-iterate_neural-synth-writer.md).

`data/tmp/c3_neural_writer_v4_20261126/` replays the same blind roster
using the released 24k writer. `context-v2/` adds a roughly 0.35 MiB
six-column context array bound to the original prompts, exact measured
donors and release. The script `scripts/editsearch/c3_neural_context_v2.py`
applies the native reverse carrier matcher on the signed physical donor
scans. Other stages share the geometry and receipt layout of the v3 replay.
[24k blind writer experiment](experiments/2026-11-26_c3-iterate_neural-writer-v4.md).

`data/tmp/c3_iterate_20261125/dispatch/guarded-context/` (25 MiB)
projects the supplied-formula two-round inputs onto the V3-closed measured
donor bank with slot four empty. The receipt binds the original physical
queries, exact writer release and guard.

### Guarded Forward-v3 peak features

`data/tmp/forward_v3_20261126/fit-peak-features/` adds 14 native float32
peak-noise columns over the 1,601,698 signed PathIon fit scans. The feature
matrix is 6,240,993,376 bytes and its physical scan offsets are 17,478,344
bytes. It uses the original retained peaks and raw intensities.
`held-peak-features/` holds four analogous matrices and offsets (67,888,248
bytes total) for the five held lanes. K128 and native K64 NP500 share a
matrix. `scripts/forward_v3/peak_features.py` builds and reads the mmap
columns. The trainer and held scorer attach them by physical scan ordinal.
The existing graph, fragment, acquisition and match-count tapes are reused.
`runs/forward/v3-guarded-full/` holds the sealed 28.2 MB terminal EMA,
positive-pass schedule, update and resource logs, and exact fit receipt.
The endpoint, fit guard and acquisition features are verified again by
`scripts/forward_v3/score.py` before it reads the held tapes.
The same script seals five panel score tables (about 8.9 MB combined)
in `data/tmp/forward_v3_20261126/held-scores/`. The `held-report/`
directory contains the complete paired report, per-query reciprocal
ranks, and fixed-pair score margins (about 612 KiB). Its builder is
`scripts/forward_v3/report.py`.
[Guarded fit](experiments/2026-11-26_forward-v3_guarded-full-model.md)

The continuation arms reuse the same positive epoch and feature columns.
`runs/forward/v31-{peak,molecule}-long/` holds the continued fit schedules,
weights and terminal receipts. The matched monoisotopic and isotope-only
held reads are under `data/tmp/forward_v31_20261126/`.
[Continuation ablation](experiments/2026-11-26_forward-v3_continuation-ablation.md)

`data/tmp/forward_v3_20261126/c3-k16/prep/` holds the independent candidate
and acquisition admission for the frozen writer's NP500 and clean-z K16
prefixes (about 205 MiB). `scripts/forward_v3/c3.py` projects the existing
native features, candidates, counts and scans. The native forward scorer
consumes the signed packs. The CPU C3 report reuses their exact candidate
and query identities for matching, exposure reads, and reciprocal ranks.
[C3 K16 diagnostic](experiments/2026-11-26_forward-v3_c3-k16.md)

`data/tmp/forward_v31_20261126/full-spectrum/` holds the zero-retrain
monoisotopic distribution replay on the same signed five panels. The
score rows keep candidate/scan counts, native LL and eleven fixed features.
Per-scan moments are pooled in memory. The full predictive ion table and
any dense m/z grid are absent from the stored output. Builders are
`scripts/forward_v3/score.py --spectrum-readout` and
`scripts/forward_v3/distribution_report.py`. The CPU report binds the
native score tape and records paired ranks, margins, and CE coverage.
[Full-spectrum readout](experiments/2026-11-26_forward-v3_full-spectrum-readout.md)

### Guarded product-ion sub-spectrum read

`data/tmp/codex_subspec_np_20261126/read/` (2.39 MiB) is built and
consumed by `python -m scripts.subspec.run`. It holds 11,999 frozen
top-five spectral and mass-only hits, discovery rows for H1 K128,
NP500 K128, NP500 right and permuted K64, and the 204 z_np
queries, plus candidate scores for the four ranking lanes.
The retrieval and report receipts bind the measured V4 embargo,
physical donor/query rows, existing exact drawn graphs and
candidate score archives. The builder opens those stores in
place. [Experiment and read](experiments/2026-11-26_codex-subspec-np_product-ion.md)

### Guarded differential peak-shift localization

`data/tmp/codex_modifinder_align_20261126/read/` (4.3 MiB)
contains physical coverage, fixed candidate localization and
analog scores, and per-query reciprocal ranks for the two
NP500 K64 lanes, H1 K128 and W1 disjoint. The W1 report also
binds the 853,685-row full and noprov shelf. Build and read with
`python -m scripts.modifinder_align.run`, using the signed
analog-ctx donor ledgers and original V4 measured copy and
series veto. The driver opens the existing Morgan, drawn graph
and native two-cut caches in place. The separate permutation
audit corrects constant-vector correlation on the frozen
feature tables. [Protocol and receipts](experiments/2026-11-26_codex-modifinder-align_site-diff.md)

### Guarded learned differential alignment

`data/tmp/codex_diffspec_align_20261126/` stores the four
`staged/` signed held feature packs (165 MiB), `fitted_inputs/`
(30 MiB) with 5,973 guarded measured right/swap contexts and up
to eight same-formula rivals, plus `profile/`, `fit/`,
`scored/` (2.3 MiB) and the family-OOF `read/` (4.7 MiB).
Packing uses `scripts/diffspec_align/prepare.py` and reuses
the measured V4, cached graphs, native two-cut masks and
R25 copies/donor identities. `scripts/diffspec_align/fit.py`
validates the compact feature digests and fits/scores the
biasless interaction head. `scripts/diffspec_align/evaluate.py`
binds geometry and candidate ordinals back to the exact
historical panels and the full 853,685-row W1 disjoint shelf.
[Experiment and receipts](experiments/2026-11-26_codex-diffspec-align_soft-difference.md)

The `measured/` child (201 MiB) records the observed-precursor
shift arm built by `scripts/diffspec_align/prepare.py --measured-shift`.
It has the same four held tapes and 5,972 fitted contexts. The
two whole-shift feature names in its manifests prevent scoring
this tape with the formula-shift weights. [Matched coordinate read](experiments/2026-11-26_codex-diffspec-align_measured-shift.md)

### Four-engine frontier autopsy

`data/tmp/codex_frontier_autopsy_20261126/` holds the original
writer-qualified `read/` and the primary `copy-qualified/` read
(about 1 MiB each). Each contains bound score-source receipts,
family-OOF rankings, per-query support and ranks, and one row per
jointly scored truth and its selected spectral blocker. The
`treecross-exposure.json` and `treecross-copy-veto.json` receipts
bind the original and panel-specific measured-positive eligibility
audits. The `provenance/treecross-v4-step9212/` directory preserves
the original signed config and one reflinked 120 MB checkpoint
after the live training directory advanced.

Build the ranking reads with `python -m scripts.frontier_autopsy.run`
and the TreeCross receipts with `python -m scripts.frontier_autopsy.exposure`.
These readers reuse the existing archived scores, family maps,
acquisition, graph and fragment stores. The case and pair tables
are the per-query inputs for follow-up controls.
[Experiment and receipts](experiments/2026-11-26_codex-frontier-autopsy_frozen-frontier.md)

### Fixed-pair multistep product-ion attribution

`data/tmp/codex_multistep_tic_20261126/` contains the signed
packed census and `pairs/` (8.5 MiB) for the same 962
four-engine consensus truth/blocker pairs. It holds per-pair
broad/tight operator recovery and discrimination, including
carrier strata and both raw and retained product TIC. The
`isotope/` read (392 KiB) further qualifies the residual
among the 952 same-formula pairs with exact atom-bounded
isotope masses. `permutation/` (24 MiB) stores the two
complete NP500 K64 score slates, exact per-query RR and
the right/swap report. Build with
`python -m scripts.multistep_tic.census`,
`python -m scripts.multistep_tic.run pairs`,
`python -m scripts.multistep_tic.run permutation` and
`python -m scripts.multistep_tic.isotope_read`. The audit
opens the existing signed graph, fragment and acquisition
stores in place. The receipts and pair tapes support
physics-model operator selection and finite-pool reads.
[Experiment](experiments/2026-11-26_codex-multistep-tic_frontier-residue.md)

### Candidate-set continuous peak contrast

`data/tmp/codex_compset_align_20261126/` binds exact
geometry and fixed candidate-set scores to the two
24,787-row NP500 K64 lanes, 19,703 H1 rows and
218,896 W1 disjoint native rows. `geometry/` (21 MiB)
contains physical score rows and coverage manifests
with capped two-cut mass evidence and a scoped
precursor-residual sensitivity. `read/` (720 KiB)
holds standalone and fixed-base family-OOF results,
NP500 permutation gates and per-query reciprocal ranks.
Build with `python -m scripts.compset_align.run geometry`
and `python -m scripts.compset_align.run read`.

`emission/` (272 KiB) binds a selected 1,668-pair
Forward-v3.1 contrast and the existing CPU peak
replay. `density/` reports NP500 partial rank
correlations against native fragment formula counts.
The builders are `scripts.compset_align.emission`
and `scripts.compset_align.density`. These audits
are independent of fitting and reuse the source
checkpoint receipt and existing geometry stores.
[Experiment](experiments/2026-11-26_codex-compset-align_competitive-peaks.md)

### Frozen forward differential autopsy

`data/tmp/codex_fwd_gap_20261126/autopsy/` holds a 1.15 MB pair table on
2,622 signed W1, NP500 and H1 drawing pairs and a 147 KB report with
source, exposure, acquisition, fragment geometry, intensity, likelihood
counterfactuals, H1 reciprocal ranks, and input digests. Build with
`python -m scripts.fwd_gap.analyze --out data/tmp/codex_fwd_gap_20261126/autopsy`.
The audit reuses the recorded v2 and v3.1 pair and peak replays and the
packed candidate graph and scan stores. The consumer is the
[differential autopsy](experiments/2026-11-26_codex-fwd-gap_differential-autopsy.md).

Its `np-kernel-exact/` follow-up holds 143 paired margin rows (26 KB) and
a 10 KB receipt binding the two frozen checkpoints, compact W1 addresses,
archived per-edge allocations and scores under common tight support.
`scripts/fwd_gap/common_kernel.py` builds it using 702 original candidate
acquisitions. [Common-kernel and corpus-coverage record](experiments/2026-11-26_codex-fwd-gap_np-kernel-density.md)

`np-density/` holds 143 pair rows (193 KB) and a 46 KB receipt with
owner-unique Morgan r2/2048 proximity and counts from the two exact fit
inventories. `scripts/fwd_gap/corpus_density.py` reuses the archive ledgers,
registered descriptors and flat-kernel pair read. The companion record
reports both actual training drawing conventions and the same-spelling
owner control.

`drawing-fit/` holds 4.2 GiB of compressed, paired training tapes across
240,400 guarded owners, 1,601,698 acquisitions and 812 physical updates.
`scripts/fwd_gap/draw_fit.py` streams the source positive epoch and existing
original corpus graph cache into common shape caps. `admission.json`
binds owner, exact acquisition, overlap and step digests. The two
representations share byte-identical packed spectral fields. The consumer
is `scripts/fwd_gap/fit.py`.
[Allocation causal fit](experiments/2026-11-26_codex-fwd-gap_allocation-causal-fit.md)

`device-rebind.json` is a 67 KB, boot-local mapping of 171 exact source
paths after the Btrfs device number changed from 33 to 55. The builder
`scripts/fwd_gap/rebind.py` validates the four stable stamp fields and
every available archived content digest. Consumers are the allocation
fit and report jobs that explicitly supply `CASMI_FILE_IDENTITY_REBIND`.
The archived fit, feature and held manifests retain their original bytes.

`runs/forward/v31-allocation-{native,original}-{scan,owner}/` holds four
27 MiB fit packages with one EMA endpoint, signed training config and
schedule per arm. Builders are `scripts/fwd_gap/fit.py` and the shared
resident Forward-v3 trainer. The `allocation-*-scores/` directories
under the scratch root hold four fixed five-panel tapes (8.9 MiB each),
with sealed per-arm reports (632 KiB each). `allocation-factorial/`
(280 KiB) binds 2,081 fixed pairs and query reciprocal ranks to the paired
main effects and interaction. `allocation-tight-shape/` (32 KiB) binds
143 NP pair records to the common flat fit read. `fit_eval.py` and
`allocation_read.py` build the comparison artifacts.

### Shared-yield frozen diagnosis

`data/tmp/codex_shared_yield_20261126/stage/` contains the signed compact
pair inventory and three physical tile tapes (about 23 MB compressed).
The source stores and exact graph, scan and occurrence IDs are reused.
`replay/` holds gate-free observed-peak native and tight density, noise
logits, original weights and frozen likelihood parity at the candidate and
acquisition level. `report-exact/` records exact common-support and original
likelihood decompositions. Builders are `scripts/shared_yield/stage.py`,
`replay.py` and `diagnose.py`. [Matched yield experiment](experiments/2026-11-26_codex-shared-yield_frozen-conditional.md)

`data/tmp/codex_shared_yield_20261126/train-stage/` packs 8,699
measured same-formula acquisition swaps into 151 guarded tiles
(52.1 MB compressed). The data pair measured owners only. The pack
reuses the signed parent positive epoch, exact geometry counts for all
four candidate–scan roles, and the original packed peak features.
`scripts/shared_yield/train_stage.py` seals the exact quartet order and
instance mapping. The fit and held builders live in `scripts/shared_yield/`.
[Quartet-fit record](experiments/2026-11-26_codex-shared-yield_quartet-fit.md)

`runs/forward/v4-yield-quartet/` holds the 28.2 MB trained EMA checkpoint,
signed stage and parent bindings, exact optimizer and epoch counts, and
fit window logs. The treatment uses the archived independent candidate
slates with the same native likelihood law. Its held scores and report
are under the shared-yield scratch directory as `treatment-scores/`
and `treatment-report/`.

The follow-up `treatment-conditional-replay/` and
`treatment-conditional-report/` reuse the compact diagnostic tape,
compare exact common support with the parent via
`scripts/shared_yield/compare.py`, and write `conditional-comparison-exact.json`.
`quartet-frontier/` contains the paired fixed-weight and family-OOF
replacement replay built by `scripts/shared_yield/fusion.py`.

### Frozen Forward-v3.1 acquisition calibration

`data/tmp/codex_tta_cal_20261126/sealed-patches/` (1.3 MiB)
contains the copy-closed reference fit and overrides for
1,997 H1, 3,569 unioned NP500 and 6,759 W1 physical
acquisitions, built by `scripts.tta_cal.stage`.
`scores/` (19 MiB), built by `scripts.tta_cal.replay`,
binds native, constant-CE, inferred-CE, and combined
observation scores to the existing signed Forward-v3.1
physical candidate tapes (19,703 H1, 24,787 per NP500
lane and 351,632 W1 rows). These scores support the
reuse of label-free observation interventions on the
unchanged scorer. `read/` (112 KiB) and `h1-read/`
(28 KiB), built by `scripts.tta_cal.read`, retain
per-query reciprocal ranks and the matched evaluation
receipts. The full read includes the W1 disjoint and
copy-guarded E180 scopes.
[Experiment](experiments/2026-11-26_codex-tta-cal_frozen-acquisition.md)

### LOTUS taxonomy batch prior

`data/tmp/codex_lotus_eb_20261126/index/` (25 MiB)
holds a ten-rank exact LOTUS index for 151,885 drawing
InChIKey14s, extended to 479,944 keys with annotations
from the existing collection-prior LOTUS/COCONUT
table. It preserves exact and pooled annotations in
separate fields. Build with `python -m scripts.lotus_eb.run index`.

The `read/` directory (124 KiB) binds the frozen Forward-v3.1
panels, public rehearsal prediction census and
matched synthetic cohort experiment. It includes
query-level reciprocal ranks and a separate labeled
slot-bound diagnostic. Build with
`python -m scripts.lotus_eb.run read` and
`python -m scripts.lotus_eb.opportunity`.
[Experiment](experiments/2026-11-26_codex-lotus-eb_batch-taxonomy.md)

### Four-engine physics fusion and C3 routing

`data/tmp/codex_4eng_regime_20261126/fusion.json`
binds the frozen engine scores, lane-specific physical
features, whole-family fits and exact metric-key
outcomes. `fusion-scores.parquet` and
`fusion-query-rr.parquet` (9.5 MiB together with the
receipt) carry the held score and rank comparisons on
218,896 W1 disjoint native rows, 19,703 H1 rows and
24,787 drawings per NP500 lane. The W1 residual read
also uses all 853,685 disjoint parent rows. Build with
`python -m scripts.four_engine_regime.read`.
[Fusion experiment](experiments/2026-11-26_codex-4eng-regime_physics-fusion.md)

`route/` (360 KiB) contains the held absence probabilities,
fixed-budget selection masks and archived action
replay for 2,750 W1 requests. The receipt reports
copy-guarded and donor-disjoint views and bounds
unavailable writer actions. Build with
`python -m scripts.four_engine_regime.route`. The
fold-offset replay is `python -m scripts.four_engine_regime.route_diagnose`.
[Routing experiment](experiments/2026-11-26_codex-4eng-regime_c3-absence-routing.md)

### E2E v7 C3 portfolio

`data/tmp/codex_v7_c3_portfolio_20261127/db/` (44 MiB)
binds the three-head family-held DB scores to the complete
1,371,319 W1 parent rows, H1 K128, and NP500 right and
swap candidate tapes. Its W1 query file retains all
2,750 requests. Build with
`python -m scripts.v7_c3_portfolio.db`.

`route/` (1.1 MiB) binds Stage 3 V2 and E2E v7
ABSENT ranks, exact-tier overlapping Omni K16 actions
and frozen suffix calibration at 20%, 30% and 50%.
Build with `python -m scripts.v7_c3_portfolio.route`.
The root `joint.json` and `joint-query-rr.parquet`
(84 KiB) hold independent full-shelf replay, per-query
reciprocal ranks and guard outcomes. Build with
`python -m scripts.v7_c3_portfolio.portfolio`.
[Joint experiment](experiments/2026-11-27_codex-v7-c3-portfolio_joint-replay.md)

### NeuralMS-Direct v1

`data/tmp/neural_ms_20261127/` retains the original and aligned 20-step
profile receipts (about 20 kB each) and the final `fit/ema.pt` and
`fit/fit.json` (20.25 MB together). The trainer
(`python -m scripts.neuralms.train`) reuses the signed V4 owner-to-scan,
rival and wrong-spectrum roles, packed graph columns, and raw peak and
CE arrays. Six passes cover 240,400 owners and 1,043,234 distinct primary
scan rows. The eval reader consumes the final EMA and its physical fit
receipt. There is no derived graph or fragment store.
[Experiment record](experiments/2026-11-27_neural-ms_direct-v1.md)

`evaluation/` (14.72 MB) holds one native drawing score parquet and one
query RR parquet per registered panel, plus `report.json`. Builder
`python -m scripts.neuralms.evaluate`. The 464,268 drawing rows bind
1,750,180 candidate–scan occurrences to five fixed slates. The receipt
binds the EMA, raw peak/CE sources, graph ordinals, Forward-v4.0 and
E2E v10.2 comparators, expected-tie scorecards, and the raw-SMILES
benchmark.

### SpecRefine measured GRPO

`data/tmp/specrefine_rl_20261127/` holds the online writer run and paired raw-draw study. `profile/run.json` and `grpo/run.json` bind the original V5 checkpoint and measured guard, the frozen exposure scope and the online update recipe. `grpo/best.pt` has the original writer ABI with the final GRPO decoder and frozen FormulaHead. The expected checkpoint size is 234 MiB. [Trainer](../scripts/specrefine/train_grpo.py) · [Experiment](experiments/2026-11-27_specrefine-rl_grpo-v1.md)

`eval/{w1,np500,z_np}/{sft,grpo}/` holds the matched query and route tapes, exact draw prefixes, and W1 candidate score replay. W1 covers 892 queries with up to 66 shared raw draws per arm. NP500 and z_np cover 500 and 204 queries with up to 100 draws per arm. The six raw tapes take about 43 MiB at 162 byte-coded tokens per draw. `eval/paired_prefix.json` consumes the per-query tapes and reports the recall, distinct-key, displacement and portfolio gates. [Blind reader](../scripts/specrefine/eval_blind.py)

`reedit/` stores the 528 blind top-draft selections, their registered drawn-graph row IDs, and 32 token draws per draft (2.7 MiB). The per-query ledger and summary compare them with W1 one-shot continuation. [Re-edit driver](../scripts/specrefine/reedit.py)

`data/tmp/specrefine_rl_20261127/v2/` holds the exact-hit reward revision. `grpo/run.json` binds the guarded inputs and objective, and `grpo/best.pt` contains the 234 MiB checkpoint after the measured sampled-KL gate. `eval` stores three treatment tapes and references the existing frozen SFT menus. `recall.json` is the paired exact-key read against the original SFT tapes, and `recall_parity.json` reproduces the original v1 recall counts as a check of the targeted-key reader. [V2 experiment](experiments/2026-11-27_specrefine-rl_grpo-v2.md) · [Recall reader](../scripts/specrefine/read_recall.py)

### Stage2-v6 paired consensus refits

`data/tmp/stage2_v6_20261127/` (28 MiB) holds three sets of NP500 gate and
query RR ledgers. `{control,a,b}/rr-*.parquet` is keyed by qid and family,
with expected reciprocal rank and cohort labels. Saved ledgers cover W1
disjoint K128 (1,713), NP500 right and perm (500 each) and H1 K128 (154).
Control and A also have the W1 disjoint shelf ledger. The corresponding
K128 W1 and K64 NP500 score tapes are keyed by qid and ik14.
`python -m scripts.stage2_v6.refit {control,a,b}` reuses the existing scored
candidates, CountFP sidecars and registered v4 Writer prior. `refit compare
--allow-partial` reads the saved ledgers for the paired JSON reports after
the gate stop. `rho_pairs.json` uses the shared per-query Spearman cohort.
`diagnostics/` holds the standalone and hybrid receipts with their keyed
score and query tapes, produced by `python -m scripts.stage2_v6.diagnostics`.
[Experiment](experiments/2026-11-27_stage2-v6_consensus-tcv8b.md)

### SpecWorld whole-graph generator

`data/tmp/specworld_gen_v2_20261127/` holds the signed oracle-latent gate.
`profile/profile.json` and `fit/{train.json,autoencoder.pt}` record the profile and
selected 8.2 MiB checkpoint on 236,660 fit owners and 967 selection keys.
`decode/` holds about 49 MiB of compact real-slot logits and the GPU timing
receipt, bound to the checkpoint. `gate/{gate.json,held.parquet}` holds 3,740
signed held owners including 2,773 locked keys, with stratified reconstruction,
coverage and latency. The builder is `scripts.specworld.train_graph_autoencoder`.
The flow baseline verifies `gate.json` before caching the frozen encoder outputs.
[Gate 1 experiment](experiments/2026-11-27_specworld_gen-v2-gate1.md)

`latents/` in the same root holds roughly 363 MiB of packed FP16 latents, atom
elements and owner offsets, keyed by the signed 240,400-owner graph row order.
`scripts.specworld.flow_latent_cache` binds the exact passed gate and frozen
autoencoder SHA-256. The flow teacher, student and development reader mmap
these arrays. `flow-role-audit.json` binds the measured K32 donor filter and
the internal held-copy exclusion. [Flow experiment](experiments/2026-11-27_specworld_gen-v2-flow.md)

`teacher/` and `student/` contain the 27.3 MiB selected field-plus-trunk
checkpoints and their fit receipts. `scripts.specworld.train_latent_flow` uses
the frozen latent cache and `scripts.specworld.flow_data` to verify measured
query/donor roles. `dev-decode-bound/` contains the signed compact five-arm
logit tape (693 MB), and `dev-read/` contains the query/draw ledgers, development
receipt and topology diagnostic (under 180 KiB). The rows cover 768 locked
owners and 49,920 attempts, matched across conditions. The builders are
`scripts.specworld.evaluate_latent_flow` and the retained
`diagnose_flow_topology.py` in this scratch root.

`flow-role-audit.json` (30 KiB) binds the 236,586 gradient owner IDs, 3,740 held
metric keys, 24,303 held copy roots, V4 measured donor roles, and archived K32
inputs for `scripts.specworld.flow_data`. It records nomination coverage and
B32 collation timing on the gradient, selection and locked roles. Flow training
and development consume those roles directly from the signed arrays and the
existing archive. Job 28232 generated the audit without a new index or peak
store. [Flow experiment](experiments/2026-11-27_specworld_gen-v2-flow.md)

`data/cache/specworld_v4_bond_order_v1/` is the packed graph bond-order sidecar
for `scripts.specworld.discrete_data` and gen-v3. It stores sorted distinct
packed drawing rows from the copy-clean V4 fit and internal held roles, plus a
native-edge CSR offset, one uint8 integral order per bond, and a representable
drawing mask. The manifest binds the V4 corpus, copy closure, gradient and held
roles, signed graph arrays, builder, and output SHA-256. The builder uses packed
atoms and bonds and Kekulizes each aromatic drawing once. It reads no SMILES
table and stores no duplicate endpoints. The expected payload is about 10 MiB.
[Discrete generator experiment](experiments/2026-11-27_specworld_gen-v3.md)

`data/tmp/specworld_gen_v3_20261127/posterior-fit/` holds the signed, frozen
8,192-bit substructure posterior for `scripts.specworld.train_discrete`.
`scripts.specworld.discrete_posterior fit` builds `ema.pt` and
`posterior-receipt.json` from the existing resident measured peaks, packed
fingerprints and V4 copy closure. The receipt binds 232,490 gradient owners,
3,072 calibration keys and 1,024 audit keys to their acquisitions and source
digests. `posterior-profile/profile.json` records the optimizer profile and
`posterior-fit/resources.jsonl` records the scoped fit metrics. The checkpoint
is under 30 MiB. The live generator uses the same trunk encoding for the
fingerprint posterior and observed analog peak-shift state.
[Guarded fit and profile](experiments/2026-11-27_specworld_gen-v3.md)

`data/tmp/specworld_gen_v3_oracle_20261128/` holds the locked Gen-v3 copy assay.
`tape/` (682 MiB) contains score arrays and a role receipt for 768 owners with
five donor mask doses, including a direct truth certificate. The GPU builder
is `scripts/specworld/diagnose_discrete_bridge.py decode` run against the
checkpoint's historical source tree. Its `evaluate` mode writes `read/`
(128 KiB), the bound raw and projected outcomes. These are oracle diagnostics.
`real-donor-distance/` (124 KiB) holds certified lower and feasible upper
distance bounds for the 1,363 real signed donor pairs, built by
`scripts.specworld.evaluate_discrete_donor_distance`. The corresponding
`data/tmp/specworld_gen_v3_20261127/locked-c3-control/` (68 KiB) binds the
native AR and Gen-v3 draw archives and the legacy C3 exposure audit. Its
reader is `scripts.specworld.compare_locked_c3`. The experiment record
consumes all three reports. [Bridge diagnostics](experiments/2026-11-28_specworld_gen-v3-bridge-diagnostics.md)

`data/tmp/specworld_gen_v4_c3_seeded_20261128/` holds the near-seed bridge
experiment. `plan.json` binds the existing integral labels and two fit-only
seed archives. `measured-near-roles/` (4.7 MB) holds 35,429 signed measured
analog nominations on 21,589 gradient owners and integral graph alignments
built by `scripts.specworld.seed_analog_roles`. `ar-fit-issues/` (3.7 MB) holds
97,616 fit-only AR-proxy issues on the signed 4,096-owner probe. `ar-near/`
(2.7 MB) holds the 3,596 certified near graph pairs on 1,047 of those owners.
`scripts.specworld.seed_engine_roles` builds both AR archives. Their manifests
bind the V4 role and copy-closure digests, source receipts, and output bytes.
`scripts.specworld.seeded_bridge_data` reads the two near archives as mmap
arrays and uses the native drawing for seed-only peak mismatch features. The
AR issues are in-sample supervision from the signed AR engine proxy.
`profile/` and `loader-profile.json` hold the optimizer and paired I/O profiles.
`fit-15200/` and `fit-30400/` hold the first phase and plateau receipts, 7.5 MiB
EMA checkpoints and exact continuation states (about 44 MiB per phase).
`scripts.specworld.train_seeded_bridge` builds both phases. The evaluator
publishes `locked-scores/` (83 MiB compact score arrays and roles) and
`locked-read/` (224 KiB owner rows and receipt) for 7,808 frozen scores over
768 owners. `copy-diagnostic.py` and `copy-errors.json` replay the observed and
masked bond-label errors from those scores. These artifacts address internal
locked evaluation.
`static-time-scores-replay/` (about 4.5 MiB) binds the archived trajectory to
two static hard-label tapes on the same 768 owners at doses 0–8.
`static-time-read/` (about 140 KiB) retains all 13,824 raw chemistry reads and
the paired report. The producer is `scripts.specworld.diagnose_seed_timestep`
with the historical checkpoint-compatible source described in the record.
[Bridge experiment](experiments/2026-11-28_specworld_gen-v4-c3-seeded.md)

`data/tmp/specworld_gen_v4_fixed_point_20261128/` holds the signed one-pass
copy probe. `head-fit/` (35 KiB) binds the 6,411 learned head weights to the
frozen Gen-v4 backbone, 8,192 sampled fit owners and 967-owner threshold
calibration. `locked-labels/` (582 KiB) carries 6,912 one-pass categorical
predictions for the nine locked doses. `locked-read/` (123 KiB) holds paired
raw chemistry and edit outcomes. `scripts.specworld.train_fixed_point_bridge`
builds these artifacts. The transient BF16 feature cache is released at exit.
[Fixed-point experiment](experiments/2026-11-28_specworld_gen-v4-fixed-point.md)

`data/tmp/specworld_w1_c3_seed_distance_20261128/certified/` (about 195 KiB)
contains graph-edit bounds on 5,386 archived candidate slots covering the
220 historical W1 C3 shortlist misses. The pair and owner tables separate
admitted engine, bypassed engine, V4 spectral analog and standalone Writer V5
roles. `scripts.specworld.measure_w1_seed_distance` and its W1 source reader
build the bound report from existing drawn graph records. This is a historical
diagnostic tape.
[W1 distance experiment](experiments/2026-11-28_specworld_w1-c3-seed-distance.md)

`data/tmp/specworld_gen_v5_combined_repair_20261128/` holds the combined
bridge fit and its post-fit diagnostics. `corruption-profile.json` (118 KiB)
records the visible error mix over 30,174 accepted signed seed pairs.
`scripts.specworld.combined_repair_data` derives it from the Gen-v4 role
archives. `scripts.specworld.train_combined_repair` reads the existing
236,586-owner fit data in place and writes `profile/` and the plateau-selected
`fit-15200/` checkpoint, resume state and calibration (about 45 MiB).
`scripts.specworld.evaluate_combined_repair` decodes and scores the locked
768 identity and 377 observed-switch cases. The qualified
`locked-labels-signed/` (196 KiB) and `locked-read-signed/` (108 KiB) bind the
raw labels, exact keys, edit counts and timing to that checkpoint.
`scripts.specworld.evaluate_w1_near_repair` compares the archived and new
checkpoints on 55 historical W1 cases. `w1-parent/` and `w1-combined/` hold
880 categorical score draws and their roles per arm (13.1 MiB each).
`w1-read/` preserves the exact-key and chemistry comparison. The W1 inputs
serve a retrospective oracle assay after fitting and calibration.
[Combined repair experiment](experiments/2026-11-28_specworld_gen-v5-combined-repair.md)

`data/tmp/writer_v5_v4_20261128/roles-fit/` contains the signed Writer
role and prior overlay. The receipt binds 236,189 measured fit owners,
3,736 selection owners and 2,563,670 admitted prior rows. It reuses the
lossless Writer pack's peak, spelling and formula arrays by address.
`scripts.aligned.writer_v5_v4_roles` builds the physical role overlay.
`scripts.aligned.writer_v5_v4_prior` certifies the wider prior and the exact
synthetic natural-product complement against the full blocked identity set.
The original narrow, wide, and heavy overlays remain the ancestry of that
certificate. Clean measured analogs are produced by
`scripts.aligned.writer_v5_v4_analogs` and bound to the final overlay.
[Experiment](experiments/2026-11-28_writer-analog_writer-v5-v4.md)

`data/tmp/writer_v5_v4_20261128/synth/` (1.2 GiB) contains 1,915,857
simulated acquisitions for 638,619 admitted structures. Its complete build
receipt binds the role pack, physical condition draws, fragment cache and
signed Forward-v4.0 teacher. `synth-profile/` (31 MiB) retains the measured
simulation profile and is rejected by the fit loader. The simulator and
synthetic analog index use `scripts.specworld.build_clean_writer_synth`.
`synth-analog/` (98 MiB) indexes 526,969 synthetic same-formula matches
and 451,594 measured context matches. Its receipt binds the full store
and clean measured bank. The native Writer consumes the published ion
and analog arrays without regenerating them during fitting.

`data/tmp/writer_v5_v4_20261128/fit/` holds the 233.5 MiB selected
Writer EMA, 709 MiB resume state and signed plateau receipt.
`scripts.specworld.train_clean_writer` profiles, fits and publishes these
from the measured, simulated and analog inputs. `profile/` retains the
128-update native timing study with its receipt.

`data/tmp/writer_v5_v4_20261128/outer-decode/` holds 199 MiB of signed
prompts, donor roles and native draw tapes for 1,211,904 label-free
attempts on 2,367 outer queries. `scripts.specworld.evaluate_clean_writer`
produces this tape and resolves its ranked exact-key prefixes before the
late-label comparison.

`data/tmp/writer_v5_v4_20261128/outer-issue/` (3.9 MiB) contains the
verified label-free K48 offers, query roles, native draw-prefix controls
and signed issuance receipt consumed by ranker-union.
`outer-read/` (48 KiB) holds the three paired exact-hit tables and the
late-label recall receipt produced by the same evaluator. The read joins
only the archived masked W1, H1 and NP500 roles.

`data/tmp/specworld_generator_20261127/` holds the signed V4 generator assay.
`profile/profile.json` is the warm 5090 update profile (about 30 KiB).
`fit/{generator.pt,train.json}` holds the first phase's 19 MiB selected EMA and
training receipt. A continuation binds that pair and records its own selected
checkpoint and trajectory in `continue/` and `continue-2-retry/` (about 20 MiB
each). These weights bind the decoder to the
trained shared spectrum trunk. The builder is `scripts.specworld.train_generator`.
It reads the measured V4 graph and spectrum arrays in place.

`read/` (1.4 MiB) holds 276,048 raw draws keyed by split, qid and draw,
4,608 signed training/calibration prompts, and the corresponding receipt
and blind and novelty reports. `scripts.specworld.evaluate_generator` binds
the exact checkpoint and ledger SHA-256. Judge-side consumers use issued
rows keyed by split, qid, ik14 and key. The scaffold read extends the existing
`murcko_stereo_free_v1` cache for missing packed training spellings.

`development_diagnosis.json` and `diagnose_development.py` total about 20 KiB.
They bind the selected checkpoint and a fixed 768-owner development projection,
with validity-stage counts for packed targets, posterior means and prior draws.

`prepared/{prepare.json,menus.parquet}` is the 1.7 MiB signed bounded editor
comparison with up to four analogs and 128 actions per query. It carries 1,024
fit prompts plus W1 absent-disjoint, NP500 and z_np (1,143 held prompts).
`scripts.specworld.editor_data prepare` produced it and
`scripts.specworld.evaluate_generator novelty` verifies its held prompts against
the generator's frozen population.
[Experiment](experiments/2026-11-27_specworld_gen-v1.md)

### SpecWorld judge component assay

`data/tmp/specworld_judge_20261127/` holds the signed V4 isolated ComplexJudge
profile and fit receipts, the held proposal projections, and held score outputs.
`scripts.specworld.train_judge component-fit` uses the registered V4 physics
checkpoint, closed V4 catalogue roles and matching wrong acquisitions.
`scripts.specworld.judge_panels` projects W1 and NP500 archived generated slates
alongside the signed native rows. `projection-v3/` holds four query and slot ledgers
(roughly 3.6 MiB), keyed by panel, qid and candidate slot. The 428 MiB
`np500-gen-packed/` holds the exact drawings in the 7,139-role frozen NP500
generated slate, copied by existing molecule-cache row, with `source_rows.npy`
and `packed.json` binding the shared cache generation. It replaces the transient
PA/PP pack dependency. The held reader verifies
its ranks and graph addresses. No generated structures from these panels enter fit.
[Experiment](experiments/2026-11-27_specworld_judge-v1.md)

### SpecWorld HybridFragPhysics component test

`data/tmp/specworld_physics_20261127/` holds the 27 kB GPU profile
and 871 kB fit checkpoint and receipt. Build with
`python -m scripts.specworld.train_physics` at `59766e94`. The isolated adapter fit
uses 48,000 measured owner visits from the signed V4 role set.
`scripts.specworld.physics_data` reads existing packed graph, exact
formula, 0–2-cut fragment and raw acquisition arrays. It creates no
derived persistent graph or fragment store.
[Experiment record](experiments/2026-11-27_specworld_physics-v1.md)

`eval/` (16.71 MB) contains one drawing score table and one query rank
table per registered panel, plus `report.json`. The 464,268 candidate
rows replay 1,750,180 physical candidate–scan pairs. The report binds
the final EMA, signed packed/source inputs, archived Forward-v4.0
scores, exact-only and hybrid reads, and the .095 swap gate.

### SpecWorld Core v1

`data/tmp/specworld_core_20261127/` holds about 26 MiB of Stage 1 fit and evaluation artifacts. `fit/{ema.pt,train.json}` binds the signed V4 roles, one pass over 240,400 owners, trunk config and sampled-list objective. `profile*/profile.json` and `usage.jsonl` retain compute and peak measurements. `eval/queries.parquet` records placement and incumbent retention for 3,390 frozen W1, NP500 and H1 queries over 8,261,601 catalogue drawings. Three `eval/*-k64.parquet` tapes carry the archived NP500 nomination reads and the fixed-right-slate permutation replay. Builders are `scripts.specworld.train_stage1` and `scripts.specworld.evaluate_stage1`. No permanent catalogue slot cache was built. [Experiment](experiments/2026-11-27_specworld_core-v1.md)

### SpecWorld Judge v2 signed joint plan

`data/tmp/specworld_judge_v2_20261127/plan/` is written by
`scripts/specworld/judge_rollouts.py`. It contains signed candidate-slot and
query-role Parquets for V4 fit and calibration, W1 disjoint, NP500 table and
perm, and H1 native. Its generated graph pack is indexed once by distinct
issued SMILES, using the shared molecule cache. The plan binds the physics
release, generator checkpoint and both rollout receipts, and is consumed
by `scripts/specworld/train_judge.py --confidence`. Profile and fit outputs
are separate siblings. Live sizes are pending the upstream release.

### SpecWorld Core v2 stopped evaluation

`data/tmp/specworld_core_v2_20261127/` (26 MiB) contains the signed-fit final EMA and update log, the guarded analog role and held coverage audits, launcher resource receipts, and file digests. `scripts.specworld.train_stage1 --arm v2` reads original signed V4 rows and guarded K32 writer nominations in place. `scripts.specworld.evaluate_stage1` opened five held acquisition views and cached their donor atom latents in device memory. The cancelled job wrote no score arrays. [Record](experiments/2026-11-27_specworld_core-v2.md)

### SpecWorld Core v2b learning gate

`data/tmp/specworld_core_v2b_20261127/` (36 KiB before resource and checksum receipts) retains `probe/train.json`, the signed V4 binding and logged score-spread, vector-norm and ranking diagnostics for 500 actual fit updates. `scripts.specworld.train_stage1 --arm v2b --probe` built the report. The failed gate produced no EMA or held score arrays. [Record](experiments/2026-11-27_specworld_core-v2b.md)

### SpecWorld Core v2c covariance-only learning gate

`data/tmp/specworld_core_v2c_20261127/` contains the signed 500-update `probe/train.json` (33 KiB), usage receipt and digests. The report records role binding, ranking CE, right and null score spread, and covariance diagnostics from `scripts.specworld.train_stage1 --arm v2c --probe`. The failed gate produced no EMA or held tape. [Record](experiments/2026-11-27_specworld_core-v2c.md)

### SpecWorld joint EMA whole-slice retrieval

`data/tmp/specworld_core_joint_read_20261127/` contains 1.4 MiB of held tapes plus usage and digests. `scripts.specworld.evaluate_stage1` loads the shared towers from the step-4,000 joint EMA and writes `eval/queries.parquet` with 3,390 signed query placements, paired no-analog placements and the frozen W1 pruning flags. The three NP500 K64 tapes retain archive and fixed-right replay scores. `eval/report.json` records the input bindings and aggregate metrics. No catalogue graph or slot cache was written. [Record](experiments/2026-11-27_specworld_core-joint-read.md)

### SpecWorld Generator v1

`data/tmp/specworld_generator_20261127/` holds the shared model retry and the one-shot generator experiment. The signed preparation writes a measured fit ledger and bounded action menus for V4 fit and the three blind panels. It uses existing molecular, metric-key and physical acquisition stores. The plan binds the preparation, provider and shared checkpoint. The supervised fitter writes an editor checkpoint, and the confidence exporter writes detached fit offers, exact-key labels, Morgan similarity and custody digests. The joint confidence reader consumes that export. Builders are `scripts.specworld.editor_data`, `train_editor` and `editor_rollouts`. [Experiment record](experiments/2026-11-27_specworld_generator-v1.md)

### SpecWorld Core centered learning gate

`data/tmp/specworld_core_centered_20261127/` retains the 500-update signed role and initialization audit report `probe/train.json` (about 36 KiB), the usage receipt and digests. `scripts.specworld.train_stage1 --arm centered --probe` built the report. There is no persistent reference cache, EMA or held score tape from this failed gate. [Record](experiments/2026-11-27_specworld_core-centered.md)

### SpecWorld HybridFragPhysics shared-trunk assay

`data/tmp/specworld_physics_v2_20261127/` holds two sampled GPU profiles
(30 KiB apiece), the full signed owner fit with a 25.3 MiB EMA and
`fit.json`, and five-panel score and query tables with `report.json`
(16.6 MiB). Build and replay with
`python -m scripts.specworld.train_physics` at `756299ad`. The fit visits 240,400
measured owners. The replay covers 464,268 drawings and 1,750,180
physical candidate–scan pairs. It uses the existing signed packed
graph, raw acquisition and peak-feature arrays. The experiment writes
no new molecular or spectral cache.
[Experiment record](experiments/2026-11-27_specworld_physics-v2.md)

### SpecWorld HybridFragPhysics cut-cascade assay

`data/tmp/specworld_physics_v3_20261127/` holds the 32 KiB
`profile-shared` report, 28 MiB signed fit, and 17 MiB score and query
tables for the five held panels. Build and replay with
`python -m scripts.specworld.train_physics`. The fit uses 240,400 signed
owner acquisitions and the replay covers 464,268 drawings and
1,750,180 physical candidate–scan pairs. The 0–3-cut geometry is derived
in bounded memory from existing packed fragment, cut-bond, formula and
bond-chemistry arrays. No persistent fragment cache is added.
[Experiment record](experiments/2026-11-27_specworld_physics-v3.md)

### SpecWorld substructure posterior v1

`data/tmp/specworld_substructure_20261127/` holds the signed three-pass fit `fit/ema.pt` and `fit/fit.json` (24 MiB), the 48-update profile, held outputs (2.0 MiB), job usage and digests. The EMA from `scripts.specworld.train_substructure` includes the spectrum trunk, formula-prior and posterior weights, and fit-only logit calibration coefficients. `scripts.specworld.evaluate_substructure` writes `eval/queries.parquet` for 3,390 signed true-formula queries, three fixed NP500 K64 tapes, and `eval/report.json`. Catalogue fingerprints stay in `isomers/fp.npy`. Fit and guarded analog targets are mapped by signed physical owner into the existing Morgan CSR cache. No persistent repacked fingerprint matrix is written. [Record](experiments/2026-11-27_specworld_substructure-v1.md)

### SpecWorld Judge v2 catalogue-only assay

The catalogue-only assay under `data/tmp/specworld_judge_v2_20261127/`
uses `physics-v3-profile/report.json` and `physics-v3-fit/{judge.pt,report.json}`
from `scripts.specworld.train_judge component-fit --confidence`. The
`native-held-preflight/` and `physics-v3-native-held/` outputs of
`scripts.specworld.judge_panels --native-v2` bind 331,532 signed drawings
across five native lanes to the matching Physics v3 and Forward-v4 scores.
The held output stores the query rosters, candidate roles, score tables
and separate exact-head and blended SwapGuard reads.
[Experiment](experiments/2026-11-27_specworld_judge-v2-physics-v3.md)

The locked Physics v4 follow-up writes a 6.9 MiB `judge.pt` and fit
receipt to `physics-v4-null-fit/` in the same directory. The fit uses
3,000 DB-only updates with Stage A null supervision and atom-local
IsoDiff. `physics-v4-null-native-held/` uses the same five-lane
drawing and output schema with the signed Physics v4 comparator
and retains 24 MiB of held tapes and receipts.
[Experiment](experiments/2026-11-27_specworld_judge-v2-physics-v4-null.md)

### SpecWorld training throughput

`data/tmp/specworld_fast_20261127/` retains the six trainer baseline profile
reports and bounded CUDA/CPU operator summaries from
`python -m scripts.specworld.profile_step` (under 1 MiB). The profiles read
each trainer's existing signed fit and write no checkpoint or new feature
store. [Experiment](experiments/2026-11-27_specworld_fast-v1.md)

`data/cache/specworld_v4_joint_geometry_k16_v1/` holds derived WL hashes,
cascade parents, complements and formula representatives for the signed
joint K16 candidate cohort. The builder is
`python -m scripts.specworld.build_joint_geometry --out data/cache/specworld_v4_joint_geometry_k16_v1`.
The receipt binds the selected native row IDs and source column identities.
`train_joint --resident-geometry` uses the sidecar to assemble original
molecule batch tensors on the GPU. Raw atom, cut and formula arrays stream
directly from the existing signed native pack. Build 28421 produced 2.77 GB
for 408,470 rows. [Experiment](experiments/2026-11-27_specworld_fast-v2.md)

### SpecWorld substructure posterior v2

`data/tmp/specworld_substructure_v2_20261127/` holds the 743 MiB resident pack from `scripts.specworld.pack_substructure_v2` (1,601,698 signed capped scans, 240,400 existing packed Morgan targets, per-pass guarded donor/scan ordinal tapes and matched null controls), the B192 resident fit EMA and report (24 MiB), and held outputs. The three-stage `scripts.specworld.evaluate_substructure_v2` reads 49 MiB of prepared frozen spectra, donor fingerprints and two fixed-slate fingerprints, writes 172 MiB of encoded scoring weights (five arms over 4,390 query views), and CPU-scores 2.3 MiB of fixed and whole-slice rank tapes. The whole catalogue uses the existing packed isomer store. Usage receipts and SHA-256 digests bind the run artifacts. [Record](experiments/2026-11-27_specworld_substructure-v2.md)

### SpecWorld v2 empirical null standardization

`data/tmp/specworld_substructure_v3_20261127/null/` stores the frozen v2 checkpoint's fit-only residual mean, 2,048-square covariance and rank-64 factor in `null.pt` (about 17 MiB), plus the exact fit/audit moments, fixed NP500 tapes and 3,390-query whole-slice result. `scripts.specworld.null_standardize` reads the signed resident and held v2 tapes. It never persists per-drawing features or denominator matrices. [Record](experiments/2026-11-27_specworld_substructure-v3-null.md)

### SpecWorld expanded substructure posterior

`data/tmp/specworld_substructure_v3_20261127/families/` contains 177 MiB of cached Morgan r3/atom-pair presence targets keyed by signed V4 owner, the 54 MiB 8,192-bit EMA, signed held acquisition and donor packs (111 MiB), encoded query weights (138 MiB), K64 and whole-slice placements. `scripts.specworld.substructure_families` projects the existing corpus CSR into the resident target order. `scripts.specworld.evaluate_substructure_families` consumes the pinned `casmi-inverse-catalogue-v1` feature shards by physical DB ordinal and keeps the r2-only score as a paired control. No new catalogue fingerprint bank is created. [Record](experiments/2026-11-27_specworld_substructure-v3-families.md)

### SpecWorld substructure v4 source and spectrum-only assays

`data/tmp/specworld_substructure_v4_20261127/source/` contains 28 MiB of signed V4-embargoed source-calibration acquisitions and cached candidate fingerprints, 12 MiB of frozen 8,192-bit calibration logits, and the paired 3,390-query whole-formula score record. `scripts.specworld.substructure_source` binds the IsoRAG calibration, physical catalogue anchor and reference tapes. The three source features use COCONUT/LOTUS isomer flags and `data/db/curated_flags.parquet`. The readout includes no PubChem SID counts. [Source record](experiments/2026-11-27_specworld_substructure-v4-source.md)

`data/tmp/specworld_substructure_v4_20261127/swap/` contains three NP500 K64 tapes for the frozen v3 checkpoint and their empirically centered, projected and exact z-score results (3.2 MiB), plus the paired K32 whole-slice query placements and job receipts. `scripts.specworld.substructure_swap` reads the existing signed V4 resident contrast views and v3 cached held weights. Covariances and per-drawing denominators are transient. [Spectrum-only record](experiments/2026-11-27_specworld_substructure-v4-swap.md)

### SpecWorld HybridFragPhysics affine-head assay

`data/tmp/specworld_physics_v4_20261127/` contains the v4 GPU fit
profile, signed fragment-packing audit, multi-epoch fit (`last.pt`,
`ema.pt`, `fit.json`, 150 MiB total), and five-panel held replay (17 MiB).
Build and replay with `python -m scripts.specworld.train_physics`. The fit
visits 238,354 signed owners four times and reserves 2,046 formula-disjoint
owners for checkpoint selection. The replay covers 464,268 drawings and
1,750,180 physical candidate–scan pairs. `profile-wave/` records a numerical
parity check and recoverable prototype patch for an alternative replay
schedule. It did not supply the final scores. No new persistent graph or
spectrum cache was built.
[Experiment record](experiments/2026-11-27_specworld_physics-v4.md)

### SpecWorld substructure v5 listwise and direct assays

`data/tmp/specworld_substructure_v5_20261127/` holds 215 MiB of signed fit roles and exact sparse fingerprint indices from `scripts.specworld.pack_substructure_v5`, a 54 MiB EMA from `scripts.specworld.train_substructure_v5`, 138 MiB of held query weights and 12 MiB of frozen reserve weights. The 28 MiB independent calibration tape adds guarded analog Tanimoto values to the previous source-calibration rows. Direct and combined held reads take about 3 MiB, including signed NP500 K64 pairings and all 3,390 whole-slice query placements. `scripts.specworld.evaluate_substructure_v5` consumes these alongside the existing packed and sparse catalogue fingerprints. [Listwise record](experiments/2026-11-27_specworld_substructure-v5-listwise.md)

### SpecWorld substructure v6 frozen projection diagnostic

`data/tmp/specworld_substructure_v6_20261127/projection/` holds the 512 KiB fit-only shared basis, 2.2 MiB of signed NP500 K64 score tapes and five-arm placements for 3,390 whole-slice queries (100 KiB). `scripts.specworld.substructure_projection` reads the existing resident V4 contrast controls and the frozen V5 EMA and held weights. It streams the existing packed/CSR catalogue and persists no projected candidate features. [Projection record](experiments/2026-11-27_specworld_substructure-v6-projection.md)

`data/tmp/specworld_substructure_v6_20261127/` also contains the 54 MiB native v6 EMA, 138 MiB of held coefficient vectors, 12 MiB of independent V4 reserve coefficient vectors, and the fixed and whole-slice score tapes. The fit reads v5's sealed CSR roles and resident spectra through `scripts.specworld.train_substructure_v5 --recipe v6`. The calibration reuses the v5 reserve candidates and acquisitions, whose bytes match v4's. The source-only evaluator skips the optional direct channel. [Native record](experiments/2026-11-27_specworld_substructure-v6.md)

### SpecWorld HybridFragPhysics packed positive-only assay

`data/tmp/specworld_physics_v5_20261127/` holds the 6 kB signed
profile, 31.1 MB three-pass EMA fit and receipts, 9.2 MB native held score
release, and 17.4 MB paired held report. Build the fit with
`python -m scripts.specworld.train_physics_v5` and replay or reduce it with
`python -m scripts.specworld.evaluate_physics_v5`. Training reuses the
1,601,698-acquisition V4-embargoed packed tape and native peak sidecar.
Replay uses the five registered lanes of 464,268 candidate drawings and
1,750,180 physical candidate–acquisition pairs. The assay writes no new
persistent graph or spectrum store.
[Experiment record](experiments/2026-11-27_specworld_physics-v5.md)

### SpecWorld substructure v7 normalized K32 retrieval

`data/tmp/specworld_substructure_v7_20261127/roles/` contains 413 MiB of signed K32 rival, six acquisition and swap tapes, and exact cached fingerprint indices. Its CSR uses 315 MiB for 648,363 nonempty drawings and 162,367,054 on-bit indices. `scripts.specworld.pack_substructure_v5 --bag-size 32 --passes 6` adds two guarded view plans without duplicating the resident peak store. V7 obtains the fixed per-candidate inverse norm from the signed offsets in fit and from packed/CSR presence in held scoring. The 8,261,601-drawing scorer uses no additional persistent fingerprint store. [Role record](experiments/2026-11-27_specworld_substructure-v7-roles.md)

The same run directory holds the fit EMA, its held and calibration slope arrays, the fixed-slate and whole-catalogue tape, and the frozen V6 L2 check in `frozen/`. `scripts.specworld.train_substructure_v5 --recipe v7` emits a checkpoint that binds the candidate normalization to all trained and held score paths. [V7 fit record](experiments/2026-11-27_specworld_substructure-v7.md) · [Frozen read](experiments/2026-11-27_specworld_substructure-v7-frozen.md)

### SpecWorld autoregressive generator roles and conditioning

`data/tmp/specworld_gen_ar_20261127/roles/` holds 135 MiB of target action tapes and role ordinals from `scripts.specworld.generator_ar_data pack`. Four connected traversals share offsets by signed V4 owner. The pack covers 236,582 gradient graphs and all 3,740 held graphs. It points into the existing resident scan bank and adds four rotated scan and K3 donor views, selected under key, measured-owner, adduct and full copy-component guards. The decoder loader gathers ragged tokens on-device and stages compact native atom/pair arrays for nominated donors from the existing packed graph store. No second graph or fingerprint cache is written.

`data/tmp/specworld_gen_ar_20261127/conditioner/` is the shared-trunk and 8,192-bit posterior checkpoint and its fit receipt from `scripts.specworld.generator_ar_data fit-conditioner` (about 54 MiB). It uses the original resident r2 and signed r3/atom-pair sidecars. This fit excludes the complete signed development owner, key and copy closure from gradients and donor inputs. The AR fitter, development read and serving adapter consume it. [Experiment](experiments/2026-11-27_specworld_gen-ar-v1.md)

The V5 timing control under `data/tmp/specworld_gen_ar_20261127/v5-decode/` contains 27 MiB of raw token, completion and formula arrays for 73,152 attempts across the frozen W1 disjoint, NP500 and z_np prompts. `scripts.specworld.profile_generator_ar_v5 --dev-run` signs the locked AR receipt, V5 checkpoint and panel sources. Its CPU `--gpu-run` stage verifies the raw tape digests and writes the 428 KiB `v5-timing/` exact-key ledger and per-budget stage costs. `scripts.specworld.evaluate_generator_ar read` binds that ledger to the blind AR tape before matching serving budgets. [Experiment](experiments/2026-11-27_specworld_gen-ar-v1.md)

`data/tmp/specworld_gen_ar_20261127/fit/` holds the 35.2 MiB selected decoder EMA, the plateau receipt and a 141 MiB optimizer/EMA resume checkpoint. `scripts.specworld.train_generator_ar` writes these files from the signed role and conditioner packs. `locked/`, `blind/`, `fp16-scoped/` and `report/` hold the bounded generation tapes and their timing/score receipts from `scripts.specworld.evaluate_generator_ar`. The [experiment record](experiments/2026-11-27_specworld_gen-ar-v1.md) binds the fit and the blind outputs.

`data/tmp/specworld_gen_ar_20261127/rollouts/` contains a 9.5 MiB Judge-compatible draw ledger (276,048 attempts), the 4,608 signed fit and source-calibration owners, a custody receipt and a count report. `scripts.specworld.rollouts_ar` builds it from the plateau checkpoint and blind tape. `scripts.specworld.judge_rollouts` consumed it in the signed acceptance check.

`data/tmp/specworld_gen_ar_20261127/time-budgets/` stores the signed 8- and 32-attempt AR timing tapes and its cost receipt, written by `scripts.specworld.evaluate_generator_ar budget`. `report-timed/blind-report.json` binds those tapes, the original 16/48 benchmark and both V5 timing products to the final paired comparison.

### Union-ranker family and acquisition-copy folds

`data/tmp/ranker_union_20261128/family-routes/` (16.6 MiB) holds `keys.parquet` with 240,400
V4 owners and `routes.parquet` with 1,601,698 physical scans. The
[manifest](../data/tmp/ranker_union_20261128/family-routes/manifest.json) binds the registered
Engine A key/copy roles, the archived corpus-representative Murcko cache, and both outputs.
`scripts.specworld.union_family_routes` assigns the combined connected components to four
acquisition-balanced folds without copying spectra or rederiving scaffolds. The ranker
input pack and upstream fold-score producers use these roles. Job 28549 used 1.131 CPU-s
and .534 GiB peak anon. The [experiment](experiments/2026-11-28_ranker-union_served-slate.md)
records the source exposure requirements on top of these routes.

`data/tmp/ranker_union_20261128/specreader-hard-negatives/` holds the shared
training-only SpecReader roster. `packed/fold-N/` contains a signed negative
Parquet partition and a full V4 owner/offset Parquet, with catalogue, clean
Writer V5 and graph edit bits 1, 2 and 4. The complete `packed/manifest.json`
binds four partitions (295 MiB) with 11,190,696 distinct negatives and all
240,400 routed owners. `stages/` exposes immutable source-only fold-0 views
(78 MiB). `v7-encoded/` (7.4 GiB) binds the single exact training formula
slopes from the four complemented V7 fits. The per-fold catalogue ranks
and part receipts are in `v7/` (231 MiB). `writer/` (33 MiB) keeps admitted
offers and owners. `writer-raw/`, `writer-fallback-raw/` and
`writer-complete-raw/` bind original tokens, the signed raw-acquisition
complement and the bridged token views. `edits-exact/` (18 MiB) contains
the 719,606 admitted edit rows on all four routes. The earlier
`edits/fold-0/` is the representative-drawing cost comparison.
Builders are `encode_union_v7_fold`, `nominate_specreader_v7`,
`specreader_writer_negatives`, `specreader_writer_fallback`,
`specreader_edit_negatives` and `pack_specreader_negatives` under
`scripts/specworld/`. [Roster build](experiments/2026-11-28_ranker-union_specreader-hard-negatives.md)

`data/tmp/ranker_union_20261128/h1-nomination/` (7.8 MiB) contains 154 signed H1 query roles
with first legacy Stage-1 formula, a reshaped spectral-input slice, re-encoded V7 bit slopes,
the 38,814 distinct-key offers up to K512, and paired family-bootstrap recall. It is built by
`scripts.specworld.substructure_nominate_h1` and `scripts.specworld.substructure_nominate`.
Only the 154 archived H1 development bags contribute. The original V7 checkpoint, corpus and
fingerprint indexes are read through the registered stores. See the
[recall receipt](../data/tmp/ranker_union_20261128/h1-nomination/score/h1-recall.json).

`data/tmp/ranker_union_20261128/selection-roles/` records the independent ranker plateau
subset. The [manifest](../data/tmp/ranker_union_20261128/selection-roles/manifest.json) binds
the 134 owner keys/families and 364 original physical scan witnesses to the V4 fold
route, copy veto and signed reserve. Run `scripts.specworld.union_selection_roles` to
derive it from cached scaffold identities. The final ranker pack uses these owners as
fold 4 outside the 240,400 fit owners and requires every producer to exclude their
families and copy groups from its training ancestry.

`data/tmp/ranker_union_20261128/v7-rival-family-index/` (21 MiB) and
`v7-fold-roles/` (718 MiB) bind the archived physical rival corpus to exact cached
Murcko families and the four signed complement policies. `scripts.specworld.substructure_fold_roles`
builds K17/K32 rivals, acquisition visits, copy-safe swap indices and complement-only
donor roles. Both list widths share the stored sparse fingerprint table.
[v7-fold-roles-check](../data/tmp/ranker_union_20261128/v7-fold-roles-check/manifest.json)
proves physical scan/owner identity and zero cross-fold exposures on those tapes.

`data/tmp/ranker_union_20261128/formula-picker-panels/` (268 KiB) binds 2,571
held bags across W1 disjoint, H1, NP500 and z_np to their raw acquisitions. The score
and late-truth receipts are separate. `scripts.specworld.formula_picker_panels`
projects signed views without copying raw peaks or applying truth-based mass overrides.
`formula-picker/` (9.6 MiB) contains four fitted complement coefficients and the frozen
stock-coefficient H1, W1 and NP500 transfer receipts. `scripts.specworld.formula_picker_fit`
reuses the deterministic signed formula features, and `c3_formula_predict` scores the
label-free raw acquisitions. See [the formula read](experiments/2026-11-28_ranker-union_formula-picker.md)
for panel scope and comparator limits.

`data/tmp/ranker_union_20261128/physics-v5/fold0/` contains the prepared fold-0
complement. Its [manifest](../data/tmp/ranker_union_20261128/physics-v5/fold0/manifest.json)
binds 179,459 owners and 1,201,273 physical scans to 621 steps and a 1.63 GB
compressed input epoch. `scripts.specworld.physics_v5_fold prepare` reuses the
PathIon graph and the Physics-v5 peak sidecar. The experiment-local mount rebind
preserves signed bytes for the original edge and adduct files. CPU 28596 used
47.73 scoped CPU-s and 1.033 GiB peak anon.

`data/tmp/ranker_union_20261128/h1-multiformula/` binds 753 blind formula lanes for
154 H1 queries to the archived V7 measured spectra and donor inputs. The prep reuses
the existing physical pack by reference. The encoder exports 24.7 MB of formula slopes
and the scorer writes 104,546 per-lane exact-key offers. The two merged output slates
fit at most 512 keys per query. `scripts.specworld.substructure_multiformula` builds
the lane plan and computes the paired recall and arithmetic parity reads.
[Manifest](../data/tmp/ranker_union_20261128/h1-multiformula/read/manifest.json).

`data/tmp/ranker_union_20261128/formula-recipients/` stores signed physical scan
ordinals for the 240,400 V4 query bags and 134 plateau bags, the native formula
window census and the copy/family-safe reciprocal swap roles. `formula_picker_oof`
projects, checks and issues the fold-specific formula prefixes while leaving the
raw spectrum store untouched. The [role manifest](../data/tmp/ranker_union_20261128/formula-recipients/manifest.json)
and [swap receipt](../data/tmp/ranker_union_20261128/formula-recipients/swap.json) bind the inputs.

`data/tmp/ranker_union_20261128/physics-v5/fold[1-3]/` adds the other three
physical complements at roughly 1.59–1.63 GB compressed each. Teacher `fitN`
directories use the prepared partition and bind the fresh checkpoint and complete
group/family ancestry. `v7-teachers/` holds the corresponding V7 precursor
and continuation receipts. Fixed source doses and the ranker plateau have separate
qualification.

`data/tmp/ranker_union_20261128/physics-v5/h1-native/` holds the exact native
Physics-v5 profile on the 154-query first-legacy-formula V7 K512 branch.
`scripts.specworld.score_union_physics_v5` writes a 1.17 MB slate and drawing
bridge, 6.91 MB of isotope counts for 576,125 pairs, and a .775 MB likelihood
tape over 38,814 candidate keys. It reads the frozen H1 acquisition and
peak stores and appends missing molecular records to shared k3 storage.
The late-truth and archived-overlap reads are bound separately in `score/`.
[Score receipt](../data/tmp/ranker_union_20261128/physics-v5/h1-native/score/manifest.json).

`data/tmp/ranker_union_20261128/h1-component-replay/` holds the 154-query
fixed component replay. `scripts.specworld.h1_component_replay` prepares
one transient 1.065 GB packed graph view for the release reader, using
the shared cached molecular records and the existing physical scan and
native count bytes. The candidate rows and emitted scalar score tapes
carry the original isomer-store ordinals. The archived legacy support
receipt and the held comparator outputs reference the exact 38,814
offers. [Experiment](experiments/2026-11-28_ranker-union_h1-component-replay.md).

`data/tmp/ranker_union_20261128/w1-archive-union/` contains the
signed 1,713-query donor-disjoint W1 archive order, original
guided-pool provenance and 739 exact catalogue exclusions.
`scripts.specworld.substructure_nominate_w1` builds the V7
physical-view projection for the 1,712 readable formula roles.
It protects the generated offers with the original pool flags
and reads proposal recall on the complete denominator.
[Preparation receipt](../data/tmp/ranker_union_20261128/w1-archive-union/inputs.json).

### SpecWorld uncapped lattice coverage audit

`data/tmp/specworld_physics_v6_ceiling_20261128/` holds three per-acquisition coverage tables and the paired summary report (0.80 MB). `scripts.specworld.lattice_ceiling` reads the signed W1 disjoint, NP500 K128 and H1 K128 truth, acquisition and packed fragment inputs. It computes sparse matches in memory and writes no precursor or graph cache. [Experiment record](experiments/2026-11-28_specworld_physics-v6-ceiling.md)

### SpecWorld normalized subformula lattice assay

`data/tmp/specworld_physics_v6_20261128/` holds the 15.086 GB compact fit
tape and 6.006 GB of compact held tapes built by
`python -m scripts.specworld.prepare_physics_v6`. The fit contains all
1,601,698 V4-embargoed acquisitions in 812 signed tiles. The five held
tapes contain 1,750,180 signed candidate–scan pairs. Each stores reused
graph and measured peak inputs plus sparse carrier, isotope and
autoregressive count-trie geometry. `parent-probe-tape/` (2.1 MB) contains
167 acquisitions over 63 independently guarded owners. Profile tapes and
`gpu-bounded-profile/result.json` bind the geometry and performance reads
cited by the experiment. `scripts.specworld.train_physics_v6` and
`scripts.specworld.lattice_replay` consume the compact tapes.
[Experiment record](experiments/2026-11-28_specworld_physics-v6-lattice.md)

`data/tmp/specworld_physics_v6_20261128/fit/` holds the 12-pass execution
receipt, per-window telemetry, exact schedule and 22.46 MB best probe EMA as
research artifacts. The endpoint guard requires two stale probe passes.
This run exited at one stale pass and supplied no held score release.

`data/tmp/specworld_physics_v6_20261128/continuation/` contains the
22.55 MB plateau-certified EMA and the optimizer-counter, probe and schedule receipts.
`continuation-scores/` contains 7.15 MB of signed per-drawing likelihoods.
`continuation-eval/` contains the 24.45 MB expected-rank, E2E fusion and
SwapGuard report and witnesses. The three stages reuse the existing signed
lattice fit, probe and held tapes.
[Continuation record](experiments/2026-11-28_specworld_physics-v6-continuation.md)

`data/tmp/specworld_physics_v6_20261128/h1-k512/` contains the compact
1.139 GB `prepared/` replay tape, candidate-cell map and drawing keys
for the original ranker-union H1 K512 slate (38,814 offers and 576,125
drawing–acquisition pairs). `scripts.specworld.lattice_h1_k512`
projects the signed native drawing bridge and cached H1 peak features,
scores the pass-11-equivalent EMA and late-joins the fixed-slate labels.
`score/` holds 0.59 MB of sealed per-offer likelihoods and the checkpoint
receipt. `report.json` contains the fixed-slate paired family intervals.
[H1 K512 replay record](experiments/2026-11-28_specworld_physics-v6-h1-k512.md)

`data/tmp/specworld_physics_v7_20261128/` contains the reachability and
same-formula assay. `positive-cut/` stores 0.602 GB of compressed
connected-fragment log priors keyed to the 812 signed v6 positive
tiles. `rank/` contains 2.436 GB of lattice geometry and cut priors for
88,629 signed V4 same-formula lists (353,423 candidate evaluations).
`probe/` binds the independent 167 acquisitions to 635 graph–scan
pairs (4.87 MB). `held-cut/` maps the five existing held tapes to their
signed raw cut witnesses (0.698 GB). `h1-k512-cut/` covers the frozen
38,814-offer H1 K512 slate (97.3 MB). The builders are
`scripts.specworld.prepare_lattice_reach` and
`scripts.specworld.replay_reach_h1`. The consumers reuse the base
exact lattice tiles through `scripts.specworld.lattice_reach_tape`.
`fit/` records the plateau-qualified 22.46 MB checkpoint and training
receipt. `held-scores/` and `held-eval/` hold 7.15 and 24.46 MB of sealed
score tables and witnesses. `h1-k512-score/` stores 0.59 MB of fixed-slate
scores. The paired and same-formula reports are small JSON artifacts
linked from the experiment record.
[Reachability fit record](experiments/2026-11-28_specworld_physics-v7-reachable-listwise.md)

`data/tmp/specworld_physics_v8_20261128/` holds the frozen-v5 lattice
residual assay. `native/` companions map the existing signed lattice
tiles to the exact v5 matcher's grammar-uncovered peak masks,
uncovered sqrt-weighted TIC, and frozen per-instance likelihoods.
The positive lane covers 1,601,698 acquisitions (103 MB), the rank
lane 353,423 graph–scan pairs (30 MB), and the independent probe
635 pairs (40 KB). The 38,814-offer K512 slate reuses the v6 geometry
and the v7 reachability witnesses, with 22 MB of native companions.
`scripts.specworld.lattice_hybrid_native` builds the companions and
`scripts.specworld.train_lattice_hybrid` consumes them. Held scoring
adds the archived stock v5 score to the residual on the original
drawing and acquisition keys. The five held companions total
101 MiB, `fit/` retains the 22.46 MB plateau-qualified EMA and
receipt, and `held-scores/` and `held-eval/` retain 7.4 MiB and
24 MiB of sealed likelihoods and ranking witnesses. K512 uses
`h1-k512-scores/` (644 KiB) and `h1-k512-report.json`. The
registered replacement result is `gate.json`.
[Hybrid fit record](experiments/2026-11-28_specworld_physics-v8-hybrid.md)

The W1 archive's sealed `encoded/` output stores 56.10 MB of frozen
V7 bit slopes for 1,712 physical formula lanes. `score/` contains
12.76 MB of V7 candidate offers and a proposal-only paired recall
receipt with the independently issued archival Writer V5 support.
The score pass uses the shared metric-key store.
[Paired receipt](../data/tmp/ranker_union_20261128/w1-archive-union/score/w1-recall.json).

`data/tmp/ranker_union_20261128/writer-all-query/` holds the
stock Writer V5 guard audit and the executable read
`verify_ancestry.py`. It projects 2,367 held query roles,
signed eligibility masks and 1,873,102 measured scan ordinals
without opening peak arrays. `ancestry.json` binds source
hashes and the resulting overlap counts. No decoder was run.
[Admission record](experiments/2026-11-28_ranker-union_writer-all-query.md).

`data/tmp/ranker_union_20261128/forward-v4/input-admission.json`
binds the existing physical fold epochs to the stock
Forward-v4.0 audit, shape, and native14 peak inputs.
`scripts.specworld.forward_v4_fold` reuses those stores
without copying their physical step payloads.
[Refit record](experiments/2026-11-28_ranker-union_forward-crossfit.md).

`data/tmp/specworld_physics_v6_20261128/structure-spread/report.json`
is the pass-11 same-formula likelihood dispersion report from
`scripts.specworld.lattice_structure_spread`. It reuses the released
panel drawing and query scores. It records 2,252 competitive query
bags across four development panels and occupies under 24 KB.
[Diagnostic record](experiments/2026-11-28_specworld_physics-v6-structure-spread.md)

`data/tmp/ranker_union_20261128/matched-formula-stack/` holds
the Top3 paired ranker inputs. `top3-census.json` counts the
signed formula lanes and the cap-specific physical replay bounds.
`catalogue-roles/` binds 240,400 V4 fit owners, 134 independent
plateau owners, and the current catalogue generation. The
8.9 MB owner and exclusion tapes are built by
`scripts.specworld.union_catalogue_roles` for nomination and
direct feature packing. The held preparation directories hold
the W1, H1, and NP500 physical roles, blind formula lanes,
catalogue-exclusion proofs, and 35 MB of scoped dense query input
read by `scripts.specworld.substructure_nominate`. Build with
`scripts.specworld.held_formula_top3`.
[Matched experiment](experiments/2026-11-28_ranker-union_matched-formula-stack.md).

The matched stack's `native-profile-k64/` holds a 60,559-row candidate
slate and shared-cache drawing map for the first 960 V4 fold-0 owners.
`scripts.specworld.prepare_union_native_shard` writes the two matching-law
requests without a new graph store. `formula-wrong/` covers 2,874 fixed
blind formula lanes and 933 conditioned partners. The same picker replay
is built independently per full V4 fold by
`scripts.specworld.score_union_formula_wrong`. It binds original acquisition
roles, complete formula denominators, and the exact output rows used by
`scripts.specworld.assemble_union_native_features`.

The matched stack now has four 11 GiB, independently sealed paired V7
slope folders `v7-fold{0..3}/`, each with native physical owner parts.
`scripts.specworld.encode_union_v7_fold` builds them and
`scripts.specworld.nominate_union_v7_fold` reads them for exact global
K512 ordering and 40-key fit sampling. The 134-owner stock
`reserve/plateau-features/` holds 15,480 independent candidate rows and
four native exposure ledgers, built by
`scripts.specworld.assemble_union_plateau_features` for the incremental
ranker pack. `native-profile-k64/pinned-parity.json` binds measured
unchanged candidate geometry and before/after device profile receipts.

The matched stack's `held/{h1-k128,w1,np500-k128}/` folders hold
stock K128 physical requests and per-producer likelihood receipts.
`scripts.specworld.assemble_union_held_features` exports feature tapes
for 154 H1, 1,713 W1 donor-disjoint and 500 NP500 measured owners.
The legacy-append receipts bind 2,344 additional H1 drawings and
40,809 additional W1 drawings, preserving the existing scored rows
and W1 C3 mask. NP500 `raw-fixed-prep/` binds 1,437 unchanged
blind formula lanes to the official donor and analog contexts.
`raw-fixed-native/` refers to 49,763 fixed drawings and 337,844
physical donor terms per producer through the same shared cache.
Build and read those lanes with
`scripts.specworld.union_np500_fixed_raw`.
[Matched experiment](experiments/2026-11-28_ranker-union_matched-formula-stack.md).

`data/tmp/specworld_physics_v7_20261128/strongest-rivals/detail.json`
is a small signed report from `scripts.specworld.lattice_rival_audit`.
It compares the same-formula highest-scoring rivals in the already
released W1 disjoint score tables. [Audit record](experiments/2026-11-28_specworld_lattice-hard-rivals.md)

`data/tmp/ranker_union_20261128/library-reference-stack/` stores
the V4 class/copy and reference comparability censuses, together
with 244,542 independently guarded W1 exact-reference and analogue
feature rows. The W1 exporter reuses the reference-library peaks,
libmatch CE arrays and registered copy containment receipts.
`scripts.specworld.union_reference_roles` builds the measured
acquisition role mask. `scripts.specworld.union_library_features`
scores the exact feature rows and `scripts.specworld.union_analog_features`
uses cached V4 Morgan fingerprints on the guarded Flash donors.
The initial W1 tapes occupy under 20 MiB and feed the fixed reference
read. [Reference experiment](experiments/2026-11-28_ranker-union_library-reference-stack.md).

`data/tmp/ranker_union_20261128/candidate-null/np500/` binds 49,676
exact drawing/adduct targets to 391,094 V4 acquisition terms and
10,667 native physical views. `scripts.specworld.union_candidate_null`
builds the 2.8 MiB bank and reads the scored offsets back onto the
fixed NP500 menus. Native scoring reuses the signed NP500 fragment
store and writes likelihoods and count receipts beside the bank.
[Candidate null experiment](experiments/2026-11-28_ranker-union_native-candidate-null.md).

`data/tmp/ranker_union_20261128/incumbent-shelf-replay/` contains
the signed 853,685-row archived W1 Stage 2 candidate replay, its
same-key and literal-drawing projections, and the C2 component read.
`scripts.specworld.read_union_incumbent` rebuilds them from the
historical Stage 2 producer tapes. The archive, replay, and compare
folders occupy about 24 MiB together. These folds and signed
replayed scores are the incumbent-plus experiment's control.
[Incumbent replay](experiments/2026-11-28_ranker-union_incumbent-shelf-replay.md).

`data/tmp/ranker_union_20261128/incumbent-plus/` contains the
87 MiB signed W1 shelf with 1,048,113 drawings and the H1 and NP500
transfer shelves with 36,296 and 64,144 drawings (4.2 and 5.7 MiB).
`scripts.specworld.build_union_incumbent_plus` and
`scripts.specworld.build_union_incumbent_transfer` bind the archived
and blind native candidate sources. `fit_union_incumbent_plus`
reads W1 for matched family-OOF fits. `read_union_incumbent_transfer`
uses the separately fit all-W1 predictors and held shelf receipts.
[Incumbent-plus experiment](experiments/2026-11-28_ranker-union_incumbent-plus.md).

`data/tmp/ranker_union_20261128/reduced-legacy-v7-physics/held-right/`
contains the 32,176-key H1 and 392,045-key W1 held unions with
selected drawing IDs, source ranks, and exact Physics-v5 scores.
`scripts.specworld.build_union_reduced_held` binds the two historic
legacy archives and first-legacy-formula V7 nominations. The H1 and
W1 tables occupy 1.2 and 15 MiB. `read_fixed.py` in their experiment
scratch reads the fixed Physics control with signed panel weights.
[Reduced union experiment](experiments/2026-11-28_ranker-union_reduced-legacy-v7-physics.md).

`data/tmp/ranker_union_20261128/isotope-lattice-selector/` contains
the signed isotope and fragment-lattice formula tapes. The
`fold0`–`fold4` feature lanes occupy 643 MiB with 17,672,522
formula rows on 240,400 V4 owners and 134 independent selection
owners. `scripts.specworld.formula_selector_features` reads the
native formula index and signed scans by reference.
`scripts.specworld.formula_selector_held_mass` binds the observed
H1 and W1 raw windows and the same-scan historical W1 mass
replay. Their feature lanes occupy 576 KiB, 5.5 MiB and 5.3 MiB
respectively. `h1-parity/h1-k128` reproduces H1 with the
production extraction fingerprints. `scripts.specworld.formula_selector_fit`
consumes these tapes with the signed independent selection and
held truth receipts.
[Selector experiment](experiments/2026-11-28_ranker-union_isotope-lattice-selector.md).

The selector's `fits/` (388 MiB) contains five cold-start tree
models, selection receipts and four complete excluded-fold rank
tapes. `reads/` (10 MiB) holds the three outer formula results and
the full 240,400-owner OOF read. `v7/` (210 MiB) holds the two fixed
K128 comparisons. `scripts.specworld.held_formula_top3` prepares
and issues the exact-key slates and `scripts.specworld.read_held_formula_caps`
pairs their signed prefixes against the older Top3 and first legacy
formula V7 controls.

`data/tmp/ranker_union_20261128/latent-formula-top5/` contains
the signed five-lane K128 V7 reads on W1 (303 MiB) and NP500 (89 MiB),
with the historical full-roster formula posterior kept by reference.
`plateau/` (24 MiB) retains the 134-owner independent slate.
`v7-fold0-profile/` (896 MiB) holds three signed encoder parts.
`v7-fold0-k128-profile/`, `physics-fold0-prep/` and
`physics-fold0-profile/` (3.6, 3.9 and 11 MiB) bind one complete
960-owner production-cost probe with 671808 paired terms.
[Five-formula experiment](experiments/2026-11-28_ranker-union_latent-formula-top5.md).

`data/tmp/ranker_union_20261128/latent-formula-joint-ranker/`
binds the calibrated W1 and NP500 proposals, the H1 feature
slates and exact proposal read (2.1 MiB), and the independent
Physics reserve features and receipts (11 MiB). The three sealed
`top5-fold[0-2]-encoder/` complement slope tapes each occupy
about 19 GiB. `scripts.specworld.read_held_formula_caps` reads
the signed W1 and NP500 offers. `scripts.specworld.held_union_shift`
constructs the paired H1 feature geometries. The fourth fold and
full-fold candidate and Physics tapes were stopped before fitting.
[Joint ranker record](experiments/2026-11-28_ranker-union_latent-formula-joint-ranker.md).

`data/tmp/ranker_union_20261128/clean-writer-reach-and-order/`
holds the incumbent-relative proposal receipt, the 27341-row
signed canonical K16 Writer tape (1.1 MiB), the 876213-row
incumbent append shelf (58 MiB), and the exact W1 family-OOF
per-drawing and per-key scores (35 MiB). `score_clean_writer_incumbent`
binds the guarded checkpoint, analog donors and pre-link content
proofs. `fit_clean_writer_incumbent` preserves historical
reader values and fits the frozen Stage2-v5.3 family recipe.
[W1 read](experiments/2026-11-28_ranker-union_clean-writer-reach-and-order.md).

`data/tmp/ranker_union_20261128/clean-writer-c3-routing/` (32 KiB)
holds the signed raw-draw frontier, historical route and held ranking
outcomes for 739 C3 owners. `scripts.specworld.read_clean_writer_c3_routing`
reads the already-issued clean Writer token arrays and the incumbent
replay without regenerating spectra or candidates. The paired read
binds the archived acquisition guard files and reports family intervals.
[C3 route read](experiments/2026-11-28_ranker-union_clean-writer-c3-routing.md).

`data/tmp/ranker_union_20261128/clean-writer-formula-center/` (20 MiB)
stores the 1,713-query family-held scores, all-W1
diagnostic booster, held H1 and NP500 canonical Writer scores, and
paired external rankings. Use `scripts.specworld.fit_clean_writer_formula`,
`scripts.specworld.score_clean_writer_incumbent`, and
`scripts.specworld.read_clean_writer_formula_held`. The predictor
uses the earlier sealed K16 shelf and the five original family folds.
`scripts.specworld.read_clean_writer_formula_guard` reuses the signed
right/perm clean Writer tapes to score both guard assignments.
[Formula-relative Writer read](experiments/2026-11-28_ranker-union_clean-writer-formula-center.md).

`data/tmp/ranker_union_20261128/clean-writer-guard-attribution/guard/`
(3.6 MiB) stores the exact 500-query right/perm guard scores from
one frozen booster under the prior and Writer block masks.
`scripts.specworld.read_clean_writer_guard_attribution` reproduces
the original base tape bit for bit before scoring the masks.
[Attribution result](experiments/2026-11-28_ranker-union_clean-writer-guard-attribution.md).

`data/tmp/ranker_union_20261128/clean-writer-independent-evidence/`
binds fresh measurements for the exact W1, H1 and supplied-formula
NP500 right/permuted clean Writer K16 extension. `targets/` and
`parent-targets/` (8 MiB) bind 40,209 append and 288,173 original
drawings with physical acquisition witnesses. `e2e-pool/` (16 MiB)
and `e2e-pack-verified/` (25 GiB) store signed comparative inputs
and counted arrays used by `score_clean_writer_e2e`. `e2e/`
(26 MiB), `native{,-parent}/` (61 MiB) and `reference{,-parent}/`
(9.2 MiB) hold the scored E2E, Physics/Forward and guarded donor
joins. Builders and scope are named in each receipt. The signed
`refit/` outputs (13 MiB) are diagnostics produced by
`scripts/specworld/fit_clean_writer_evidence.py`.
[Matched refit result](experiments/2026-11-28_ranker-union_clean-writer-independent-evidence.md).

`data/tmp/specreader_frag_20261128/` holds the Arm A preflight receipts.
`scripts.specworld.profile_fragment_reader` stages two transient native
tiles with 64 V4 legacy-rival bags and 344 complete right-spectrum
acquisitions. Each tile is 15.51 MB. It reads the existing three-cut
`kmine2` graph store and full-peak `kmine2512` view. The latter retains
the raw peak count of every signed V4 acquisition. The signed
recipient/donor map supplies the wrong-spectrum slots.
`scripts.specworld.read_fragment_reader` publishes the fixed-slate
comparator receipt from archived v5 and v6 releases. These receipts
contain no model checkpoint or fitted scores.
[Experiment record](experiments/2026-11-28_specworld_specreader-frag.md).

For the fold 0 development path, `fold0-overflow/` in the same root
holds 562 replacement truth drawings, 7.37M native packed fragments,
a native-row bridge and a receipt (227 MiB). The builder is
`scripts.specworld.pack_fragment_reader_overflow`. The reader's tile
builder consumes the bridge for repaired-geometry update checks.
`fold0-gradient-debug.json` and `fold0-overflow-debug.json` contain
optimizer checks with zero fit epochs.

`fold0-catalogue-tiles/` (15 MiB) and `fold0-mixed-tiles/` (17 MiB)
each hold two 16-owner development tiles staged by
`scripts.specworld.profile_fragment_reader` from ranker-union's
signed catalogue or combined fold 0 roster. Each tile preserves
the complete right acquisitions and the proposal source flags.
`scripts.specworld.debug_fragment_reader_fit` consumes the tiles
for optimizer and mining checks, with zero V4 epochs.

`data/tmp/specreader_frag_quarter_20261128/` is the sealed fold 0
fit and scoring workspace. `prepare_fragment_reader_acquisitions`
maps 400,425 full right scans and 167,034 recipient-conditioned
wrong slots, with roughly 17 GiB of peak features and subformula
annotations. `prepare_fragment_reader_drawings` binds one packed
three-cut drawing bank and a CSR proposal table to the 60,941
owners in ranker-union's fold 0 roster. `train_fragment_reader`
reads both banks and writes the plateau checkpoint and timing
receipts. `score_fragment_reader` stages the locked W1-disjoint
and NP500 guard views and writes their split-scoped reader scores.
[Quarter-data record](experiments/2026-11-28_specworld_specreader-frag-quarter.md).

`data/tmp/specreader_frag_nearfirst_20261128/` holds the near-first
fit inputs and the stopped anchored residual. `drawings/` (41 GiB) is
the fold 0 near-first drawing bank: 32 nearest rivals per training
owner and 63 per validation owner from Arm B's pool `4caada7f…`, with
the quarter bank's exact repairs. `anchor/` (3.6 GiB), from
`scripts.specworld.anchor_fragment_reader`, is frozen Forward-v4.0's
per-instance log-likelihood (18,611,743 float32 values). It is scored
under the served 128-peak input law, with exact repairs scored as their
native records. `residual-fit/` (31 MiB), from
`scripts.specworld.train_residual_fragment_reader`, has the epoch-1
EMA checkpoint, the epoch-2 state, the stdout ledger and per-drawing
W1-200 residuals. `stack/` holds the
`scripts.specworld.stack_residual_ensemble` receipts against the
five-checkpoint Forward ensemble.
[Quarter-data record](experiments/2026-11-28_specworld_specreader-frag-quarter.md#2026-11-29-frozen-forward-anchor-and-listwise-residual-stopped-at-epoch-2).

### Candidate-side analog delta preflight

`data/tmp/specreader_analog_20261128/` holds five JSON receipts (130 KB)
from `scripts.specworld.analog_delta_coverage` on the same 1,181
competitive W1-disjoint bags. The reports bind the fixed truth and
Forward-v4.0 rival drawings, 5,880 acquisition views, and the signed
V4 copy and family routes. Projection reads the existing native packed
drawing and fragment arrays and shared Morgan and drawn graph caches.
The summary receipts register the coverage, atom-order correction and
direction comparison. [Arm C experiment](experiments/2026-11-28_specworld_analog-delta.md).

`data/tmp/specreader_analog_20261128/fold0-debug{,-wide}/` holds
two pairs of signed development tiles (25.34 MB total) prepared by
`scripts.specworld.profile_analog_delta`. They bind available fold-0
exact-formula slates, reciprocal wrong views, V4 donors and independent
null scans. The update profiler consumes fixed mass responses and
shared geometry from these tiles. Two JSON receipts describe captured
timing and finite updates at zero V4 epochs. [Fold-0 engineering record](experiments/2026-11-28_specworld_analog-delta-fit.md).

`data/tmp/specreader_analog_20261128/fold0-shared-edits-debug/`
contains 1.27 MB of fold-0 development tiles and their receipt.
`scripts.specworld.profile_analog_delta prepare-shared-shard` reads
the ranker-union edit partition and packs 64 truths and 192 edits.
The development role authorizes an adapter check with zero updates.
[Engineering record](experiments/2026-11-28_specworld_analog-delta-fit.md).

`data/tmp/specreader_analog_20261128/fold0-shared-catalogue-debug/`
holds two 25.97 MB development tiles for 256 owners on the exact
shared V7 shelf. `fold0-three-source-debug/` holds two 8.23 MB tiles
for 64 owners from the combined catalogue, Writer and edit pack.
Both use `scripts.specworld.profile_analog_delta prepare-shared-shard`.
The 1.5 KB `fold0-three-source-profile.json` receipt records the
captured timing and pre-deduplication mining counts for the three pools.
[Engineering record](experiments/2026-11-28_specworld_analog-delta-fit.md).

### Natural-product Writer formula-only roles

`data/tmp/np_denovo_20261128/roles/` (26 MiB) binds 324,195 catalogue
representatives from the measured-free simdata pool to the current V4
keys and copy-excluded owners, the clean Writer internal embargo and the
outer Murcko scaffold exclusion. `np-source.parquet` addresses IsomerStore
rows by metric key. The emitted training rows address 134,190 existing
Writer prior token spans and 186,211 supplemental spans in
`np_extra_{tokens,offsets,formula}.npy`. A further 3,794 rows lack a
supported native-vocabulary spelling. The measured control and fixed
selection arrays address 203,592 and 838 clean Writer owner rows,
respectively. `scripts.specworld.np_denovo_roles` builds and verifies
the pack. `scripts.specworld.pretrain_np_denovo` reads the row pointers.
`roles-memory-profile.json` (22 KiB) binds the byte-identical lower-memory
rebuild and its process scope.
[Admission record](experiments/2026-11-28_np-denovo_formula-only-roles.md)

`data/tmp/np_denovo_20261128/analog/` holds a 13 MiB filtered view of the
clean Writer donor bank. `scripts.specworld.np_denovo_donors` retains the
first four certified >6-edit donors per signed fit and S1 owner. Its train
arrays and held Parquet keep native Writer ordinals. Carrier peak and
molecule arrays link to the original bank. The boot-local
`writer-identity.json` verifies 34 changed file identities against archived
content digests. `fit-identity.json` also carries the existing V4 corpus
identity proof. The spectral trainer reuses the signed resident scan bank
and posterior in memory and writes no duplicate peak or fingerprint store.
[Prior-dose record](experiments/2026-11-28_np-denovo_prior-dose.md)

`data/tmp/np_denovo_20261128/cohort/` binds the 410 W1 C3 queries with
certified absence of a <=6-edit donor in the frozen 16-slot context.
`scripts.specworld.evaluate_np_denovo cohort` reads the clean Writer
donor archive and shared graph cache, publishing only the qid/bag map,
blind donor ordinals and distance census. Both timed arms read the same
map. The 204 z_np denominator comes from the existing score panel.

### Analog-delta quarter data

`data/tmp/specreader_analog_20261128/quarter/` holds the 1.4 KB
resident-ingress qualifier and the priority-2 quarter fit chain.
`fit-geometry/` is the 60,941-owner sealed fold-0 projection of the
three-source roster, with 52 candidate slots per owner and an estimated
15.7 GB of fixed arrays. Interrupted preparation stages a recoverable
prefix in `.fit-geometry.incomplete/` with signed blocks and publishes
only the complete roster. `reserve-geometry/` contains the independent
134-owner selection shelf with at most 12 same-formula rivals per bag.
Both are built by `scripts.specworld.profile_analog_delta` and consumed
by `scripts.specworld.fit_analog_delta_quarter`. The same runner writes
`fit/fit.json` and the reserve-selected `best.pt` after plateau.

`held/` stages W1 and the two official raw NP500 geometry lanes
(327,674, 171,915 and 167,285 drawing-acquisition matches).
`scripts.specworld.read_analog_delta_quarter` builds the tiles and
reduces their completed endpoint into `held-report.json`.
[Quarter record](experiments/2026-11-28_specworld_analog-delta-quarter.md).

`data/tmp/specreader_analog_20261128/near-first/` holds the 144 KiB
W1 witness and 284 MiB staged candidate import. The W1 witness binds
12,537 physical drawing rows in 200 bags to identical Forward-v4 scores.
`scripts.specworld.import_cross_near_first` decodes Arm B's graph rows
against the signed V4 and ranker-union stores. It stages 13,536,417
metric-key rivals across four folds and a 4,509-owner validation role.
The family/copy routes close that role to 6,154 owners. The fit geometry
builder reads the fold tapes and validation role by digest. The held
reader binds the W1 witness when it reports the sampled comparison.
[Near-first record](experiments/2026-11-28_specworld_analog-delta-near-first.md)

The graph-only dose outputs `data/tmp/np_denovo_20261128/prior-{np,measured}/`
hold two 129 MiB decoder EMA checkpoints per population at 12M and 36M
live target tokens, the 388 MiB resumable state and the small signed
`prior.json` receipts. `scripts.specworld.pretrain_np_denovo` produces
them. The spectral trainer verifies the training-role and dose digests
before loading decoder parameters.

`data/tmp/np_denovo_20261128/spectral-profile-loader/profile.json`
records the qualified warm spectral replay, separated from worker startup,
capture and held scoring. `width-profile/profile.json` binds the
interleaved width timing. `clean-decode-grouped/` (52 MiB) contains the
clean four-budget baseline as one maximal draw tape per panel and formula
route. `scripts.specworld.evaluate_np_denovo` writes these receipts and
reuses their nested prefixes during blind exact-key issuance.

`data/tmp/np_denovo_20261128/issue-clean-grouped/` (3.2M) contains the blind
exact-key offers, counts and cumulative chemistry timing for all four
nested budgets on the 410 W1 and 204 z_np queries. The evaluator
verifies the exact-key tape before its paired truth join.

`data/tmp/np_denovo_20261128/clean-baseline-read.json` binds the signed
clean offers to the frozen 410-query W1 C3 and 204-query z_np truth
rosters. It stores aggregate exact-key counts and family-bootstrap
intervals at K16/K48. The separate reader uses the existing evaluator
and `casmi.specworld.union_metrics.paired_report`.

### Fixed-panel F0 fragment states

The optional `casmi.one.fread_states.build_panel` builder writes
`f0_fragment_states/<digest>/` beside the shared MolStore. Each
complete directory contains sorted MolStore drawing IDs, capped
fragment offsets and compact state values, with source, runtime,
checkpoint and file digests in its manifest. States use the
encoder's native precision and panel wire layout. Candidate and
spectrum digests bind that layout because a different packing
can change BF16 encoder outputs. A panel must place each
drawing in one wire batch. The signed NP500 21,151-pair tape
needs 2.115 GB for 8,238 drawings. The `read_panel` consumer
reopens the matching state table for the native F0 likelihood.
The staged reader requires the table to fit on the device.
Use `resident=False` for bounded per-batch mmap gathers.

`data/tmp/ideate_system_20261128/` contains the tiny tape-headroom reduction script and JSON receipt.
It projects signed W1 and H1 query outcomes and rival keys, the W1 clean Writer trace and paired scores,
and the existing formula, transfer and network receipts. It has no new per-structure data. The output
records input SHA-256 digests, family bootstrap intervals and process usage.
[System ideation read](experiments/2026-11-28_ideate-system_tape-headroom.md)

The same ideation scratch directory also holds `redteam.py` and `redteam.json`
for the top-five and replicate-coverage analysis. It projects existing signed
W1 rival/owner and H1/C3 issued-order summaries. The output records input
digests, intervals and process usage. [Ordering stress test](experiments/2026-11-28_ideate-system_ordering-redteam.md)

### Admitted NP reach ideation

`data/tmp/ideate_reach_20261128/` holds the truth-side 943-query audit (~.3 MiB).
`audit.py` projects signed NP prior row pointers and existing fingerprints, graph and
skeleton caches. Its `audit.parquet` holds per-query distance bounds and motif indicators.
`paths.parquet` holds verified exact named edit witnesses keyed by panel and qid.
`summarize.py` joins signed Writer, physics, formula and source archives for
`summary.json`. These ledgers contain truth-side information used for evaluation.
[Experiment and receipt links](experiments/2026-11-28_ideate-reach_admitted-np-support.md)

The same scratch directory holds `challenge.json`, produced by `summarize.py --second`.
It binds the archived formula swaps, MassSpecGym support, clean Writer offers and
product-ion core controls. [Matched read](experiments/2026-11-28_ideate-reach_fragment-localization-challenge.md)

`msg_provenance.py` joins the frozen holdout and physical scan source columns to the MSG
metadata support, fold and clean Writer offer tapes. `msg-provenance.json` records the
source/domain strata and receipt. No external peak arrays enter this projection.
[Source-provenance read](experiments/2026-11-28_ideate-reach_msg-provenance-transfer.md)

`formula_topology.py` projects signed Writer offers and the admitted NP formula catalogue
through the existing cycle-rank text reader. `formula-topology.json` binds the blind projection
and retains the formula-conditioned support summaries.
[Ring allocation read](experiments/2026-11-28_ideate-reach_formula-topology.md)

`raw_draw_frontier.py` reads the signed clean z_np token prefixes and projects one exact
key support census through formula, composition and skeleton filters. `raw-draw-frontier.json`
retains blinded reserve checks, per-budget exact reach and cost.
[Frontier census](experiments/2026-11-28_ideate-reach_raw-draw-frontier.md)

`cross_carrier.py` projects physical corpus metadata for the signed z_np and W1
physics acquisitions. `cross-carrier-coverage.json` records carrier opportunities
under increasingly restrictive metadata filters.
[Carrier coverage](experiments/2026-11-28_ideate-reach_cross-carrier-coverage.md)

`nested_fragments.py` reads the shared native origin masks and saved same-ion
foreign pair ordinals for the fixed-decoy comparison. `nested-fragments.json`
and its cache-only pilot retain the aggregate coverage and effect intervals.
[Nested fragment read](experiments/2026-11-28_ideate-reach_nested-fragment-localization.md)

`unknown_series.py` freezes within-corpus modified-cosine query edges under signed
copy guards. `unknown-series.json` and its pilot hold shared scaffold, half-core
and same-cell mass-control aggregate counts.
[Unknown-series read](experiments/2026-11-28_ideate-reach_unknown-series-sharing.md)

`partnered_core_offers.py` checks candidate-shelf one-port core intersection and
partner-only support on the frozen query graph. `partnered-cores.json` retains
aggregate blind-menu and late truth-join results. The `main-cache-parity/`
receipt and projected output proofs reproduce the original admitted NP census.
[Partnered core read](experiments/2026-11-28_ideate-reach_partnered-core-offers.md)

`core_ion_visibility.py` reuses the same blinded spectral edges to measure
truth-side intact-core mass co-observation. `core-ion-visibility.json` binds
edge, native centroid and control mass result scopes.
[Core ion visibility](experiments/2026-11-28_ideate-reach_linked-core-ion-visibility.md)

`network_transport.py` repeats the signed blind edge assay on W1 C3. The
pilot and source projection are `network-transport-pilot.json` and
`network-transport.json`.
[Network transport](experiments/2026-11-28_ideate-reach_network-transport.md)

`weak_ion_tail.py` reuses frozen same-formula graph rivals and matched foreign
views. `weak-ion-tail.json` binds paired band support and scope.
[Weak-ion locality](experiments/2026-11-28_ideate-reach_weak-ion-locality.md)

`isotope_availability.py` projects M+1 and sideband spacing from the same
matched views, then joins cached graph fragment compositions.
`fragment-isotope-availability.json` retains query and anchor counts.
[Residual isotope opportunity](experiments/2026-11-28_ideate-reach_fragment-isotope-availability.md)

`residual_edit_witnesses.py` projects the older exact structural witnesses
onto current reserved-formula V5/MSG misses. `residual-edit-witnesses.json`
keeps the source, distance and parent-cap reductions with the signed inputs.
[Residual edit witnesses](experiments/2026-11-28_ideate-reach_residual-edit-witnesses.md)

`edit_portfolio_residual.py` freezes exact-key archival menu fusion before
joining current V5/MSG misses. `edit-portfolio-residual.json` records
candidate digests, the fixed-policy scope and the paired control contrast.
[Residual edit portfolio](experiments/2026-11-28_ideate-reach_edit-portfolio-residual.md)

`switch_exclusive_ions.py` compares verified one-switch products' ion
matches against their actual parent and an already-issued sibling edit.
`switch-exclusive-ions.json` binds the fixed graph and spectral comparisons.
[Switch-exclusive ions](experiments/2026-11-28_ideate-reach_switch-exclusive-ions.md)

`whole_graph_bounds.py` scans the signed graph roster and writes conservative
per-query edit lower bounds and two truth-side shortlists in
`whole-graph-bounds.parquet`. The arithmetic and row-binding preflight uses
`whole_graph_bounds_check.py`. The two JSON receipts have the same basenames.
[Whole-roster graph bounds](experiments/2026-11-28_ideate-reach_whole-roster-graph-bounds.md)

`admitted_near_frontier.py` runs the existing graph coupling and bounded
exact checks from the two fixed lists. `admitted-near-frontier.parquet`
and its JSON receipt hold global distance intervals and verified edit parts
without storing proposed product structures.
[Admitted near frontier](experiments/2026-11-28_ideate-reach_admitted-near-frontier.md)

`admitted_complete_frontier.py` checks every categorical survivor at six
on both residual cohorts. Its matching Parquet and JSON retain only certified
distance intervals, operation counts and binding receipts.
[Complete admitted frontier](experiments/2026-11-28_ideate-reach_admitted-complete-frontier.md)

`clean_w1_near_overlap.py` projects current signed clean Writer exact ranks
on the 416 historical W1 parent misses and established graph intervals.
`clean-w1-near-overlap.json` keeps group sizes, source labels and scope.
[Clean W1 near overlap](experiments/2026-11-28_ideate-reach_clean-w1-near-overlap.md)

`same_carrier_complement.py` projects co-observed protonated complementary
masses from cached exact one-cut masks. `same-carrier-complement.json`
holds right, foreign, and same-sum shifted control reductions.
[Same-carrier complement](experiments/2026-11-28_ideate-reach_same-carrier-complement.md)

`current_z_writer_geometry.py` prices short graph-edit distances on
the actual clean V5 prefixes. `current-z-writer-geometry-cache-only.json`
records the earlier cache projection, and the final JSON binds an
interval Parquet of the same basename. The graph rows missing at first
are populated in the existing drawn graph store.
[Current z_np Writer geometry](experiments/2026-11-28_ideate-reach_current-z-writer-geometry.md)

`formula_prior_support.py` reads three signed graph-only Writer prior
snapshots and scores the fixed truth/rival spellings on CPU.
`formula-prior-support.{json,parquet}` retain likelihood and fixed-menu rank.
`de_novo_throughput_target.py` and `far_prior_selectivity.py` produce the
same-named JSON receipts with hyphenated filenames, covering actual formula
budgets and the paired certified-far projection.
[Prior likelihood](experiments/2026-11-28_ideate-reach_formula-prior-support.md)
· [Budget projection](experiments/2026-11-28_ideate-reach_de-novo-throughput-target.md)
· [Far-prior selectivity](experiments/2026-11-28_ideate-reach_far-prior-selectivity.md)

`masked_prior_support.py` replays native heavy inventory and strict SMILES
on the prior likelihood tape's reconstructed fixed paths.
`masked-prior-support.json` retains the controlled probability summary.
[Native mask replay](experiments/2026-11-28_ideate-reach_masked-prior-support.md)

`far_loss_attribution.py` combines the verified np-denovo raw exact count
with the actual prompt budgets and validates the exact formula of the three
sampled far keys. `far-loss-attribution.json` retains the stage counts.
[Far loss attribution](experiments/2026-11-28_ideate-reach_far-loss-attribution.md)

### Archived v7-fix ordering audit

`data/tmp/ideate_order_20261128/` (~1.5 MiB) contains the CPU-only
ordering reductions for the 1,713 donor-disjoint W1 owners, 154 H1
owners and 500 NP500-right owners. `read.py` binds the native v7-fix
coordinates and W1 held predictions. `np.py` reads the signed NP500
shortlist and native issued lists. `contrast.py` and `extra.py` join
the peak tapes, structure annotations and acquisition metadata.
Parquets retain per-owner ranks, exact-rival contrast evidence and
the frozen peak challenge. Used by the
[experiment record](experiments/2026-11-28_ideate-order_shelf-audit.md)
and [ranked ideation report](ideas/2026-11-28_ideation_order.md).

`writer-c3-issuance.py`, `shelf-neighbour.py` and `fragment-family.py`
replay the exact W1 C3 issuance, existing Morgan fingerprints and
geometry-reweighted Forward-v2 peak tapes. Their JSON receipts retain
source digests, paired family intervals and resource usage. The
fragment-family Parquets contain one row per eligible W1/H1 owner,
with the plain, grouped and null peak contrasts. The remaining small
reproducers and outcomes are linked by cycle in the ranked report.

`consensus.py` and `consensus.json` in the ideation scratch directory
project archived W1, H1 and NP500 candidate scores and record family intervals
for two-reader agreement on unchanged two- and five-key candidate sets.
[Agreement replay](experiments/2026-11-28_ideate-system_consensus-challenger.md)

`residual.py` and `residual.json` project the registered physical scan
isotope-lattice measurements and existing issued-key loss rasters.
The receipt covers 2,571 owners across four panels, including the
single unmeasurable z_np owner. [Residual scan audit](experiments/2026-11-28_ideate-system_residual-switch.md)

`transfer.py` and `transfer.json` use the frozen board power calibration
CSV to price historical sign decisions, with a declared anchor-chain
exclusion. The output binds the archive digest and three fixed mappings
plus the tied policy. [Transfer regret read](experiments/2026-11-28_ideate-system_transfer-regret.md)

`local_null.py` and `local_null.json` project the signed 49,763-drawing
NP500 native scorer and background bank. The output reports exact top-two
exchange counts, RR and fixed-drawing wrong-view rank correlation.
[Local null replay](experiments/2026-11-28_ideate-system_local-null-challenge.md)

`placement.py` and `placement.json` reduce the 739-owner frozen v7-fix
paired tape into exact accepted-key counts and five protected-slot oracle
bounds. The receipt binds the released paired output digest.
[Protected issuance frontier](experiments/2026-11-28_ideate-system_protected-issuance-frontier.md)

`one_sided.py` and `one_sided.json` join the signed ceiling-audit
higher rival and copy-closed reference coverage tapes by exact key.
The result is family-resampled top-five regret stratified by which
higher rivals have measured evidence. [One-sided reference test](experiments/2026-11-28_ideate-system_one-sided-reference.md)

`partial_veto.py` and `partial_veto.json` use the same signed reference
and rival inputs to record partial exact-rank movement past individually
covered blockers. [Partial-veto composition](experiments/2026-11-28_ideate-system_partial-veto-composition.md)

`adaptive.py` and `adaptive.json` compare fixed-budget owner assignment
over the signed clean Writer 64/256/512 prefix archive. The receipt
documents exact-key support, assigned attempt counts and input digests.
[Depth allocation test](experiments/2026-11-28_ideate-system_adaptive-prefix-depth.md)

`reciprocal_design.py` and `reciprocal_design.json` price a prospective
reciprocal-isomer acquisition challenge from the digest-bound W1 rank tape
and declared hypothetical effects. They hold no new spectra.
[Assay power and design](experiments/2026-11-28_ideate-system_reciprocal-challenge-size.md)

`isotope.py` and `isotope.json` apply the registered fragment-spacing
predicate to 5,714 admitted physical W1/H1 scans without deriving
structures. The JSON binds original acquisition arrays, metadata, code
and exact rank-roster digests. [Isotope eligibility](experiments/2026-11-28_ideate-system_fragment-isotope-eligibility.md)

`isotope_assignment.py` and `isotope_assignment.json` join native
finalists to existing packed fragment-formula tables and signed
centroids. The receipt records exact graph availability, isotope
geometry and family rank bounds. [Fixed-anchor audit](experiments/2026-11-28_ideate-system_isotope-assignment-contrast.md)

`finalist_ref.py` and `finalist_ref.json` bind native first and second
keys and the existing independent-reference comparisons. The output
reports matched coverage and RR changes on complete W1/H1 owners.
[Matched-reference replay](experiments/2026-11-28_ideate-system_matched-finalist-reference.md)

`background.py` and `background.json` use the original signed W1/H1
peak array windows to check the censoring ceiling for a cross-precursor
background observation. [Censoring audit](experiments/2026-11-28_ideate-system_cross-precursor-background.md)

`recurring_peaks.py` and `recurring_peaks.json` check family-disjoint
in-window recurrence against the existing isotope-box feasibility
operator for the original W1/H1 scans. [Recurrence read](experiments/2026-11-28_ideate-system_recurring-incompatible-peaks.md)

`rank_moments.py` and `rank_moments.json` derive finite-rank support bounds
from the existing W1/.510 paired ranks and recorded public aggregates.
They contain no public submissions or hidden data.
[Rank-moment identification](experiments/2026-11-28_ideate-system_rank-moment-identification.md)

`finalist_interaction.py` and `finalist_interaction.json` use the existing
fixed-drawing NP500 Forward and Physics scores and the official donor
partner map for a truth-facing hard-rival comparison.
[Fixed-drawing interaction](experiments/2026-11-28_ideate-system_finalist-interaction-vs-rho.md)

`reciprocal_inventory.py` and `reciprocal_inventory.json` under
`data/tmp/ideate_system_20261128/` bind the Stage-3 W1, H1 K128 and NP500 K128
baseline eval receipts and list mutual exact-formula, shared-adduct measured-owner
pairs with common candidate drawing identifiers. The pair census uses six narrow
Parquet projections and records maximum-cardinality counts for the archive control
study (<30 KiB). [Consumer](experiments/2026-11-28_ideate-system_existing-reciprocal-controls.md)

`batch_key_exclusion.py` and `batch_key_exclusion.json` in
`data/tmp/ideate_system_20261128/` read the digest-bound W1/H1 query and rival
projections. The report gives 400-owner and full-panel exact exclusion headroom for
transductive key uniqueness, and stores input digests and clustered intervals (7 KiB).
[Consumer](experiments/2026-11-28_ideate-system_batch-key-exclusion.md)

`shortlist_context.py` and `shortlist_context.json` in
`data/tmp/ideate_system_20261128/` bind the 184-feature H1 native booster,
physical candidate source, 3,850 archived finalist drawings and their cached
keys. The report measures effects of recomputing relative features under different
candidate contexts without changing finalist evidence or membership (<15 KiB).
[Consumer](experiments/2026-11-28_ideate-system_shortlist-context-invariance.md)

`context_w1.py` and `context_w1.json` in
`data/tmp/ideate_system_20261128/` use the existing native W1 row, OOF
score, feature matrix and held model receipts. They report finalist-preserving
spectral normalization under two complementary tail contexts and a fixed inverse
prefix, with class-wise clustered intervals (<18 KiB).
[Consumer](experiments/2026-11-28_ideate-system_context-stability-w1.md)

`joint_likelihood_tape.py`, `joint-likelihood-oracle.json`,
`joint-{w1,h1-k128,np500-k128}-{queries,finalists}.parquet`,
`joint_temperature.py` and `joint-temperature.json` in
`data/tmp/ideate_system_20261128/` bind the existing seven reader scores to
native W1 and issued H1/NP500 exact same-formula finalists. They retain the
coverage-aware chooser, pairwise error matrices, family-held scalar temperatures
and paired MRR by acquisition count and class (<1 MiB). [Consumer](experiments/2026-11-28_ideate-system_joint-likelihood-finalists.md)

`joint_reliability.py` and `joint-reliability.json` under
`data/tmp/ideate_system_20261128/` replay the signed seven-expert finalists with
a family-held CPU listwise combiner and its fixed 2:1 override. The receipt binds
the preceding oracle and records per-panel unsupported strata, effects and
fitted coefficients (<30 KiB).
[Consumer](experiments/2026-11-28_ideate-system_joint-likelihood-reliability.md)

`joint_width.py` and `joint-width.json` under `data/tmp/ideate_system_20261128/`
reuse the same signed seven reader joins on all 25 issued drawings to report
nested per-formula specialist coverage and weighted perfect placement (about
20 KiB). [Consumer](experiments/2026-11-28_ideate-system_joint-likelihood-width.md)

`direct_finalist_mrr.py` and `direct-finalist-mrr.json` under
`data/tmp/ideate_system_20261128/` use the signed seven-reader finalist
projection to compare exact stochastic reciprocal-rank optimization against
categorical calibration within the same held-family folds. The receipt stores
parameters, analytic verification and deterministic shelf deltas (<20 KiB).
[Consumer](experiments/2026-11-28_ideate-system_direct-finalist-mrr.md)

`composition_headroom.py`, `composition-headroom.json`,
`composition_monotone.py`, and `composition-monotone.json` under
`data/tmp/ideate_system_20261128/` join the signed full native W1 score shelf to
the existing seven-source finalist projections. They record 349 per-owner
supports and depth-transport scenarios restricted to E2E, TreeCross and
CasReadout (about 300 KiB). [Consumer](experiments/2026-11-28_ideate-system_composition-coverage-headroom.md)

`forward_checkpoint_ensemble.py`, `forward-checkpoint-ensemble.json` and
`forward-ensemble-t4-cost.json` under `data/tmp/ideate_system_20261128/` bind the
stock and four stock-recipe 75% Forward likelihoods on the locked W1 same-formula
scope. They give fixed and family-held subset MRR plus arithmetic from archived
physical T4 timings (<20 KiB).
[Consumer](experiments/2026-11-28_ideate-system_forward-checkpoint-ensemble.md)

`forward_ensemble_transfer_score.py`, `ensemble-transfer-fit{0,1,2,3}/`,
`forward_ensemble_transfer_read.py` and `forward-ensemble-transfer.json`
under `data/tmp/ideate_system_20261128/` bind the existing four 75% Forward weights to
the registered H1/NP500 K128 and NP500 K64 right/permuted score panels. The
reducer preserves molecules and acquisitions when comparing geometric
likelihood pools. [Consumer](experiments/2026-11-28_ideate-system_forward-ensemble-transfer.md)

The completed external score tapes occupy 8.9 MiB of Parquet. The
`forward_full_member_w1.py` reducer in the same directory is ready to compare
independent full-data scores when the owning line publishes them. It uses the
locked W1 geometry and membership-matched averages of 75% counterpart subsets.
[Transfer and replacement specification](experiments/2026-11-28_ideate-system_forward-ensemble-transfer.md)

`data/tmp/ideate_system_20261128/forward-ensemble-v81/` (3.3 MiB) contains
digest-bound `fwd_ens_ll` and `fwd_v4_stock_ll` with literal drawing
coordinates and physical query scan bags for H1 K128, NP500 K128 and the two
official NP500 K64 views. `external.json` binds the published files; the combined
`manifest.json` also inventories seven v2 W1 lanes and candidate-acquisition
work. `forward_ensemble_handoff.py` builds the exports. No sparse training tape
was written for truth-conditioned archived W1 coverage. [Consumer](experiments/2026-11-28_ideate-system_forward-ensemble-v2-handoff.md)

`forward_v81_contract.py` exports `fwd_ens_ll` and `fwd_ens_explained` as
`v8-stage2-reader-v1` tapes under
`data/tmp/ideate_system_20261128/forward-ensemble-v81/scalar-two-channel/`.
Each slate keeps its original stage row order and hash. The manifest also records
literal coverage of the full v7-fix H1 and NP500 Stage-2 comparison shelves
and per-candidate cost from archived T4 fixtures (about 2.4 MiB).
[Consumer](experiments/2026-11-28_ideate-system_forward-ensemble-v81-contract.md)

`v8_forward_ens_live.py` and `forward-ensemble-v2-source.json` under
`data/tmp/ideate_system_20261128/` bind the label-free held-parent K64
native v2 W1 Forward replay to sealed checkpoint and corpus geometry.
Its row-ordered likelihood, explained-intensity, stock and K64 mask tapes
preserve the full slate and leave the three scalar scores null outside K64.
The tape manifest binds the signed held-family parent control used to make
the W1 mask. Lanes 0 and 2 are the registered futility pair, about 4.4 MiB
across 391,756 ordered rows. The tapes land in
`data/tmp/kaggle_v8_composition_20261128/w1-features-fwdens/lane-N/`.
[Experimental scope](experiments/2026-11-28_ideate-system_forward-ensemble-full-v2.md)

`forward-margin-serve.json` and `forward-margin-swapguard.json` in the
same scratch directory retain signed W1, H1 and NP500 selection-policy
comparisons and official K64 guard readouts. Their matching Python scripts
bind the prior fixed-five tapes. The reports retain resources, physical
work and paired reciprocal-rank outcomes without copying candidate rows.
[Margin replay](experiments/2026-11-29_ideate-system_forward-margin-serve.md) · [Official guard](experiments/2026-11-29_ideate-system_forward-margin-swapguard.md)

`data/tmp/forward_tautomer_20261128/` (approximately 109 MiB)
holds exact-drawing state maps, three paired scoring sessions and
their held-family reducer. `prepare.py` binds 132,312 locked W1
rows and two official 24,787-row NP500 K64 slates. It scores
1,912,964 candidate-acquisition terms across the three lanes.
`controls.py` adds 513,305 exact original terms under
`replay-original/` to isolate state differences on the archived
stock score scale. Graph and metric-key cache additions use the
shared stores. `report.json` binds the inputs and paired results.
[Consumer](experiments/2026-11-28_ideate-chem_forward-tautomer-aggregation.md)

`data/tmp/issued_cell_panel_20261129/` (about 240 KiB) holds
the frozen timsTOF-first issued-list panel. `freeze.py` binds
the 2,750 ordered W1 and 154 H1 incumbent outputs and the 204
signed z_np physical owners. `owners.parquet` records exact
metric keys, acquisition strata, catalogue witnesses and null
RR for the missing z_np endpoint. `backtest.py` writes the
153 supported nominal weights and historical effects before
opening the public report. `board-backtest.json` binds both
steps and compatible mixture bounds. The H1 and incumbent
level diagnostics have separate receipts.
[Consumer](experiments/2026-11-29_ideate-chem_frozen-issued-cell-panel.md)

`data/tmp/cohort_eb_20261129/` (about 22 MiB) contains exact
archived likelihood/prior joins for H1, NP500 and both W1 source
cohorts. `prepare.py` writes separate blinded candidate,
issued-list and outcome tapes for intact and deletion runs.
`fit.py` binds the candidates before emitting posterior scores.
`evaluate.py` computes held issued ranks. `static-tilt.json`
and `full-guard.json` record the fixed synonym comparison and
complete NP500 K64 SwapGuard.
[Consumer](experiments/2026-11-29_ideate-chem_blind-cohort-empirical-bayes.md)

`data/tmp/common_null_eb_20261129/` (about 240 KiB) binds the
NP500 common-null recovery audit. `recover.py` uses exact
fixed-right pairs of two native readers, constructs 324
fixed-width synthetic owners and a 414-owner natural check,
and seals likelihood ratios before reading the outcome map.
`report.json` contains crossed absence/degradation results.
`profile_check.py` verifies constrained likelihood optima
and writes `optimization-check.json`.
[Consumer](experiments/2026-11-29_ideate-chem_common-null-absence-recovery.md)

`data/tmp/c3_issued_census_20261129/` binds the 1,146 exact
W1 C3 owner outcomes and all above-truth issued rivals across
the seven v2 lanes. `census.py` traces candidate coordinates
through signed slot-fill and wide-pool archives. The V5
proposal audit and nominal headroom are in `report.json`,
and `stage2-control.json` preserves the distinct held reference.
[Consumer](experiments/2026-11-29_ideate-chem_c3-issued-location-census.md)

`data/tmp/c3_order_20261129/` (7 MB) holds the C3 truth-versus-leader joins
for all 2,750 W1 v2 owners. `issued_all.parquet` is each issued 25 with its
channel, recomputed slot-fill `m`, and Stage-2 reader and catalogue columns
(builder `issued_all.py`). `pairs*.parquet` holds C3 truth and leader rows.
`gate_oof.parquet` and `gate_eval.json` hold the family-held promotion gate.
[Consumer](experiments/2026-11-29_c3-order_truth-vs-leader-mechanism.md)

`data/tmp/c3_membership_counterfactual_20261129/` holds
about 8 MiB of W1 v2 membership-replay receipts and scripts.
`rescore.py` binds the served catalogue, lane slates and five
boosters, producing `truth-metadata.parquet` (853 signed
truth drawings) and lane score overrides. `writer_replay.py`
replays issued ranks on the 376 original in-list losses.
The 18 KiB `writer-owner-ranks.parquet` records exact and
conditional support by QID, and `issued_report.py` produces
the paired estimate and missing-read bounds.
[Consumer](experiments/2026-11-29_ideate-chem_c3-membership-counterfactual.md)

### v7-fix catalogue-present truth locations

`tmp/retrieval_tail_20261129/` contains the 48 KiB `owners.parquet`
keyed by panel and qid, with 1,213 W1 timsTOF catalogue-present
owners and 154 H1 Orbitrap owners. `locations.py` reads the
signed incumbent issue, shelf, pool and unmasked membership
tapes. `audit.py` checks the literal competition scorer position
and weights family resamples. `held.py` compares the archived
held booster on the identical Stage-2 shelves and reads the
completed lane-0 writer replay. The JSON receipts and builders
take about 55 KiB together. The only consumer is the
[location census](experiments/2026-11-29_retrieval-tail_incumbent-locations.md).

### v7-fix public rank probes

`tmp/board_anatomy_20261129/` binds the 400 visible candidate
lists, the two private Kaggle kernel version receipts and the
watcher's status, submission IDs and conditional reach result.
`scripts.kaggle.board_rank_probe` appends one CSV transform to
archived v7-fix and inverts its rank moments. The per-query
visible CSVs total about .42 MiB. The private
`casmi-torch-v7fix-frozen` v1 dataset restores the retired
2.9 GiB wheels at the same release digest. The local upload
staging links to the frozen original files.
[Experiment](experiments/2026-11-29_board-anatomy_score-probe-design.md)

### V4 reciprocal measured isomer census

`data/tmp/ideate_system_20261128/v4-reciprocal-census.json` and
`v4-cached-reciprocal.json` record the signed V4 source, pair and held W1
counts, and exact four-cell coverage from the native Forward fold-0 profile.
The matching Python scripts bind the corpus, family/copy routing and score
tapes. The JSON reports occupy about 12 KiB on disk and create no duplicate
graph or scan store. [Census](experiments/2026-11-29_ideate-system_v4-reciprocal-isomer-census.md)

### Forward allocation replay

`data/tmp/ideate_system_20261128/forward-value-of-information.{json,tsv}`
has 84 archived W1 and NP500 query/candidate budget cells, signed source
identities, a stock margin student comparison and projected T4 costs.
The adjacent Python reducer reads the existing candidate/score tapes and
produces no new shelf or fit checkpoint.
[Allocation record](experiments/2026-11-29_ideate-system_forward-value-of-information.md)

### Copy-closed catalogue coverage

`data/tmp/absent_coverage_20261129/` retains about 11 MB of CPU-only coverage
evidence. The native and source manifests bind the signed V4 training and
copy veto, corrected corpus keys, processed-copy registry, primary database
and allowed source releases. The roster has 21,297 instrument-key rows.
The 1,408 PubChem-absent rows carry independent scan roots, family status
and per-source exact-key and same-formula results. The exceptional primary
rows and deduplicated formula tapes permit same-formula replay. Builders
`scripts.absent_coverage.audit`, `scripts.absent_coverage.catalogues` and
`scripts.absent_coverage.report`. Consumer is the local catalogue admission
and board pricing decision. [Record](experiments/2026-11-29_absent-coverage_local-catalogues.md)

### Held reciprocal Forward score tape

`data/tmp/ideate_system_20261128/forward-reciprocal-held/` retains
2,000 signed measured isomer pairs, 8,000 score cells, four checkpoint
and fold receipts, and the formula-block statistics. The compact fold
shards preserve restart progress. The scripts beside the directory
reuse the signed V4 member drawing index and frozen physical spectra.
[Scoring record](experiments/2026-11-29_ideate-system_forward-reciprocal-held.md)

### c2-next frozen top-formula order

`data/tmp/c2_next_20261129/` stores the signed V4 common slates, teacher reads
and literal held slot replays. `signed/slate-{0,1,2,3}/` binds 1,369,642
truth and rival drawings and their cross-fitted V7 posterior. The stock
Forward ledgers under `signed/forward-*/` use 9,148,096 physical terms,
then publish one score per common slate drawing. The combined slate and
Forward outputs occupy about 78 MiB. Writer token and q ledgers declare
unsupported exact rows before mining. The miner retains V4 owner coverage
and writes hard-rival margins and signed physical scan pointers. It reuses
the original fragment, peak and acquisition-condition stores. The fit
writes only the small residual head and its optimizer state. The held
target export binds the frozen top-formula hypothesis drawings, and the
CPU oracle writes literal issuer and rank outputs with no model fit.
Builders live in `scripts/c2_next/`.
[Experiment](experiments/2026-11-29_c2-next_final-order.md)

The blind `held-geometry/` artifact maps 894,130 native candidate spellings
to existing packed or shared molecule records. It carries 56,332 previously
capped draws in exact three-cut form and their existing raw observations
remain elsewhere. The map is 11.5 MB and the compressed-filesystem geometry
is 23 GiB on disk. Build with `scripts.c2_next.score --prepare-geometry`.
The same module's held scorer reads the prepared mapping and publishes an
atomic per-panel score receipt that can resume across CUDA attempts.

`held-scores/` holds the 14 MiB sealed epoch-twelve tape for 915,185
top-formula candidates from the seven W1 lanes, H1, NP500 and z_np.
`scripts.c2_next.replay` applies it to the exact frozen CPU writer and
publishes ordered literals and owner-level ranks. The separate
`scripts.c2_next.z_np` reads the archived five-formula drawing order.
Both bind a fixed checkpoint and preserve the original slot scope.

## SpecUni Tanimoto-Hard V4 Same-Formula Rival Index

`data/cache/specuni_tanimoto_hard_v4_k24/` (~37 MiB: `owner_row.npy`, `owner_mol_id.npy`,
`hard_rows.npy` `(235183, 24) int32`, `hard_tan.npy` `(235183, 24) float16`, `meta.json`)
stores the exact top-24 highest-Tanimoto (`morgan2-2048`) strictly V4-clean same-formula rivals
for all 235,183 unblocked corpus owners (from `data/e2s/isomers/fp.npy` +
`data/cache/rdkit-2026.03.3/morgan2-2048`, ZERO RDKit, 2,722,185 FP-bearing unblocked candidates).
Built by `casmi.specuni.expanded_data.build_tanimoto_hard_index` (`31.3s` wall, `0.13s` Numba mine,
`2.64 GiB` peak anon) and consumed by `V4ExpandedBagSource.load(use_tanimoto_hard=True)`
(`SpecUni v18-stepchange`, [Experiment](experiments/2026-12-01_specuni_v18-stepchange.md)).

## SpecUni Per-Model Evaluation Score Cache

`data/cache/specuni_eval_scores/` (honors `CASMI_CACHE_ROOT`; ~1–5 MiB per `(model, panel)` `.npz`)
caches per-model `score_v10_native_specuni` outputs (`rag`, `norag`, `fwd`, `p_absent`, `meta_json`)
content-addressed by `(inference_code_digest, ckpt_sha256, packed_dir+spectra_dir+slate_digest,
sidecar_digest, c1_digest, eval_cfg_sig)` so adding one new SpecUni checkpoint to an ensemble
re-scores only the new model while invalidating automatically on any input or inference code change.
Written atomically and read by `casmi.v10_native.serve.score_v10_native_specuni` (enabled by default
in `scripts/v10_native/eval_h1_np500_w1.py`, disable via `--no-model-cache`).
[Experiment](experiments/2026-12-03_makefast_specuni-serve-speedup.md)

## Reflib v2 Per-Peak Fragment & Complement Sketch Store (`q_unif`, v33)

`data/cache/reflib_v2_v10_sketches/` (`4.6 GiB`: `spec_off.npy` `11M`, `peak_mz.npy` `136M`,
`peak_in.npy` `68M`, `frag_sketch_32.npy` `2.2G` float16, `comp_sketch_32.npy` `2.2G` float16,
`peak_matched.npy` `34M` uint8, `peak_entropy.npy` `68M` float16, `meta.json`) stores basis-invariant
32-dim `r1+r2` WL CountSketch + substructure provenance + scale-free elemental fragment and complement
sketches for the top-32 fragment peaks of all `1,328,084` spectra (`285,488` molecules, `35,506,445`
peaks, `27,872,641` matched = `78.5%`) in `data/reflib_v2/`.
Built once via `scripts/v33/build_reflib_v2_v10_sketches.py --mode q_unif --max-peaks 32 --workers 8`
(8-process `forkserver` over `mol_cache()` 64-lane v10 items, `mlq 35793`, `1500.8s` wall, `5.0G` peak
anon, `0` GPU, 100% fold- and model-invariant). Consumed via zero-copy mmap (`ReflibV10SketchStore`) by
`scripts/v33/score_and_pack_v33_bilateral.py`, `scripts/v33/build_joint_bags_from_slates.py`,
`BilateralPairformerV33`, and `JointForwardPairformerV33`.
[Experiment](experiments/2026-12-11_v33_t245-af3-template-probe.md)



## Fixed development and confirmation inputs, 2026-12-11

| Path | Contents and scale | Producer and reader |
|---|---|---|
| `data/tmp/blind_replay_20261211/` | Historical predictions across 22 systems, unfiltered and stage-specific exposure counts, archive controls. 232 KiB incl `domains.json` over 2,750 W1 owners and `dev_bias_aliases.json` over 2,951 dev slates. The stage-specific masks describe 954 distinct keys. | `scripts.posterior.domains`, `scripts.v33.dev_bias_aliases`, `casmi.eval.transfer`, `scripts.v33.panel_exposure` and `casmi.eval.screen --anchors-only`. Retain with the pinned source tapes under `t235_board_transfer_20261211` and `reach_vs_order_20261211`. See [transfer](experiments/2026-12-11_board_blind-replay.md). |
| `data/tmp/rival_attention_20261211/` | 566 MiB including both groups and repaired fits. 1,808 training questions from extra_2148 and 1,012 development views from eval_1012_v13cond. The subdirectory `canonical/` shares train.npz by link, binds 500,439 raw rows to 500,305 keys and contains the corrected `fit/`, `shift/`, `signed/` releases, `selection.json` (316 KiB) and `group_inputs/` (115 MiB, 883,775 training slots plus 500,305 development slots). `groups_initial_audit.json` tracks formula support. The two 52 MiB sets of grouped fits preserve both the original and corrected runs. Use quarantine.json, leaderboard.json, intervention.json, proposal_purity.json, route_owners.json and route_audit.json to check selection and exposure before reuse. Parent fit retained to reproduce the earlier correction. | `scripts.posterior.prepare`, `prepare_groups`, `train`, `judge`, `selection`, `repair`, `quarantine`, `leaderboard`, `proposal_intervention`, `proposal_purity` and `route_audit`. [Factorial record](experiments/2026-12-11_posterior_rival-attention.md). |
| `data/tmp/v33_blind_20261211/` | 215 MiB dev shards plus split manifest and one fixed comparison declaration. 2,951 retained dev from 3,765 eligible owners. 992 reserved owners, 777 retained. Confirmation reuses source shards. | `scripts/v33/blind_split.py` binds existing `v33_joint_bags_20261211` shards, spectra and Forward hashes. `verify_blind_split.py` binds training, `confirm_pair.py` creates a single claim and publishes only a paired aggregate on success. Keep the declaration, claim and receipt together. |
| `data/tmp/v33_attribution_20261211/` | 8 KiB. Initial gradient-pair audit, 16 training questions and BF16 inference cost on four dev questions. | `scripts/v33/train_joint_v33.py` audit mode. [Arm A protocol](experiments/2026-12-11_v33_joint-forward-pairformer-factorial.md). |
| `runs/v33_joint_e2e/arm_a_20261211_{live,frozen}/` | Matched 23.85M parameter model destinations for the same 5,355 retained fold-1 owners. Checkpoint size depends on optimizer state, approx. 0.3–0.7 GiB per run. | `scripts/v33/train_joint_v33.py`. The registered comparison reads last.pt and summary.json. Only a gate-passing EMA can produce best.pt. |
| `data/tmp/transport_envelope_20261211/` | 156,703 B of aggregate order and calibration diagnostics over 22 archive releases. | `casmi.eval.transport` writes report.json and within.json for [transport](experiments/2026-12-11_board_transport-envelope.md). |
| `data/tmp/paired_deltas_20261211/` | 873,357 B for 22 releases and 231 unordered pairs, plus 4 intervention tapes in the source archive. | `casmi.eval.deltas` reads t235 and W1 to produce report.json and interventions.json. [Backtest](experiments/2026-12-11_board_paired-deltas.md). |
| `data/tmp/v33_masked_20261211/inputs/` | 3.2 MiB. 845 opaque raw bags, 2,053 scans, test.parquet plus catalogue.json, references.json, audit.json. Parent entropy_profile.json records 30 scan timings. | `scripts.v33.masked_policy` builds, `scripts.v33.masked_replay` verifies, issues and compares. [Protocol](experiments/2026-12-11_v33_masked-policy.md). |
| `data/tmp/discovery_20261211/` | 2,087,189 B in w1-offers/ by ordered acquisition, 99,508 B in writer_complement.json and 26,243 B in writer_order.json. Total 851 MiB including the studies below. Projected raw-v5-clean/ inference assets 878,495,477 B with 236,182 permitted donors. | `scripts/discovery/{writer_offers,writer_complement,writer_order,prepare_blind,audit_blind}.py`, `issue_blind.py` and the independent grader. [Writer study](experiments/2026-12-11_discovery_writer-complement.md). |
| `data/tmp/discovery_20261211/` raw proposals | 13,490 proposals in raw-v5-offers/ (436,149 B), 3,925,782 B cached proposal features, raw-v5-grade.json (31,496 B), v5-draws/ receipt and routes (81,175 B), projection-823fd0f5.py (14,985 B) and three exposed IDs under judge-only/. The grade and exposure flags stay outside inference. | `scripts.discovery.resolve_blind`, `prepare_writer_features`, `writer_uniform`, `exposure_mask`. `casmi.v33.writer_union` reads verified draws for [paired replay](experiments/2026-12-11_discovery_arbiter-issue.md). |
| `data/tmp/discovery_20261211/` ranking | arbiter.json and arbiter_sensitivity.json (126,468 B), arbiter_issue/ (1,500 B portable weights and 3,510 B report). choice_observations.npz (3,737,966 B for 34,615 alternatives), choice.json, choice_attribution.json (762,416 B), anchor.json, anchor_diagnose.json (1,699,904 B) and incumbent_{native,transfer,terms,permutation}.json (415,683 B). | `scripts.discovery` modules for [arbitration](experiments/2026-12-11_discovery_writer-arbitration.md), [conditional choice](experiments/2026-12-11_discovery_choice.md), [anchoring](experiments/2026-12-11_discovery_anchored-writer.md) and [incumbent interventions](experiments/2026-12-11_discovery_incumbent-transfer.md). No scoring-time access to the graded tapes. |
| `data/tmp/discovery_lineage_20261211/` | 1,485,938 B of signed ownership, role, drawing and support tables, release and summary. 845 development owners. 213,992 eligible measured owners (1,350,268 spectra), 213,990 donors, 217,719 teachers (1,399,417 spectra), 2,180,026 prior and 503,231 simulated targets. | `scripts/discovery/lineage*.py`. Use `scripts.discovery.lineage_release.resolve()` only for training custody. Refit the simulator and rebuild the evidence and indices for a [disjoint refit](experiments/2026-12-11_discovery_writer-lineage.md). No serving feature. |
| `data/tmp/acquisition_shift_20261211/` | 580 KiB of weights and three reports. 845 development owners and a visible 400-query training-copy control. | `casmi.eval.acquisition` and `acquisition_replay` for [source stress tests](experiments/2026-12-11_board_acquisition-shift.md). |
| `data/tmp/isomer_evidence_20261211/report.json` | 17,108 B, 308 historical rank losses and 90 same-formula catalogue rival pairs. | [Reciprocal evidence audit](experiments/2026-12-11_v33_isomer-evidence.md), aggregate counts only. |
| `data/tmp/v33_training_slates_20261211/` | 105 MiB of inputs, plan.json and cost_sample.json. 6,810 fold-1 owners, 15,322 raw scans, 14,980 after scan packing. The 96-owner profile subset is for resource accounting only. | `scripts.v33.training_slates`, `profile_training_export` and the raw serving pipeline. [Policy](experiments/2026-12-11_v33_training-slates.md). Use the acquisition guard before fitting. |
| `data/tmp/v33_augment_acquisitions_20261211/` | 16 MiB of provenance, eligibility and control/augmented raw inputs. 6,689 eligible owners with 3,951 additional recordings. | `scripts/v33/augment_acquisitions*.py` and [paired export](experiments/2026-12-11_v33_augment-acquisitions.md). Only eligible nonempty shards are trainable. Retain every owner in the reach report. |
| `data/tmp/v33_ion_pairs_20261211/` | 592 KiB, pairs.parquet and pairs.json for 16,850 measured pairs. teacher.json (20,096 B), teacher.npz (20,276 B) and teacher_control.json (6,478 B). | `scripts.v33.ion_pairs`, `ion_teacher*` and `scripts.discovery.frontier_ions`. [Training-only diagnostic](experiments/2026-12-11_v33_ion-teacher-fit.md). |
| `data/tmp/v33_frozen_20261211/` | Temporary, anonymous backing file, no cross-process state. Provision up to 90 GiB for 5,355 whole training slates. | `casmi.v33.frozen_grid` stores and checks evidence before the trainable bridge. [Cost and exactness tests](experiments/2026-12-11_v33_frozen-reuse.md). |
| `data/tmp/historical_exposure_20261211/` | 183,413 B, ledger.parquet, inventory.json, comparisons.json and decision.{json,parquet}. Training and decision participation over all 845 W1 owners, including null labels. | `scripts.discovery.historical_exposure{,_stats,_decision}` and `casmi.eval.screen`. [Provenance](experiments/2026-12-11_discovery_historical-exposure.md). Judge only. |
| `data/tmp/paired_forecast_20261211/` | 546,779 B, report.json and odds.json. 22 historical releases, 231 contrasts. | `casmi.eval.forecast` and `casmi.eval.forecast_odds` reproduce [historical sensitivity](experiments/2026-12-11_board_odds-transfer.md). |
| `data/tmp/cumulative_screen_20261211/` | 131,356 B immutable posterior.json for 118 contrasts on 845 owners in 581 families, history.sqlite initially 81,920 B, grows with successful grades. No per-owner grade in the journal. | `scripts.posterior.seed_screen` initializes a fresh installation. `casmi.eval.cumulative` reads and appends. [Simultaneous intervals](experiments/2026-12-11_board_cumulative-screen.md). |
| `data/tmp/loss_atlas_20261211/` | 1,284,668 B report.json, report_slices.json and channel.json. Fixed development grades over 845 plus separate 167 overlap views. | `scripts.discovery.loss_atlas`, `channel_limit` and `render_atlas` for the [interactive report](reports/loss-atlas-2026-12-11.html). The first two aggregate snapshots are content-pinned. |
| `data/tmp/discovery_20261211/` incidence and source decisions | 875,525 B incidence.json and incidence_resample.json. 5,089,563 B leader_channel*.json and leader_channel_writer.npz with spelling, vocabulary coverage and controls on 34,615 alternatives and 236,182 permitted donors. | `scripts.discovery.incidence`, `incidence_resample`, `leader_channel_writer` and related `leader_channel_*` scripts for [source ordering](experiments/2026-12-11_discovery_leader-channel.md). [Site placement](experiments/2026-12-11_discovery_site-choice-issue.md) also populated 2,671 shared canonical-key lookups. |
| `data/tmp/discovery_upstream_loss_20261211/` | 332,364 B owners.parquet, report.json and repeats.json for historical 1,012 views and 58 repeated NP acquisitions. | `scripts.discovery.upstream_loss{,_physics,_repeats}` for the [support audit](experiments/2026-12-11_discovery_upstream-loss.md). |
| `data/tmp/discovery_far_panel_20261211/` | 14,870,062 B. 739 owners in 599 groups, 1,398 scans. 159 natural absences, 324 hidden and 256 controls. Query and placebo arms, isolated 4,492-owner training tables, 209,484 measured eligibility map. Reuses shared Murcko cache with 904 additional lookups. | [Build and independent run commands](experiments/2026-12-11_discovery_far-panel.md) via `scripts.discovery.far_panel*`. No timsTOF cases. Neither judge nor eligibility maps are inference inputs. |
| `data/tmp/v33_ion_pairs_20261211/` direction extension | direction.json (101,982 B), direction.npz (103,690 B), direction_fit.json (57,848 B), direction_fit.npz (149,326 B). Same 16,850 measured pairs. | `scripts.v33.ion_direction*` and `scripts.discovery.ion_transfer*`. [Directional training](experiments/2026-12-11_v33_ion-direction.md). |
| `data/tmp/ion_transfer_20261211/` and `data/tmp/ion_residual_20261211/` | 21,294 B support.json, scores.json, depth.json plus 20,064 B report.json, 536 eligible pairs. | `scripts.discovery.ion_transfer`, `ion_transfer_depth` and `ion_residual` for [finalist challenges](experiments/2026-12-11_discovery_ion-residual.md). Aggregate diagnostics only. |
| `data/tmp/v33_training_slates_20261211/cost_profile.json` | 2,671 B timing and resource summary, 96 owners. | `scripts.v33.profile_training_export run`, [cost profile](experiments/2026-12-11_v33_training-slates.md), no reusable slates. |
| `data/tmp/discovery_20261211/{direct_issue,leader_issue}/` | 16,137 and 34,205 B. Four frozen coefficient packets and a report per issuer. Panel and library folds on 845 or 839 owners. | `scripts.discovery.direct_issue_verify` and `scripts.discovery.leader_issue_verify`. Portable [Direct](experiments/2026-12-11_discovery_direct-issue.md) and [pooled-price](experiments/2026-12-11_discovery_leader-issue.md) order replay. |
| `data/tmp/decision_refit_20261211/` | 294,759 B. report.json and audit.parquet cover 845 owners, 582 fit logs including the pooled replay and 581 family omissions. | `scripts.discovery.decision_refit` for the [historical decision comparison](experiments/2026-12-11_discovery_decision-refit.md). |
| `data/tmp/shortlist_20261211/` | 72,965 B. report.json and omitted.parquet for 845 owners and 24 omitted keys. | `scripts.discovery.shortlist` and `shortlist_audit`, [search tail](experiments/2026-12-11_discovery_shortlist.md). |
| `data/tmp/discovery_precursor_rescue_20261211/` | 51,017 B. controls.json, report.json, keys.json and aliases.json for 845 owners and extended catalogue checks on 14 high-error public controls. | `scripts.discovery.precursor_rescue` and `precursor_rescue_keys`, [mass intervention](experiments/2026-12-11_discovery_precursor-rescue.md). |
| `data/tmp/v33_matched_numerics_20261211/k_grad_numerics.json` | 5,244 B. Two development bags, two evaluation modes at fixed 35964 weights. | `scripts/v33/submit_35964_numerics.sh`, [numerical audit](experiments/2026-12-11_v33_matched-k-grad-numerics.md). |
| `data/tmp/v33_reciprocal_score_20261211/report.json` | 12,028 B. 35 pairs and four treatments on common candidate graphs in 35964 development. Aggregate only. | `scripts/v33/reciprocal_score.py`, [paired response](experiments/2026-12-11_v33_reciprocal-score.md). |
| `data/tmp/discovery_far_proposer_20261211/` | 25,097,178 B baseline. parts.parquet, index.json, paired issued predictions and grade.json. 4,492 allowed fit owners and 739 development queries. | `scripts.discovery.far_proposer_{grammar,run,judge}` for [donor assembly](experiments/2026-12-11_discovery_far-proposer.md). |
| `data/tmp/v35_pooled_terms_20261211/report.json` | 124,490 B. Source coverage on 34,615 retained proposals and 26 anonymous pair explanations from 845 development owners. | `scripts.v35.pooled_terms` writes and `scripts.v35.pooled_terms_summary` reads the [V34 pool attribution](experiments/2026-12-11_v35_pooled-terms.md). |

## V34, V35 and discovery evidence, 2026-12-11

Use these inventories as part of the registry. They bind row populations, builders, consumers, receipts and measured logical bytes. The physical projection is shared between the V34 and V35 comparison menus. Every new slate needs its own valid evidence.

* [V34 artifacts](reports/v34-artifacts-2026-12-11.md) cover the matched response network, Direct grids, attribution and current raw reader. The original zero-domain and corrected instrument grids have different meanings.
* [V35 artifacts](reports/v35-artifacts-2026-12-11.md) cover the anonymous measured choice grids, training, preregistered predictions, judges, uncertainty, ambiguity controls, transfer and censored training-only retrieval. The latter retains 469,645 rows for 1,505 owners and omits uncertified rivals from every list.
* [Discovery artifacts](reports/discovery-artifacts-2026-12-11.md) cover raw proposals and ballots, role isolation, search and cost proofs, compact source controls and the 845-owner system comparison. The exact audit of the 61 misses added only missing spellings to the shared MetricKeys cache.
* `data/tmp/v35_nested_20261211/{fit,held}/` has five files, 2,351,343 bytes. [Trainer](../scripts/v35/nested_train.py) uses the original uniform V35 fit grid for 27,292 acquisitions. [Issuer](../scripts/v35/nested_issue.py) freezes all 29,448 positions for 6,408 scans. [Judge](../scripts/v35/nested_grade.py) verifies hidden positions and compares reveal policies on component zero. Weights, two receipts, scores.npz and grade.json are retained. No deployment or reserve claims.

These supplements describe the same outputs as any earlier inline entries with identical paths. Count each file once.

## Standalone catalogue inverse and conditional writing

[Refit and release artifacts](reports/refit-artifacts-2026-12-11.md) cover the physical split, priors, per-scan inputs, early refits and deployment tests. The additional signed products below live under `data/tmp/`. Builder and reader names are modules under `scripts/discovery/`. A directory includes its receipts and retained child files. All sizes are bytes. The training role has 70,902 owners and 424,020 scans. Receiver means 18,038 owner-disjoint TRAIN queries with 106,004 scans, supplied composition and zero RR for 446 absent answers. Historical lists use a different [protocol](validation.md#single-inverse-and-de-novo-search). Multiple rows in a weights file are separate experiments with separately scored outputs.

| Directory | Bytes | Rows and purpose | Builders → consumers |
|---|---:|---|---|
| `discovery_catalogue_replay_20261211/` | 23,945,267,297 | 20,785,817 distinct indexed structures, 88,171,434 query positions | `catalogue_replay_issue → catalogue_replay and all catalogue issuers` |
| `discovery_continuous_spectra_20261211/` | 399,603,319 | FIT and receiver, interpolated fragment and loss bins | `continuous_spectra_issue → round_fit, round_grade_issue` |
| `discovery_view_spectra_20261211/` | 590,378,619 | FIT paired measurement views | `view_spectra_issue → round_fit, challenge_fit` |
| `discovery_round_fit_20261211/` | 543,360,561 | Six independent FIT networks | `round_fit → round_grade_issue` |
| `discovery_round_grade_20261211/` | 2,483,603,181 | Receiver scores, positions and grade for the round controls | `round_grade_issue → round_grade and rotation_grade` |
| `discovery_round_diversity_20261211/` | 436,777 | Historical dependence analysis on receiver lists | `round_diversity → diagnostic only` |
| `discovery_rotation_support_20261211/` | 10,641,616,370 | 9,220,484 added packed drawings for 9,808,756 distinct negatives | `rotation_build and rotation_plan → rotation_inputs` |
| `discovery_rotation_fit_20261211/` | 182,337,743 | Two FIT networks with changing catalogue negatives | `rotation_fit → rotation_grade_issue, unified_projection` |
| `discovery_rotation_grade_20261211/` | 713,869,226 | Two full receiver tapes, ranks and summaries | `rotation_grade_issue → rotation_grade, challenge_grade, unified_grade` |
| `discovery_inverse_live_20261211/` | 168,824,246 | 845 archived groups, 2,053 scans, 34,615 positions and 88,562 others. Includes the 11,163-record fingerprint overlay | `inverse_live_inputs, inverse_live_issue and inverse_live_rotate → inverse_live_grade, challenge_live, mass_live` |
| `discovery_inverse_writer_20261211/` | 454,376,045 | 79 small CHNO receivers with known inventory | `inverse_writer and inverse_writer_score → inverse_writer_grade` |
| `discovery_inverse_writer_absent_20261211/` | 3,959,235,557 | 446 receiver misses, 392,689 donor fragments and 1,187,105 exact products | `inverse_writer_absent* → inverse_writer_comp* and unified_projection` |
| `discovery_inverse_cross_20261212/` | 2,532,344 | 845 exposed owners on retained positions | `inverse_cross → comparison and attribution` |
| `discovery_challenge_fit_20261212/` | 974,592,023 | Five training variants on FIT | `challenge_fit → challenge_issue and challenge_live` |
| `discovery_challenge_grade_20261212/` | 1,776,291,132 | Five full receiver rankings | `challenge_issue → challenge_grade, adaptive_grade` |
| `discovery_challenge_live_20261212/` | 39,802,962 | 845 owners on retained and extended lists, controlled precision and context interventions | `challenge_live, challenge_live_adaptive, challenge_live_{pack,perturb,precision} → corresponding grades and mass_live` |
| `discovery_exchange_read_20261212/` | 224,463,037 | 804 unique endpoints of the 169 and 438 pair sets | `exchange_roster and exchange_read → exchange_scale and paired audits` |
| `discovery_recurrence_spectra_20261212/` | 550,326,337 | FIT and receiver, additional weak repeated ions | `recurrence_spectra_issue → adaptive_fit and adaptive_issue` |
| `discovery_adaptive_fit_20261212/` | 2,724,190,797 | Five FIT networks, including Structure | `adaptive_fit → adaptive_issue, challenge_live_adaptive and join_proposals` |
| `discovery_adaptive_grade_20261212/` | 1,776,322,837 | Five full receiver tapes, rank counts and grades | `adaptive_issue → adaptive_grade, join_grade and mass_grade` |
| `discovery_unified_writer_20261212/` | 4,648,956,490 | 1,024 indexed and 446 absent receivers. Original 1,397,206 slots, signed graph inventory, judgments and 22,758 decisive comparisons | `unified_projection, unified_menus and unified_writer → unified_grade, unified_conditional, unified_opportunity*, join_fixed and join_decisions` |
| `discovery_unified_swap_20261212/` | 8,505,833 | 411 receivers, 624 directed swaps, 987,757 scored slots | `unified_swap → unified_swap_grade` |
| `discovery_counterjoin_20261212/` | 314,299,437 | 70,902 FIT owners, 105,255 reciprocal pairs, 207,520 physical negatives | `counterjoin_vocab and counterjoin_issue → counterjoin, join_fit, join_decisions` |
| `discovery_join_fit_20261212/` | 1,199,244,583 | Three independent exchange objectives on FIT | `join_fit → join_issue and join_proposals` |
| `discovery_join_grade_20261212/` | 1,066,619,785 | Three full receiver tapes and the Structure reference axis | `join_issue and catalogue_trial → join_grade and join_fixed` |
| `discovery_join_proposals_20261212/` | 4,688,345,896 | 1,470 owners per policy. Structure 1,378,003 positions, both 1,382,370. Fixed prices retained, two scratch fragment matrices retired | `join_{proposals,graphs,prices,proposal_audit} → join_fixed and join_decisions` |
| `discovery_join_fixed_20261212/` | 11,191,446 | Two score rows on the original 1,397,206 positions, 2,940 probes and immutable links to two other rows | `join_fixed → join_decisions` |
| `discovery_join_decisions_20261212/` | 1,151,253 | 1,470 physical decisions under fixed and fresh offers | `join_decisions → decision and reach audits` |
| `discovery_mass_grid_20261212/` | 263,587 | 32,767 boundaries from 69,648,363 FIT peaks | `mass_grid_issue → mass_grid and mass_spectra_issue` |
| `discovery_mass_spectra_20261212/` | 391,697,973 | FIT and receiver with the seven other channels unchanged | `mass_spectra_issue → mass_fit, mass_issue and overlap diagnostics` |
| `discovery_mass_fit_20261212/` | 1,199,242,711 | Three independent networks with crossed observation and loss changes | `catalogue_fit and mass_fit → mass_issue, mass_live` |
| `discovery_mass_grade_20261212/` | 1,066,635,181 | Three full receiver tapes and six paired contrasts | `mass_issue → mass_grade` |
| `discovery_mass_live_20261212/` | 11,151,606 | 845 historical acquisition groups with m/z overlays and 123,177 positions | `mass_live_inputs and mass_live → mass_live_grade` |
| `discovery_raw_gate_20261212/` | 44,043 | 18,038 selected receiver bags and 845 historically exposed acquisition groups | `raw_gate, raw_gate_shift, raw_gate_center → opt-reach audit` |
| `discovery_prefix_coverage_20261212/` | 1,390,957 | 1,470 Structure cases, coverage of two ranked prefixes and calibrated policies | `prefix_coverage → prefix_bound and opt-decision audit` |

### Held-family ion and site comparisons

All paths below are under `data/tmp/`. Candidate ordinals and the role, measurement and checkpoint pins in each receipt are part of the key. These are development products.

| Directory | Bytes | Rows and scope | Builder → consumers |
|---|---:|---|---|
| `discovery_rel_ions_20261212/` | 550,690,159 | 70,902 FIT and 18,038 receiver, up to 96 intact tuples | rel_ions_issue → rel_reader_data, rel_live, analog_memory |
| `discovery_rel_bank_20261212/` | 14,838,632,287 | 12,878,597 new representatives, 18,957,197 shared, 69,112 witnesses | rel_bank_issue, rel_bank_witness → rel_bank, rel_issue |
| `discovery_rel_oof_20261212/` | 800,632,994 | Two disjoint family-complement fits routing 70,902 queries | rel_oof, rel_oof_train → rel_issue_oof |
| `discovery_rel_issue_20261212/` | 1,535,398,495 | 360,990,403 FIT scores, 11,098,728 kept FIT and receiver positions | rel_issue_oof, rel_issue → rel_issue_grade, rel_reader_data |
| `discovery_rel_sites_20261212/` | 3,135,291,974 | 6,079,775 FIT and 1,966,450 receiver graphs including pad, with indices | rel_site_inputs → rel_reader_data |
| `discovery_rel_reader_20261212/` | 78,779,386 | Three full 12-pass fits, 70,902 decisions and five 18,038-query score rows | rel_reader_fit, rel_reader_issue → rel_reader_grade, rel_switch, rel_live |
| `discovery_rel_reader_grade_20261212/` | 804,316 | All 18,038 and conditional exposure tests | rel_reader_grade → rel_reader_contact |
| `discovery_rel_switch_20261212/` | 28,229,922 | Three 18,038 × 128 rows with 12,750 exchanges | rel_switch → rel_switch_grade |
| `discovery_rel_live_20261212/` | 21,423,217 | 845 exposed, 2,053 scans, 34,615 slots, 430 extra drawings, five rankings | rel_live_inputs, rel_live_shift, rel_live_vocabulary → rel_live, rel_live_grade |
| `discovery_rel_live_swap_20261212/` | 210,686 | 646 exchanges and 199 unchanged controls on 34,615 scores | rel_live_swap → rel_live_swap_grade |
| `discovery_rel_sites_wide_20261212/` | 2,623,395 | 4,739 expanded graphs, 34,615 scores and 845 nulls | rel_sites_wide → rel_sites_wide_issue, rel_sites_wide_grade |
| `discovery_rel_completion_20261212/` | 947,315,777 | 1,470 owners × three equal 1,378,003-position policies, 569,935 additional graphs | rel_completion_caps, rel_completion_issue, rel_completion_prices → rel_completion_grade |
| `discovery_rel_completion_density_20261212/` | 18,878,348 | 1,704,040 distinct drawings across original and conditioned policies | rel_completion_density → rel_completion_density_grade |

### Conditional transfer and raw search

Paths below are under `data/tmp/`. For real inference all catalogue structures must remain addressable independently of the measured test queries.

| Directory | Bytes | Rows and scope | Builder → consumers |
|---|---:|---|---|
| `discovery_transfer_prior_20261212/` | 79,938,758 | Twelve public attributes for 11,098,728 FIT and receiver positions plus 34,615 historically masked offers | transfer_prior_issue, transfer_prior_history → transfer_fit, transfer_issue |
| `discovery_transfer_residual_20261212/` | 255,393,718 | Conditional statistics over 1,790 ion cells and 16,384 codes, four joint or ablated fits, six rank rows on 18,038 and 845 | transfer_fit → transfer_issue, observed_transfer |
| `discovery_transfer_grade_20261212/` | 4,471,979 | Two full grade receipts with paired and contact diagnostics | transfer_grade, transfer_grade_metrics → conditional transfer evaluation |
| `discovery_observed_bank_20261212/` | 18,186,593,327 | All 90,446,124 catalogue representatives, 9,216-bit presence in signed compressed tiles | observed_bank_issue → observed_bank, observed_bank_io, observed_issue |
| `discovery_observed_search_20261212/` | 122,353,338 | Original row IDs, true measured projections and hypothesis routes for history 845, visible test 400 and upstream 1,438 | observed_search, observed_search_prospective → observed_search_grade, observed_bank, observed_issue |
| `discovery_trajectory_20261212/` | 2,276,313,589 | Three optimizer or support treatments on 70,902, all 88,171,434 receiver placements and 845 historical menus | trajectory_weights, trajectory_fit, trajectory_post, trajectory_issue, trajectory_live → trajectory_grade, trajectory_live_grade |
| `discovery_rel_rewire_20261212/` | 105,000,227 | Chemical contexts for 1,966,449 indexed and 1,704,040 generated drawings | rel_completion_rewire → rel_completion_rewire_grade, rel_completion_search_grade |
| `discovery_rel_search_mass_20261212/` | 1,736,442,009 | 2,494 searches with fresh physical projection of 964,408 drawings | rel_completion_search → rel_completion_search_issue, rel_completion_search_prices, rel_completion_search_grade |
| `discovery_rel_source_calibration_20261212/` | 2,947,475 | 2,494 source and reach assessments with 28 training complements | rel_completion_calibration → rel_completion_calibration_grade |
| `discovery_prospective_raw_20261212/` | 29,355,287 | 1,477,545 raw ordinals, 274,194-owner closure, 1,438 development queries, 9,673 scans, contact masks and separate answers | prospective_frame, prospective_families, prospective_export, prospective_audit, prospective_screen, prospective_counts → prospective, prospective_judge, prospective_masks, observed_search |
| `discovery_observed_issue_20261212/` | 4,047,726,702 | Three policies, complete historical, rehearsal and prospective raw projections, portable Structure parameters and runtime | observed_issue → observed_issue_rank, observed_issue_grade, observed_runtime, observed_transfer |
| `discovery_observed_transfer_20261212/` | 422,975,529 | Frozen conditional terms on all three observed menus, two transports and raw decisions | observed_transfer_inputs, observed_transfer_issue → observed_transfer_grade, observed_transfer_shift |
| `discovery_ion_bridge_20261212/` | 4,571,503,499 | FIT and receiver cut intervals, both side bit masks and measured hits on the released menus | ion_bridge_source, ion_bridge_issue → ion_bridge, cleavage_fit, analog_memory_local |
| `discovery_ion_bridge_live_20261212/` | 27,465,756 | 34,615 historical positions, 540,023 cuts, 594,756 matches | ion_bridge_live → cleavage_fit, cleavage_issue, cleavage_grade |
| `discovery_cleavage_base_20261212/` | 73,176,462 | Two fixed energy offsets and outside probabilities on the 70,902 × 128 FIT menus | cleavage_base_issue → cleavage_base, cleavage_fit |
| `discovery_observed_sites_20261212/` | 2,497,787,572 | Native atom and bond fields on 90,821,723 physical catalogue drawings | observed_sites_build → observed_sites, observed_bridge, observed_bundle |
| `discovery_observed_bridge_20261212/` | 669,017,379 | History and prospective raw policy union with measured hit intervals | observed_bridge_issue → observed_bridge_verify, physical order tests |
| `discovery_observed_bundle_20261212/` | 24,306,682,236 | 90,821,723 drawings, smiles, identity and public index with 22,923,553,991-byte reflinked deployment bundle and 400 rehearsal outputs | observed_bundle_build, observed_bundle_stage → observed_bundle_check, observed_bundle_gpu |
| `discovery_cleavage_reader_20261212/` | 50,695,182 | 70,902 FIT conditional likelihood optimization and 5 sealed comparisons on 18,038 and 845 menus | cleavage_fit → cleavage_issue, cleavage_grade |
| `discovery_cleavage_grade_20261212/` | 4,703,793 | 2 sealed grade receipts with signatures, contact and coverage diagnostics | cleavage_grade → ordered evidence comparison |
| `discovery_prospective_cover_20261212.npy` | 274,322 | Denial flag for each of 274,194 owner IDs, independent of score or selection | prospective_cover_issue → reference donor filtering |
| `discovery_prospective_library_cover_20261212.npy` | 414,029 | Denial flag for each of 413,901 open reference IDs | prospective_cover_issue → training supplement filtering |
| `discovery_raw_references_20261212/` | 58,911,056 | Inference-only 845 history, 400 visible and 1,438 FIT-control inputs with 824,677 screened scan pairs after physical masks, 10 ppm and same-key source veto | raw_references_library, raw_references_match, raw_references → raw_references_tokens, raw_references_grade |
| `discovery_trajectory_tied_20261212/` | 2,483,923,051 | Three 100,164,608-parameter checkpoints, each two fixed BF16 contexts, 18,038 complete searches and 845 historical menus | trajectory_tied_fit → trajectory_tied evaluation |
| `discovery_cleavage_audit_20261212/` | 326,216,749 | 22 frozen physical interventions, count channels, sensitivity probes, 18,038 + 845 | cleavage_audit → physical attribution |
| `discovery_observed_cleavage_20261212/` | 17,370,714 | Isotope, carrier and declared interpretations of 845 and 1,438 raw queries | observed_cleavage_issue → observed_cleavage_grade |
| `discovery_observed_early_20261212/` | 1,792,742,864 | 300,983,481 exposures in three populations, 66,439,031 distinct | observed_early_table, observed_early_issue → observed_early_release, observed_early_grade |
| `discovery_context_reader_20261212/` | 89,542,508 | Four FIT conditional models and nine decision arms, 18,038 and 845 | context_fit, event_fit → context_issue, event_issue |
| `discovery_context_grade_20261212/` | 2,750,705 | Two complete grade reports with within-class and exact alias evidence | context_grade → endpoint and memory tests |
| `discovery_analog_memory_20261212/` | 1,281,935,767 | 70,902 and 18,038 measured donor assignments, 12 whole and 9 local responses, controls and conditional ratio tests | analog_memory_issue, analog_memory, analog_memory_local → analog_memory_balance, context_fit |
| `discovery_analog_raw_20261212/` | 646,389,221 | Raw signed analogue evidence with local anchors, placement and counterfactual location prices | analog_memory_raw, analog_memory_historical, analog_memory_sites, analog_counterfactual → context_issue and local edits |
| `discovery_raw_references_alternate_20261212/` | 18,626,445 | Inference-only 1,438 exposed inputs joined to 267,067 measured pairs under the custodian's source and contact masks, 9,203 admitted owner-identity edges | raw_references_alternate → raw_references_tokens, raw_references_grade |
| `discovery_reference_odds_20261212/` | 59,248,806 | 36 FIT-only conditional parameters, full physical reference updates on 845 historical, 400 visible and two views of 1,438 exposed owners, signed order receipts and exposed comparison | reference_odds_fit, reference_odds_issue → reference_odds_grade |
| `discovery_analog_anchors_20261212/` | 273,691,164 | Donor anchor evidence on supplied compositions | analog_memory_anchors → analog_memory_anchor_grade |
| `discovery_bridge_channel_20261212/` | 58,026,662 | K1 products conditioned on measured carriers, isotopes and assignments | observed_bridge_channel_issue → observed_bridge_channel_release |
| `discovery_cleavage_opportunity_20261212/` | 176,480,602 | Exposure corrections at fixed chemistry | cleavage_opportunity → score sensitivity |
| `discovery_cleavage_two_pack_20261212/` | 3,908 | Event packing and decoding profiles | cleavage_two_pack → K2 cost check |
| `discovery_composition_anatomy_20261212/` | 395,789 | Aggregate history, prospective and visible inputs | observed_search_anatomy → upstream losses |
| `discovery_composition_evidence_20261212/` | 683,942,059 | Physical composition updates before catalogue truncation | observed_search_chemistry, observed_search_issue, observed_search_fit → observed_search_rank, observed_search_assess, observed_search_parity |
| `discovery_event_grade_20261212/` | 32,893,331 | Sealed scores re-read for 18,038 and 845 including opportunity decomposition | event_grade → paired family intervals |
| `discovery_external_prior_20261212/` | 3,164,542 | 247 admissible owners, 508 scans, 215 groups | external_prior_family, external_prior_copy, external_prior_attribution, external_prior_issue, external_prior_coverage → external_prior_release.load |
| `discovery_ion_hazard_20261212/` | 88,560,954 | Four physical models on 70,902 FIT, scores on 18,038 and 845 | ion_hazard_fit → ion_hazard_issue, event_grade |
| `discovery_ion_two_cut_20261212/` | 10,437,663,967 | 891,569,028 two-boundary assignments | ion_two_cut_catalogue, ion_two_cut_issue → ion_two_cut.load |
| `discovery_motif_20261212/` | 3,206,096,682 | 18,957 FIT group bit priors, two supervised models and paired outcomes | motif_bank, motif_inputs, motif_fit → motif grades and diagnostics |
| `discovery_multiplex_transfer_20261212/` | 28,237,802 | Isolated source ambiguity study with separate veto | prospective_transfer_guard → multiplex_transfer |
| `discovery_novel_witness_20261212/` | 7,365 | Aggregate reverse-edit support on 238 historical and 89 raw natural absences | novel_witness → proposal coverage audit |
| `discovery_observed_anatomy_20261212/` | 114,998,384 | Per-stage losses on observed menus | observed_anatomy → search and calibration diagnostics |
| `discovery_observed_context_20261212/` | 61,252,481 | 845 and 1,438 observed decisions | observed_context → calibrated site comparisons |
| `discovery_observed_event_20261212/` | 482,832,388 | 1,438 + 845 decisions incl native overlay, K2, yield, withheld and orbit, across late/early policies as applicable | observed_event, observed_event_direct → observed_event_grade, observed_overlay_grade, observed_event_direct_grade, observed_yield_grade |
| `discovery_observed_fast_20261212/` | 3,723 | Visible-400 numerical guard and cost report | observed_fast_run → observed_fast_verify |
| `discovery_observed_physical_20261212/` | 22,982,642,177 staged | Portable single-model package, 400 visible inputs, independent predictions | observed_physical_stage → observed_physical_check, observed_physical_runtime |
| `discovery_observed_physical_early_20261212/` | 231,546,192 | Matched 128 after early evidence on raw roles | observed_physical_early, observed_physical_products_issue → observed_physical_products_grade |
| `discovery_observed_two_channel_20261212/` | 451,919,493 | K2 for both late and products menus on raw history and prospective | observed_two_channel_issue → observed_two_channel_verify, observed_two_channel.load |
| `discovery_path_reader_20261212/` | 79,096,609 | Independent and posterior-conditioned K2 fits and scores for supplied and historical roles | path_reader_fit → path_reader_issue, event_grade |
| `discovery_prospective_capacity_20261212/` | 2,513,580 | Transitive contact and admission statistics | prospective_capacity → prospective_custody |
| `discovery_prospective_transport_20261212/` | 412,272 design | Custodian-only 751 disjoint units in two sealed panels | prospective_seal → prospective_judge |
| `discovery_prospective_{c1_cover,inference_cover}_20261212.npy` | 414,029 each | 413,901 library identities with policy-specific denial masks | prospective_c1_cover, prospective_policy_cover → allowed inference |
| `discovery_prospective_{c1_scans,external_scans}_20261212.npy` | 2,579,841 each | Scan-level exclusions for measured and supplementary references | prospective_c1_scans, prospective_supplemental → reference guard |
| `discovery_prospective_all_nonfit_cover_20261212.npy` | 274,322 | 274,194 owner roles in denial bitmap | prospective_transfer_guard → supplemental masks |
| `discovery_raw_references_grade_20261212.json` | 167,180 | Exposed opportunity and precision read | raw_references_grade → reference terms |
| `discovery_rel_raw_completion_20261212/` | 2,371,639,200 | Raw written graphs at conditional physical prices, retained after 39367 | rel_completion_raw_identity, rel_completion_raw_emit → rel_completion_raw_grade, rel_completion_raw_hazard_rank, rel_completion_raw_k2_{data,price,rank,grade} |
| `discovery_trajectory_ladder_20261212/` | 6,504,000,690 | 88,171,434 scored offers and signed FIT and receiver sparse physical trajectories | trajectory_ladder_fit_build, trajectory_ladder_receiver_build → trajectory_ladder_fit, trajectory_ladder_issue, trajectory_ladder_grade |

The oriented site extension under `discovery_analog_raw_20261212/sites/` adds 11 MiB for 5,850 history and 10,468 prospective pairings via `analog_memory_sites.load`. The writer lazily persists canonical drawings keyed by certificate in `data/cache/rdkit-2026.03.3/completion_drawings_v1/` via `inverse.completion_raw_export.literals` (17,525,548 bytes before shifted generation). 38891 added 137,757 values to `murcko_scaffolds_stereo_free` via `external_prior_scaffolds.fill` (24,464,452 bytes total). 38901 added 60,213 `skeletons_certificate-v2` values (920,322,070 bytes total) for the same exclusion check.
| `discovery_reference_null_20261212/` | 200,150,379 | Two reverse-source FIT likelihoods, 55,344 new sparse physical addresses with environmental evidence, signed product and reference decisions over 845 and two views of 1,438, comparison | reference_null_fit, reference_null_expand, reference_null_event → reference_null_issue, reference_null_grade |

| Further discovery assets under `data/tmp/` | Bytes | Population | Builder → consumer |
|---|---:|---|---|
| `discovery_observed_physical_20261212/path/` | 22,923,675,580 + 2,414 manifest | Private decision weights, code, and local reference checks on raw 400 | observed_path_reference, observed_path_stage → observed_path_gpu and observed_path_check |
| `discovery_observed_physical_20261212/{environment/delivery/catalogue,path/delivery/reader}/` | 22,923,520,000 + 245,760 | Catalogue archive cloned from verified sources, independent reader archive. No query answers. | observed_physical_delivery, observed_path_delivery → private offline Kaggle kernel |
| `discovery_botanical_release_20261212/` | 24,723,200 | Li crop.db and Rypar flavonoids.mgf CC BY 4.0 with all seven initial survivors vetoed by 39488, inventory only | botanical_sources, botanical_release → eligibility checks only |
| `discovery_charge_calibration_20261212/` | 1,250,919,587 | FIT ion and loss calibration landmarks | observed_search_calibration → observed_calibration |
| `discovery_cleavage_overlay_20261212/raw/` | 294,885,797 | 44,199 eligible catalogue graphs and 4,742 historical drawings with exact endpoint directions | cleavage_overlay_issue → cleavage_overlay_table, observed_overlay_table |
| `discovery_cleavage_peer_shift_20261212/` | 185,632 | Same 845 history acquisitions, 509 reached shared between K41 and K128 | cleavage_peer_shift → conditional controls |
| `discovery_composition_fallback_20261212/` | 3,341,306 | Dimer and double-charge study on uncovered queries | observed_search_fallback_inputs, observed_search_fallback_score → observed_search_fallback_order, observed_search_fallback_grade |
| `discovery_novel_parent_20261212/` | 884,242,268 | Cross-formula parents and independent edits on exposed raw acquisitions | novel_parent, local_parent, local_transduction → masked order |
| `discovery_observed_ion_tail_20261212/` | 1,686,315,081 | Additional 96-position blocks from all exposed raw acquisitions with identity-preserving witnesses | observed_ion_tail, observed_ion_tail_issue → observed_ion_pages |
| `discovery_observed_path_mass_20261212/` | 448,832 | Formula priors vs conditional ranking on raw menus | observed_path_mass → formula likelihood diagnostics |
| `discovery_observed_two_portable_20261212/` | 6,707 | One-pass geometry parity report, 2,283 acquisitions | observed_two_portable → mounted verification |
| `discovery_path_opportunity_20261212/` | 81,256,251 | K2 intervention prices and branch contributions, 845 and 1,438 | path_opportunity → path_opportunity_formula, path_opportunity_grade |
| `discovery_products_opportunity_20261212/` | 78,741,418 | 66-field K1 counterfactuals on the same products | products_opportunity → products_opportunity_grade |
| `discovery_prospective_history_contact_20261212/` | 85,414 | Historical 845 versus FIT chemistry contact, post-grade only | prospective_history_contact → prospective_history_masks |
| `discovery_prospective_transfer_guard_20261212/` | 47,825,546 | Supplemental contact flags and custodian-only omitted-source cache | prospective_transfer_guard → prospective_transfer_contacts |
| `discovery_rel_raw_shift_20261212/` | 2,518,811,632 | Hydrogen shift proposals over raw offered seeds | rel_completion_raw_shift, completion_shift → local completion grades |
| `discovery_yield_grade_20261212/` | 6,487,883 | Grade-only counts for 97,685 receiver and 34,615 history offers | yield_counts → yield_grade |
| `discovery_yield_reader_20261212/` | 98,053,240 | Three conditional fits, parent reissue and held alternatives | yield_reader_fit → yield_reader_issue, event_grade |
| `discovery_selection_sample_20261212/axis/` | 1,050,501 | Nominal-mass matched public 65,536 × 2 identities | selection_sample → eligibility audit |
| `discovery_selection_prior_20261212/` | 524,526 | Public formula and structural odds over issued raw supports | selection_prior → selection_prior_grade |
| `discovery_path_multiplicity_20261212/` | 848,746,814 + 272,606,816 + 10,735,648 | Exact compositional multiplicities for FIT, receiver and history | path_counts_issue, path_counts_release → path_multiplicity |
| `discovery_reference_portable_20261212/` | 1,443,106,070 apparent including reflinked local package 716,366,261 | 362,651 eligible B4 public acquisitions, 68,885 keys, 60,042 physical mappings, 16,384 FIT tims null calibration, independent K2 aggregate controls | reference_portable_mask, stage, calibrate, pack → reference_portable_runtime, local, issue, grade |
| `discovery_withheld_ion_20261212/` | 107,581,573 | Four posterior exchange fits over 70,902 FIT, 18,038 and 845 prices | withheld_ion_fit → withheld_ion_issue, event_grade |
| `discovery_path_orbit_20261212/` | 126,454,974 | Four learned opportunity models and issued prices on supplied and historical | path_orbit_fit → path_orbit_issue, event_grade |
| `discovery_acquisition_hazard_20261212/` | 107,594,438 | Four scan-conditioned rate fits and two supplied releases | acquisition_hazard_fit → acquisition_hazard_issue, event_grade |
| `discovery_path_gradient_20261212/` | 446,738 | Posterior award to likelihood gradient ratios on reached training offers | path_gradient → withheld diagnosis |
| `discovery_observed_counts_20261212/` | 74,976,641 | Multiplicities on both raw policies including 1,438 and 845 | observed_counts_issue → path_multiplicity_table |
| `discovery_path_contamination_20261212/` | 418,189 | Formula intervention observations on both exposed raw roles and policies | path_contamination → path_contamination_grade |
| `discovery_path_marginal_20261212/` | 2,530 | Bitwise check over 288,676 raw live positions | path_marginal_replay → portable path_marginal |
| `discovery_observed_tail_power_20261212/` | 11,912,953 | Per-operator numerical checks on extra peak support | observed_tail_power_trace, observed_tail_power_issue → tail control |
| `discovery_fit_structure_20261212/` | 989,929,593 | 70,902 FIT owners, two 840-step donors, 25,124 schedules and 54,003,408 comparisons | fit_structure_bank, fit_structure_train, fit_structure → fit_structure_issue |
| `discovery_fit_structure_issue_20261212/` | 1,516,858,218 | 360,990,403 exact prices on donor-excluded FIT, authenticated menus and aggregate contrasts | fit_structure_issue → fit_prior_honest_inputs |
| `discovery_fit_prior_20261212/` | 582,933,781 | First four producer-local chemistry and catalogue offsets, legacy 38515 support | fit_prior inputs and fits → FIT controls |
| `discovery_fit_prior_honest_20261212/` | 2,991,633,438 | Four donor-only priors with site and public projection, 70,902 owners, 8,848,807 positions and 6,067,311 drawings | fit_prior_honest_inputs, fit_prior_honest_fit and fit_prior_honest_train → fit_prior_honest.load |
| `discovery_products_crossfit_20261212/` | 2,720,851,700 | Measured products on 70,902 with held families | observed_search_crossfit and observed_search_crossfit_values → fit_routes_menu |
| `discovery_fit_routes_20261212/` | 17,510,335,568 | Raw FIT exhaustive menu products, both priors and code cache | fit_routes_codes and fit_routes_issue → fit_routes_menu |
| `discovery_fit_routes_bridge_20261212/` | 6,646,166,678 | K1 graph re-use and incidence audit on FIT | fit_routes_bridge_profile and fit_routes_bridge_issue → raw training support |
| `discovery_trajectory_ladder_raw_20261212/` | 30,902,209,211 | 247,143,324 physical exposures, input schedule and raw K1 scores, menus and K2 controls | trajectory_ladder_raw inputs and prices → trajectory_ladder_raw_path and grade |
| `discovery_trajectory_null_20261212/` | 699,603,357 | 229,627 unique unselected peers and aligned projections | trajectory_null_issue → trajectory_null_prices |
| `discovery_deployment_measurements_20261212/` | 845,624,008 | B4 production-only eligibility and scan capacity proof | deployment_capacity, deployment_eligible → deployment_inputs |
| `discovery_prospective_b4_guard_20261212/` | 1,262,515 | Eligibility mask including original and omitted positive recording checks, discovery held roles excluded | prospective_b4_chemistry and prospective_b4_guard → deployment_eligible |
| `discovery_prospective_streaming_20261212/` | 2,430 | Parquet reader A/B on 2,539,608 original acquisition rows | prospective_streaming → memory audit |
| `discovery_novel_density_20261212/` | 2,049,578 | Grade-only parent convergence contrasts | novel density audit → proposal pricing |
| `discovery_novel_parent_depth_20261212/` | 18,832 | Aggregate formula expansion over blind parent archive | novel_parent_depth → convergence search |
| `discovery_novel_convergence_20261212/` | 993,634,483 | Distinct-parent digests across exposed 2,283 raw queries | novel_convergence → candidate issuance |
| `discovery_oxygen_standards_20261212/` | 4,400,804 | External source formulas and exclusion statistics | oxygen_standards → inventory only |
| `discovery_prospective_botanical_guard_20261212/` | 7,173 | Acquisition veto of all seven initial survivors | prospective_botanical_guard → botanical audit |
| `discovery_standard_formulas_20261212/` | 2,104,780 | Utrecht QE 2,324 CC BY assignments for formula coverage | standard_formulas → metadata only |
| `discovery_prospective_selection_guard_20261212/` | 137,877 | Exclusion bitmap for public density fits | prospective_selection_guard → selection_chemistry_data |
| `discovery_selection_chemistry_20261212/` | 467,039,219 | 6,542 guarded matched pairs, 849 withheld nominal masses, 574,295 chemistry projections | selection_chemistry_data → selection_chemistry |
| `discovery_selection_capture_20261212/` | 831,674 | Registry overlap and catalogue formula pricing diagnostics | selection_capture → counts audit |
| `discovery_rel_omission_20261212/` | 80,037,693 | 38,694 certificate-verified omitted-key prototypes on exposed history menus | rel_completion_omission_source → source calibration |
| `discovery_acquisition_regime_20261212/` | 2,717,091,404 | Metadata precision and precursor diagnostics on physical measurement roles | observed_search_regime → calibration support |
| `discovery_cross_formula_20261212/` | 135,945,737 | Five trial fits on 70,902 with new raw menus including 4,942 unretained truths | cross_formula_fit, route_training → cross_formula_issue |
| `discovery_crossfit_mass_20261212/` | 3,129,701,698 | 10,857,045 shared positions and 4 × 1,680 Structure iterations | crossfit_mass_bank, crossfit_mass_train and crossfit_mass_fit → crossfit_mass_issue |
| `discovery_deployment_menu_20261212/` | 16,736,435,450 | 70,662 production owners, 8,520,990 positions, physical projections and conditional eligibility | deployment_menu_projection, deployment_menu_labels → deployment_path, deployment_mix |
| `discovery_fit_rare_20261212/` | 47,598,314 | Sparse memberships on supplied and 10.113B raw FIT offers | fit_rare_prior → donor shrinkage diagnostic |
| `discovery_fit_routes_two_20261212/` | 8,807,382,046 | 5,719,427 distinct FIT drawings, 712,223,803 two-boundary assignments | fit_routes_two_issue → fit_routes_table.Table, training only |
| `discovery_internal_loss_20261212/` | 126,484,583 | One full conditional fit per internal transition treatment and signed prices | internal_loss_fit → internal_loss_issue |
| `discovery_observed_tail_inventory_20261212/` | 95,044 | Assignment correlations over recurrent tail peaks and matched nulls | observed_tail_inventory → support audit |
| `discovery_path_isotope_20261212/` | 36,727 | Assignment ambiguity counts on FIT without identity outcomes | path_isotope → isotope sensitivity |
| `discovery_path_ladder_20261212/` | 402,636,920 | Receiver and historical supplied, physical history and prospective virtual orders | path_ladder_issue receiver and observed → path_ladder_table |
| `discovery_path_scan_20261212/` | 869,938,985 | Complete acquisition projections for 70,902 FIT, 18,038 receiver and raw exposures | scan_context, path_scan → path_scan_table |
| `discovery_prospective_contrast_20261212/` | 24,829,289 | Label-free visible menu and matched mass shifts over omitted measurements | prospective_contrast → ambiguity audit |
| `discovery_prospective_observation_loss_20261212/` | 17,118,684 | 400 visible inputs, acquisition bottleneck and same-formula support | prospective_observation_loss, prospective_event_loss → measurement audit |
| `discovery_rel_fit_h_20261212/` | 490,889,451 | 67,695 exact H-transfers on natural and omitted FIT owners | rel_fit_h → conditional donor learning |
| `discovery_selection_admit_20261212/` | 74,040,052 | Density table for global masked inventory, reselected menus and K2 | selection_density → pre-admission measurement |
| `discovery_trajectory_site_20261212/` | 19,121,212,136 | Repeated assignments sharing endpoint features across real same-formula competitors | trajectory_site_alias → deeper context design |
| `discovery_deployment_reach_20261212/` | 13,293 | Signed deployment-only pruning and fixed costs by composition | deployment_reach |
| `discovery_deployment_repeat_20261212/` | 40,192,319 | Production FIT and supplement, calibrated physical readers for aggregate comparison | deployment_repeat* → deployment replay |
| `discovery_novel_physical_20261212/` | 787,508,724 | 2,283 exposed owners ×128 new edit positions K1 and K2 | novel_physical_issue → effect, order, grade |
| `discovery_observed_cross_scale_20261212/` | 944,232 | 845 and 1,438 closed positions, order and magnitude of relative energies | observed_cross_scale → rivals, grade |
| `discovery_observed_tail_contrast_20261212/` | 44,358 | Omitted recurrent components and shifted negative controls on published routes | observed_tail_contrast |
| `discovery_observed_upgrade_20261212/` | 12,917,668 | Portable single-reader chemistry on bound raw product routes and standalone script | observed_upgrade* |
| `discovery_path_ladder_virtual_20261212/` | 835,282,810 | 70,902 physical FIT owners, reused aliases and additional oriented moments | path_ladder_virtual → conditional transition readers |
| `discovery_prospective_precision_20261212/` | 209,870,459 | Visible 400 unlabelled, direct vs shifted omitted component opportunity | prospective_precision* |
| `discovery_residual_background_20261212/` | 98,018,227 | 70,902 FIT, normalized aperture likelihood | residual_background_fit → residual_background_issue |
| `discovery_scan_marks_20261212/` | 154,901,535 | 70,902 FIT plus measured 48-cue context | scan_marks_fit → scan_marks_issue |
| `discovery_selection_delivery_20261212/` | 3,564,855 | Deployment-only unmasked grid, 39898 columns | selection_delivery → observed_upgrade |
| `discovery_acquisition_cross_20261212/` | 108,396,147 | Public products at frozen physical offsets with signed acquisition emulation | observed_search_acquisition* → sensitivity |
| `discovery_analog_visible_20261212/` | 141,655,721 | 400 public acquisitions, donor inference only | analog_visible* |
| `discovery_conditional_cleavage_20261212/` | 3,393,323 | 70,902 FIT, measured activation and typed products | conditional_cleavage_fit → issue |
| `discovery_deployment_inverse_20261212/` | 7,010,580,815 | Production-only additional 70,662 assignments and signed combined negative bank | deployment_inverse_{labels,bank} → retrieval |
| `discovery_deployment_regate_20261212/` | 833,769,481 | Two raw roles and corrected production order | deployment_regate* → post-issue aggregate |
| `discovery_measurement_assignment_20261212/` | 26,632 | Same source measurement pairs and cycle census | measurement_capacity → production aggregate |
| `discovery_mount_catalogue_20261212/` | 934,535,922 | Residual signed model catalogue transport and remote rebuild manifests | mount_catalogue* → observed split launcher |
| `discovery_mount_graph_20261212/` | 36,946 | 90,821,723 exact graph rows, 2,048 sparse charge corrections, cache and residual byte audits | mount_graph* → physical preparation |
| `discovery_novel_fit_contacts_20261212/` | 4,105,354 | FIT held identity with curated parent incidence | novel_fit_contacts, novel_reverse → family audit |
| `discovery_novel_fit_unlisted_20261212/` | 350,367 | 1,790 natural and matched omissions, all 90.8M parent graph support | novel_fit_unlisted, novel_full_support → novelty audit |
| `discovery_prospective_probes_20261212/` | 39,720,171 | 1,438 and 845 fixed omitted ion control exposures | prospective_probes* → diagnostic |
| `discovery_recurrence_routes_20261212/` | 4,605,935,537 | Disjoint recurrent windows, acquisition maps and native geometry | recurrence_routes* |
| `discovery_rel_placement_20261212/` | 7,473,418,441 | Conditional legal choices on witnessed donor placements | rel_placement* |
| `discovery_selection_competition_20261212/` | 517,756 | Admission reweighting 39843, retained-target attribution | selection_competition → grade |
| `discovery_selection_cross_20261212/` | 1,090,250 | Two raw products with public density and 39862 | selection_cross → grade |
| `discovery_absent_composition_20261212/` | 192,753,179 | Target-free precursor composition alternatives on FIT and both exposed sources | absent_composition* → grade |
| `discovery_branch_mass_contrast_20261212/` | 140,983 | Supplement acyl pair geometry and exchange | branch_mass_contrast and exchange → aggregate only |
| `discovery_cooperative_cleavage_20261212/` | 145,465,962 | Matched six-step geometry, complementary vs separable fragmentation rates | cooperative_cleavage_fit → measured comparisons |
| `discovery_deployment_geometry_20261212/` | 118,069 | Production-only 5,105 close fingerprint contrasts | deployment_geometry → static projection |
| `discovery_enveda_anchor_20261212/` | 10,622 | 700 exposed Enveda-180 39151 vs 39845 receipt | enveda_anchor → board sensitivity |
| `discovery_novel_full_route_20261212/` | 481,138,537 | 3,329 FIT and 845+1,438 exposed parent route alternatives | novel_full_route and novel_routes → geometry and acquisition grade |
| `discovery_observed_geometry_20261212/` | 261,227 | Raw historical and prospective extended signatures and parity | observed_geometry* → standalone reader |
| `discovery_residual_mixture_20261212/` | 37,469 | FIT 65,960 retained accuracy and drift | residual_mixture → normalized mass training |
| `discovery_scan_mean_20261212/` | 245,694,466 | 39963 per-scan and per-acquisition erasures | scan_mean_issue → grade |
| `discovery_analog_geometry_20261212/` | 790,186,276 | Generated C/H/W 803,536 native drawings, 958,042 transitions, 857,773 offers | analog_memory_geometry* → same-reader writer arbitration |
| `discovery_cleavage_dynamics_20261212/` | 80,514,969 | 70,902 FIT and exposed evidence, Adam schedule+rotation | cleavage_dynamics_fit / issue → 40346/47, 40388/89 |
| `discovery_conditional_innovation_20261212/` | 3,721,903 | 70,902 raw FIT, matched angular and overlap | conditional_innovation_fit → conditional_innovation_issue |
| `discovery_conditional_precision_20261212/` | 141,011,197 | FIT separate formula and structural model | conditional_precision_fit and issue → conditional_precision_grade |
| `discovery_conditional_product_power_20261212/` | 133,862,252 | 70,902 FIT excluding specified power channels and supplied predictions | product_power_fit / issue → 40422 |
| `discovery_deployment_inverse_overlay_20261212/` | 3,949 | 33 inverse tensors checksums only | deployment_inverse_overlay → portable gate validation |
| `discovery_deployment_regate_reader_20261212/` | 93,691,151 | 230,087 new and 2,257 control prices after balanced search | deployment_regate_reader → prospective_regate |
| `discovery_fragment_lineage_20261212/` | 2,973,219,135 | 473,497,132 transitions on FIT plus exposed evaluation geometry | fragment_lineage* → lineage reader |
| `discovery_homologue_geometry_20261212/` | 201,756 | 7,666 public contrasts outside supervised formulas, aggregate | homologue_geometry → prior diagnostics |
| `discovery_novel_full_price_20261212/` | 1,153,830,274 | 5,612 spectrum ordinals × 4.671B projections over 90,446,124 representatives | novel_full_{price,spans,context,paired,market} → 40452 |
| `discovery_novel_full_sources_20261212/` | 167,762,532 | FIT indexed parent actions | novel_full_sources → rel_branch |
| `discovery_observed_product_20261212/` | 1,166,778,544 | 400 visible competition queries, balanced projected drawings and portable package | observed_product_{stage,visible,physical,gate} → Kaggle 40378/410/411 |
| `discovery_path_context_deploy_20261212/` | 1,650,741,288 | 6,399,116 B4 observations, ladders and occupancy | path_context_deploy → trajectory_site_hybrid 40392 |
| `discovery_physical_centers_20261212/` | 164,217,644 | 70,902 FIT and sealed physical calibration scores | physical_centers_fit / issue → physical_centers_grade |
| `discovery_physical_centers_read_20261212/` | 56,199 | 8,192 TRAIN calibration anchors | physical_centers_read → 40436 |
| `discovery_precision_mechanism_20261212/` | 32,943 | TRAIN calibration diagnostics | precision_mechanism → 40266 |
| `discovery_precision_path_20261212/` | 173,654,213 | Raw FIT widths and centers | precision_path_fit / issue → precision_path_grade |
| `discovery_product_power_opportunity_20261212/` | 75,381 | Measured competing product abundances | product_power_opportunity → 40386 |
| `discovery_prospective_calibrated_20261212/` | 8,811,886 | FIT conditional native calibration | prospective_calibrated* → calibrated transfer |
| `discovery_prospective_native_20261212/` | 258,088 | Products 845 and 1,438 inverse-ablation digests | prospective_native_issue / grade → 40343/44 |
| `discovery_prospective_regate_20261212/` | 595,137 | Exposed balanced production controls | prospective_regate* → production checks only |
| `discovery_recurrence_batch_20261212/` | 1,144,996,084 | 18.04M FIT components plus two exposed raw products, dense addresses only | recurrence_batch_segments → recurrence_batch |
| `discovery_recurrence_contrast_20261212/` | 3,656,421 | 70,902 raw FIT, conditional location of unretained marks | recurrence_contrast_fit / issue → 40380 |
| `discovery_recurrence_grid_20261212/` | 16,152 | Two raw ungraded event ticks | recurrence_grid → 40395 |
| `discovery_recurrence_link_20261212/` | 18,776 | Recurrent event-to-site incidence | recurrence_link → phase diagnostics |
| `discovery_rel_branch_20261212/` | 5,645,368,757 | Admitted FIT-only donor operators | rel_branch* → cross-source competition |
| `discovery_selection_depth_20261212/` | 494,303,424 | Adaptive complete and fixed-budget comparisons 845 + 1,438 | selection_depth* → 40376, inverse diagnostics |
| `discovery_universal_composition_20261212/` | 41,225,191 | 153,253,165 observed candidate formulas, bounded enumeration | universal_composition* → blind proposal check |
| `discovery_charge_localization_20261212/` | 839,678,682 | 209,898,219 signed FIT and development graph bonds | four-byte charge_localization geometry → directed charge projection |
| `discovery_composition_conditioning_20261212/` | 427,476,288 | Common FIR chemical proposal checks for 845, 1,438 and 3,329 | observed_search_* → precursor displacement controls |
| `discovery_deployment_innovation_20261212/` | 213,300 | 134,092 mixed active raw FIT and B4, no held comparisons | deployment_innovation → regate_supplement |
| `discovery_inverse_view_20261212/` | 6,991,270 | Original and partial observations of 40125 | inverse_view* → signed inverse-view analysis on exposed products |
| `discovery_novel_operator_20261212/` | 626,440,424 | 1,952,157 nonempty FIT operations | novel_operator* and novel_descriptors → held-family alternatives |
| `discovery_observed_reprice_20261212/` | 1,905 | Visible 400 prior sensitivity, no grade | observed_reprice* → deployment rehearsal |
| `discovery_observed_ring_guard_20261212/` | 1,230 | Seven exceptional structures and 14 neighboring controls | observed_ring_guard* → portable graph consistency |
| `discovery_observed_scalar_20261212/` | 8,485,810 | Visible 400 deployment-only 40469 scalar and release | observed_scalar* → private marvintmb/casmi-discovery-scalar |
| `discovery_observed_support_innovation_20261212/` | 327,182 | Fixed products offered to 845 and 1,438 owners, class intervention prices and aggregates | observed_support_innovation* → 40576 |
| `discovery_odds_allocation_20261212/` | 3,652,791 | 70,902 FIT, same admissions as 40469 | odds_allocation_fit → odds_allocation_issue |
| `discovery_product_power_pairs_20261212/` | 101,268 | Supplied and products equal-support power contrasts | product_power_pairs → 40470–72 |
| `discovery_recurrence_censor_20261212/` | 10,653 | Measured versus displaced anchor exclusion by scan | recurrence_censor → 40519 |
| `discovery_regate_innovation_20261212/` | 5,825,541 | Balanced and mixed 40469 repriced products | regate_innovation → 40569/70 production only |
| `discovery_regate_supplement_20261212/` | 9,410,162 | Authorized mixed production fits, no evaluation right | regate_supplement → production only |
| `discovery_rival_gradient_20261212/` | 1,516,728,940 | 70,902-owner measured-gauge interventions | rival_gradient* → supplied 18,038 |
| `discovery_trajectory_shift_20261212/` | 3,605,748 | Six versus twelve directed shells | trajectory_shift* → transfer and ranking |
| `discovery_valence_assembly_20261212/` | 3,327,405,574 | 70,902 families routed by owner, ring blocks and terminal posts | valence_assembly* → FIT-only blank assembly |
| `discovery_novel_site_20261212/` | 736,651,638 | 15.3M owner–graph pairs and held-family assignment | novel_site_mix, novel_site_grade → competition and contact |
| `discovery_inverse_view_grade_20261212/` | 156,094 | 40649/53 raw aggregates | inverse_view_grade → inverse acquisition channel review |
| `discovery_analog_parent_20261212/` | 804,266,244 | Balanced-projection W evidence, packed parent bits and query routes | analog_parent → writer |
| `discovery_analog_portable_20261212/` | 1,501,953,387 | Portable C vocabularies and donor caps | analog_memory_portable → C/W projection |
| `discovery_observed_writer_20261212/` | 1,970,672,834 | Balanced raw independent writer support and catalogue certificate | observed_writer scripts → release audit |
| `discovery_observed_duplex_20261212/` | 1,903,708,708 | Duplex inverse, private Model wrapper and visible raw acquisition | observed_duplex_stage / model / verify → independent C and W audits |
| `discovery_v13_portable_20261212/` | 154,915 | Full v13 launcher, in-memory comparison wrapper and cached Stage B receipts | v13_portable / profile → private rehearsal |
| `discovery_novel_absolute_20261212/` | 148,588,948 | 40719 restored singleton and multi-parent prices | novel_absolute → 40722 donor-recovery analysis |
| `discovery_concerted_fragmentation_20261212/` | 3,393,335 | FIT 70,902 latent chemistry and prior calibration | concerted_fragmentation_fit → concerted_fragmentation_issue |
| `discovery_odds_pressure_20261212/` | 271,186 | 40694 FIT gradient and evidence pressure on two slices | odds_pressure_audit → objective audit |
| `discovery_prospective_reliability_20261212/` | 100,068 | 2,419 FIT transfer and 2,244 diagnostic, 845/1,438 exposed | prospective_reliability → confidence analysis |
| `discovery_regate_mechanism_20261212/` | 650,775 | 40696/97 heavy 79 and regated raw attribution | regate_mechanism_grade → conditional calibration analysis |
| `discovery_trajectory_contrast_20261212/` | 3,496,541 | Scalar chemistry and typed measured support contrasts | trajectory_contrast → signature treatment |

### Discovery transfer checks, 2026-12-12

| Directory under data/tmp | Bytes | Population | Producer and consumer |
|---|---:|---|---|
| `discovery_scalar_check_20261212/` | 463,534 | Hosted 400 rehearsal, source, metadata, log and CSV | Kaggle kernels pull/output → discovery-scalar v1 parity |
| `discovery_dual_policy_20261212/` | 9,654,276 | 845 historical raw-window and scalar literal keys, paired and channel reports | scripts.discovery.dual_policy → incumbent transfer diagnostic |
| `discovery_live_donors_20261212/` | 146,437,596 | Balanced W pre-spelling 845/1,438 and isolated 400 proposal tapes plus visible geometry controls | observed_writer_w_issue/acquire → writer grade and deployment parity |
| `discovery_valence_junction_20261212/` | 199,522,483 | 3,329 FIT OOF rooted chemistry and ion fields | valence_junction* → held competition |
| `discovery_retrieval_subspaces_20261212/` | 1,506,043,031 | 70,902 FIT + 18,038 TRAIN | retrieval_subspaces → retrieval_subspaces_issue → retrieval_subspaces_grade / retrieval_transfer |
| `discovery_retrieval_amplitude_20261212/` | 2,328,258,016 | 70,902 FIT + 18,038 TRAIN | retrieval_amplitude → retrieval_amplitude_issue → retrieval_joint_grade |
| `discovery_portable_c_20261212/` | 111,158,853 | Pre-spelling completion dictionaries for 845, 1,438 and 400 | observed_writer_c_issue → observed_writer_joint and writer_balanced_grade |
| `discovery_reference_scalar_20261212/` | 48.8 MB | 845 and 1,438 development only | reference_scalar_issue → reference_scalar_grade |
| `discovery_reference_production_20261212/` | 2,640,123,810 plus receipts | 1,514,119 B4 scans including 1,507,208 raw training records, deployment only | reference_production_stage → reference_production_visible |
| `discovery_writer_balanced_grade_20261212/` | 399,488,631 | 845 + 1,438 40125/40469 balanced + D, 568,260 valid generated positions, carrier effects and signed joint grades | writer_balanced* → writer grade and valence-junction pricing |
| `discovery_reader_fit_gap_20261212/` | 72,609,941 | 70,902 FIT menus with 40469 BF16 physical and scalar scores, 40515/16 conditional audit | reader_fit_gap → reader_fit_gap_grade, peak_graph_inputs |
| `discovery_peak_graph_competition_20261212/` | 1,877,845,109 | FIT 70,902 and exposed 845/1,438 ×128×96 physical log marks, learned reader and sealed scores | peak_graph_marks → peak_graph_fit, peak_graph_issue, peak_graph_grade, directed_peak_inputs |
| `discovery_observed_event_20261212/trajectory_contrast_issue/` | 20,605,320 | 845 + 1,438 exposed grades | trajectory_contrast_issue → trajectory_contrast_grade |
| `discovery_observed_event_20261212/charge_flux_issue/` | 14,459,755 | 845 + 1,438 exposed grades | charge_flux_issue → charge_flux_grade |
| `discovery_charge_localization_20261212/learned/` | 3,582,978 | 70,902 FIT | charge_flux_fit → charge_flux_issue |
| `discovery_valence_transfer_20261212/` | 22,176,043 | 845 and 1,438 exposed 40890 menus | valence_transfer* → FIT chemistry calibration transfer |
| `discovery_writer_frontier_20261212/` | 45,901 | Exposed 845 and 1,438 source bounds and paired intervals | writer_frontier → writer arbitration |
| `discovery_product_site_attention_20261212/` | 3,604,757 | 70,902 FIT | product_site_fit → product_site_issue |
| `discovery_observed_event_20261212/product_site_issue/` | 12,127,834 | 845 + 1,438 | product_site_issue → product_site_grade |
| `discovery_writer_check_20261212/` | 444,213 | Private writer v1 hosted 400 rehearsal, source, metadata, log and CSV | Kaggle kernels pull/output → scripts.kaggle.discovery_parity |
| `discovery_biosynthesis_positions_20261212/` | 469,886,194 | FIT 65,960 and exposed 845/1,438 geometry, weights, prices and reports | biosynthesis_inputs → biosynthesis_fit, biosynthesis_issue, biosynthesis_grade |
| `discovery_retrieval_production_20261212/` | 1,891,828,622 | Duplex checkpoint and 247,143,324 prices across both exposed roles | retrieval_production, retrieval_production_issue → duplex_regate and proposed completions |
| `discovery_duplex_host_20261212/` | 809,706,375 | Private model metadata and reflinked Duplex state | 40945 → private model upload |
| `discovery_duplex_completion_20261212/` | 109,945,764 | Signed C proposals for the three exposed rehearsal and comparison roles | duplex_completion → 40952 verification and writer grade |
| `discovery_biosynthesis_support_20261212/` | 22,304 | Exposed 845 and 1,438 positional intervention bounds | biosynthesis_support → comparison of isomer supports |
| `discovery_duplex_donors_20261212/` | 129.8 MiB | Fresh Duplex W on 845/1,438 and isolated 400 | duplex_donors* → duplex_regate_writer and observed_duplex_compare |
| `discovery_directed_peak_competition_20261212/` | 9,912,643,129 | 70,902 FIT and 845 history / 1,438 prospective products, sparse six-hop assignments, 40977 model and grade | directed_peak_inputs → directed_peak_table / directed_peak_fit → directed_peak_issue / directed_peak_grade |
| `discovery_duplex_regate_20261212/` | 444,459,996 | Duplex orders, calibrated effects and paired C+W grades on 845 and 1,438 raw queries | duplex_regate* → release decision |
| `discovery_analog_geometry_kernel_20261212/` | 989 MB | 70,902 FIT and exposed 845 and 1,438 reference comparisons | analog_geometry_kernel, analog_geometry_fit → analog_geometry_grade |
| `discovery_valence_disconnect_20261212/` | 7 kB | Valence disconnect counts | valence_disconnect → writer reach diagnostics |
| `discovery_valence_exchange_20261212/` | 961 MB | Fragment exchange proposals and evidence | valence_exchange* → writer reach diagnostics |
| `discovery_retrieval_occupancy_20261212/` | 3,516,916,584 | 70,902 FIT and 18,038 receiver prices | retrieval_occupancy → retrieval_occupancy_issue → retrieval_occupancy_grade |
| `discovery_peak_multiplicity_20261212/` | 9,625,091 | FIT counts checkpoint, 845 history / 1,438 prospective pre-Duplex prices and grade | peak_multiplicity_fit → peak_multiplicity_issue → peak_multiplicity_grade |
| `discovery_reference_mounted_20261212/` | 82.54 MB sidecar | 1,514,119 public measurements, 6,911 extras and 400 visible checks | reference_mounted_stage → reference_mounted_visible, reference_mounted_audit |
| `discovery_ion_depth_20261212/` | 2,378,591,069 | Two 70,902 FIT inverse models, 2 × 88,171,434 receiver scores, 18,038 grades | ion_depth → ion_depth_issue → retrieval_occupancy_grade |
| `discovery_peak_duplex_20261212/` | 50,662,830 excluding transient geometry | 41057 isomer corrections and 41063 grades on 845 + 1,438 Duplex joint DB/C/W after final aliases | peak_duplex_inputs → peak_duplex_issue → peak_duplex_grade |
| `discovery_inverse_edit_transport_20261212/` | 49,267,662 | 2,051,173 frozen FIT offer logits | inverse_edit_support, inverse_edit_inputs → inverse_edit_issue |
| `discovery_inverse_edit_20261212/` | 274,875,802 | 41031 held parent and graph grades | inverse_edit_grade → inverse_edit_isomers, inverse_edit_phase |
| `discovery_inverse_edit_wide_20261212/` | 225,716,316 | 6,839,301 expanded FIT offers, 41080 grade and 41091/41103 matched measurements | inverse_edit_wide, inverse_edit_expand → inverse_edit_wide_issue, inverse_edit_wide_grade, inverse_edit_pairs, inverse_edit_attribution |
| `discovery_valence_global_20261212/` | 137,697,498 | Structural recurrence on both exposed panels and chemistry index | valence_global → valence_global_grade |
| `discovery_reference_v13_20261212/` | 126 MiB | Polarity and precursor-window evidence on 845 and 1,438 raw menus | reference_v13_profile, reference_v13 → reference_v13_grade |
| `discovery_reference_veto_20261212/` | 9.1 MiB | Historical v13 archive keys, contacts, issue and grade | reference_veto → 41151 |
| `discovery_valence_indexed_20261212/` | 792,289,176 | FIT and exposed structural recurrence, 24 OOF chemistry fields | valence_indexed* → reader features |
| `discovery_carrier_contrast_20261212/` | 29,461,472 | Two learned charge models, equal-count contact swaps and 845 history/1,438 prospective projections | carrier_contrast_fit → carrier_contrast_issue → carrier_contrast_grade |
| `discovery_ion_decoder_20261212/` | 2,328,259,738 | 70,902 FIT decoder-regularized inverse weights and 2 × 88,171,434 TRAIN prices | ion_decoder → ion_decoder_issue → retrieval_occupancy_grade |
| `discovery_v13_scalar_audit_20261212/` | 305,299,996 | Historical 845 scalar and v13 common order, S2 and residual comparisons | v13_scalar_audit, swap, s2, residual, minimal |
| `discovery_atom_measurement_20261212/` | 879,598,230 | 424,020 FIT scans, 2,053 historical and 8,369 supported prospective scans with raw measured peaks | atom_measurement_issue → atom_measurement_release → atom_ion |
| `discovery_valence_legacy_20261212/` | 9.2 kB | Historical guided reach census | valence_legacy → valence_guided |
| `discovery_atom_context_20261212/` | 1,408,386,826 | FIT, history, prospective and W1 owner- and slot-bound graph CSR | atom_context_build, atom_context_w1 → atom_context_store |
| `discovery_physical_list_calibration_20261212/` | 552,372,690 | 39785 FIT and 41019 raw 845/1,438 comparisons | list_calibration_data, fit, issue → list_calibration_grade |
| `discovery_valence_guided_20261212/` | 1,351,316,329 | 2,930,192 exposed owner–graph alternatives | valence_guided* → 41214 |
| `discovery_retrieval_response_20261212/` | 3,490,908,734 | 70,902 FIT, 18,038 TRAIN prices | retrieval_response, issue, shapes → retrieval_occupancy_grade |
| `discovery_retrieval_frame_20261212/` | 3,490,863,766 | 70,902 FIT, 18,038 TRAIN prices | retrieval_frame, moments, issue → retrieval_support_grade |
| `discovery_retrieval_v13_20261212/` | 477,955,219 | 421,417 W1 prices and standalone discovery provider | retrieval_v13, bits, issue, provider → retrieval_v13_grade and Stage B |
| `discovery_retrieval_agree_20261212/` | 1,196,782,240 | W1/H1/NP500 raw queries and exact literals for Duplex and Agree | retrieval_agree, inputs, issue → retrieval_agree_grade, audit, retrieval_free_issue |
| `discovery_split_moment_20261212/` | 3,490,796,862 | 70,902 FIT single, paired and cross fits and 18,038 supplied prices | split_moment → split_moment_issue → retrieval_support_grade |
| `discovery_inverse_edit_v13_20261212/` | 3,905,934 | 20,414 v13 literal positions on 845 histories, 945 FIT links and 12,652 scan pairs | inverse_edit_v13, donors, movement, siblings, adjacent, all_scans → grades |
| `discovery_retrieval_free_20261212/` | 813,421,322 | Balanced 141,564 production fit and 751,943 prices | retrieval_free, issue → retrieval_free_grade |
| `discovery_ion_measure_20261212/` | 3,490,922,743 | Three 70,902 FIT high-weight decoder fits and 18,038 TRAIN prices | ion_measure → ion_measure_issue → retrieval_support_grade |
| `discovery_v13_portable_20261212/` | 155 kB | 59392985-compatible private launcher, hooks and local eight-query replay | v13_portable → provider verification |
| `discovery_predictive_ion_20261212/` | 16,648,470 | FIT 39785 and raw Duplex panels | predictive_ion_fit, issue → predictive_ion_grade |
| `discovery_retrieval_null_20261212/` | 12,527,035 | 751,943 raw components and 70,902 FIT reference | retrieval_null → retrieval_null_grade |
| `discovery_atom_ion_20261212/` | 66,126,347 | 61,952 FIT owners, 4,008 internal selection | atom_ion_train → atom_ion_issue |
| `discovery_atom_menu_20261212/context/` | 9,955,271 | history, prospective and W1 all valid drawings at eight views | atom_ion_issue → atom_menu_grade |
| `discovery_retrieval_early_20261212/` | 12,297,952 | 751,943 literal positions, four interim training checkpoints | retrieval_early → retrieval_early_grade |
| `discovery_retrieval_blockage_20261212/` | 43,141 | 751,943 slots on W1, H1 and NP500 | retrieval_blockage → aggregate diagnostics |
| `discovery_atom_uniform_20261212/` | 66,126,541 | uniform rivals, 61,952 FIT + 4,008 internal | atom_transfer → uniform issue |
| `discovery_atom_menu_20261212/uniform/` | 9,957,839 | 709,093 slots history/prospective/W1 | atom_transfer → atom_menu_grade |
| `discovery_valence_inserts_20261212/` | 16,045,421 | sealed paid lists, W1 and Duplex insert comparison | valence_inserts → grade |
| `discovery_atom_measurement_deployment_20261212/` | 2,892 | receipt for signed B4 70,662 owner measurements and decoder targets | atom_measurement_deployment_issue → atom_measurement_deployment.load |
| `discovery_masked_partners_20261212/` | 52,981,418 | 5,719,427 FIT drawings, matched bridge masks and 1,801,796-parameter graph trunk | masked_partners_build, masked_partners_fit → masked_partners_release |
| `discovery_atom_{race,naive}_20261212/` | 66,126,538 and 66,126,502 | K8 conditional race and uncorrected control | atom_race → atom_menu_issue |
| `discovery_atom_menu_20261212/{race,naive}/` | 9,968,020 and 9,957,802 | 709,093 slots per reader | atom_race → atom_menu_grade, atom_contrasts |
| `discovery_atom_deployment_20261212/` | 870,420,067 | B4-only 4,092,291 new graphs and 9,115,398 positions | atom_deployment_build → atom_menu_deployment.graphs |
| `discovery_source_selection_20261212/` | 113,628,250 | 1,333,060 listed IK14s for FIT leading 16, W1, H1, NP500 and 41019 | source_selection_data, fit, issue → grade |
| `discovery_atom_{crop,partners}_20261212/` | 66,126,806 and 66,127,007 | 61,952 FIT owners with scan corruption or graph transfer | atom_lab → atom_menu_issue |
| `discovery_atom_menu_20261212/{crop,partners}/` | 9,958,195 and 9,958,298 | 709,093 signed graph slots each | atom_lab → atom_menu_grade |
| `discovery_atom_strict_20261212/` | 66,126,908 | 61,952 FIT, corrected cyclic exposure | atom_lab → atom_menu_issue |
| `discovery_atom_menu_20261212/strict/` | 9,958,337 | 709,093 slots | atom_lab → atom_menu_grade |
| `discovery_isolation_resolution_20261212/` | 10,054,126 | 41333 W1/H1/NP500/prospective public submenus, COCONUT October + LOTUS April | isolation_resolution → diagnostic grade |
| `discovery_atom_supply_20261212/` | 66,126,596 | deployment training 136,622 owners | atom_supply → atom_lab supply |
| `discovery_atom_menu_20261212/supply/` | 9,958,808 | full 709,093 positions | atom_lab → atom_menu_grade |
| `discovery_atom_literal_20261212/` | 116 MiB | 325,981 graphs and 654 H1/NP500 measurements, strict/supply logits | atom_literal_inputs, issue → atom_literal_grade, atom_literal_w1 |
| `discovery_duplex_check_20261212/` | 6,669 | pulled private Duplex v1 launcher and mount metadata | Kaggle kernels pull → discovery_parity |
| `discovery_retrieval_race_20261212/` | 3,745,216,623 | 70,902 FIT full teacher-conditioned clocks, 3 × 88,171,434 scores | retrieval_race_bank, retrieval_race, issue → grade, mix, pressure |
| `discovery_atom_bridge_20261212/` | 1,219,286,943 | 41207 FIT, products, W1 bridge endpoints and 41331 deployment-only suffix | atom_bridge_build, atom_bridge_deployment → atom_bridge_store |
| `discovery_atom_endpoint_20261212/` | 66,128,780 | 61,952 FIT with bridge endpoint bias | atom_lab endpoint → atom_endpoint_issue |
| `discovery_atom_menu_20261212/{endpoint,endpoint_controls}/` | 9,958,719 and 9,858,689 | 709,093 signed slots, intact, count, erase, swap | atom_endpoint_issue → atom_menu_grade and atom_endpoint_grade |
- `data/tmp/discovery_atom_grounded_20261212/` 66,128,548 B 41400 fixed 24-pass 136,622-owner atom_grounded → atom_endpoint_issue. Under `data/tmp/discovery_atom_menu_20261212/`, grounded 9,959,350 B and grounded_controls 9,865,784 B on history/prospective/W1 → atom_menu_grade, atom_endpoint_grade and endpoint_residual (endpoint_controls now 9,864,929 B).
- `data/tmp/discovery_atom_local_20261212/` 72 MiB, H1/NP500 5,585,473 native bridge endpoints and two sets of six intervention tapes, scripts.discovery.atom_local_bridges → atom_local_issue → atom_local_grade.
- `data/tmp/discovery_atom_two_20261212/{fit,history,prospective,w1,deployment}/` 1,292,993,084 payload bytes. 41424/25 scripts/discovery/atom/atom_two_build.py → atom_two_store.py → atom_segment.py, 41207 native drawings and production-only 41331 suffix, bridge DFS intervals and interned cyclic prefix coordinates.
- `data/tmp/discovery_atom_segment_20261212/` 66,129,087 B atom_lab segment 61,952 FIT training, 4,008 internal → atom_segment_issue. Under discovery_atom_menu_20261212/ segment 9,959,120 B and segment_controls 9,859,059 B on history/prospective/W1 → atom_menu_grade, atom_segment_grade, atom_contrasts.
- `data/tmp/discovery_atom_menu_20261212/segment_counts/` 9,859,220 B atom_segment_counts on three raw menus → atom_segment_count_grade. Segment directory now 9,964,775 B with atom_contrasts. Under the same root recurrence 9,958,943 B and recurrence_controls 9,859,020 B, atom_segment_issue → atom_menu_grade and atom_segment_grade on the same support. Input `data/tmp/discovery_atom_recurrence_20261212/` 66,590,354 B from atom_lab recurrence on 61,952 training owners and 4,008 internal.
- `data/tmp/discovery_retrieval_race_deploy_20261212/` 5,470,827,026 B scripts/discovery/retrieval/retrieval_race_{deploy_bank,production,raw,v13,gate}.py, 141,564 balanced donors and historical/prospective/W1 H1 NP500 exposed prices consumed by retrieval_race_{v13,gate}_grade.
- `data/tmp/discovery_atom_sibling_store_20261212/{bridges.npz,pairs.npz,receipt.json}` 56,756,814 B 41453–55 scripts/discovery/atom/atom_sibling_build.py derives K1/K2 for 41451 237,364 additional drawings → atom_sibling_store.append for atom_neighbors. 41457 verified all 70,902 × 144 positions. Pooled roster mass support upstream.
- `data/tmp/discovery_challenger_stress_20261212/{w1,h1,np500}{,_origin}.json` 215,372 B. 41475–80 and 41489–92 scripts/discovery/challenger/challenger_{stress,origin}.py, aggregate rank transitions and conditional fits on 845/154/500 exposed owners for discovery challenger-stress.
- `data/tmp/discovery_atom_siblings_20261212/` 108,672,578 B offers, addresses, graphs, axes, audit and mass, scripts.discovery.atom_siblings_{routes,lookup,graphs,release,audit,mass} → atom_sibling_store. 72,208 new drawings added to graph cache.
- Under `data/tmp/discovery_atom_<name>_20261212/` neighbors 66,129,762 B and exchange 66,590,796 B. atom_lab on 61,952 FIT → atom_segment_issue. Under discovery_atom_menu_20261212/ neighbors 9,959,551 B and neighbors_controls 9,859,522 B, exchange 9,959,404 B and exchange_controls 9,859,428 B on raw and W1 → atom_menu_grade and atom_segment_grade.
- `data/tmp/discovery_race_donors_20261212/diagnostic/` 96,193,081 B two NPZ and three receipts, historical + prospective 845/1438 owners × 128 pre-spelling slots from scripts.discovery.race_donors price, geometry, acquire → retrieval joint writer grade. `data/tmp/discovery_race_completion_20261212/` 95,040,653 B, nine receipts and two proposals via race_completion → retrieval joint C/W on those owners.
- `data/tmp/discovery_atom_literal_two_20261212/pairs.npz` 54,427,738 B 41505 atom_local_two.py cyclic and chain pairs for 325,981 native H1 and NP500 drawings → local Exchange and Council diagnostics.
- `data/tmp/discovery_retrieval_race_physical_20261212/` 574,331,800 B, exposed 845 history + 1,438 prospective. scripts/discovery/retrieval/retrieval_race_{physical,prices,physical_grade,generated,generated_grade,topology,guard}.py → paired physical rerank, fresh C/W grade and archived writer witness regression.
- `data/tmp/discovery_atom_literal_two_20261212/` 78,432,419 B before Council, 41505 H1/NP500 K2 plus 41508 Exchange six arms, 41509/12 signed v13 and 15-slot prefixes → 41524 grade. atom_local_two.py, atom_local_two_issue.py, atom_literal_prefix.py, atom_literal_council.py, atom_local_two_grade.py.
- `data/tmp/discovery_head_contest_20261212/` 2,645,825 B. 41513–40 scripts/discovery/head/head_contest.py → head_contest_{grade,check,two}.py. Exposed 845/154/500 v13 top-15 offline pair evidence and judge arrays with signed inputs and aggregate reports. No production or protected evaluation.
- `data/tmp/discovery_atom_contest_20261212/` 68,252,259 B, 41535 atom_lab contest → 41548 atom_contest_issue → 41550 atom_contest_grade. FIT and signed native top15 updates, controls and exposed grades for history, prospective, W1, H1 and NP500.
- `data/tmp/discovery_reference_supply_20261212/` ~18 MiB metadata, joins and diagnostics. scripts/discovery/reference/reference_supply{,_local,_qtof,_room}.py → THEOBROMA, local structure and MultiMS2 contact ceilings on historical members.
- `data/tmp/discovery_atom_council_20261212/` 66,615,286 B atom_council_train FIT model and receipt 41502. atom_council_issue → atom_menu_grade, atom_segment_grade, atom_council_grade in `data/tmp/discovery_atom_menu_20261212/{council,council_controls}/` 20,234,933 B. H1 and NP500 Council 41558/61 bring discovery_atom_literal_two_20261212 to 86,639,133 B.
- `data/tmp/discovery_atom_events_20261212/` 68,718,627 B. 41565 scripts.discovery.atom_lab events on FIT → 41573/74 atom_challenge_issue and atom_challenge_grade on native leading slates, 41583 atom_events_validate on internal held FIT.
- `data/tmp/discovery_atom_unprior_20261212/` 242,152 B 41577 scripts.discovery.atom_unprior, five exposed panels conditional rank comparison of Council and Contest.
- `data/tmp/discovery_atom_three_20261212/` 3.54 GB scripts.discovery.atom_three_{plan,build,store}, 41580/84 native top 15 FIT, history, prospective, W1, H1, NP500 → Triad. CSR of 419,199,055 connected K3 products on 940,166 exact drawings, 337,051,453 projected from cached masks and 82,147,602 added by tree coordinates. Sorted neutral mass, oriented bond ordinals, lost-component count and explicit active support.
- `data/tmp/discovery_atom_reciprocal_20261212/` 68,251,375 B 41581 atom_lab reciprocal on measured blocks, 41586/87 atom_challenge_issue/grade on native leading slates.
- `data/tmp/discovery_atom_triad_20261212/` 68,951,387 B, 41589 atom_lab triad trained on FIT prefixes. 41591 atom_triad and 41592 atom_challenge_grade, five exposed panels with K3 controls.
- `data/tmp/discovery_bio_position_20261212/` 21,175,823 B scripts/discovery/bio/bio_position*.py, COCONUT/LOTUS temporal cuts for W1/H1/NP500 45,168 offered keys excluding 98 banned archive identities, grades only.
- `data/tmp/discovery_atom_origin_20261212/` 65,683,549 B. 41597 atom_lab origin on balanced measured blocks, 41607/08 atom_challenge_issue and grade on all native leader slates.
- `data/tmp/discovery_atom_contrast_20261212/` 65,925,739 B. 41609 atom_lab contrast on conditional donor prefixes, 41616 atom_contrast and 41619 atom_challenge_grade on five exposed panels.
- `data/tmp/discovery_atom_triangle_20261212/` 68,787,085 B payload. 41618 atom_lab triangle on 15-way FIT, 41624 atom_triangle issue, 41628 atom_challenge_grade on five prior slates.
- `data/tmp/discovery_atom_placebo_20261212/` 1,633,854 B payload. 41623 atom_placebo on five prior slates with frozen 41589, 41625 atom_challenge_grade.
- `data/tmp/discovery_atom_twins_20261212/` 784,506,212 B, atom_twins_{census,symmetry,build,ties}, atom_twins_store and atom_twins_mask for 41654. FIT-only reciprocal alternatives, 48,641 training and 3,134 validation owners with 212,164 positions and 83,437,109 K3 rows. 41655 flags 34/3 possible ties.
- `data/tmp/discovery_atom_{coupling,orbit}_20261212/` 68,490,198 and 68,941,017 B, atom_lab FIT training, named issuers and atom_challenge_grade on five exposed panels. Orbit sibling directory ending `_assay` 17,441 B atom_orbit_assay before/after internal validation reports.
- `data/tmp/discovery_atom_{weak,trace,tracepair,tracesite}_20261212/` 1,633,423 / 1,633,428 / 1,633,635 / 1,634,065 B, atom_weak and atom_trace interventions on the same five panels and atom_challenge_grade.
- `data/tmp/discovery_reaction_memory_20261212/events.npz` and JSON 19 MiB, reaction_memory strict 61,952 FIT training owners, 41658 events for 41672 folded reaction comparison.
- `data/tmp/discovery_atom_censor_20261212/` 68,259,229 B, atom_lab censor on FIT 15-way, atom_censor and atom_challenge_grade apply weak-ion interventions to five exposed slates.
- `data/tmp/discovery_rival_mask_20261212/` 1,112,448,913 B at 41707, scripts/discovery/rival/rival_mask*.py, rival_mask_store.load/append for atom_intervene. 70,902 FIT owners, 16 blind views each 15 DB and up to 8 generated, 796,516 canonical drawings with K1/K2. 41700 release, 41707 proof.
- `data/tmp/discovery_atom_orbit_20261212/matched.{npz,json}` 510,417 B, atom_orbit_matched comparison of 41589/41654 on 1,132 internal validation owners.
- `data/tmp/discovery_atom_cavity_20261212/` 68,259,557 B, atom_lab cavity on FIT 15-way, atom_cavity and atom_challenge_grade on five exposed slates.
- `data/tmp/discovery_atom_intervene_20261212/` 71,326,072 B. atom_lab intervene with 67,741 training and 4,411 internal competition examples, atom_intervene_assay and atom_challenge_issue/grade on exposed slates.
- `data/tmp/discovery_rival_offset_20261212/` 22,320,628 B, rival_offset*.py 41730 out-of-fold calibrated prices on 72,152 ×23 mixed observations, consumed by atom_repriced. Related rival_mask directory 1,112,466,278 B including 41716.
- `data/tmp/discovery_rival_three_20261212/` 2,745,574,819 B, rival_three_{plan,build,verify} and rival_three.attach on 54,724 extra DB and 785,630 H-move drawings. 332,748,644 additional directed products, FIT only, 41744 verified, for atom_mixedtriad.
- `data/tmp/discovery_v13_portable_ion_20261212/` 33,494,392 B incl JIT caches, v13_portable_ion_stage/bundle/provider and v13_portable_guard_stage, Triad inference weights with signed H1 8q replay and private Kaggle v13-triad kernel.
- `data/tmp/discovery_triad_host_20261212/` model metadata, hardlinked Triad state 28,840,374 B and pulled v1 source with metadata for pinned rehearsal, Kaggle CLI.

- `data/tmp/discovery_intermediate_unmixing_20261212/` 330,188,136 bytes. scripts.discovery.intermediate_build 41717, 41720–22 projects measured K1/K2 emissions on 61,952 FIT train competitions and the 41525 W1/H1/NP500 exposed prefixes. 41725 intermediate_support → 41734 intermediate_assay → 41751 intermediate_control. FIT-only predictive assay and alternate scans. No release or promotion.
- `data/tmp/discovery_atom_repriced_20261212/` 71,326,513 B, atom_lab repriced 72,152 conditional menus, held assay and 41755/57 exposure grade.
- `data/tmp/discovery_atom_routing_20261212/` 64,746 B, atom_routing origin-restricted W1/H1/NP500 diagnostics comparing 41589, 41652, 41712 and 41740.
- `data/tmp/discovery_reaction_memory_20261212/{density.npz,density.json,density_grade.json}` 19 MiB reaction_memory_density* 41758/60/64 six strict FIT/exposed axes. Separate {supplement,breadth,intensity,side}.json ~156 KiB aggregate isolated B4 training diagnostics only.

- `data/tmp/discovery_inventory_inference_20261212/` 46,425,339 bytes. 41763 scripts.discovery.inventory_sources → 384,294 neutral open PubChem registration keys across 15 non-spectral alias sets. inventory_sim 41770, inventory_issue 41781 → inventory_grade 41783/85/86 and inventory_bound 41790–92. Includes development-only W1 censored, H1 and NP500 score tapes. No promotion.
- `data/tmp/discovery_atom_mixedtriad_20261212/` 72,021,719 B, atom_lab mixedtriad K3 on mixed FIT menus, held assay and 41772/73 five exposed grades.
- `data/tmp/discovery_atom_amplitude_20261212/` 24,733,025 B, atom_lab amplitude within-scan conditional pairs, 41776/78 five exposed grades, initializer for wager.
- `data/tmp/discovery_atom_response_20261212/` 24,444,310 B, atom_lab response on augmented 136,622, atom_response_read 41782/84 deployment diagnostics on three menus only.
- `data/tmp/discovery_atom_wager_20261212/` 24,733,916 B, atom_lab wager signed 23-way mixed FIT and 41794/95 exposed scores.
- `data/tmp/discovery_atom_neighbor_20261212/` 24,735,604 B, atom_lab neighbor translated product pairs on FIT and 41801/02 exposed scores.
- `data/tmp/discovery_neighbor_adaptation_20261212/` 16,342,190 bytes through 41818. scripts.discovery.neighbor_adaptation{,_issue,_grade} binds 16 raw-copy-screened 61,952-eligible FIT neighbors for 4,008 held owners and 845/1438/154/500 exposed acquisitions, 14 local contrast tapes on six 15-way axes and aggregate grades. No evaluation or promotion.
- `data/tmp/discovery_residual_teacher_20261212/` 13,891,555 B. residual_teacher 41812/13 on opposite training halves, 72,152 × 23 signed full and weak-removed prices, residual_read 41823 and atom_apprentice.
- `data/tmp/discovery_neighbor_adaptation_20261212/{edits.json,edits.npz,edit_grade.json}` another 12,708,313 bytes through 41835. scripts.discovery.neighbor_adaptation_edits, neighbor_adaptation_edit_grade on 54,235 intact signed K2 FIT teacher pairs and six 15-way development competitions, no release.
- `data/tmp/discovery_reaction_memory_20261212/{score.json,library.npz,challenge*,shift.json}` ~20 MiB additional. scripts.discovery.reaction_memory_score, reaction_memory_issue, reaction_memory_grade and reaction_memory_shift, 41672/88/92 and 41704, FIT-only joint activation counts, six development price tapes and aggregate matched grades.
- `data/tmp/discovery_atom_complement_20261212/` 255,460 B, scripts.discovery.atom_complement_inputs, atom_complement, atom_complement_simplex and atom_complement_bound, 41807/21/28/44. Aggregate signed-tape census, held-panel diagnostics and shared price bounds on 1,499 exposed W1/H1/NP500 owners, 23 issues with 22 distinct primary responses. No release.
- `data/tmp/discovery_atom_apprentice_20261212/` 72,022,849 B. atom_lab apprentice K3 conditional on 41812/13 mixed K2 predictions, held assay, issue and grade 41850/51/53.
- `data/tmp/discovery_origin_frontier_20261212/` 10,280 B. scripts.discovery.origin_frontier v13 paid-25 active route frontiers on W1, H1, NP500, 41848.

### Legacy issuer replacement across the exposed panels

[41845, 41855](experiments/2026-12-12_discovery_portfolio-ceiling.md) use scripts/discovery/portfolio/portfolio_ceiling.py to verify archived answer keys and full-policy RR on W1 845, H1 154 and NP500 500. data/tmp/discovery_portfolio_ceiling_20261212/ holds aggregate profile.json and report.json (35,346 bytes) for strategy and rank stress. No per-owner scores published.
- `data/tmp/discovery_neighbor_adaptation_20261212/calibration*` 91,749,780 bytes through 41865. scripts.discovery.neighbor_adaptation_calibration_data, neighbor_adaptation_calibration and neighbor_adaptation_calibration_grade, 54,319 FIT queries by 16 outside-fold donors and 15 real choices, distance-stratified conditional odds, 11 development arms on six competitions. No release.
- `data/tmp/discovery_atom_whiten_20261212/` 71,975,403 B. atom_lab whiten 41857 mixed K3 with learned signature covariance, intervened validation responses and five exposed comparisons.

[41875–76](experiments/2026-12-12_discovery_portfolio-response.md) scripts/discovery/portfolio/portfolio_response.py uses the same 845 exposed W1 owners and immutable score ledgers. data/tmp/discovery_portfolio_ceiling_20261212/response{_profile,}.json (13,453 bytes) contains aggregate calibration stress for release diagnostics.
- `data/tmp/discovery_guided_fit_20261212/` 1,781,048,347 B. scripts.discovery.guided_fit_* for 70,902 signed FIT owners, independent six-shift products, 973,312 canonical drawings K1/K2. 41869 guided_fit_store.load/append, 41870 guided_fit_offset.load on 67,795 mixed rows. Consumers atom_guided and joint DB+H+guided support. [Release and checks](experiments/2026-12-12_discovery_guided-fit-contests.md).

[41884–85, 41888](experiments/2026-12-12_discovery_portfolio-treatment.md) scripts/discovery/portfolio/portfolio_{treatment,reversal}.py uses the 845 exposed W1 responses, 421,417 canonical literal entries and 41652 weak update for fixed listing interventions only. data/tmp/discovery_portfolio_ceiling_20261212/{treatment_profile,treatment,reversal}.json (28,100 bytes) stores aggregate order checks and owner-mass sensitivity, no individual outcomes.
- `data/tmp/discovery_guided_joint_20261212/` 41055797 B. scripts.discovery.guided_joint_* resolves metric aliases across 39785 K128, 41700 H and 41869 guided on all 70,902 FIT owners. 41899 guided_joint_store.load for 144 logical slots on atom_joint_geometry, 41902 all 16 views. [Release](experiments/2026-12-12_discovery_guided-joint.md).

- `data/tmp/discovery_atom_{guided,tandem}_20261212/` (71.12/72.03 MB), atom_lab plus atom_intervene_assay, atom_challenge_issue and grade. K2 guided or dual objective K3 on mixed listed/edit FIT, internal held and signed five exposed panels, diagnostics. `data/tmp/discovery_atom_joint_geometry_20261212/verify.json` (1 kB) atom_joint_geometry verifies 70,902×160 source addresses for atom_transport, no persisted second copy.
- `data/tmp/discovery_atom_nested_20261212/` 71,481,495 B. atom_lab nested, atom_intervene_assay, atom_dynamic_issue and atom_dynamic_grade. Selected checkpoint plus retained 4411 FIT validation outcomes and five exposed 15-position challenges, read by [41972](experiments/2026-12-12_discovery_atom-nested.md).
- `data/tmp/discovery_atom_prism_20261212/` 14,748,379 B. atom_lab prism, atom_dynamic_issue and atom_dynamic_grade. Selected 61952 FIT positive emission model, 4008 validation, five 15-position challenges. [41981](experiments/2026-12-12_discovery_atom-prism.md) and cohort prediction.

- `data/tmp/discovery_series_20261212/` 1,401,347,428 bytes through 41996. [41912–28](experiments/2026-12-12_discovery_series-completion.md) scripts.discovery.series_{corpus,links,issue,products} generate a masked COCONUT/LOTUS 457664-parent incidence graph (15,903,713 handles) and two 256-pair offers per 2,283 exposed axes, yielding 681958 unique exact products. [41934–52](experiments/2026-12-12_discovery_series-site.md) series_{novel,v13,site} compare old contacts and project parent-excluded rooted support on every signed v13 W1/H1/NP500 slot. [41960–66](experiments/2026-12-12_discovery_series-portable.md) series_mobile_* compile search and site projections on all 457760 public representatives, no historical removals in the portable release. Only `mobile/{series.py,manifest.json,index.bin}` for serving. [41976–96](experiments/2026-12-12_discovery_series-rescue.md) series_rescue* grade precursor-conflict proposals on W1 and prospective Duplex. [41984–91](experiments/2026-12-12_discovery_series-placement.md) series_placement* estimate masked 32-fold composition-excluded neighbourhood preferences for challengers in held 41540 menus. All score and grade files stay local.
- `data/tmp/discovery_atom_transport_20261212/` 148,280,383 B and `data/tmp/discovery_atom_menu_20261212/transport{,_controls}/` 19,710,117 B together. atom_transport 41908, assay 41997 on FIT 144 and 128-way, issue 41998 and [42001](experiments/2026-12-12_discovery_atom-transport.md) on three complete and five prefix decision sets.
- `data/tmp/discovery_cohort_emission_20261212/` 56,023,244 B. scripts.discovery.cohort_emission 41993 uses Prism to predict 9,702 measured FIT and 2,053 W1 individual scans. [42004](experiments/2026-12-12_discovery_cohort-emission.md) grades prior changes in cohort_emission_grade.

- `data/tmp/discovery_opponent_20261212/` 67,643,817 B. [41990–42000](experiments/2026-12-12_discovery_opponent-transfer.md) scripts.discovery.opponent_pairs projects unordered K1 evidence from 8,735 sampled FIT, 845 history and 1,438 prospective DB128 menus. opponent_contrast compares exposed W1/H1/NP500 pairs, saves aggregates only. [42007](experiments/2026-12-12_discovery_opponent-race.md) opponent_nominate seals four 39785 same-formula rival slots per 70,902 FIT owner for opponent_race, no exposed inputs.
- `data/tmp/discovery_atom_horizon_20261212/` 68,128,525 B. atom_horizon train, atom_dynamic_issue and atom_dynamic_grade. 136,622 production positives, 3 exposed challenges. [42013](experiments/2026-12-12_discovery_atom-horizon.md).
- [42023](experiments/2026-12-12_discovery_opponent-transfer.md) scripts.discovery.opponent_residual restricts historical and W1 comparisons to identical leader metric keys, `data/tmp/discovery_opponent_20261212/residual.json` 13,463 B, aggregate diagnostic.
- `data/tmp/discovery_poly_tree_20261212/` 51,744,883 B. [42022 and 42026](experiments/2026-12-12_discovery_poly-tree.md) scripts.discovery.poly_tree_build and poly_tree_native project postorder spanning trees by native drawing for 65,960 retained FIT positives and 55,919 live signed top-15 positions across history, prospective, W1, H1 and NP500. poly_tree.load feeds atom_poly and the fragmentation polynomial. poly_tree_check verifies every variant against native bonds.
- [42015/16, 42030–34](experiments/2026-12-12_discovery_opponent-race.md) scripts.discovery.opponent_race, opponent_assay and opponent_compare. `data/tmp/discovery_atom_opponent_{balanced,rank}_20261212/` 68,421,202/68,421,130 B, independently trained 61,952 retained FIT checkpoints and 5 exposed panel issues/grades. `data/tmp/discovery_opponent_20261212/{internal,compare}.json` 42,191 B, 4,008 validation and paired exposed aggregates, diagnostic only.
- [42035/37/38](experiments/2026-12-12_discovery_fragment-polynomial.md) `data/tmp/discovery_atom_poly_20261212/` 23,064,714 B and [42041/44/47](experiments/2026-12-12_discovery_fragment-transfer.md) `data/tmp/discovery_atom_isotope_20261212/` 23,233,291 B. scripts.discovery.atom_lab poly/isotope on 61,952 FIT, poly_issue/hydrogen_issue all acquisitions for five 15-wide panels, poly_grade/hydrogen_grade. The latter adds complementary H transfers. Fit-only complementary 30,813 / 31,139 owners via atom_lab isoa/isob in `data/tmp/discovery_atom_{isoa,isob}_20261212/` 21.59 MB each, [42045/46](experiments/2026-12-12_discovery_fragment-posterior.md) for local posterior inference.
- `data/tmp/discovery_poly_rivals_20261212/` 285,372,869 B. [42050/55](experiments/2026-12-12_discovery_poly-rivals.md) scripts.discovery.poly_rivals_build adds 712,242 typed topologies to the immutable 42022 FIT prefix. poly_rivals.positions and poly_rivals.load expose 989,400 original FIT positions for 65,960 retained owners with forced answer. poly_rivals_check verifies schedules consumed by the latent fragmentation reader. FIT training and internal validation only.
- [42056](experiments/2026-12-12_discovery_fragment-posterior.md) `data/tmp/discovery_fragment_posterior_20261212/` 1,776,120,161 B. scripts.discovery.poly_extract evaluates the complementary directed-transfer emitters on 989,400 FIT physical positions and the full emitter on 60,120 validation and 55,919 exposed physical positions. FP16 local and global score functions plus digests for poly_pack and atom_posterior.
- [42060–62](experiments/2026-12-12_discovery_fragment-posterior.md) `data/tmp/discovery_atom_posterior_20261212/` 6,240,434 B. atom_lab posterior fit on 61,952 FIT slates, poly_assay and poly_decide on five 15-way comparisons.
- [42085](experiments/2026-12-12_discovery_cluster-circuit.md) `data/tmp/discovery_cluster_circuit_20261212/` 378,175,838 B, scripts.discovery.cluster_release and src/casmi/models/inverse/cluster_program.cpp. Register schedules and saved value addresses on 121,879 positions from cluster_order, four explicit holdouts with placeholder programs and frozen ranking. cluster_table for atom_cluster.
- [42074/91/96](experiments/2026-12-12_discovery_cluster-order.md) `data/tmp/discovery_cluster_order_20261212/` 11,846,068 B. scripts.discovery.cluster_order_build projects native atom_context_store endpoints and elimination orders on the exact 121,879 signed 42022 active positions. cluster_order.load for cluster_release. cluster_order_check validates native parity and separator replay. cluster_order_tail records separate residual bounds and orders.
- [42102](experiments/2026-12-12_discovery_cluster-held.md) `data/tmp/discovery_cluster_held_20261212/` 5,346,792 B. scripts.discovery.cluster_held_build extends 42074 orders to 60,120 held FIT physical positions from 42050. cluster_held.load for the internal validation circuit compiler only.
- [42073/80/84](experiments/2026-12-12_discovery_detector-consensus.md) `data/tmp/discovery_atom_detector_20261212/` 40,739,781 B. scripts.discovery.atom_detector, detector_issue and detector_grade train on 61,952 FIT owners, issue 11 projected-mass controls for 4,008 held and five exposed prefixes. [42092](experiments/2026-12-12_discovery_detector-mark.md) `data/tmp/discovery_detector_rank_20261212/` 225,290,315 B. detector_rank caches 128 observed addresses per scan sorted by intensity, independently pinned FIT/history/prospective/H1/NP500. Used by atom_detector_mark.
- [42098, 42104/08](experiments/2026-12-12_discovery_detector-mark.md) `data/tmp/discovery_atom_detector_mark_20261212/` 26,845,666 B. scripts.discovery.atom_lab detector_mark fits 61,952 FIT owners. detector_mark_issue emits 11 scores for 60,120 held and 55,919 shared exposed positions. detector_mark_grade verifies donor parity with 42084 and grades the five panels and E180 strata.
- [42123](experiments/2026-12-12_discovery_cross-sid.md) `data/tmp/discovery_cross_sid_20261212/w1.{npz,json}` 18,194,417 B. scripts.discovery.cross_sid_build literal SID and formula group projection, representative visibility and separate raw IK14 controls on 421,417 ship_raw rows. cross_sid.load('w1') for the crossed physical reader.

- [Cross-scalar](experiments/2026-12-12_discovery_cross-scalar.md) in `data/tmp/discovery_cross_scalar_20261212/w1/` (22 MiB) stores exact 40569 prior components on v13 member positions (845 × 550 padded, 161,334 eligible), 40469 physical and contextual scalar prices, controls and mask. Built by `scripts.discovery.cross_scalar`, `scripts.discovery.cross_scalar_physical` from cross_sid, 40125 and 40469. Reader `cross_scalar_physical.load("w1", pin)` for the exposed opponent diagnostic. Only signed receipts remain for transient geometry.

- `data/tmp/discovery_compass_stub_20261212/` (300,956 B local before hosted download), three synthetic slates and 400 sample placeholder rows, scripts/kaggle/v13_compass_stub{,_verify}.py → v13_compass_stub_check.py.
- `data/tmp/discovery_cross_menu_20261212/` 768 KiB. scripts/discovery/cross/cross_menu.py produces 845 historical, 1438 prospective and 845 served owner summaries for the paired reader comparison.
- [Cross-scalar W1 sensitivity](experiments/2026-12-12_discovery_cross-scalar.md) in `data/tmp/discovery_cross_scalar_20261212/tail/` (12.2 MiB after transient geometry), `cross_scalar_tail` prior and `cross_scalar_tautomer` direct vs canonical prices on 162,924 W1 member slots, for exposed comparison only. Includes 1,590 alternate drawings excluded by the primary exact-SID mask.
- `data/tmp/discovery_cross_v13_20261212/library-*` 221,557,625 B. scripts.discovery.cross_v13_library and cross_v13_library_{audit,survival}. 42134–42286 reference features, 10,581,219 initial plus 745,067 new prices on 730 supported exposed pilot owners, exact scan overlap and S1g direct-reference census. Read by cross_v13_rank and cross_v13_masked_{search,library}. No outcomes, no release.
- [42288](experiments/2026-12-12_discovery_cross-sid.md) `data/tmp/discovery_cross_sid_20261212/prospective.{npz,json}` 14,425,015 B. scripts.discovery.cross_sid_build exact physical addresses for 365,000 literal S1g offers in the 42285 replay. cross_sid.load('prospective') for 41400 and scalar readers.
- [42293/97](experiments/2026-12-12_discovery_cross-grounded.md) `data/tmp/discovery_cross_grounded_20261212/` 65,531,818 B. scripts.discovery.cross_grounded_build joins catalogue geometry for 163,353 drawings and cross_grounded_issue scores 202,997 eligible contacts in 365,000 literal offers from 42288 via frozen 41400 and 41408. cross_grounded.load for the crossed reader analysis and exclusion supplement.
- [Cross-scalar prospective](experiments/2026-12-12_discovery_cross-scalar.md) `data/tmp/discovery_cross_scalar_20261212/prospective/` (34 MiB) via `cross_scalar` and `cross_scalar_physical` contains 40570 prior components, coverage and signed contextual 40469 prices on 202,997 exact guided member offers over 730 exposed tims acquisitions, for cross-menu diagnosis and exclusion replay. Transient geometry dropped.
- `data/tmp/discovery_cross_v13_20261212/library-ties.json` 3,205 additional B. scripts.discovery.cross_v13_library_ties, 42302 ordering sensitivity on the 730 supported owners under the literal and masked donor sets. Read for paired robustness.
- `data/tmp/discovery_cross_v13_20261212/masked/{library-*,masked-references.*,hits.parquet}` 221,686,225 B. scripts.discovery.cross_v13_masked_search, cross_v13_masked_library, cross_v13_library_survival. 42205–42319. 1,159 per-query donor exclusions, 18,250 replacement hits for 730 supported pilot owners, 48 initial and guided-only tapes on 11,318,281 offers. Read by cross_v13_exclude and cross_v13_rank. No target access or release.
- [42285](experiments/2026-12-12_discovery_cross-v13.md) `data/tmp/discovery_cross_v13_20261212/` excluding library-* and masked/, 1,194,294,595 B. scripts.discovery.cross_v13_{source,pool,inverse,rank,guided,seal} over 738 opaque exposed tims owners, 730 readable. Signed raw projection, reference hits, 24 batches of primary and guided prices and literal 365,000 offers. Read by cross_sid_build and cross_v13_exclude. No outcomes.
- [42322–23](experiments/2026-12-12_discovery_cross-v13-exclusion.md) `data/tmp/discovery_cross_v13_20261212/masked/` excluding the separate reference registration, 1,175,590,781 B. scripts.discovery.cross_v13_{exclude,rank,seal,shift} over the same 730. Signed alternate competition, sparse inverse deltas, 365,000 donor-excluded offers and comparison for crossed scoring and catalogue address validation.
- [42325](experiments/2026-12-12_discovery_cross-sid.md) `data/tmp/discovery_cross_sid_20261212/exclusion.{npz,json}` 14,425,077 B. scripts.discovery.cross_sid_build reuses verified 42288 literal and IK14 matches for 365,000 altered offers after direct reference exclusion. cross_sid.load('exclusion') for both crossed readers.
- [42327](experiments/2026-12-12_discovery_cluster-train-order.md) `data/tmp/discovery_cluster_train_order_20261212/` 82,255,892 B. scripts.discovery.cluster_train_order_build reuses 42074 and 42102 topologies for 929,280 TRAIN-only positions in 42050. cluster_train_order.load supplies ordered native graphs to the contrastive circuit compiler.
- [42328/32](experiments/2026-12-12_discovery_cross-grounded.md) `data/tmp/discovery_cross_grounded_20261212/exclusion/` 18,744,557 B. cross_grounded_build and cross_grounded_issue with literal reuse score 202,374 eligible 42325 reference-excluded offers. cross_grounded.load and cross_read consume all six outputs in release order.
