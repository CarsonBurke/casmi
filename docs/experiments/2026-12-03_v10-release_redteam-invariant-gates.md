---
date: 2026-12-03
line: v10-release
arm: redteam-invariant-gates
status: completed
topics:
  - release
  - kaggle-serving
  - neural-ranker
  - library-matching
  - formula-adduct
  - forward-model
  - shortcut-leakage
  - eval-protocol
result: "Full line-by-line red-team audit of main serving/model stack + read-only audit of .worktrees/v11-unify; fixed 25+ confirmed P0/P1/P2 bugs across 19 source files (zero merge conflicts with v11-unify); shipped two-tier Release Invariant Gate (src/casmi/v10_native/release_gate.py + scripts/v10_release/verify_release_invariants.py) separating Tier-1 structural/contract HARD FAILs from Tier-2 side-by-side shift WARNINGs vs incumbent (no brittle hardcoded numeric distribution cutoffs). Retroactive check on v10.6 Kaggle receipt (v10_stage_receipt.json) exits 1 catching all 4 Tier-1 contract bugs (PROD_QUARANTINE_VETOED_C1 1,386+592=1,978 scans; E2E_RAG_SILENTLY_DROPPED shards 0 & 1) and flagging Tier-2 CHANNEL_SHIFT_PI_P50 (0.0203 vs 0.1905 = 9.4x collapse). 116/116 CPU pytest PASS (cpujob mlq 31739, peak anon 3.11 GB), 14/14 test_release_invariants PASS, 0 new ruff warnings."
---

## 2026-12-03: redteam-invariant-gates (v10-release) — Deep Red-Team Audit, Serving/Model Bug Fixes & Two-Tier Release Invariant Gate

### Motivation
`v10.6` (`ref 59296985`, `0.492` Public LB vs `v8_e0` `0.526`) shipped with four defects that were directly observable before submission:
1. `pi_bias = -2.40` + `k_edit=8, k_written=8` crushed Kaggle `pi_p50` to `0.0203` (`9.4x` below `v8`'s `0.1905`) and collapsed `W1 C3` (`0.5838 -> 0.1454`).
2. `quarantine=True` executed in Kaggle production (`n_quarantined = 1,386 + 592 = 1,978` across the two T4 shards in `v10_stage_receipt.json`).
3. `E2E-TTA` silently dropped `LibrarySidecar` (`has_library_sidecar: false` on both shards) when chunked (`max_w=96 > e2e_max_candidates=64`).
4. Dropping `Forward-v4.5` caused a `-0.0214` `[M+Na]+` regression on `NP500`.

### Two-Tier Release Invariant Gate Design
Per steering feedback ("hard rules are likely not a good idea"), `src/casmi/v10_native/release_gate.py` and `scripts/v10_release/verify_release_invariants.py` strictly separate:
- **Tier 1 — Structural / Contract Invariants (HARD FAIL, exit 1):** Only invariants that are unconditionally bugs regardless of architecture or cohort:
  - Zero fallbacks (`fell_back == []`), `v10_rows == total_rows`, `0` NaNs/Infs, `100%` coverage, exact `molecule_id` order, `1..25` valid RDKit SMILES per row, `0` duplicate `metric_key`s.
  - Zero `pc_sids` / forbidden feature columns (`FORBIDDEN_FEATURE_TOKENS`), zero NIST/forbidden filenames, `v4_leak_check == 0`, valid SHA-256 manifest, `0` missing transitive imports (`audit_transitive_casmi_imports`).
  - Explicit config-vs-execution contracts: production `n_quarantined == 0` & `quarantine == False` (vs dev-eval `quarantine == True`), configured RAG sidecars not silently dropped (`has_library_sidecar == True`, `tc_rag_enabled == True`), configured ortho engines executed, physical VRAM/wall budgets.
- **Tier 2 — Diagnostic Diff & Shift Warnings (WARN, exit 0 unless Tier 1 fails — NO brittle hardcoded numeric hard-block cutoffs):**
  - Prints a side-by-side comparison table against incumbent (`v8-release` defaults or `--incumbent-receipt`) across `W1 ALL / C1 / C2 / C3 / EnvNP / board_weighted`, `H1`, `NP500` (`overall`, `[M+Na]+`, `has_negative`, `Zero-CE`), `SwapGuard`, and Kaggle receipt distribution telemetry (`pi_p10/p50/p90`, `hyp@1/5/25`, `n_quarantined`, VRAM, wall, `submission.csv` bytes).
  - Emits loud structured WARNINGs on sharp shifts or slice regressions so anomalies like `v10.6`'s `9.4x` `pi_p50` collapse or `-0.438` `W1 C3` drop scream during review without blocking legitimate architectural breakthroughs.

### Retroactive Verification on `v10.6` Receipt
Running `scripts/v10_release/verify_release_invariants.py --receipt data/tmp/v106_clean_fusion_20261203/kaggle_out_v2/v10_stage_receipt.json`:
- **Exit code:** `1` (`HARD FAIL: 4 hard fails, 1 warning`)
- **Tier 1 HARD FAILs:**
  - `PROD_QUARANTINE_VETOED_C1`: Shard 0 quarantined `1,386` C1 library scans in production mode (expected `0`)
  - `E2E_RAG_SILENTLY_DROPPED`: Shard 0 built `LibrarySidecar` yet `e2e_tta.has_library_sidecar=False` (`chunks=2`)
  - `PROD_QUARANTINE_VETOED_C1`: Shard 1 quarantined `592` C1 library scans in production mode (expected `0`)
  - `E2E_RAG_SILENTLY_DROPPED`: Shard 1 built `LibrarySidecar` yet `e2e_tta.has_library_sidecar=False` (`chunks=2`)
- **Tier 2 WARNING:**
  - `CHANNEL_SHIFT_PI_P50`: `0.02030` vs incumbent `0.19050` (`-0.17020`, `0.11x`, `9.4x collapse`).

### Concrete Bugs Fixed on `redteam-gates` (19 Modified Source Files)
1. **`src/casmi/v10_native/serve.py`:** Fixed `LibrarySidecar(Path)` `TypeError` crash -> `LibrarySidecar.open(...)` when `tc_use_rag=True`; wired `c1_store=active_c1` into `score_v10_native_orthogonal_physics`.
2. **`src/casmi/v8_unify/serve_engines.py`:** Fixed `Forward-TTA` `_edge_op` `per_peak` flag (`bool(model.per_peak_noise)` instead of hardcoded `False`); fixed inverted `delta_ppm` sign (`+` -> `-`); added `_filter_valid_forward_scans` (unknown adduct / `|charge|!=1` / empty / zero-intensity guard) to `score_forward_tta_live` and `_run_forward_v5_live_core`; fixed `all_orb` chunk shortcut to require query-level majority Orbitrap; preserved `unmatched` when `score_forward_v5_tta_live(..., with_ppm_tta=False)`; fixed `upgrade_live_library_to_v3` when `donor_present.npy` is absent (`donor_width <= 4`) and dense slot indexing; guarded null spectra / 1D CE in `cap_query_spectra_for_pack`; guarded empty `cands_df` in `score_forward_tta_live` & `score_treecross_tta_live`.
3. **`src/casmi/v8_unify/serve_c1_matcher.py`:** Verified `data/library_open_v2/structures.parquet["key"]` is 100% tautomer-canonical `metric_key` (`14/14` tautomer-shifted rows); updated `build_live_c1_pairs`, `score_c1_matcher_live`, and `build_live_c1_store` to match `metric_key` first with fallback to `ik14`, support `id_col`, enforce `quarantine` even when `query_store.path == ref_store.path`, validate `np.isfinite`, and cast `id_col` to `Int64`.
4. **`src/casmi/v8_unify/serve_specuni.py`:** Wired `model.cfg.denoise_mode` and optional `c1_store` into `score_specuni_live`; keyed heavy chunk merging on `[id_col, "row"]` before `ik14` max-aggregation; checked `agg_df` directly for NaN fail-fast (independent of stereoisomer row counts); guarded empty partitions; fixed `_z_per_group` NaN poisoning.
5. **`src/casmi/v8_unify/formula_recall.py`:** Sanitized NaN before descending Polars sorts; fixed `_softmax_logp` & `score_formula_head_blind` NaN -> uniform `1/nc` bug; strictly capped `fh_targets` and output to `<= top_k`.
6. **`src/casmi/v10_native/{formula_v11,meta_v11}.py`:** Deterministic sort before `.unique("ik14")` and `if not valid_qids:` guard in `formula_v11.py`; deterministic tie-breaker in `meta_v11.py` `top3_q`.
7. **`src/casmi/isoformer/{c1_peakformer,c1_matcher,c1_sidecar,library}.py`:** Clipped `aq`/`ar` in `compute_pair_carrier_deltas`; computed `w_avg / w_denom` in FP32; respected `amp` dtype instead of forcing `.half()` on CPU/FP32; sanitized NaN before descending sort in `C1CandidateStore.from_dataframe`; guarded `R_peak > 0` in `library.py`.
8. **`src/casmi/forward/{physics_v5,model,cascade}.py`:** Upper-bound clamped `adduct_id`, `mode`, `domain_id`, `lib_id`; guarded `0 * NaN` in `compute_breakdown_features`; guarded `B == 0` in `forward/model.py`; skipped `~valid[starts]` padding runs in `_packed_dag_sdpa` (with `getattr(ctx, "valid", None)` safety).
9. **`src/casmi/specuni/{model,tta}.py`:** Guarded `0 * NaN` in `compute_scan_obs_stats`; passed `n_scans_cap=int(sv_in.shape[1])` to `SpecUniDuelHead`; masked `active_ks` by `spec_valid`; ran `post_cand` in FP32 inside `forward_rag_from_base`; added `_max_valid_lib_sim` (guards `R == 0` crash, masks invalid/quarantined donors, merges `c1_feat[..., 1]`); fixed `CE <= 0.0` parity in `specuni/tta.py`.
10. **`src/casmi/treecross/{eval,tta,model}.py`:** Fixed unknown adduct sentinel in `_load_adduct_deltas`; propagated per-view `expl_views` under `tta_enabled=True` + RAG; fixed `_recompute_scan_energy` 4-channel schema when `grass_tau == 0.0`; guarded empty `cands_df` and mapped empty `formula == ""` to `-1` with `>= 0` mask in `_formula_group_mask`.

### Audit Findings Deferred for `.worktrees/v11-unify` Merge & Future Training (Not Edited Here to Avoid Merge Conflicts)
- **`v11-unify` P0 (`decision.py:1234-1251`):** `_V11_SLATE_SCORE_COLS` expects `tc_v3_norag`, `tc_v3_rag`, `fwd5_bilat`, `fwd45_ll`, `e2e_score`, `e2e_p_absent` whereas `serve_v10_native` writes `phys_tc_tta_norag`, `phys_tc_v3_rag`, `phys_fwd40_bilat`, `phys_e2e_tta` -> all ortho engines silently skipped.
- **`v11-unify` P0 (`decision.py`):** `score_v11_unify_on_slot_fill` left-joins `scored_slate` onto Stage-A `slots_df`, dropping every `FormulaHead ±20ppm` DB-rescued row; also joins on `(qid, ik14)` instead of `(qid, metric_key)`.
- **`v11-unify` P1 (`run_v10_stage.py:80-98`):** Coalesces null `formula` on `written` rows with Stage-A top-1 DB member's `__served_f` instead of RDKit `CalcMolFormula(smiles)`.
- **`v11-unify` P1 (`build_kaggle_v10.py:514`):** CLI default `--c1-min-prob` still `0.70` vs `0.80` in `stage_v10_dataset`.
- **`decision.py` P0 (both `main` & `v11-unify`, `:1265-1305`):** `Arm2CrossChannelInterleave` reads pre-`slot_fill` `pl.col("release").first()` as `h1_rel` instead of `pl.col("release").max()`, inverting `inc_slot1_hyp`/`inc_rank_adv` when Arm 1b promotes a low-ranked C3 hypothesis.
- **`specuni/model.py` Training-Side P0/P1 (for next training run, not inference on existing checkpoints):** Head-1 `combine_energies_and_observe` with `all_bits` before `match_likelihood`; `slot_max_logit` cross-bag pooling when `bq > 1`; `freeze_head1()` freezing `duel_frag_proj` when `latent_ce_est is None`.

### Verification
- `tests/test_release_invariants.py`: **14/14 PASS** (`1.54s` CPU, `62 MB` peak).
- Full 13-file CPU regression suite (`cpujob` mlq job `31739`, `CUDA_VISIBLE_DEVICES=""`, `-m "not gpu"`): **116/116 PASS** in `112.73s` (`peak anon 3.11 GB` of `6 GB` cap).
- Pre-existing note: `@pytest.mark.gpu` test `test_v9_specuni_serve.py::test_specuni_v3_live_fp16_parity_h1` compares live serving against stale Nov 30 `h1.parquet` export generated before Dec 1 `Ceiling-Fixes v1` (`006cd4771`, water-fill `P=160` + diverse `S=12` scans).
- `ruff check`: `0` warnings on all new/modified lines.
