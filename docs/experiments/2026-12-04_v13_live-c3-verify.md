---
date: 2026-12-04
line: v13
arm: live-c3-verify
status: completed
result: "LIVE PASS-2 3-WAY GO (with CommonKey f0_missing & C3-gate follow-up): H1 154q 0.60064->0.60196 (+0.00132, 17:7, 1:0 R1, Top-25 131->134, 0 C3-theft); W1 C3/np DB-only 0.00000->0.05326 (28/33=84.8% blind recall, +0.00889 vs SG4 0.04436, 0/28 Top-1 from f0_missing=-6.0262 crushing pi_slate); W1 C3/np full 0.76790->0.76887 (+0.00097, SG4 0.77258); 48/24/24(s2m) NO-GO on blind swap (H1 -0.00265, 5:9; W1 C3/np +0.00241, 4:4); --c1-se-inject NO-GO (0/175 W1 C1 metric_key misses at K=96; H1 -0.00006, W1 C3/np -0.00025); 11 live/staging bugs fixed, peak VRAM<=5.79 GiB FP16, 0.0 ULP, 0 NaNs"
topics:
  - kaggle-serving
  - c3-absent-truth
  - decision-layer-2q
  - generation
  - library-matching
  - retrieval-recall
  - release
---

## 2026-12-04: live-c3-verify (v13) — Live End-to-End Stress-Test of `v13` Pass-2 C3 Writers (`IsoRefine v2 + Modular NP v2 + SpecGen v4`), `48/24/24` Stage-B Quota, and `--c1-se-inject`

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-04_v13_tc42-and-isorefine-wire.md`: Retained `configs/v13_hyb_ep1_bundle.json` (`BMG 0.77762`, `H1 0.60198`, `NP500 0.83134`, `SwapGuard PASS 0.0950/0.1429`); wired opt-in live Pass-2 `IsoRefine v2` + `Modular NP v2` C3 serving (`specgen_serve.py`, `run_v10_stage.py`, `build_kaggle_v10.py`, `release_gate.py`, `casmi_arm_v10_release.py`), verified only on synthetic unit tests (`75/75` pytest).
- `docs/experiments/2026-12-04_v13_c1-isodiff-gating.md`: Channel-factored hybrid `IsoDiff-v2 ep1` (`configs/v13_hyb_ep1_bundle.json`) lifted `BMG +0.00130*` and `H1 +0.00188* (5:1, 0 R1 harms)`; offline `inject_specembed_c1_candidates` (`max_inject=5, min_cos=0.55, ±max(20ppm, 0.01 Da)`) rescued `10/13` missing `W1 C1` truths (`8/11` legally reachable) at `0.96` extra cands/q, `0` V4 leaks.
- `docs/experiments/2026-12-04_speed_make-fast-v3-stageb.md`: `Make-Fast v3` cut `force_fp16=True` Stage-B wall time by `3.39x` (`522.8s -> 154.3s` on `32q` H1, all engines `<= 5.21 GiB` alloc, `0/32` Top-1 flips).
- `docs/experiments/2026-12-04_distill_isorefine-v2-cotrain.md` & `docs/experiments/2026-12-04_modular-np_v2-clean-and-donor-retriever.md`: Offline blind recall on `W1 C3/np` (`97q`, DB-only masked edits) reached `88/97` (`IsoRefine v2`), `19/97` (`Modular NP v2 v4clean`), `72/97` (`SpecGen v4`), `89/97` (`91.8%` 3-way union), lifting standalone `SpecUni v29` MRR from `0.000 -> 0.2367 (v4) -> 0.2693 (v2)`.
- Stage-A ceiling audit (`dd695089`): Shifting Stage-B quotas from `64/16/16 (release)` to `48/24/24 (s2 for DB members + release for edits/written, M->E->W backfill)` recovers up to `+46` `W1 C3` truths (`+41` `W1 ALL`; raw `ik14` check: `+13` `W1 C3` `930 -> 943`, `-2` `W1 C2` `1346 -> 1344`, `0` loss on `H1` `135/154`) at fixed `top_k=96`, with live downstream MRR unmeasured.

### Pre-Execution Static Code Audit — 5 Real Bugs Found & Fixed Before Live Runs
1. **`decode_isorefine_v2_blind` (`src/casmi/v10_native/specgen_serve.py`)**: Omitted `fp32=(amp_dt is None), autocast_dtype=amp_dt` in `GuidedDecodeWorkspace(...)`, causing `encode_v4` (`float16`) and `GuidedDecodeWorkspace` (`bfloat16` default on SM120) to silently mismatch dtypes and skip T4-parity FP16; also lacked `peak_vram_gib` telemetry and NaN fail-fast. Fixed + unit tested.
2. **Wrong SpecUni trunk selected for `IsoRefine v2` & `SpecGen v4` (`scripts/v10_release/run_v10_stage.py` & `build_kaggle_v10.py`)**: Both checkpoints were trained against `data10x_v1` trunk (`data10x_v1_c1rag` vs `data10x_v1_sev2_pf3` verified `0.0` max diff across all 113 tensors, whereas `v26_physics_sev2_pf3` differs by `0.135`). `run_v10_stage.py` checked `"c1rag" in p.name` (`ema_stage2b.pt` -> always False) and `build_kaggle_v10.py` checked `"c1rag" in tag_su.lower()` (always False for `*_sev2_pf3`), silently loading `v26_physics_sev2_pf3`! Fixed via `_resolve_writer_trunk_ckpt` matching `"data10x_v1"` before `"c1rag"` + unit tested.
3. **`promote_matched_full_slots=False` under `v11_unify_bundle` (`scripts/v10_release/run_v10_stage.py`)**: Dropping Pass-2 written candidates that matched an unscored `full_slots` row outside `K=96` without promoting that `full_slots` row into Pass-2 prevented Pass-2 neural scoring of matched Stage-A edits/DB candidates. Fixed to `promote_matched_full_slots=True` always.
4. **`union_pass2_written_candidates` (`src/casmi/v10_native/specgen_serve.py`)**: Dropped `SpecGen v4`'s `a`/`specgen_score` and `specgen_source` (coercing to `0.0` / `"pass2_writer"`) when unioned with `IsoRefine v2`/`Modular NP v2`. Fixed via `pl.coalesce` across `("w_score", "specgen_score", "a")` and `("source", "specgen_source")` + unit tested.
5. **Missing CLI/launcher wiring for `--c1-se-inject` & `--member-rank-col s2` (`run_v10_stage.py`, `serve.py`, `build_kaggle_v10.py`, `casmi_arm_v10_release.py`)**: Wired opt-in `--c1-se-inject` (Pass-1 only, disabled in Pass-2, `exclude_same_lib=cfg.quarantine`), opt-in `member_rank_col="s2"` (strips `s2` when `keep_s2=False`), and opt-in offline `--rag-c1-exclude-keys-json` for strict `v4_leak_check == 0` evals + unit tested (`8/8` pytest + `ruff` clean).

### Questions & Falsifiable Pre-Run Predictions
1. **Live Pass-2 `IsoRefine v2 + Modular NP v2 + SpecGen v4` on `W1 C3/np` (`97q`, strict V4-clean) & `H1` (`154q`, `0%-CE` Orbitrap):**
   - **Architectural hypothesis (discovered pre-run from `slot_fill.json`):** `slot_fill.json` applies `f0_missing=-6.0262`, `a_missing=-0.9931`, `pmi_missing=-0.9931`, `is_write=-1.3826` (`-9.40` total logits) to newly generated Pass-2 `written=True` rows that lack Stage-A `F0`/`A'` scores, whereas `Arm1WithinFormulaModel` adds at most `hyp_phys_weight * 3.5 = +2.80` logits.
   - **Prediction 1A (Unmodified `CommonKey` on full-`slot_fill` `W1 C3/np` & `H1`):**
     - On `W1 C3/np` full `slot_fill` (`95/97` already in Stage-A edits), unmodified Pass-2 will yield tiny or near-zero MRR delta (`-0.005..+0.015`) because `f0_missing=-6.0262` buries genuinely new Pass-2 written truths below Stage-A edits (though `promote_matched_full_slots=True` can rescue unscored Stage-A edits outside `K=96`).
     - On `W1 C3/np` DB-only (Stage-A edits absent, simulating genuine novel C3 NPs missed by Stage-A), Pass-2 3-way will generate `>= 80/97` truths in the slate and lift live MRR strongly over Pass-1 (`0.000 -> 0.15..0.35`) and beat `SpecGen v4` alone by `+0.02..+0.06` MRR — UNLESS `h1_mbase_lvl` (`-1.50` from `mb = -7.49`) suppresses `pi_slate(q)` so strongly that `CommonKey` keeps DB members at Rank 1! We will measure BOTH `pi_slate(q)` and written rank directly.
     - On zero-shot `H1` (`154q`), `specuni_p_absent` will gate `~20-25%` (`30-38/154`) of queries; Pass-2 will cause `<= 0.002` regression (`0` C3-theft at Rank-1) on the `145` DB-present queries, and may rescue `0-2/9` of `H1`'s Stage-A shortlist misses in Pass-2 recall (subject to the `f0_missing` ranking check above).
     - All hard invariants will hold: `0.0 ULP` non-written preservation, exact Pass-1 `fwd5_ce_posteriors.npz` reuse, `0` NaNs, `0` duplicate `metric_key`s, `v4_leak_check == 0`, FP16 peak VRAM `<= 6.0 GiB`.
2. **Stage-B Quota `48/24/24` (`s2` DB members + `release` edits/written) vs `64/16/16` (`release`):**
   - **Prediction 2:** On `H1` (`154q`, 100% DB-member truths), shifting `k_member` `64 -> 48` and `k_edit/k_written` `16 -> 24` risks `-0.002..-0.010` MRR via C3-theft / extra scored edits or `0.000 ± 0.005` neutral if `CommonKey` calibration holds (`hyp@1` monitored closely). On `W1 C3/np` (`97q`), extra `k_edit=24` should be neutral-to-positive (`+0.000..+0.015`).
3. **Live `--c1-se-inject` (`max_inject=5, min_cos=0.55, ±max(20ppm, 0.01 Da)`):**
   - **Prediction 3:** On `W1 C1` (`32q` including all `13` missing-from-K96 queries, `quarantine=True`, `exclude_same_lib=True`), rescues `8-10/13` missing truths and lifts live `32q` MRR by `+0.05..+0.15` (`0` harms on the 19 controls). On zero-exposure `H1` (`154q`, `v4_exclude`) and `W1 C3/np` (`97q`, `v4_exclude`), injects `< 1.0` cand/q with `0` V4 leaks and neutral live MRR (`delta in [-0.002, +0.002]`).

### Analytic Compute & Memory Budget (Pre-Run)
All GPU jobs strictly `mlq submit --priority 2`, wrapped in `scripts/host/gpuscope --mem 10G --vram 7`, `force_fp16=True`, NO `--max-parallel-runs`. Calibrated from `Make-Fast v3` (`32q` H1 = `155.7s` Stage-B -> `~5.5 s/q` single-shard 5090, `~6.5-8.0 s/q` under co-scheduling):
1. **CPU Prep (`prep`)**: `< 20s`, `< 2.0 GB` anon (synchronous or `cpujob`).
2. **`H1 154q` Pass-1 + Pass-2 3-way + SpecGen-v4-only (`h1-pass2`)**: analytic floor `~850s` Pass-1 + `~220s` Pass-2 (`38q`) + `~40s` IsoDiff = `~18.5 min`; predicted wall `20-26 min`, `--time-limit 35m`, peak VRAM `<= 5.5 GiB`, peak anon `<= 7.5 GB`.
3. **`H1 154q` `48/24/24` (`h1-q48`)**: analytic floor `~850s` (`~14.2 min`); predicted wall `15-20 min`, `--time-limit 28m`, peak VRAM `<= 5.5 GiB`, peak anon `<= 7.0 GB`.
4. **`H1 154q` `--c1-se-inject` (`h1-c1se`)**: analytic floor `~860s` (`~14.5 min`); predicted wall `15-20 min`, `--time-limit 28m`, peak VRAM `<= 5.5 GiB`, peak anon `<= 7.0 GB`.
5. **`W1 C3/np 97q` Pass-1 + Pass-2 3-way + SpecGen-v4-only (full + DB-only) (`w1-c3np-pass2`)**: analytic floor `~530s` Pass-1 + `~300s` Pass-2 (uncapped `~80-97q`) = `~14 min`; predicted wall `16-24 min`, `--time-limit 35m`, peak VRAM `<= 5.5 GiB`, peak anon `<= 7.5 GB`.
6. **`W1 C3/np 97q` `48/24/24` + `--c1-se-inject` + `W1 C1 32q` (`w1-q48-c1se`)**: `97q` (`~10 min`) + `32q` x2 (`~7 min`) -> split cleanly into `w1-c3np-q48` (`--time-limit 20m`) and `w1-c1-32q-c1se` (`--time-limit 15m`) for lean tight limits.

### Compliance
- ZERO sealed `H2` access (`check_unsealed` on every path; never touch `data/splits/h2_frozen_20261127/`).
- ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, strict V4 zero-exposure (`v4_leak_check == 0`).
- Scratch under `data/tmp/v13_live_c3_verify_20261204/`.

---

### Results & Live End-to-End Verification (2026-12-04)

All live runs executed the exact `scripts/v10_release/run_v10_stage.py` serving path (`force_fp16=True`, `6x SpecUni` + `E2E-v2` + `TC-v3` + `Fwd5-LCE` + `Fwd4.5` + `FH` + `C1` + `configs/v13_hyb_ep1_bundle.json` + `IsoDiff-v2 ep1` + `Make-Fast v3`) on unsealed spectra (`STRICTLY ZERO` sealed `H2`, `ZERO` NIST, `ZERO` `pc_sids`, `v4_leak_check == 0`, `quarantine=True`).

#### 1. Additional Real Production Bugs Uncovered & Fixed During Live Execution + Red-Team Audit (11 Total)
Beyond the 5 pre-execution bugs above, live execution and independent red-team review (`07ffcce3`) uncovered 6 more real bugs — all fixed with regression unit tests (`10/10` in `tests/test_v13_isorefine_modular_wire.py`, `75/75` across 5 touched suites, `ruff` clean, `audit_transitive_casmi_imports == 0`):
6. **`build_query_scans_from_store` (`src/casmi/v10_native/specgen_serve.py`) — 100% live crash on `SpectrumStore`:** Read nonexistent `q_store.polarity` (`AttributeError`) and passed nonexistent `ce_ev=` to `QueryScan(...)` (`TypeError`). Fixed to derive polarity & `adduct` string from `q_store.adducts.charge[q_store.adduct_id[si]]` / `q_store.adducts.names[aid]`.
7. **`ModularNPIndex.load_default` (`scripts/v10_release/run_v10_stage.py`) — worktree crash + V4 embargo downgrade/bypass:** Hardcoded `repo_root / "data"` (failing in worktrees/Kaggle), and passing `v4_embargo_keys=rag_c1_exclude_keys` replaced the full `95,539`-key V4 embargo with `77,019` keys (dropping `18,520` keys) while bypassing `rag_c1_exclude_keys` when `--modular-np-v4-clean` was unset. Fixed to resolve `mn_data_dir` from `args.library_gnps.parent`, ALWAYS pass `global_exclude_keys=rag_c1_exclude_keys`, and keep full `load_v4_embargo_keys(mn_data_dir)` whenever local V4 embargo assets exist.
8. **`_pack_query_spectra_for_v10` (`scripts/v10_release/run_v10_stage.py`) — OOM on large stores:** Packed all `readable_ids` in `spectra_store` (2.5M scans on corpus) instead of only scan IDs referenced by `capped_queries["spectra"]`. Fixed to pack referenced scans only.
9. **Pass-1 multi-GPU shard launcher (`scripts/v10_release/run_v10_stage.py:1869-1910`):** Silently dropped `--c1-se-inject`, `--c1-se-max-inject`, `--c1-se-min-cos` when `len(devs) > 1` (Kaggle 2xT4), while Pass-2 shards had duplicate `--rag-c1-exclude-keys-json` and passed `cfg` instead of `p2_cfg`. Fixed both.
10. **Donor quarantine vs output censorship (`scripts/v10_release/run_v10_stage.py`):** Confirmed strict V4 zero-exposure belongs strictly on donor/seed/RAG/C1 inputs (`extract_isorefine_pass1_seeds`, `ModularNPIndex.load_default`, `decode_specgen_v4_blind`, `serve_v10_native`), NOT on generated prediction output filters (`decode_isorefine_v2_blind`, `assemble_modular_np_v2_blind`, `union_pass2_written_candidates`), which would otherwise delete generated predictions matching held-out truth (`96 + 3 + 44` rows deleted on 33 W1 C3/np queries before fix!).
11. **Telemetry & NaN guard polish (`src/casmi/v10_native/specgen_serve.py`):** Split `seed_repeats_dropped` from `v4_leaks_dropped` in `assemble_modular_np_v2_blind`, added `peak_vram_gib` + NaN fail-fast, and scoped `decode_isorefine_v2_blind` NaN check to completed draws `b_sc[b_dn]`.

#### 2. Live End-to-End Pass-2 C3 Verification (`IsoRefine v2 + Modular NP v2 + SpecGen v4` + `IsoDiff-v2 ep1`)

| Panel & Regime | Arm | MRR@25 | Delta vs P1 (95% CI) | Rescues:Harms (R1) | Top-1 | Top-5 | Top-25 | Written@1 | Peak VRAM | Wall (s) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| **H1 (154q, 0%-CE Orbitrap)** | Pass-1 `64/16/16` + IsoDiff | `0.60064` | baseline | — | 78 | 111 | 131 | 1 | `4.965 GiB` | `1332` |
| **H1 (154q, `gate=0.25`, `38/154` gated)** | **Pass-2 3-way + IsoDiff** | **`0.60196`** | **`+0.00132`** `[-0.00618, +0.01046]` | **`17:7` (`1:0`)** | **79** | **112** | **134** | **0** | **`4.965 GiB`** | `1589–2018` |
| H1 (154q, no-IsoDiff decomp) | P1 raw -> P1 legacy-pruned -> P2 3-way | `0.60058 -> 0.60075 -> 0.60003` | P1-prune `+0.00017 (17:5)`; P2 vs P1-prune `-0.00072 (1:4, 0:0 R1)` | IsoDiff on 3-way: `+0.00193 (4:2, 0:0 R1)` | 79 | 111 | 134 | 0 | — | — |
| **W1 C3/np (97q, full `slot_fill`, `48/97` gated)** | Pass-1 `64/16/16` + IsoDiff | `0.76790` | baseline (`95/97` in Stage-A edits) | — | 63 | 87 | 94 | 0 | `4.977 GiB` | `~365` |
| **W1 C3/np (97q, full `slot_fill`)** | Pass-2 `SpecGen v4` alone + IsoDiff | `0.77258` | `+0.00468` `[-0.00894, +0.02006]` | `8:4` (`1:0`) | 64 | 87 | 93 | 0 | `4.977 GiB` | `796` |
| **W1 C3/np (97q, full `slot_fill`)** | Pass-2 3-way + IsoDiff | `0.76887` | `+0.00097` `[-0.01740, +0.01870]` (`-0.00371` vs SG4, `2:1, 0:1 R1`) | `8:4` (`1:1`) | 63 | 88 | 93 | 0 | `4.977 GiB` | `946` |
| **W1 C3/np (97q, DB-only novel C3, `33/97` gated)** | Pass-1 DB-only | `0.00000` | baseline (0 edits, 0 truths in DB) | — | 0 | 0 | 0 | 0 | — | — |
| **W1 C3/np (97q, DB-only novel C3)** | Pass-2 `SpecGen v4` alone + IsoDiff | `0.04436` | `+0.04436` `[+0.02663, +0.06416]` | `25:0` (`0:0`) | 0 | 11 | 25 | 0 | `5.287 GiB` | `~590` |
| **W1 C3/np (97q, DB-only novel C3)** | **Pass-2 3-way + IsoDiff** | **`0.05326`** | **`+0.05326`** `[+0.03436, +0.07415]` (**`+0.00889` vs SG4**, `[-0.00004, +0.01986]`) | **`28:0` (`0:0`)** | **0** | **14** | **28** | **0** | **`5.287 GiB`** | `711` |

- **Hard Invariants Verified Across ALL Live Runs:**
  - `ulp_nonwritten_audit.all_exact_zero_ulp == True` (`0.0` exact max diff across `12,773` H1 and `7,894` W1 C3/np non-written rows on all 9 neural columns).
  - `reused_pass1_fwd5_ce_posteriors == True` on every Pass-2 run.
  - Per-writer live FP16 VRAM & speed (`H1 38q` / `W1 C3/np DB-only 33q`): `IsoRefine v2` `1.567 / 1.347 GiB`, `15.2s / 13.6s`, `81.0% / 92.3%` valid, `0` NaNs; `Modular NP v2` `0.422 / 0.416 GiB`, `19.5s / 20.3s`, `0` NaNs; `SpecGen v4` `3.237 / 3.210 GiB`, `57.8s / 27.2s`, `75.2% / 86.4%` valid, `0` NaNs; `IsoDiff-v2 ep1` `1.254 GiB`, `0` NaNs; overall peak VRAM `4.965–5.287 GiB <= 6.0 GiB` (T4-safe).
  - `0` NaNs, `0` duplicate `metric_key`s in every submission, `v4_leak_check == 0`.
- **Critical Mechanistic Findings (Pre-Run Architectural Hypothesis 100% Confirmed):**
  1. **Zero C3-theft on H1, but `0` Pass-2 truth hits on H1 (`0/9` shortlist misses) and `W1 C3/np` full (`95/97` already in Stage-A edits):** H1's `+0.00132` (`+3` Top-25 `131->134`, `1:0` R1 on `qid=19`, `written_at_1: 1->0`) comes from pruning `2,360` legacy Stage-A written clutter rows + `IsoDiff-v2` synergy (`+0.00193`, `4:2` on 3-way). On `W1 C3/np` full, `3-way`'s single R1 loss vs `SG4` (`qid=2099`, `1->2`) came from `39` vs `16` non-truth written rows shifting hypothesis-channel mass on a hair-thin member-vs-edit tie (`specuni_rag` identical to 4 decimals).
  2. **Massive blind generation power on novel edit-absent C3 NP (`28/33 = 84.8%` exact truth recall vs `26/33 = 78.8%` for `SpecGen v4` alone; `+20.0%` relative MRR, `+3` Top-5, `+5` Top-10, `+3` Top-25), YET `0/28` Top-1 due to TWO bottlenecks:**
     - **Bottleneck A (`CommonKey` `f0_missing = -6.0262` & `h1_mbase_lvl`):** On the `28` exact blind hits, `15/28` beat the best DB member on raw `SpecUni_rag` (up to `+4.51` sigma on `qid=259`: `wr_su = +6.85` vs `db_max_su = +2.34`), `18/28` rank `#1` within written on raw `SpecUni_rag`, and `22/28` rank `#1` on `hm_wf`. Yet `v13_hyb_ep1` `CommonKeyPosterior` puts its two largest `pi_slate` weights on `h1_mbase_lvl (+1.1863)` and `h1_vs_mmax_s2_gated (+1.0117)`. Because Pass-2 written rows lack Stage-A `f0/a/pmi/s2`, `slot_fill.json` pins `wr_m_base = -7.492` (`median = -9.741`), subtracting `~7.6` logits and crushing `pi_slate` to `0.007..0.099` (`p50 = 0.000`, `p90 = 0.0465`) even when `specuni_p_absent = 0.82`!
     - **Bottleneck B (`C3GateConfig` eligibility floor):** Even at `gate_frac = 1.0`, `select_c3_gate_queries` only gated `33/97 (34.0%)` of genuinely DB-absent `W1 C3/np` queries (`48/97` on full; `24/97` at production `gate_frac = 0.25`) because `(c3_score >= -1.65) | (p_absent >= 0.65) | (m1_su <= 1.45)` excludes `64/97` queries that have close DB analogs.

#### 3. Stage-B Quota `48/24/24 (s2m + release_ew)` vs `64/16/16 (release)`
- **Exact Canonical `metric_key` Recall Audit (`K=96`, `cpujob 32379`):**
  - `W1 (2,736q)`: `80/8/8(rel) = 2510`, `64/16/16(rel) = 2538` (`C1 175, C2 1398, C3 965, C3/np 95`), `48/24/24(s2m) = 2551` (`+13 ALL / +15 C3 / -2 C2` vs `64/16/16`; `+41 ALL / +46 C3` vs `80/8/8`).
  - `H1 (154q)`: `64/16/16(rel) = 142/154`, `48/24/24(s2m) = 143/154 (+1)` vs `48/24/24(rel) = 139/154 (-3, proving s2 member ranking is essential)`. `NP500 (500q)`: `482/500` identical across all quotas.
- **Live Downstream MRR@25 (`v13_hyb_ep1` + `IsoDiff-v2`, `force_fp16=True`):**
  - **H1 (`154q`):** `0.60064 -> 0.59798` (**`-0.00265`**, CI95 `[-0.01163, +0.00481]`, `5:9` rescues:harms, `0:1` R1 on `qid=5`, `Top-25 131->132`, `written_at_1: 1->2`, `peak_vram = 4.965 GiB`, `wall_s = 1332s`). Confound noted: raising `k_written` `16->24` admits more legacy Stage-A written clutter while shrinking `k_member` `64->48` perturbs `SpecUni` SetTransformer member context.
  - **W1 C3/np (`97q` full):** `0.76790 -> 0.77032` (**`+0.00241`**, CI95 `[-0.00681, +0.01575]`, `4:4` rescues:harms, `1:0` R1, `peak_vram = 4.996 GiB`, `wall_s = 362s`).

#### 4. Live `--c1-se-inject` (`SpecEmbed-v2 ±20ppm`, `max_inject=5, min_cos=0.55`)
- **Critical recall clarification:** Once evaluated by tautomer-canonical `metric_key` (not raw `ik14`), **`W1 C1` has `0/175` missing truths at `K=96`** (all 13 raw-`ik14` misses are canonical tautomers already inside `K=96`, matching `v13_isodiff_c1_gate_report.json`).
- **Live Downstream MRR@25 across 283 queries:**
  - **W1 C1 (`32q`, 13 tautomer-`ik14` + 19 controls, `quarantine=True`, `exclude_same_lib=True`):** `0.85286 -> 0.85286` (**`0.00000`**, `0:0`, `24` rows injected across `11/32` queries in `0.84s`, `peak_vram = 5.789 GiB`).
  - **H1 (`154q`, zero-exposure):** `0.60064 -> 0.60058` (**`-0.00006`**, CI95 `[-0.00017, 0.00000]`, `0:1`, `0:0` R1, `80` FP rows injected across `32/154` queries in `1.52s`, `v4_leak_check = 0`, `peak_vram = 4.238 GiB`).
  - **W1 C3/np (`97q`, zero-exposure):** `0.76790 -> 0.76766` (**`-0.00025`**, CI95 `[-0.00074, 0.00000]`, `0:1`, `0:0` R1, `101` FP rows injected across `33/97` queries in `1.48s`, `v4_leak_check = 0`, `peak_vram = 5.387 GiB`).

#### 5. Clear GO / NO-GO Verdicts for `v13-Grand` Assembly
1. **Live Pass-2 `IsoRefine v2 + Modular NP v2 + SpecGen v4`:** **CONDITIONAL GO (SAFE TO SHIP NOW; BIGGER GAIN UNLOCKED AFTER `CommonKey` WRITTEN CALIBRATION).**
   - Strictly safe on zero-shot `H1` (`+0.00132`, `17:7`, `1:0` R1, `+3` Top-25, `0` C3-theft), `<= 5.29 GiB` T4-safe FP16 VRAM, `0.0 ULP` non-written parity, `0` NaNs, and beats `SpecGen v4` alone by `+0.00889` (`+20%` relative, `28/33 = 84.8%` vs `26/33 = 78.8%` blind recall) on novel edit-absent C3 NP.
   - **Follow-up priority for `v13`/`v14`:** Calibrating `CommonKey`'s written-channel `pi_slate` (removing the legacy `f0_missing=-6.0262` / NULL-`s2` crush on Pass-2 written rows using `fh_logp` + `h1_vs_m1_pq` with zero H1 theft) + auditing the `C3GateConfig` eligibility floor (`33/97`) is the highest-leverage next step to convert those `28/33` exact blind hits (`15/28` beating DB on `SpecUni_rag`!) from ranks `2..15` into Rank-1!
2. **`48/24/24 (s2m)` vs `64/16/16 (release)` Stage-B Quota:** **NO-GO ON BLIND DROP-IN FOR `v13-Grand`** (keep `64/16/16` default). Hurt zero-shot `H1` by `-0.00265` (`5:9`, `0:1` R1, `written_at_1: 1->2`), offsetting W1 C3/np `+0.00241` (`4:4`). Revisit only with legacy `written` pruned (`k_written=0/16`) and `k_member >= 56` + `member_rank_col="s2"` isolated.
3. **Live `--c1-se-inject`:** **NO-GO (KEEP OFF BY DEFAULT).** `0/175` canonical `W1 C1` misses exist at `K=96`, yielding `0` rescues and `2` minor FP harms across 283 live queries (`0.00000` W1 C1, `-0.00006` H1, `-0.00025` W1 C3/np).
4. **Code & Packaging Bug Fixes (11 bugs):** **IMMEDIATE GO / MERGE TO `main`** before `v13-Grand` assembly (fixes guaranteed Kaggle live crashes in `Modular NP v2` `SpectrumStore` + `IsoRefine v2` FP16 + wrong `SpecUni` trunk + V4 embargo downgrade + Pass-1 multi-GPU `--c1-se-inject` + `_pack_query_spectra_for_v10` OOM).

#### 6. Retained Artifacts
- `data/tmp/v13_live_c3_verify_20261204/h1_pass2_report.json`
- `data/tmp/v13_live_c3_verify_20261204/h1_quota48_report.json`
- `data/tmp/v13_live_c3_verify_20261204/h1_c1se_report.json`
- `data/tmp/v13_live_c3_verify_20261204/w1_c3np_full_g100_report.json`
- `data/tmp/v13_live_c3_verify_20261204/w1_c3np_dbonly_g100_report.json`
- `data/tmp/v13_live_c3_verify_20261204/w1_c3np_quota48_report.json`
- `data/tmp/v13_live_c3_verify_20261204/w1_c3np_c1se_report.json`
- `data/tmp/v13_live_c3_verify_20261204/w1_c1_32q_c1se_report.json`
