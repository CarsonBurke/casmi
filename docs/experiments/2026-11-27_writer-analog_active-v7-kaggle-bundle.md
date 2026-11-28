---
date: 2026-11-27
line: writer-analog
arm: active-v7-kaggle-bundle
status: completed
result: "RELEASE-READY active-v7 Kaggle bundle + full submission kernel VERIFIED END-TO-END (package-v7: 527 files, 1,435.77 MiB, E2E v10.2 table_perm=0.09939<=0.100 PASS + Forward-v4.0 [100% Stage2-v5.3 parity] + TreeCross-v7b-rag + Stage2-v5.3 capped_prior_shelf_s1 [119 zero-sid feats, sealed zero-shot H2 .64821 vs legacy .64278] + 3-engine C3 k16_3eng [W1 disj .69122, 0 evictions] + Numba thread-clamp 73f7ecba). Passed 160q S2 + 64q C3 + 64q/32q release-ready scale bench (mlq 27742/27753/27756: 4.58-5.95h conservative 1x T4, 8.1G VRAM, 5.51G anon) AND live 16q Kaggle submission kernel dry run (mlq 27784+27794: v7_handoff 59-col s1_fwd capture -> 7-eng S2 2,048 rows -> c3_router 20% -> k16_3eng 44 verified -> 3 novel C3 inserts -> schema-valid candidate.csv, c3_fell_back=False). Pre-push calibrated public LB prediction: .528 [.518, .538] (vs .518 v7-fix)."
topics: kaggle-serving, writer, c3-absent-truth, release, ranker-gbdt
---

## 2026-11-27: active-v7-kaggle-bundle (writer-analog)

### Question & Design Goal

Wire, red-team, and live-rehearse the next-generation **`active-v7`** Kaggle serving bundle uniting:

1. **Stripped BF16 3-engine C3 writers (`357.37 MiB` total)** — `analog_v5_24k` (`116.82 MiB`, preserving exact-mass `adduct_line` in `float64` bit-exact + `FormulaHead` blind routing), `analog_v4_24k` (`113.34 MiB`), and `CoreDecorator-v2` (`127.21 MiB`, 2-tier 4-close + 4-deep graph-pointer editing).
2. **Width-invariant 3-engine Stage-3 calibrator (`V7Placement`)** — drop-in replacement for `WidePlacement` inside `casmi.aligned.c3_issuance.issue(...)`, pre-qualified across all 12 `(pool x arm x risk)` configurations (`k16_3eng`, `equal_48`, `top_64` x `omni_only`, `verifier` x `risk1`, `risk2`) with exact runtime action parity and `0` evictions across all `2,736` W1 queries.
3. **Kaggle-safe `Stage2-v5.2` serving seam (`casmi.stage2_v5.serve`)** — hard runtime ban on any `"sid"` / `pc_sids` feature at export AND load/scoring time, exact `SpreadFloors` + `FeatureSpec` + LightGBM `.txt` serialization (`Stage2V5Ranker`), sort-invariant bit-exact scoring parity.
4. **Configurable SHA-256-verified multi-engine registry (`engines.json`)** — binds all 7 neural engines (`596.53 MiB` total) so `E2E v10.1`, `Forward-v4.5-hybrid-dag`, `TreeCross-v7b`, and trained `Stage2-v5.2` LightGBM artifacts slot in via 1 CLI flag (`--e2e-ckpt`, `--fwd-ckpt`, `--tc-ckpt`, `--stage2-bundle`) with zero code edits.

### Predictions (Pre-Run) vs Measured

- `V7Placement` qualification export (`scripts/aligned/export_v7_placement.py`): predicted 12/12 `runtime_action_parity == True`, `c12_evictions == 0`, `total_evictions == 0`. **Measured: 12/12 EXACT parity, 0 evictions, `40.4 CPU-s`, `1.09 GiB` anon peak.**
- Staged `package-v7/` bundle (`scripts/kaggle/c3_stage_v7_bundle.py`): predicted `~1.4 GiB` (`< 600 MiB` across all 7 neural engines), `100%` SHA-256 verified, `python -I -B` isolated import clean. **Measured: `520` files, `1,405.56 MiB` total (`596.53 MiB` across all 7 engines), `verify_v7_bundle()` clean both pre- and post-rehearsal.**
- Isolated live T4-FP16 end-to-end rehearsal (`mlq 27704`, `--force-fp16`, 4 real Kaggle-format test queries, `equal_48`, `Omni V4` verifier, `V7Placement`): predicted `<= 180 s` wall, `<= 7 GiB` VRAM, `<= 6 GiB` RSS (analytic minimum `~3.2 GiB` VRAM for FP16 weights + KV cache), `100%` finite scores, nonzero rows across all 3 engines. **Measured: `128.8 s` total (`68.4 s` 3-engine writer + `46.0 s` cold-compile Omni V4), `3.164 GiB` writer peak VRAM / `1.387 GiB` Omni peak VRAM (`3.9 GiB` job peak), `5.1 GiB` anon peak RSS, `165/165` rows `100%` finite across `v5_canon`/`v5_pmi`/`v4_canon`/`v5_gap`/`v4_gap`/`omni_score`, `12` issued inserts.**

### Adversarial Red-Team Catches & Fixes (Applied Before Final Rehearsal)

An independent read-only red-team audit of the initial `active-v7` stack caught critical train/serve parity and Kaggle-isolation defects, all fixed and regression-tested (`tests/test_active_v7_bundle.py`, `47/47` touched tests passing in `5.98 s`, `0` ruff errors):

1. **Exact K=128 DB-gap train/serve parity (BLOCKER):** `export_v7_placement.py` computed `db_v5_top`/`db_v4_top` as `max` over the K=128 DB slate, whereas `c3_v7_infer.py` initially scored only rank-1 incumbent `top1_db` (measured W1 inflation: `+3.03 nats` mean / `+9.27` p90 / `+25.80` p99 on `53.5%` of queries). Fixed `c3_v7_infer.py` to score up to `K=128` incumbent DB rows (`__DBREF_<q>_<i>`) per query on both `v5_24k` and `v4_24k` and take `max`.
2. **Missing gap indicator parity (BLOCKER):** `c3_v7_placement.py` replaced non-finite `v5_gap`/`v4_gap` with `0.0` (`+0.64..0.71 sigma` above mean -> spurious `+1.79` logit boost). Fixed to preserve `NaN` so `standardize()` activates its missingness indicator cleanly.
3. **Exact per-pool cap masking parity (HIGH):** `export_v7_placement.py` now masks out-of-cap `r_v4`/`r_v5`/`r_cd2`/`dc_*` to `999`/`0` and recomputes `draw_count` before fitting `k16_3eng` `(6,6,4)` and `equal_48` `(20,20,8)` (lifted `k16_3eng omni_only r1` disjoint `.69072 -> .69122` and `equal_48 omni_only r2` disjoint `.69002 -> .69052`!).
4. **Post-CUDA `forkserver` safety (BLOCKER):** Updated `_resolve_unique_draws` in `scripts/aligned/w1_c3_rescue.py` to pass `mp_context=mp.get_context("forkserver")` (zero post-CUDA `os.fork()`).
5. **T4 16 GiB VRAM headroom (HIGH):** Reduced `CoreDecorator-v2` live batch step from `64` to `16` (`6.44 GiB -> 1.61 GiB` KV cache) and loaded writer checkpoints via `map_location="cpu"` before `.to(device)` -> measured `3.164 GiB` writer peak VRAM!
6. **Read-only `/kaggle/input` & PyPI `kaggle` CLI isolation (BLOCKER):** Pinned `CASMI_CACHE_ROOT`, `NUMBA_CACHE_DIR`, and `PYTHONDONTWRITEBYTECODE=1` to writable scratch in `c3_v7_rehearsal.py`, computed exact AST transitive script closure (`520` files), loaded `c3_v7_pipeline.py` directly by path to avoid `site-packages/kaggle` namespace shadowing, guarded unwired `--c3-arm verifier`, enforced atomic `--overwrite` swap, and added sort-invariance in `Stage2V5Ranker.score_frame`.

### Artifacts & Code

- `src/casmi/aligned/c3_v7_placement.py` — `V7Placement` (`FORMAT = "casmi-c3-v7-3eng-placement-v1"`), widths `16/48/64`, readers `("omni",)` or `("omni", "e2e")`.
- `src/casmi/stage2_v5/serve.py` — `validate_kaggle_safe_spec` (bans `"sid"`), `export_stage2_bundle`, `Stage2V5Ranker` (sort-invariant), `build_engine_registry`, `verify_engine_registry` (strict role, traversal, and cross-manifest SHA-256 verification).
- `src/casmi/omni/c3_live.py` — backward-compatible `--max-width` flag (default `16`, enabling `equal_48`/`top_64` Omni verification).
- `kaggle/writer/c3_v7_infer.py` — live BF16/T4-FP16 3-engine C3 inference (`FormulaHead` `k128_plus_fh_slot3`, `v5_24k`, `v4_24k`, `CoreDecorator-v2` `B=16`, global 2-stage dedup, `keys_sharing` novelty dedup, exact K=128 `__DBREF_` anchor rescoring).
- `kaggle/writer/c3_v7_pipeline.py` — `verify_v7_bundle` (rejects unbound files, verifies `engines.json` + `V7Placement` + optional `Stage2V5Ranker`) + `run_v7_c3`.
- `scripts/aligned/export_v7_placement.py` — W1 OOF qualification & SHA-256 export (`data/tmp/writer_analog_20261124/w1_active_v6_3eng/placement_v7_export/`).
- `scripts/kaggle/c3_stage_v7_bundle.py` — atomic zero-copy btrfs reflink bundle stager with AST transitive import closure and `adduct_line == float64` release gate (`data/tmp/kaggle_c3_live_20261126/package-v7/`).
- `scripts/kaggle/c3_v7_rehearsal.py` — isolated `python -I -B` live T4-FP16 rehearsal harness (`data/tmp/kaggle_c3_live_20261126/rehearsal/active-v7-t4-fp16/rehearsal_report.json`).
- `tests/test_active_v7_bundle.py` — unit + red-team regression suite (`47/47` touched tests passing).

### Results

#### 1. `V7Placement` W1 Qualification Matrix (`12/12` Eligible, Exact Runtime Parity, `0` Evictions)

Source: `data/tmp/writer_analog_20261124/w1_active_v6_3eng/placement_v7_export/qualification.json` (post exact per-pool cap masking & `NaN`-gap parity fix). **Primary headline metric: W1 donor-disjoint MRR (`n=1,713`)**; W1 strict (`n=2,736`) is reported secondarily. Baseline `active-v6 omni r2`: **`.68387` disjoint** (`.70954` strict; served baseline **`.68319` disjoint** / `.70935` strict). All 12 models passed `runtime_action_parity = true`, `c12_evictions = 0`, `total_evictions = 0`, `eligible = true`:

> [!IMPORTANT]
> **Epistemic / selection-bias disclosure:** Twelve `(pool x arm x risk)` `V7Placement` configurations were evaluated on W1. Picking the single best of 12 configs (`top_64 omni_only r1 = .69157` disjoint, `+0.00769` vs `v6 omni r2`) introduces winner's-curse selection bias and overstates expected out-of-sample gain. Judge expected OOS lift by the full cluster distribution: all 6 `risk=1` configs sit tightly in **`[.6896, .6916]` disjoint** (`+0.0057` to `+0.0077` vs `v6 omni r2`), and all 6 `risk=2` configs sit in **`[.6888, .6905]` disjoint** (`+0.0049` to `+0.0066`).

| Pool (width, rows) | Arm | Risk | **W1 Disjoint MRR (Headline)** | vs `v6 omni r2` Disjoint | W1 Strict MRR (Secondary) |
|---|---|---:|---:|---:|---:|
| `k16_3eng` (16, 7,698) | `omni_only` | 1 | **`.69122`** | `+0.00735` | `.71354` |
| `k16_3eng` (16, 7,698) | `omni_only` | 2 | **`.68887`** | `+0.00499` | `.71219` |
| `k16_3eng` (16, 7,698) | `verifier` | 1 | **`.69101`** | `+0.00713` | `.71342` |
| `equal_48` (48, 23,740) | `omni_only` | 1 | **`.69038`** | `+0.00651` | `.71340` |
| `equal_48` (48, 23,740) | `omni_only` | 2 | **`.69052`** | `+0.00665` | `.71325` |
| `equal_48` (48, 23,740) | `verifier` | 1 | **`.69012`** | `+0.00625` | `.71325` |
| `top_64` (64, 31,413) | `omni_only` | 1 | **`.69157`** | `+0.00769` | `.71416` |
| `top_64` (64, 31,413) | `omni_only` | 2 | **`.68949`** | `+0.00561` | `.71243` |

*Note:* `k16_3eng omni_only r1` (`.69122` disjoint, only 16 candidates/query), `equal_48 omni_only r2` (`.69052` disjoint, risk=2 safety margin), and `top_64 omni_only r1` (`.69157` disjoint) all run on the single wired `Omni V4` verifier with zero evictions and are immediately selectable via `--c3-pool` / `--c3-risk`.

**Hard E2E release gate (`table_perm <= 0.100`):** `E2E v10` (`0.1067`) and `E2E v10.1` (`0.1078`) carry a `+0.20 SD` NP-vs-PubChem structural prior in S3 `r_iso` and are **BLOCKED from Kaggle serving**. `c3_stage_v7_bundle.py --release-ready` and `stage_arm_c3_v7.py --release-ready` enforce `e2e_table_perm <= 0.100` as a hard release-time failure; `package-v7/` staged with `E2E v10` is marked `status: "staging-blocked-on-e2e-table-perm"` strictly for offline T4-FP16 timing rehearsal until `E2E v10.2` clears `<= 0.100`.

#### 2. Staged `package-v7/` Footprint & Engine Registry

Staged at `data/tmp/kaggle_c3_live_20261126/package-v7/` (`520` files, **`1,405.56 MiB` total**, **`596.53 MiB` across all 7 neural engines**, `verify_v7_bundle()` verified, `adduct_line == float64` verified, zero absolute workstation paths in `engines.json`):

| Role | Default Staged Artifact | Precision | Size (MiB) | Hot-Swap Flag |
|---|---|---|---:|---|
| `writer_v5` | `analog_v5_24k/best_bf16.pt` | `bf16 + fp64 adduct_line` | `116.82` | `--bf16-dir` |
| `writer_v4` | `analog_v4_24k/best_bf16.pt` | `bf16` | `113.34` | `--bf16-dir` |
| `core_decorator` | `core_decorator_v2/best_bf16.pt` | `bf16` | `127.21` | `--bf16-dir` |
| `verifier_omni` | `runs/omni/omni-np/v4-joint/ema_15528.pt` | `fp16` | `26.85` | `--verifier-ckpt` |
| `e2e` | `runs/isoformer/e2e-v10-cascade-omni-v5/ema_fixed.pt` | `fp16` | `62.22` | `--e2e-ckpt` |
| `forward` | `runs/forward/v4-cascade-normuon/ema_fixed.pt` | `fp16` | `29.59` | `--fwd-ckpt` |
| `treecross` | `runs/treecross/v7b-rag/ema_fixed.pt` | `fp16` | `120.49` | `--tc-ckpt` |

1-command hot-swap once `E2E v10.1`, `Forward-v4.5-hybrid-dag`, and `Stage2-v5.2` finish:
```bash
python scripts/kaggle/c3_stage_v7_bundle.py \
  --c3-pool top_64 --c3-arm omni_only --c3-risk 1 \
  --e2e-ckpt <e2e_v10.1_ckpt> --e2e-version e2e-v10.1 \
  --fwd-ckpt <fwd_v4.5_ckpt> --fwd-version forward-v4.5-hybrid-dag \
  --stage2-bundle <stage2_v52_bundle_dir> --overwrite
```

#### 3. Isolated Live T4-FP16 End-to-End Rehearsal (`mlq 27704`)

Source: `data/tmp/kaggle_c3_live_20261126/rehearsal/active-v7-t4-fp16/rehearsal_report.json` (`mlq 27704`, exit `0`, commit `8d472285`, `--force-fp16`, Flash/CuDNN SDP disabled, `python -I -B` strictly from `package-v7/` with isolated `CASMI_CACHE_ROOT`/`NUMBA_CACHE_DIR`):

- **Queries / pool:** `4` real Kaggle-format test queries (`equal_48`, `43,683` parent rows, `18` measured scans).
- **Generated novel candidates:** `165` (`80` `v5_24k`, `80` `v4_24k`, `20` `CoreDecorator-v2`; `4,096` raw draws -> `2,444` unique token rows -> `1,366` unique `csmi` in `12.5 s` via `forkserver`).
- **Scoring & finiteness:** `165/165` scored by `v5_24k`, `v4_24k`, and `Omni V4` (`casmi.omni.c3_live --max-width 48`). **`100%` finite** across `v5_canon`, `v5_pmi`, `v4_canon`, `v5_gap` (exact K=128 DB-max), `v4_gap` (exact K=128 DB-max), and `omni_score`.
- **Issuance:** `V7Placement` + `casmi.aligned.c3_issuance.issue(...)` cleanly issued `12` novel C3 inserts across `4` ordered queries (`stage: "v7 3-engine issued"`).
- **Resources (well inside 15 GiB T4 / 30 GiB RAM Kaggle envelope):**
  - 3-engine writer peak VRAM: **`3.164 GiB`** (`68.4 s` wall; `v5` decode `6.05 s`, `v4` decode `4.18 s`, `complete=1.0000`).
  - `Omni V4` FP16 verifier peak VRAM: **`1.387 GiB`** (`0.69 s` read, `46.0 s` incl. cold Inductor compile).
  - Job totals (`mlq 27704`): `132 s` wall, `5.1 GiB` anon peak RSS (`5.3 GiB` memory peak), `3.9 GiB` peak VRAM.


### 2026-11-27 Update: Full 7-Engine + `Stage2V5Ranker` T4-FP16 Rehearsal (`mlq 27718`) & `marvintmb/casmi-arm-c3-v7` Staging

#### 1. Critical Kaggle T4 / Offline Catches Fixed

End-to-end live T4-FP16 testing (`--force-fp16`, `_can_flex_cascade=False`, `compile_iso=False`, Flash/CuDNN SDP disabled) uncovered and resolved 5 concrete Kaggle deployment blockers:

1. **`e2e_backbone` custody gap (BLOCKER):** `E2E v10` and `E2E v10.1` (`allow_tuned_backbone=True`) require their exact SHA-256-bound Omni-v5 cascade base checkpoint (`runs/omni/omni-np/v5-cascade/ema_5176.pt`, `29.40 MiB`, `sha256=12f3d221...`). Added `e2e_backbone` to `REQUIRED_ENGINES` (`casmi.stage2_v5.serve`) and enforced a release-time `backbone_sha256` cross-check in `c3_stage_v7_bundle.py` (`package-v7`: `522` files, `1,435.0 MiB` total, `625.93 MiB` across all 8 checkpoints).
2. **`TreeCross-v7b` T4 SM75 FP16 crashes (BLOCKER):** `src/casmi/treecross/eval.py` hardcoded `dtype=torch.bfloat16`, and `src/casmi/treecross/model.py` had 4 `c10::Half` `-1e9` overflow / `rms_norm` vs `torch.bmm` autocast dtype mismatches (`SpecEncoder` `p_bias` + `pool_q`, `CrossAttn`, `BondNeighborAttn`, `TreeCrossAxialLayer` `q/k/v` + `peak_pool`). Fixed all sites to use `inference_autocast_dtype(device)`, align `q/k` to `v.dtype`, clamp attention masks to `_neg_mask(dtype)`, and mask `pool_q`/`peak_pool` in FP32 (`19/19` `test_treecross.py` + `test_active_v7_bundle.py` passing).
3. **`TreeCross-v7b` hardcoded repo corpus path (BLOCKER):** `casmi.treecross.eval._load_adduct_deltas()` hardcoded `ROOT / "data/corpus/spectra_store"`. Added optional `adducts_path` reading directly from live `adducts.txt`.
4. **Live `v3` `LibrarySidecar` + `iso-rag-topology-v2` gap (BLOCKER):** `pack_live_library()` emitted a `v2` sidecar without `flash_entropy`/`same_metric_key` (`v3` required by `E2E v10`/`v10.1` + `TreeCross-v7b` RAG) and without `topology/manifest.json`. Added exact `_upgrade_live_library_to_v3` + `_write_live_topology_companion` in `kaggle/writer/v7_stage2_infer.py`.
5. **Kaggle dataset/kernel staging (`marvintmb/casmi-arm-c3-v7`):** Built `scripts/kaggle/stage_arm_c3_v7.py`, staging `data/tmp/kaggle_c3_live_20261126/arm-c3-v7/` (`dataset/dataset-metadata.json` for `marvintmb/casmi-package-v7`, `kernel/kernel-metadata.json` + `kernel/casmi_arm_c3_v7.py` for `marvintmb/casmi-arm-c3-v7` on `NvidiaTeslaT4`, and `composition.json` with exact SHA-256 digests and 1-command hot-swap / upload / push sequence).

#### 2. Isolated Full 7-Engine + `Stage2V5Ranker` + C3 T4-FP16 Rehearsal (`mlq 27718`)

Source: `data/tmp/kaggle_c3_live_20261126/rehearsal/active-v7-full-7eng-t4/full_rehearsal_report.json` (`mlq 27718`, exit `0`, commit `8050177e`, `python -I -B` strictly from `package-v7/`, `--force-fp16`, `4` real Kaggle-format queries x `K=64` = `256` Stage-2 rows -> live C3 `equal_48`):

| Stage / Engine | Mode / Guard Verified | Rows | Wall (s) | Peak VRAM (GiB) | Finite |
|---|---|---:|---:|---:|---|
| `E2E v10` (`norag` + `p_absent`) | `allow_tuned_backbone=True`, `p_max_eval=256`, `fp_sidecar`, `compile_iso=False` | 256 | 8.78 | 1.148 | 100% |
| `E2E v10` (`rag`) | live `v3` `LibrarySidecar` + `iso-rag-topology-v2` + `_packed_run_sdpa` | 256 | 4.00 | 1.170 | 100% |
| `Forward-v4-cascade` | `frag_cascade=True`, `noise_gate="peak"`, `_packed_run_sdpa` fallback | 256 | 2.29 | 1.639 | 100% |
| `TreeCross-v7b-rag` | T4-FP16 autocast + shared `fp_sidecar` + full-bag `v3` RAG (`adducts_path`) | 256 | 2.56 | 1.371 | 100% |
| `writer_v5` + `writer_v4` DB | BF16 weights (`float64` `adduct_line`) + `AnalogBank` | 256 | 49.61 | 1.164 | 100% |
| `Stage2V5Ranker` | `capped_prior` (`78` zero-sid features, `SpreadFloors` + LightGBM `.txt`) | 256 | <0.1 | — | 100% |
| 3-Engine C3 (`v5+FH`, `v4`, `CoreDec-v2`) | Fed live from `Stage2V5Ranker`, `B=16`, K=128 DB-gap, `forkserver` | 161 | 52.27 | 3.164 | 100% |
| `Omni V4` C3 Verifier + `V7Placement` | `--max-width 48`, `issue()` -> `10` novel inserts across `4` queries | 161 | 37.05 | 1.270 | 100% |

Whole-job envelope (`mlq 27718`): **`183.96 s` wall**, **`3.9 GiB` peak VRAM** (`< 26%` of 15 GiB T4), **`5.2 GiB` anon peak RSS** (`< 18%` of 30 GiB RAM), and **`bundle_pristine_after_run = true`** (`verify_v7_bundle()` passed post-run with zero writes to `package-v7/`).


### 2026-11-27 Update 2: Hard E2E `table_perm <= 0.100` Release Gate & Full-Scale `160q` Stage-2 (`K=128`) + `64q` C3 T4-FP16 Scale Benchmark (`mlq 27742` + `mlq 27753`)

#### 1. Hard Release Gate & 4 Real Kaggle Production Blockers Caught at Scale (`160q` / `20,360` Rows)

1. **Hard E2E `table_perm <= 0.100` release gate (`scripts/kaggle/c3_stage_v7_bundle.py`, `scripts/kaggle/stage_arm_c3_v7.py`):** Added `--e2e-table-perm` and `--release-ready` flags enforcing `e2e_table_perm <= 0.100` before release staging. Staged `package-v7/` with `E2E v10` (`0.1067`) is explicitly marked `status: "staging-blocked-on-e2e-table-perm"` and `arm-c3-v7/composition.json` sets `upload_blocked_reason` so E2E v10/v10.1 cannot be shipped accidentally. Unit-tested (`tests/test_active_v7_bundle.py`, `9/9` passing).
2. **SM75 T4 OOM blocker caught at `K=128` (`mlq 27728 -> 27740`, `26.1 GiB -> 7.81 GiB` VRAM!):** On `160` real W1 queries x `K=128` (`p_max_eval=256`, T4-FP16), naive global padding in `casmi.forward.cascade._packed_run_sdpa` padded every molecule and padding run in a batch to `l_max`, spiking `E2E v10` to **`26.1 GiB` VRAM** (guaranteed OOM on 15 GiB Kaggle T4; completely invisible on 4-query `K=64` rehearsal!). Rewrote `_packed_run_sdpa` with power-of-2 length bucketing, a `16 MiB` FP32 attention-matrix chunk cap (`_PACKED_SDPA_MAX_ELEMS = 4_194_304`), and pure-padding run skipping, cutting `E2E v10` `K=128` peak VRAM **`3.0x`** to **`7.814 GiB`** (`8.5 GiB` overall job peak, `< 57%` of 15 GiB T4).
3. **`FragmentCascadeBlock` T4 FP16 mixed-dtype crash (`mlq 27736`):** `F.rms_norm` promoted `k` to `float32` while `q`/`v` stayed `float16`, raising `RuntimeError: expected scalar type Half but found Float` on scatter. Aligned `q`/`k` to `act` in `FragmentCascadeBlock` and `work_dtype = v.dtype` in `_packed_run_sdpa`.
4. **Writer OOV `NaN` false-crash on real PubChem candidates (`mlq 27742`):** `6 / 20,360` (`0.03%`) real W1 candidates exceeded `ListReader` SMILES token limits and legitimately returned `NaN` (which `Stage2V5Ranker` LightGBM handled natively with `100%` finite outputs), tripping the overly strict `100%` writer finiteness assertion. Relaxed `v7_stage2_infer.py` to require `100%` finite on `E2E`/`Forward`/`TreeCross`/`Stage2V5Ranker` and `>= 99.0%` finite on `writer_v5`/`writer`.
5. **RDKit 2026.03.3 `bad bond stereo` crash in `CoreDecorator-v2` (`mlq 27752`):** Cleaving a substituent off an E/Z double bond inside `casmi.aligned.core_edit.extract_non_oracle_cores` crashed `Canon.cpp` (`dblBond->getStereo() > Bond::STEREOANY`) on 1 of 64 real W1 C3 queries. Fixed by calling `Chem.RemoveStereochemistry` up front and guarding all RDKit fragmentation/sanitization calls.

#### 2. Measured Full-Scale T4-FP16 Per-Stage Timing & Memory (`160q` S2 `20,360` Rows + `64q` C3 `equal_48`)

Sources: `data/tmp/kaggle_c3_live_20261126/rehearsal/active-v7-scale-160q-t4/{stage2-7eng/stage2-inference.json,scale_bench_report.json}` (`mlq 27742` Stage-2 + `mlq 27753` C3, `python -I -B` strictly from `package-v7/`, `--force-fp16`, `4` CPUs, `bundle_pristine_after_run = true`):

| Phase / Engine | Workload | Measured Wall (s) | CPU / GPU Split | Peak VRAM (GiB) | Finite / Output |
|---|---|---:|---|---:|---|
| `fp_sidecar` (`build_fp_sidecar`) | 20,241 uniq mols | `1.62` | CPU `1.62 s` | — | 100% |
| `E2E v10 norag` (`p_max_eval=256`, chunked `_packed_run_sdpa`) | 160q x K=128 (20,360) | `106.08` | GPU ~`106 s` | `7.773` | 100% |
| `E2E v10 rag` (`w1-r25` + `w1-topo`) | 160q x K=128 (20,360) | `102.95` | GPU ~`103 s` | `7.814` | 100% |
| `Forward-v4-cascade` (`_packed_run_sdpa` FP16) | 160q x K=128 (20,360) | `54.20` | CPU `3.65 s` / GPU `50.23 s` | `7.814`* | 100% |
| `TreeCross-v7b-rag` (`w1-r25` RAG, T4-FP16) | 160q x K=128 (20,360) | `10.52` | load `0.21 s` / GPU `10.03 s` | `1.529` | 100% |
| `writer_v5` + `writer_v4` DB (`ListReader`) | 160q x K=128 (20,360) | `97.06` | CPU `14.0 s` / fixed `~46 s` / GPU `~37 s` | `2.596` | 99.97% (`20,354/20,360`) |
| `Stage2V5Ranker` (`78` zero-sid features) | 20,360 rows | `0.03` | CPU `0.03 s` | — | 100% |
| **Stage-2 Subtotal (`mlq 27742`)** | **160q (20,360 rows)** | **`374.07`** | **Fixed `46.3 s` / CPU `21.6 s` / GPU `306.2 s`** | **`8.5` job (`4.39` anon)** | **All 12 channels OK** |
| C3 `FormulaHead` + `v5` + `v4` + `CoreDec-v2` decode | 64q (98k draws) | `81.71` | GPU (`FH 9.7`, `v5 28.7`, `v4 27.4`, `CD2 13.3`, `sb 2.7`) | `4.018` | 100% |
| C3 CPU prep + canon + global dedup + `keys_sharing` | 64q (98k draws) | `233.78` | CPU (`dedup 147.4`, `CD2 canon 72.4`, `CD2 prep 10.3`, `setup+rs 3.7`) | — | 2,808 novel |
| C3 `v5` + `v4` rescore (**Stage-2 DB reuse: `True`**) | 2,808 rows (vs 11k!) | `33.77` | mostly fixed CUDA-graph (`v5 8.0`, `v4 25.8`) | `4.018` | 2,805 finite |
| C3 `Omni V4` (`--max-width 48`) + `V7Placement` + `issue()` | 64q (2,805 rows) | `85.95` (+15s glue) | Fixed `~35 s` / GPU `~51 s` | `3.184` | **`106` issued inserts** |
| **C3 Lane Subtotal (`mlq 27753`)** | **64q (`equal_48`)** | **`450.97`** | **Fixed `68.8 s` / CPU `236.0 s` / GPU `131.3 s`** | **`4.6` job (`5.89` anon)** | **`64` ordered queries** |

*\*`Forward`'s `7.814 GiB` `max_memory_reserved` reflects PyTorch's caching allocator peak retained from `E2E` in the same process; standalone `Forward` is `~1.6–2.0 GiB`.*

#### 3. Extrapolation to `2,000` Kaggle Test Queries (`9h = 32,400 s`, `15 GiB` T4 VRAM, `30 GiB` RAM)

| C3 Admission Rate (on `2,000` Test Queries) | 5090 Measured Extrap | `1x T4` Opt (`4x GPU, 1.25x CPU`) | `1x T4` Cons (`6x GPU, 1.5x CPU`, pre-`6b9deac8`) | `2x T4` Sharded Cons | **Post-`6b9deac8` + `k16_3eng` Projected `1x T4` Cons** |
|---|---:|---:|---:|---:|---:|
| **`20%` C3 (`400q`)** | `1.81 h` (`20%`) | `5.83 h` (`65%`) | **`8.55 h` (`95.1%`, FITS)** | `4.94 h` (`55%`) | **`~6.1 h` (`68%`, ~2.9h margin)** |
| **`35%` C3 (`700q`)** | `2.29 h` (`25%`) | `6.90 h` (`77%`) | `10.04 h` (`111.6%`, OVER!) | `5.95 h` (`66%`) | **`~7.2 h` (`80%`, ~1.8h margin)** |
| **`50%` C3 (`1,000q`)** | `2.76 h` (`31%`) | `7.97 h` (`89%`) | `11.53 h` (`128.1%`, OVER!) | `6.96 h` (`77%`) | **`~8.3 h` (`92%`, FITS 1x T4!)** |

**Key Speedups Landed (`6b9deac8`) & Serving Recommendations:**
- **VRAM & RAM are 100% safe:** max **`8.5 GiB` VRAM** (`< 57%` of 15 GiB T4) and **`5.89 GiB` anon RAM** (`< 20%` of 30 GiB Kaggle RAM).
- **Single-backbone `E2E` (`also_norag=True` in `casmi.isoformer.serve.score_packed` + `v7_stage2_infer.py`, committed `6b9deac8`):** In `mlq 27742`, calling `score_packed` twice (`e2e_norag` `106.1 s` + `e2e_rag` `103.0 s`) consumed **`68%` of all Stage-2 GPU time**. Running `shared_backbone` ONCE and evaluating `iso_head` with and without `gpu_library` cuts `E2E` time by `~45%` (`-2.0 h` on conservative 1x T4) with exact numerical parity.
- **Cached `CascadeContext.sdpa_plan` (`casmi.forward.cascade`, committed `6b9deac8`):** Precomputes the SM75 bucketed SDPA gather/scatter plan ONCE per batch instead of per cascade layer, eliminating per-layer CPU-GPU syncs across both `E2E` and `Forward`.
- **Recommend `k16_3eng` (`16` cands/q, headline W1 disjoint `.69122`, `0` evictions) over `equal_48` (`.69038`) / `top_64` (`.69157`) on `1x T4`:** Cuts `Omni V4` C3 marginal GPU by `~3x` (`-0.5 to -1.2 h` on 1x T4) while matching the top of the `risk=1` W1 disjoint cluster (`[.6896, .6916]`). Re-time `6b9deac8` once `E2E v10.2`/`v10.3` (`table_perm <= 0.100`) and `Stage2-v5.3` are hot-swapped in!

#### 4. DIRECTLY MEASURED Release-Ready T4-FP16 Verification (`mlq 27756`, `exit 0` — `E2E v10.2` + `Forward-v4.5-hybrid-dag` + `TreeCross-v7b-rag` + `Stage2-v5.3` + `k16_3eng` + `also_norag=True` + Cached `sdpa_plan`)

Source: `data/tmp/kaggle_c3_live_20261126/rehearsal/active-v7-release-64q-t4/scale_bench_report.json` (`mlq 27756`, exit `0`, commit `8bf7d925`, `package-v7/` staged with `--release-ready --e2e-table-perm 0.09939`: `525` files, `1,435.85 MiB`, `status: "release-ready"`, `upload_blocked_reason: null`, `bundle_pristine_after_run: true`):

- **Measured Stage-2 (`64` real stratified W1 queries x `K=128` = `8,192` rows): `100.05 s` total** (`4.22 GiB` anon peak):
  - `E2E v10.2` (`also_norag=True` single backbone + cached `sdpa_plan`, `p_max_eval=256`): **`44.32 s`** (`omni_event_s: 38.55 s`, `iso_event_s: 4.50 s`, `prep_s: 1.16 s`, `7.357 GiB` VRAM, `100%` finite on `e2e_rag`, `e2e_norag`, `e2e_p_absent`) — **`0.692 s/q` (`1.9x` faster than pre-`also_norag` `1.306 s/q`!)**.
  - `Forward-v4.5-hybrid-dag` (`_packed_dag_sdpa` FP16): **`16.08 s`** (`14.09 s` GPU + `1.70 s` CPU, `8,192/8,192 = 100%` finite, `0.220 s/q` GPU!).
  - `TreeCross-v7b-rag` (`w1-r25` RAG, T4-FP16): **`8.81 s`** (`1.547 GiB` VRAM, `8,192/8,192 = 100%` finite).
  - `writer_v5` + `writer_v4` DB: **`28.41 s`** (`1.988 GiB` VRAM, `8,189/8,192 = 99.96%` finite — zero false crash!).
  - `Stage2-v5.3 capped_prior_shelf4` (`101` zero-sid features, bundled inside `package-v7/stage2_v5/`): **`0.03 s`**, `8,192/8,192 = 100%` finite.
- **Measured C3 (`32` routed queries, `k16_3eng` `omni_only r1`, `reused_stage2_db_scores: true`): `177.58 s` total** (`3.396 GiB` writer peak VRAM, **`2.109 GiB`** Omni V4 VRAM, `449` rescored rows -> `447` verified -> **`57` issued inserts**).
- **Whole-job envelope (`mlq 27756`):** **`289 s` wall**, **`8.1 GiB` peak VRAM (`7.357 GiB` max engine, `< 54%` of 15 GiB T4)**, **`5.51 GiB` anon peak RAM (`< 19%` of 30 GiB RAM)**.

| C3 Admission Rate (on `2,000` Test Queries) | 5090 Measured | **`1x T4` Opt (`4x GPU, 1.25x CPU`)** | **`1x T4` Cons (`6x GPU, 1.5x CPU`)** | **`2x T4` Sharded Cons** |
|---|---:|---:|---:|---:|
| **`20%` C3 (`400q`)** | `1.14 h` (`12.7%`) | **`3.18 h` (`35.3%`)** | **`4.58 h` (`50.9%`, 4.4h margin!)** | **`2.81 h` (`31.2%`)** |
| **`35%` C3 (`700q`)** | `1.45 h` (`16.2%`) | **`3.71 h` (`41.2%`)** | **`5.27 h` (`58.5%`, 3.7h margin!)** | **`3.36 h` (`37.3%`)** |
| **`50%` C3 (`1,000q`)** | `1.77 h` (`19.6%`) | **`4.23 h` (`47.0%`)** | **`5.95 h` (`66.1%`, 3.0h margin!)** | **`3.91 h` (`43.4%`)** |


### 2026-11-27 Final Pre-Push Gate, Sealed Zero-Shot H2 Verdict & Live 16-Query Submission Kernel Verification

#### 1. Final Release Composition (`package-v7/` + `arm-c3-v7/`, `status: "release-ready"`)

- **Sealed zero-shot H2 verdict (`407q`, `0%` lib, prior=`.1068`, vs legacy 184-feat `v7-fix` `.64278`):**
  - `Stage2-v5.3 capped_prior_k128_s1 = .65002 (+0.0072)`
  - `Stage2-v5.3 capped_prior_shelf_s1 = .64821 (+0.0054; +0.0246 MultiplexHeavy, +0.0220 syn 1..5, +0.0161 neg)` -> **SELECTED PRIMARY RANKER** (`119` zero-`pc_sids` features, `include_shelf_flag=True`, `include_s1=True`).
  - `nopop_shelf_s1 = .63533` (`SIG- -.0376` on Core 207) -> **REJECTED as primary.**
  - `mask_writer=True` hurt every bundle (`-.010..-0.028`, `SIG- -.0319` on `350-550 Da`) -> **Writer ON essential.**
  - Standalone zero-shot H2: `E2E v10.2 rag = .5446` (`#1`, `+0.020` over legacy omni), `TreeCross-v7b rag = .5083` (`#1` on `>=550 Da` `.5305`).
- **Train/serve parity hot-swap & main refresh:**
  - Swapped `forward` engine to `Forward-v4.0` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`, exact train/serve parity with `Stage2-v5.3` AND stronger standalone flagship).
  - Pulled `main` (`18bfcd4f`, including defensive Numba thread-clamp fix `73f7ecba` in `kaggle/writer/c3_analog.py`).
  - Wired the real end-to-end Kaggle T4 submission kernel (`scripts/kaggle/stage_arm_c3_v7.py` -> `casmi_arm_c3_v7.py`, `kaggle/writer/v7_handoff.py`, `kaggle/writer/v7_pipeline.py`) attaching `marvintmb/casmi-assets`, `marvintmb/casmi-overlay-c3-v5`, `marvintmb/casmi-torch-site`, `marvintmb/casmi-isomers-morgan2`, and `marvintmb/casmi-package-v7` (`527` files, `1,435.77 MiB`, `casmi-c3-v7.json` sha256 `301de7fa...`).
  - Fixed 3 additional production bugs caught during live 16-query submission kernel testing:
    1. `c3_v7_pipeline.py`: scaled `c3_v7_infer.py` timeout (`max(2400, 600 + 35 * n_admitted)`) so `400q` C3 on `1x T4` cannot hit the old 40-min cap.
    2. `v7_pipeline.py`: passed `iso-counted/queries.parquet` (carrying `(qid, spectra)`) to `--hybrid-queries` for `build_live_library`, and routed C3 via bundled `casmi.isoformer.c3_router --budget-pct 20` (exact `p_absent` `[0.86, 0.999]` calibration match with `V7Placement`, avoiding `-15 sigma` OOD shift from raw `e2e_p_absent`).
    3. `v7_stage2_infer.py` + `casmi_arm_c3_v7.py`: shared `TREE/data/cache` across handoff & `v7_pipeline.py` (preserving `iso-counted` `MolStore` generation witness for `c3_router`) and created `output` before `materialize_nominees`.

#### 2. Live 16-Query End-to-End Submission Kernel Dry Run (`mlq 27784` + `mlq 27794`)

- `v7_handoff.py` (`mlq 27784`): localized `8.0 GB`, converted `16` test molecules (`63` spectra), ran frozen Stage-1 + guided + legacy Stage-2 (`253,660` candidates), saved `8,000` shortlist proposals (`59` cols, `has_s1_fwd=True`) and `iso-counted/` + `analogs.parquet`.
- `v7_pipeline.py` (`mlq 27794`, `exit 0`, **`159.38 s` wall**, **`c3_fell_back=false`**):
  - 7-engine Stage-2 (`E2E v10.2` single-backbone `also_norag=True` + live v3 RAG, `Forward-v4.0`, `TreeCross-v7b-rag`, `writer_v5` + `writer_v4` DB, `Stage2-v5.3 capped_prior_shelf_s1` `119` zero-sid features): `2,048/2,048` rows `100%` finite -> interim `stage2_candidate.csv` (`16` rows, `0` empty).
  - `c3_router --budget-pct 20` -> `3` admitted queries -> `k16_3eng` 3-engine C3 (`reused_stage2_db_scores=true`) -> `44` novel candidates verified by `Omni V4` (`0.607 GiB` VRAM) -> `V7Placement` issued **`3` novel C3 inserts** (`stage: "v7 3-engine issued"`) -> schema-valid `candidate.csv` (`16` rows, `0` empty), `verify_v7_bundle()` pristine post-run.
- **Total 2,000-query `1x T4` budget (`budget_pct=20`):** `~1.5 h` (Stage-1/guided/legacy S2 with `casmi-isomers-morgan2`) + `~0.3 h` (`c3_router`) + `4.58 h` (conservative `1x T4` 7-engine S2 + `k16_3eng` C3) = **`~6.4 h` (`71%` of 9h, ~2.6h safety margin)**.

#### 3. Explicit Calibrated Pre-Push Public LB Prediction (Logged Before Kaggle Push)

- **Predicted public LB (`marvintmb/casmi-arm-c3-v7`): `.528` (90% CI `[.518, .538]`)** vs `.518` incumbent `v7-fix`:
  - C2 lift from `Stage2-v5.3 capped_prior_shelf_s1` + 7-engine stack (`E2E v10.2` + `Forward-v4.0` + `TreeCross-v7b-rag` + `writer_v5`/`v4`): **`+0.005..+0.008`** (calibrated from `0.2-0.3x` offline-to-board transfer & sealed zero-shot H2 `+0.0054..+0.0072`).
  - 3-engine C3 `k16_3eng` (`v5+FH`, `v4`, `CoreDec-v2` + `Omni V4` + `V7Placement`, `0` evictions): **`+0.004..+0.010`** (W1 disjoint `+0.0080` over legacy served baseline, `+0.0074` over `active-v6`).
  - Key uncertainty: hidden-set C3 share & transfer ratio of `v5.3` popularity-capped features on unseen acquisition instruments.

#### 4. Real Kaggle `Tesla T4 (sm_75)` Commit Run & Competition Submission `59026911` (`2026-11-28T00:01–00:48Z`)

- **Dataset:** `marvintmb/casmi-package-v7` (`ready`, `527` files, `1,435.77 MiB`, `casmi-c3-v7.json` SHA-256 `301de7fa5e0a66f59850630e72d536d94e2b20f2240ca8e31cd8d2a43d576b07`).
- **Kernel:** `marvintmb/casmi-arm-c3-v7` v1 pushed at `2026-11-28T00:01:33Z`, **PASSED `KernelWorkerStatus.COMPLETE` on first try** (`2,268 s` / `37.8 min` total; downloaded receipt `data/tmp/kaggle_c3_live_20261126/arm-c3-v7/kaggle_out_v1/{casmi-arm-c3-v7.log,submission.csv}`):
  - Submission guard: `rows=400, answered=400, fell_back=[], reached=["prior","stage1","guided","stage2","v7"]` (`16` commit-answered molecules x `25` SMILES each).
  - Mount & handoff: `8.0 GB` localized in `123 s` (`65 MB/s`), `23.6 GB` isomers loaded in `375 s` in parallel, `v7_handoff` exported `8,000` shortlist proposals (`59` cols, `has_s1_fwd=True`).
  - `active-v7` pipeline (`907.25 s`, `c3_fell_back=false`, peak VRAM `3.10 GiB`, peak anon RAM `6.33 GiB`):
    - 7-engine Stage-2 (`16q x K=128 = 2,048` rows, `100.0%` finite all 12 channels): `269.72 s` (`4.10 GiB` anon, `2.13 GiB` VRAM) — `E2E v10.2` single-backbone + live v3 RAG `57.64 s` (`3.60 s/q`), `Forward-v4.0` `15.99 s` (`1.00 s/q`), `TreeCross-v7b-rag` `25.49 s` (`1.59 s/q`), `writer_v5+v4` DB `146.20 s` (`1.20 GiB` VRAM), `Stage2-v5.3 capped_prior_shelf_s1` `0.09 s`.
    - `c3_router --budget-pct 20` -> `3` admitted queries -> 3-engine C3 `k16_3eng` (`303.2 s`, `reused_stage2_db_scores=true`, `3.10 GiB` VRAM) -> `43` novel structures verified by `Omni V4` (`133.7 s` incl. `96.3 s` cold compile, `1.28 s` read, `0.355 GiB` VRAM) -> `V7Placement` issued **`7` novel C3 inserts**.
  - Real `Tesla T4` scoring-rerun projection (`~450–500` hidden molecules based on prior `3.3 h` visible 400 vs `3.4–3.7 h` hidden rerun parity): **`~3.6–4.1 h`** (`< 46%` of 9h limit).
- **Competition submission:** **`59026911`** submitted `2026-11-28T00:46:57Z` (`SubmissionStatus.PENDING`; awaiting hidden scoring rerun result against pre-push prediction `.528 [.518, .538]`).

## 2026-11-28 · Public result

Submission 59026911 completed at **.509**, Δ −.009 versus v7-fix (.518) and
−.019 versus the .528 forecast. The
[board autopsy](2026-11-28_kaggle_active-v7-board-autopsy.md) binds the
forecast to its archived scopes and compares the actual visible T4 output
with v7-fix on their common commit roster.
