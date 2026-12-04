---
date: 2026-12-04
line: specuni
arm: fix-edge-overflow
status: completed
result: "Fixed 2 P0 silent corruption bugs in SpecUni serving: (1) caps[edges]/hits=4 dropped 622,400 edges (44/2,039 chunks, up to 56.2%) & 4,560 hit windows (229/2,039 chunks) -> 0 retries, 0 remaining, <=3.54 GiB FP16 VRAM; (2) gpu_peak_features clamped padding bug corrupted last scan via np.empty garbage (0.512 LL non-determinism -> 0.000027 max diff); full-stack v13_hyb_ep1 BMG +0.00004 (NP500 heavy +0.00079), SwapGuard PASS (perm -0.00196 standalone)."
topics:
  - kaggle-serving
  - forward-model
  - np-chemistry
  - speed
---

## 2026-12-04: fix-edge-overflow (specuni) — Eliminate Silent `edge_overflow` / `hit_overflow` in `SpecUni` Serving & Audit All Live Stage-B Engines

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-04_v13_sev3-fullstack-verify.md`: Discovered P0 silent data-corruption bug in `src/casmi/specuni/data.py:912` (`caps["edges"] = _p2(max(8192, int(caps["peaks"]) * hits * 2), 16384)`). On heavy molecule `W1 EnvNP qid=696` (`C43H55N5O7`, ~2,278 frags/mol), even `k=12` candidates generated `62,025` fragment-peak match edges against `caps["edges"] = 32,768`, silently dropping `29,257` edges (`47.2%`) and collapsing `Head 1` `specuni_ll_fwd` by `-3.8` LL (`-3.34 -> -7.26`). Avoiding that overflow shifted heavy `>=500 Da` `NP500` standalone `SpecUni 6m NoRAG` by `+0.02289` MRR.
- Pre-existing exact `count.json` receipts on disk (`data/tmp/iso_unified_20261124/w1-packed/count.json`, `data/tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/count.json`, `data/tmp/verifier_20261122/np500/table/count.json`): exact max window width `widest` is `20` on `W1`, `18` on `H1`, and `27` on `NP500` (`24` on `NP500 perm`), with max single-instance edges `6,116` on `H1` and `11,526` on `NP500`.

### Question, Hypotheses & Stage-B Audit Predictions
1. **Stage-B Engine Audit (`SpecUni`, `Forward-v5`, `Forward-v4.5`, `E2E-v2`, `TreeCross-v3`, `IsoDiff-v2/v3`):**
   - `SpecUni`: Confirms BOTH silent `edge_overflow` (`caps["edges"] = 8 * peaks` with `hits=4`) AND potential silent `hit_overflow` (`hits=4` vs `widest=18..27` across `H1`/`W1`/`NP500`).
   - `Forward-v5` & `Forward-v4.5`: Use CPU Numba exact `Collator._match_peaks` (zero `hits` cap) + recursive `BatchOverflow` splitting in `collate_fitting` — zero silent drops possible; verify max single-item `edges/peaks` against `32 * peaks` cap.
   - `E2E-v2` (`casmi.isoformer.serve.score_packed`): Uses exact `packed_hits` (`widest` from `count.json`) and exact `edge_counts` (`edges.npz`) — zero silent drops possible; verify `tta_mode` overflow accounting.
   - `TreeCross-v3`: Uses dense `(P,)` per-peak `casmi.inverse.annotate` — no `compact_match` edge/hit buffer.
   - `IsoDiff-v2` & `IsoDiff-v3`: Use fixed `INFER_HITS = 20`, `BATCH_INFER_CAPS` (`edges = 196,608`, estimating `3 * peaks` in `_bag_cost`), `INFER_CAPS` (`edges = 131,072`), and `torch._assert_async((edge_overflow == 0) & (hit_overflow == 0))` — on heavy NPs with `widest > 20` (e.g. `NP500 widest=27`) or high edge density, these risk a hard CUDA device-side assert crash unless protected by fail-safe overflow retry and higher caps.
2. **Prediction (Fix Impact on `SpecUni 6m`, `v13_hyb_ep1`, `v12_grand`, and `SwapGuard`):**
   - Fixing `caps["edges"]` + adding fail-safe `edge_overflow`/`hit_overflow` retry in `SpecUni` (`prepare_shared_chunk_gpu` and `model.py` inference calls) and `IsoDiff-v2/v3` (`extractor.py`) guarantees `edge_overflow_remaining == 0` and `hit_overflow_remaining == 0` on 100% of queries.
   - Standalone `SpecUni 6m` (`RAG` and `NoRAG`) will gain on heavy `>=500 Da` natural products (`+0.005..+0.025` MRR on `NP500` heavy and `W1 EnvNP` heavy, neutral-to-positive on `H1`), lift full-stack `v13_hyb_ep1` and `v12_grand` on `NP500` heavy & `W1 EnvNP`, preserve `SwapGuard PASS` (`perm <= 0.100`, `median_rho <= 0.250`), keep peak FP16 VRAM `<= 4.0 GiB` (T4-safe), and add `< 3%` wall-time overhead with zero Triton compile-churn.

### Analytic Compute, Memory & VRAM Budget (Pre-Run)
All CPU jobs >1 GB / >1 min via `scripts/host/cpujob`; all GPU jobs via `mlq submit --priority 2` + `scripts/host/gpuscope` (`mlq --vram` matched to `gpuscope --vram`, NO `--max-parallel-runs`), `force_fp16=True`:
1. **Pack prep (`h1 154q`, `np500 500q`, `w1_sub 385q`, `sg_perm 500q`) (`cpujob --mem 10G --threads 4`):** Analytic min ~20 s / ~2.0 GB; predicted ~45–90 s, ~3.5–5.5 GB peak anon.
2. **`union_ann` (`SEv3`) + Baseline Overflow Audit across all 4 panels (`mlq --priority 2`, `gpuscope --mem 6G --vram 4`):** Analytic min ~15 s / ~2.5 GiB VRAM; predicted ~45–90 s, ~2.8–3.5 GiB VRAM, ~3.0–4.5 GB peak anon.
3. **Live `iso-rag-sidecar-v3` build (`cpujob --mem 14G --threads 4`):** Analytic min ~25 s / ~4.0 GB; predicted ~50–100 s, ~5.5–8.5 GB peak anon.
4. **Matched `Before` vs `After` `SpecUni 6m` FP16 scoring (`mlq --priority 2`, `gpuscope --mem 8G --vram 6`, `force_fp16=True`):**
   - `Before` (`h1 + w1_sub + sg_perm`, `np500`): ~18–22 min total (`--time-limit 35m` per job), peak VRAM `<= 3.8 GiB`, peak anon `~3.5–5.5 GB`.
   - `After` (`h1 + w1_sub + sg_perm`, `np500`): ~18–22 min total (`--time-limit 35m` per job), peak VRAM `<= 4.0 GiB`, peak anon `~3.5–5.5 GB`.
5. **Paired full-stack eval (`v13_hyb_ep1` + `v12_grand` + standalone + SwapGuard, 5,000-draw paired family-cluster CIs) (`cpujob --mem 12G --threads 4`):** predicted ~120–240 s, ~6.0–8.5 GB peak anon.

### Compliance
- **STRICTLY ZERO sealed `H2`** (`check_unsealed` enforced on every path).
- **STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, strict V4 zero-exposure (`v4_leak_check == 0`, `quarantine=True`).**

---

### Results & Findings (2026-12-04, Final)

#### 1. Stage-B Engine Audit (`overflow_audit_before.json`, GPU `mlq 32484`)

| Engine | Live Path | Matching Backend | Silent `edge_overflow`? | Silent `hit_overflow`? | Measured Worst Case & Action |
|---|---|---|---|---|---|
| **`SpecUni`** | `score_v10_native_specuni` (`chunk_k=32, bq=2, max_frags=120k`) | GPU Triton `compact_match` (`hits=4`, `edges=8*peaks`) | **YES (P0): 44/2,039 chunks (13q), 622,400 dropped edges** (up to **56.16%** on `W1 qid=696`, **46.12%** on `NP500 qid=1258`, **20.10%** on `H1 qid=39`) | **YES (P0): 229/2,039 chunks (89q), 4,560 windows** (`21.9%` of `NP500` chunks!) | **FIXED:** density-scaled unrounded `caps["edges"]`, default `hits=8` (`0/2,039` overflow), `compact_match_exact` fail-safe retry + telemetry + fail-closed `edge_overflow_remaining == 0`. |
| **`Forward-v5`** | `score_forward_v5_tta_live` | CPU Numba exact `Collator._match_peaks` + recursive `BatchOverflow` halving | No (`0` possible) | No (unbounded) | Clean. Exact `edges.npz` max: `NP500 widest=27, max e/pk=113.43`; `W1 widest=20`; `H1 widest=18`. |
| **`Forward-v4.5`** | `score_forward_tta_live` | Same exact CPU Numba collator | No (`0` possible) | No (unbounded) | Clean. |
| **`E2E-v2`** | `casmi.isoformer.serve.score_packed` | Exact `packed_hits` (`widest` from `count.json`) & `edge_counts` (`edges.npz`) | No (`0` possible) | No (`0` possible) | Clean. |
| **`TreeCross-v3`** | `score_treecross_tta_live` | Dense `(P,)` per-peak `casmi.inverse.annotate` | No (no edge buffer) | No (no hit cap) | Clean. |
| **`IsoDiff-v2/v3`** | `score_isodiff_v{2,3}_top8_live` | GPU Triton `compact_match` (`INFER_HITS=20`, `edges=131k/196k`, `torch._assert_async`) | `0` observed on top-30 heavy Top-8 bags across all 4 panels (max `15,187` edges on `W1 qid=696`, `5,234` on `NP500`), but assert-crash risk on extreme Kaggle NPs | `0` observed on Top-8, but `INFER_HITS=20 < NP500 widest=27` | **HARDENED:** wired `compact_match_exact` in inference mode (`extractor.py`), raised `INFER_HITS 20 -> 24` (same `BH=32` tile), raised `_bag_cost` edge estimate `3x -> 12x` (`infer.py`). |

#### 2. Baseline `SpecUni` Overflow Breakdown (`2,039` production chunks BEFORE fix)

| Panel | Chunks | Queries | `edge_overflow` chunks / queries | Dropped edges (`hits=4`) | Worst single-chunk drop | `hit_overflow` (`hits=4`) chunks / queries / windows | `hit_overflow` (`hits=8`) | `max(e / real_pk)` | `max(e / real_ir)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H1` | 279 | 154 | 6 / 2 | 54,973 | 20.10% (`qid=39`) | 8 / 8 / 41 | **0** | 10.83 | 2.22 |
| `NP500` | 898 | 500 | 33 / 8 | 284,092 | 46.12% (`qid=1258`) | 197 / 63 / 4,113 | **0** | 18.30 | 2.78 |
| `W1_sub` (`EnvNP+C1`) | 433 | 385 | 3 / 1 | 248,017 | 56.16% (`qid=696`) | 16 / 9 / 200 | **0** | 20.46 | 3.26 |
| `SwapGuard perm` | 429 | 500 | 2 / 2 | 35,318 | 33.31% (`qid=1428`) | 8 / 9 / 206 | **0** | 14.63 | 1.71 |
| **Total** | **2,039** | **1,539** | **44 / 13** | **622,400** | **56.16%** | **229 / 89 / 4,560** | **0** | **20.46** | **3.26** |

#### 3. Second P0 Silent Corruption Bug Uncovered During Parity Verification (`gpu_peak_features` Uninitialized Padding Leak)

While verifying 0-ULP bit-for-bit parity between two candidate `caps["edges"]` formulas (`scores_after` vs `scores_after_vram`), we observed `3.54%` of `H1` rows drifting by up to `0.511` LL even across two consecutive runs of identical code in one process (`mlq 32513`). Field-by-field binary search (`mlq 32516`, `mlq 32518`) isolated the root cause:
- `RaggedCollator` allocates `buf = np.empty(nbytes, np.uint8)` and writes real peaks only up to `npk.sum() < shape.upeaks`.
- Six callers (`specuni/data.py` x2, `specuni/tta.py`, `forward/contrastive_v5.py`, `absent/error_map_edit.py`, `plddt/model.py`) called `up_spec, _, up_valid, _ = segments(s_peaks, shape.upeaks)` and passed `up_spec` directly to `casmi.forward.kinetics.peak_features`.
- `segments()` clamps invalid padding indices to `S - 1` (the **last real spectrum** in the chunk), whereas `peak_features` checked `valid = spec < S` (expecting `spec == S` for padding).
- Whenever `malloc` reused freed heap bytes containing `> w_max` or `NaN` (`0xFF`) in `p_w[npk.sum():]` / `p_mz[npk.sum():]`, `peak_features` silently corrupted `rel_w`, `rank/n`, and `13C` features of the last real spectrum in every chunk with `feat=None` (100% of `denoise_mode="ABC"` models and packs without precomputed `feat`), shifting `ll_fwd` by up to `0.512` LL and flipping top-1 candidates (`0xFF` test: `ll_fwd max_diff = 0.512295`).
- **Fix:** Hardened `casmi.forward.kinetics.peak_features` (`valid = (spec < S) & (arange(Pn) < ends[-1])`, `spec_eff = where(valid, spec, S)`, `mz_safe = where(valid, mz, 100.0)`) AND fixed all 6 callers to pass `torch.where(up_valid, up_spec, int(s_peaks.shape[0]))`.
- **Verification (`mlq 32520`):** `0xFF` (`NaN`) padding diff dropped `0.512295 -> 0.000002`, and 2x full-`H1` `m0` run-to-run `ll_fwd` max diff dropped `0.511026 (3.544% > 1e-3) -> 0.000027 (0.000% > 1e-3)`.

#### 4. Matched Paired `Before` vs `After` Results (`force_fp16=True`, `paired_ab_report.json`, `mlq 32524/32525/32545`)

**Row-level score shifts (`After` vs `Before`):** `6.4%–8.1%` of rows shifted `> 1e-3` across all 4 panels, with max shifts `14.69` LL (`NP500`), `10.95` LL (`W1_sub`), `6.24` LL (`H1`), `4.16` LL (`SwapGuard perm`).

**Standalone `SpecUni 6m` (MRR@25, 5,000-draw paired family-cluster 95% CI):**

| Signal | Panel | `Before` | `After` | `Delta` | 95% CI | `R:H` (`r1 R:H`) |
|---|---|---:|---:|---:|---|---|
| `SpecUni 6m RAG` | `NP500` all (`500q`) | 0.41759 | 0.41590 | -0.00169 | `[-0.00500, +0.00061]` | `2:3` (`0:2`) |
| `SpecUni 6m RAG` | `NP500` heavy `>=500 Da` (`210q`) | 0.36064 | 0.35899 | -0.00166 | `[-0.00726, +0.00213]` | `1:2` (`0:1`) |
| `SpecUni 6m RAG` | `W1 EnvNP` (`250q`) | 0.58544 | 0.58939 | **+0.00395** | `[-0.00014, +0.01220]` | `1:1` (`1:0`) |
| `SpecUni 6m RAG` | `W1 EnvNP` heavy `>=500 Da` (`48q`) | 0.53743 | 0.55826 | **+0.02083** | `[+0.00000, +0.06383]` | `1:0` (`1:0`) |
| `SpecUni 6m RAG` | `W1 C1` (`175q`) | 0.54435 | 0.54486 | **+0.00051** | `[+0.00000, +0.00157]` | `1:0` (`0:0`) |
| `SpecUni 6m RAG` | `H1` all (`154q`) | 0.34918 | 0.34539 | -0.00379 | `[-0.01122, +0.00000]` | `0:2` (`0:1`) |
| `SpecUni 6m RAG` | `H1` heavy `>=500 Da` (`63q`) | 0.34849 | 0.33923 | -0.00926 | `[-0.02778, +0.00000]` | `0:2` (`0:1`) |
| `SpecUni 6m NoRAG` | `NP500` all / heavy | 0.40617 / 0.34504 | 0.40595 / 0.34324 | -0.00022 / -0.00180 | `[-0.00277, +0.00165]` | `3:2` (`0:1`) |
| `SpecUni 6m NoRAG` | `W1 EnvNP` all / heavy | 0.51449 / 0.47727 | 0.51644 / 0.49810 | **+0.00195 / +0.02083** | `[-0.00600, +0.01167]` | `1:2` (`1:1`) / `1:0` (`1:0`) |
| `SpecUni 6m NoRAG` | `H1` all / heavy | 0.34416 / 0.30804 | 0.33921 / 0.29576 | -0.00495 / -0.01228 | `[-0.01295, -0.00008]` | `1:4` (`0:1`) |
| `SpecUni 6m fwd` | `NP500` all / `W1 EnvNP` heavy | 0.26591 / 0.16322 | 0.26754 / 0.16582 | **+0.00163 / +0.00260** | `[-0.00094, +0.00601]` | `3:8` (`1:0`) / `1:0` |

**Full-Stack Bundles (zero-refit `H1`/`NP500` + exact 5-fold OOF `W1`):**

| Bundle | Metric | `Before` | `After` | `Delta` | 95% CI | `R:H` |
|---|---|---:|---:|---:|---|---|
| **`v13_hyb_ep1`** | **BMG** | 0.77695 | **0.77699** | **+0.00004** | — | — |
| `v13_hyb_ep1` | `NP500` all / heavy `>=500 Da` | 0.83223 / 0.79903 | **0.83256 / 0.79982** | **+0.00033 / +0.00079** | `[0.0, +0.00101]` / `[0.0, +0.00243]` | `1:0` / `1:0` |
| `v13_hyb_ep1` | `W1 EnvNP` all / heavy `>=500 Da` | 0.87311 / 0.86569 | 0.87309 / 0.86569 | -0.00002 / +0.00000 | `[-0.00006, 0.0]` | `0:1` / `0:0` |
| `v13_hyb_ep1` | `W1 C1` (`175q`) | 0.83304 | 0.83304 | +0.00000 | `[0.0, 0.0]` | `0:0` |
| `v13_hyb_ep1` | `H1` all / heavy (`hyp@1` unchanged `0.0779`) | 0.60196 / 0.64604 | 0.60194 / 0.64599 | -0.00002 / -0.00005 | `[-0.00006, 0.0]` | `0:1` |
| **`v12_grand`** | **BMG** | 0.77585 | **0.77589** | **+0.00004** | — | — |
| `v12_grand` | `NP500` all / heavy `>=500 Da` | 0.83251 / 0.79970 | **0.83284 / 0.80049** | **+0.00033 / +0.00079** | `[0.0, +0.00101]` / `[0.0, +0.00243]` | `1:0` / `1:0` |
| `v12_grand` | `W1 EnvNP` / `W1 C1` / `H1` | 0.87277 / 0.82999 / 0.60008 | 0.87275 / 0.82999 / 0.60007 | -0.00002 / 0.0 / -0.00002 | — | `0:1` / `0:0` / `0:1` |

**SwapGuard (`500q` right/perm):**

| Model / Stack | `Before` (`right / perm / rho`) | `After` (`right / perm / rho`) | Gate (`perm<=0.100, rho<=0.250`) |
|---|---|---|---|
| `v13_hyb_ep1` Pure-Physics NoRAG | `0.69248 / 0.09579 / 0.14346` | `0.69247 / 0.09572 / 0.14346` | **PASS** (`perm -0.00007`) |
| `v12_grand` Pure-Physics NoRAG | `0.68353 / 0.09579 / 0.14455` | `0.68352 / 0.09572 / 0.14455` | **PASS** (`perm -0.00007`) |
| Standalone `SpecUni 6m NoRAG` | `0.66856 / 0.09797 / 0.00743` | `0.66861 / 0.09601 / 0.00673` | **PASS** (`perm -0.00196`, `right +0.00005`) |
| Standalone `SpecUni 6m RAG` (diag) | `0.67532 / 0.12412 / 0.13093` | `0.67532 / 0.12263 / 0.13589` | `perm -0.00149` |

#### 5. Serving Telemetry: Peak VRAM, Wall Time, Power & Retries (`force_fp16=True`)

| Panel | `Before` Wall | `After` Wall | `Before` Peak VRAM (`alloc / serve`) | `After` Peak VRAM (`alloc / serve`) | Retries (`edge / hit`) | Remaining (`edge / hit`) | NaNs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `H1` (`154q`) | 378.5 s | **288.1 s** | 2.678 / 3.308 GiB | **2.678 / 3.312 GiB** (+4 MB) | `0 / 0` | **`0 / 0`** | `0` |
| `W1_sub` (`385q`) | 468.9 s | **312.3 s** | 2.611 / 3.151 GiB | **2.611 / 3.153 GiB** (+2 MB) | `0 / 0` | **`0 / 0`** | `0` |
| `SwapGuard perm` (`500q`) | 324.1 s | **234.7 s** | 2.588 / 3.146 GiB | **2.588 / 3.154 GiB** (+8 MB) | `0 / 0` | **`0 / 0`** | `0` |
| `NP500` (`500q`) | 964.0 s | **674.9 s** | 2.845 / 3.542 GiB | **2.845 / 3.542 GiB** (+0 MB) | `0 / 0` | **`0 / 0`** | `0` |

- Note on `caps["edges"]` VRAM tuning: an initial naive formula `_p2(caps["peaks"] * hits * 4)` double-rounded `caps["peaks"]` and spiked `H1`/`NP500` peak VRAM to `4.383 / 4.302 GiB`. Replacing it with the unrounded subformula-density-scaled formula (`mean_formulas = real_item_rows / real_spectra`) restored peak FP16 VRAM to within `<= 8 MB` of `Before` (`<= 3.542 GiB`, comfortably under the `4.0 GiB` T4 target) while keeping `retries = 0 / 0` and `remaining = 0 / 0` on pass 1 across all 2,039 chunks.
- GPU utilization (`gpulog report`, concurrent `mlq 32524 + 32525`): ~367–372 W mean power, 99–100% GPU util, 9.3–10.9 GiB combined VRAM.
- Eval job (`mlq 32545`): 177.9 s wall, 7.96 GB peak anon (vs 12 GB declared).

#### 6. Mechanistic Interpretation
- **Why standalone `W1 EnvNP heavy` jumped `+0.02083` (`qid=696` rescued to rank 1) while full-stack `W1 EnvNP heavy` was `+0.00000`:** `qid=696` (`C43H55N5O7`) was already rank 1 in full-stack `v13_hyb_ep1` via the `s2` library anchor, whereas on less `s2`-saturated `NP500` heavy queries the fix directly rescued full-stack ranking (`+0.00079` heavy / `+0.00033` all, `+0.00004` BMG on both `v13_hyb_ep1` and `v12_grand`).
- **Why standalone `H1` shifted `-0.00379` RAG / `-0.00495` NoRAG (`-0.00002` full-stack):** Existing `SpecUni 6m` checkpoints were trained before both fixes (under `hits=4`, `edges=8*peaks`, and noisy `gpu_peak_features` on the final scan of chunks); restoring dropped edges on `H1 qid=39` (`pmz=791.26`) flipped 1 standalone rank-1 (`0` full-stack rank-1 flips). Future `SpecUni` training runs now receive exact, deterministic, overflow-free `Head 1` gradients and peak features.

### Receipts Retained
- `data/tmp/fix_specuni_edge_overflow_20261204/overflow_audit_before.json`
- `data/tmp/fix_specuni_edge_overflow_20261204/paired_ab_report.json`
- `data/tmp/fix_specuni_edge_overflow_20261204/telemetry_before_after_clean.json`
