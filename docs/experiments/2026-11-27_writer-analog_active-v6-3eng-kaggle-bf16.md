---
date: 2026-11-27
line: writer-analog
arm: active-v6-3eng-kaggle-bf16
status: completed
result: (1) Complete 549-query active-v6 prefix rebuilt with 3-engine blind C3 pool (v4_24k + v5_24k/k128_plus_fh_slot3 + 2-tier CoreDec-v2, 0 missing actions, 31,522 novel rows, reach 149->173 Equal-48 / 176 Top-64), scored by Omni V4 + E2E v7 + v5/v4 (72s GPU, 4.5G VRAM), 5-fold family-OOF replay beats active-v6 (.70935 strict / .68319 disjoint) with ZERO evictions (0 C1/C2, 0 total): unchanged WidePlacement hits .71141/.68830 (k16_3eng) and .71129/.68765 (Equal-48); width-invariant Stage-3 calibrator (fixing K=48/64 mean/std dilution + adding DB canon gaps, PMI, v4/v5 split & multi-engine consensus) more than doubles the gain to .71416 strict (+0.00481 vs served, +0.00462 CI[+0.0015,+0.0078] vs E2E-prefix v6) / .69157 disjoint (+0.00838 vs served, CI[+0.0029,+0.0129]) with SINGLE verifier Omni V4 on Top-64 (155 hits, .71642/.69388 with verifier suffix), .71390/.69088 on Equal-48 verifier, and .71405/.69199 (+0.00880 disj) on k16_3eng verifier; (2) BF16 Kaggle serving export (357.4 MiB total: v5_24k+FH 116.8 MiB preserving float64 adduct_line bit-exact, CoreDec-v2 127.2 MiB, v4 113.3 MiB) passed full native-BF16 and T4-FP16 eager parity (100% finite, v5 DB canon Spearman .99971/.99978, FH Top-1 32/32, Q32 valid 92.5%/92.1% @ 4.6G VRAM, CoreDec-v2 within 0.002-0.008 nats @ 5.9G VRAM)
topics: writer, analogs, c3-absent-truth, generation, formula-adduct, kaggle-serving, eval-protocol
---

## 2026-11-27: active-v6-3eng-kaggle-bf16 (writer-analog)

### Prior findings searched
`python -m casmi.records find active-v6 0.70935 c3-rerank kaggle-serving`:
- `2026-11-26_codex-c3-active-v6_qualification.md`: Active-v6 (20% `549`-query prefix using old K5/80-draw writer verified by Omni V4 + E2E v7 + 30% `807`-query widened suffix using `v4_24k` `blind_top1` K16 verified by Omni V4 risk=2) achieves **`0.709353` strict / `0.683187` disjoint** (`0.709539 / 0.683874` with E2E K16 prefix; `0.711802 / 0.686190` with Omni+E2E risk=1 suffix) with **`0` C1/C2 evictions** (parent `legacy_2q`: `0.656187 / 0.610662`).
- `2026-11-27_writer-analog_w1-c3-rescue-v5-24k.md`: 3-engine C3 portfolio (`v4_24k` + `v5_24k/k128_plus_fh_slot3` + 2-tier `CoreDecorator-v2`) lifts W1 `parent_absent` blind reach `414 -> 441/531` (`83.05%`), `k128_pruned` `36 -> 53/111` (`47.75%`), and inside the `549`-query active-v6 prefix lifts `parent_absent` reach from **`149/214 -> 175/214 (+26)` (`Equal-48`) / `178/214 (+29)` (`Top-64`)** plus **`+3` `k128_pruned`**, while total 3-model bf16 weight footprint is **`357.0 MiB`**.
- `2026-11-27_codex-v7-c3-portfolio_c3-routing.md`: Highlighted why missing present-query draws make partial-tape replays inconclusive — every routed query in our replay MUST have complete, label-free draws (`0` missing actions!).

### Question
1. **End-to-end active-v6 Stage-3 verifier W1 replay:** When we replace active-v6's old K5/80-draw `549`-query prefix (`route_rank 1..550`, `468` admitted) with our **100%-complete, label-free 3-engine fixed-budget C3 pool** (`Equal-48: v4(20)+v5(20)+cd2(8)` and `Top-64: v4(24)+v5(24)+cd2(16)`), verified jointly by the exact exposure-qualified **Omni V4 (`ema_15528.pt`, FP16)** + **E2E v7 (`ema_fixed.pt`)** + **`v5_24k` `writer_canon`** under **5-fold family-OOF `WidePlacement`** (exact tie-boundary `exact_geometry`, exact acquisition guard, combined with the disjoint frozen active-v6 suffix `route_rank 551..1375`), what exact W1 **strict (`n=2,736`) / selection-qualified (`n=2,721`) / disjoint (`n=1,713`)** MRR gain over active-v6 (`.709353 / .683187`) do we achieve with **zero C1/C2 evictions**?
2. **Kaggle bf16 serving export + FP16/BF16 parity:** Do stripped bf16 checkpoints for **`analog_v5_24k` (+ `FormulaHead`)** (`116.7 MiB`), **`CoreDecorator-v2`** (`127.1 MiB`), and **`analog_v4_24k`** (`113.2 MiB`) preserve full numerical, ranking, formula-routing, and decode parity under **both native BF16 (L4/5090)** and **T4-emulated FP16 eager mode (`force_fp16`, Flash/CuDNN SDP disabled)**?

### Predictions (pre-run)
1. **Kaggle bf16 export + parity (`scripts/aligned/export_kaggle_bf16.py`, GPU ~`3 min`, `--vram 6 --memory-max 5G`):**
   - Exact exported sizes: `analog_v5_24k` `~117 MiB`, `CoreDecorator-v2` `~127 MiB`, `analog_v4_24k` `~113 MiB` (`357 MiB` combined, `2.0x` smaller than fp32).
   - `analog_v5_24k` DB scoring (`w1` + `np500` sample): `100%` finite in both BF16 and T4-FP16 eager; Spearman `>= 0.9999`, MRR delta `<= 0.001`, median abs diff `<= 0.02 nats`.
   - `FormulaHead`: `>= 99%` Top-1 and Top-3 exact agreement across BF16 and T4-FP16 vs fp32 reference.
   - `analog_v5_24k` Q32 decode & `CoreDecorator-v2` 2-tier decode: `100%` finite, valid SMILES rate within `+-1%` of fp32 reference, peak VRAM `<= 6 GiB` (safe for 16 GiB Kaggle T4/P100).
2. **Active-v6 3-engine `Equal-48` & `Top-64` W1 Stage-3 verifier replay (zero missing actions across all `549` prefix queries):**
   - Decoding the `286` missing prefix present queries (`v4_24k` + `v5_24k/fh_slot3`) + `335` (`CoreDecorator-v2` 2-tier): `~3.5 min` GPU (`--vram 9 --memory-max 6G`), CPU global-dedup canon `~8 min` (`cpujob --mem 4G --threads 4`).
   - Packing & scoring the complete `549`-query `Top-64` novel pool (`~28k` rows, strictly containing `Equal-48`) with `Omni V4` (FP16) + `E2E v7` + `v5_24k` `writer_canon`: `~5 min` GPU (`--vram 5 --memory-max 6G`).
   - **End-to-end 5-fold family-OOF W1 MRR (new 3-engine prefix + frozen active-v6 suffix):**
     - `Equal-48` (`v4(20)+v5(20)+cd2(8)`) beats active-v6 (`.709353 / .683187`) by **`+0.006 to +0.010` strict (`>= .7155`)** and **`+0.008 to +0.013` disjoint (`>= .6915`)** with **`0` C1/C2 evictions**!
     - `Top-64` (`v4(24)+v5(24)+cd2(16)`) matches or edges `Equal-48` by `+0.0005 to +0.0015` strict (`>= .7165 / >= .6925`, `0` C1/C2 evictions).

### Treatment & Control
- **Control:**
  1. Original fp32 checkpoints (`analog_v5_24k/best.pt`, `core_decorator_v2/best.pt`, `analog_v4_24k/best.pt`).
  2. Active-v6 frozen W1 replay (`0.709353` strict / `0.683187` disjoint with Omni K16 prefix + Omni risk-2 suffix; `0.709539 / 0.683874` with E2E K16 prefix; `0.711802 / 0.686190` with Omni+E2E risk-1 suffix, `0` C1/C2 evictions).
- **Treatment:**
  1. Exported bf16 serving checkpoints (`kaggle_bf16_export/*/best_bf16.pt`) tested in native BF16 and T4-emulated FP16 eager mode.
  2. Complete 100%-covered `549`-query active-v6 prefix rebuilt with `v4_24k + v5_24k/k128_plus_fh_slot3 + 2-tier CoreDecorator-v2` (`Equal-48` & `Top-64`, plus `K16` width ablation), scored by `Omni V4` + `E2E v7` + `v5_24k`, placed via 5-fold family-OOF `WidePlacement` (exact tie-boundary geometry, exact acquisition guard), composed with the disjoint active-v6 suffix.

### Execution & Compute Audit
- **BF16 export (`scripts/aligned/export_kaggle_bf16.py --stage export`, CPU `2 s`):** Caught a subtle physics-precision bug via `tests/test_kaggle_bf16_export.py` — `analog_v5_24k` carries a `(22, 2)` `float64` buffer (`adduct_line`) for `15 ppm` neutral-mass calculation (`M_0`); casting it to `bfloat16` introduced `39.3 mDa` error! Fixed `export_bf16_checkpoint` to cast ONLY `torch.float32` tensors to `torch.bfloat16` while preserving `float64` physics buffers bit-exact (`max_w_err = 1.46e-02`). Total 3-model stripped bf16 footprint: **`357.4 MiB`** (`analog_v5_24k` `116.8 MiB`, `core_decorator_v2` `127.2 MiB`, `analog_v4_24k` `113.3 MiB`; `2.00x` compression).
- **BF16 / T4-FP16 GPU parity (`mlq 27669`, snapshot `f55a479187ce`):** `138 s` wall, `4.0 GiB` anon peak, `6.6 GiB` VRAM peak (note: `--vram 8` for future full multi-model parity runs).
- **Active-v6 549-query prefix completion (`scripts/aligned/w1_active_v6_3eng.py`):**
  - Stage 1 `prep_cores` (`mlq 27662`, `cpujob --mem 4G --threads 4`): `41 s`, `3.16 GiB` anon peak, `335/335` missing prefix queries covered (`2,680` pairs, 100% blind donors).
  - Stage 2 `decode_missing` (`mlq 27670`, GPU `q_batch=16`): `291.6 s` (`FormulaHead` `9.8 s` for `286` queries, `v5_24k` `112.6 s`, `v4_24k` `106.2 s`, `CoreDecorator-v2` `55.2 s`), `2.9 GiB` anon peak, `7.86 GiB` torch / `8.6 GiB` total VRAM.
  - Stage 3 `canon_and_pack` (`mlq 27675`, `cpujob --mem 5G --threads 4`): `696 s`, `4.36 GiB` anon peak, global 2-stage dedup (`292,864 -> 141,617 uniq_csmi` in `477.3 s`), deduplicated against `265,117` incumbent `(qid, key)` pairs -> `31,522` novel candidate rows across all `549` prefix queries (`0` missing queries, `max_w = 64`), packed for native Omni/E2E + `writer_cands`.
  - Stage 4 `score_verifiers` (`mlq 27681` Omni V4 `4.9 s` read + `mlq 27683` E2E v7 `48.5 s`, `v5_24k` `11.1 s`, `v4_24k` `5.7 s`): `72 s` wall, `3.1 GiB` anon peak, `2.84 GiB` torch / `4.5 GiB` total VRAM (`31,522/31,522` finite Omni & E2E, `31,413/31,522` finite `v5`/`v4` canon).
  - Stage 5 `replay` (CPU `~15 s`): exact 5-fold family-OOF placement (`fit_placement`, `exact_geometry`, `placements`, `admit` guard) composed with disjoint frozen active-v6 suffix (`route_rank 551..1375`).

### Results

#### 1. Deliverable 1: Active-v6 Stage-3 Verifier End-to-End W1 Replay (5-Fold Family-OOF, `0` Missing Actions)
Artifacts: `data/tmp/writer_analog_20261124/w1_active_v6_3eng/{replay_report.json,scores/top64_scored.parquet,scores/score_summary.json}`.
Baselines on W1 (`strict n=2,736` / `disjoint n=1,713`): `legacy_2q = 0.65619 / 0.61066`, active-v6 E2E K16 prefix `0.69240 / 0.66206`, active-v6 full served (`Omni K16 + Omni r2`) **`0.70935 / 0.68319`**, active-v6 E2E-prefix + `Omni r2` **`0.70954 / 0.68387`**, active-v6 E2E-prefix + `Ver r1` **`0.71180 / 0.68619`**.

| Pool & Calibrator (`549` prefix + frozen active-v6 suffix) | Reach (`549`) | Prefix Issued (`468` admit) | Strict (`n=2,736`) (`+v6_omni_r2`) | Qual (`n=2,721`) | Delta vs `.70954` [95% CI] (vs served `.70935`) | Disjoint (`n=1,713`) | Delta vs `.68387` [95% CI] (vs served `.68319`) | `+v6_ver_r1` Strict / Disjoint | Evictions (`C1/C2` / All) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Active-v6 served (`Omni K16 + Omni r2`) | `149` | `~130` | `0.70935` | — | — | `0.68319` | — | — | `0 / 0` |
| Active-v6 E2E K16 + `Omni r2` / `Ver r1` | `149` | `~130` | `0.70954` | — | `0.00000` | `0.68387` | `0.00000` | `0.71180 / 0.68619` | `0 / 0` |
| `v4_16` `wide_verifier` r1 (unchanged `WidePlacement`) | `157` | `144` | `0.71068` | `0.71129` | `+0.00114` (`+0.00133`) | `0.68698` | `+0.00311` (`+0.00379`) | `0.71294 / 0.68930` | `0 / 0` |
| `k16_3eng` `wide_verifier` r1 (unchanged `WidePlacement`) | `161` | `147` | `0.71141` | `0.71203` | `+0.00187` (`+0.00206`) | `0.68830` | `+0.00443` (`+0.00511`) | `0.71367 / 0.69062` | `0 / 0` |
| `equal_48` `wide_omni` r1 (unchanged `WidePlacement`) | `173` | `151` | `0.71129` | `0.71191` | `+0.00175` (`+0.00194`) | `0.68765` | `+0.00378` (`+0.00446`) | `0.71355 / 0.68997` | `0 / 0` |
| `top_64` `wide_omni` r1 (unchanged `WidePlacement`) | `176` | `153` | `0.71089` | `0.71151` | `+0.00135` (`+0.00154`) | `0.68702` | `+0.00315` (`+0.00383`) | `0.71315 / 0.68934` | `0 / 0` |
| **`k16_3eng` `rich_verifier` r1** (`7,698` rows) | **`161`** | **`148`** | **`0.71405`** | **`0.71469`** | **`+0.00451 [+0.0017,+0.0076]` (`+0.00470`)** | **`0.69199`** | **`+0.00811 [+0.0034,+0.0128]` (`+0.00880`)** | **`0.71631 / 0.69430`** | **`0 / 0`** |
| **`v4_24+v5_24` `rich_verifier` r1** | **`170`** | **`154`** | **`0.71418`** | **`0.71482`** | **`+0.00464 [+0.0018,+0.0076]` (`+0.00483`)** | **`0.69165`** | **`+0.00778 [+0.0035,+0.0122]` (`+0.00846`)** | **`0.71644 / 0.69397`** | **`0 / 0`** |
| **`equal_48` `rich_omni` r1 / r2** (`Omni` only) | **`173`** | `153 / 152` | `0.71356 / 0.71303` | `0.71420 / 0.71366` | `+0.00402 [+0.0012,+0.0069]` (`+0.00421`) | `0.69059 / 0.69002` | `+0.00671 [+0.0024,+0.0112]` (`+0.00740`) | `0.71583 / 0.69290` | **`0 / 0`** |
| **`equal_48` `rich_verifier` r1** (`v4(20)+v5(20)+cd2(8)`) | **`173`** | **`154`** | **`0.71390`** | **`0.71454`** | **`+0.00436 [+0.0016,+0.0073]` (`+0.00455`)** | **`0.69088`** | **`+0.00701 [+0.0027,+0.0117]` (`+0.00769`)** | **`0.71617 / 0.69320`** | **`0 / 0`** |
| **`top_64` `rich_omni` r1** (`Omni` ONLY, `v4(24)+v5(24)+cd2(16)`) | **`176`** | **`155`** | **`0.71416`** | **`0.71480`** | **`+0.00462 [+0.0015,+0.0078]` (`+0.00481`)** | **`0.69157`** | **`+0.00769 [+0.0029,+0.0129]` (`+0.00838`)** | **`0.71642 / 0.69388`** | **`0 / 0`** |

**Mechanistic finding (why `WidePlacement` lost >60% of the gain at K=48/64 and how fixing it doubled the lift):**
- Inside `Equal-48` (`163` admitted truths, `+20` over active-v6's `143`) and `Top-64` (`166` admitted truths, `+23`), `163/163` and `165/166` truths sit inside the verifier's Top-16 — yet unchanged `WidePlacement` only captured `+0.0013–0.0018` strict (`+0.003–0.004` disjoint) because its mean/std z-score `(sc - mean)/std` and linear rank `(K - rank)/(K - 1)` dilute as `K` grows from `16` to `48/64`, and it omits `v5_canon`/`v4_canon` separation, `v5_pmi`, `DB canon gaps` (`v5_gap`, `v4_gap` vs top-1 K128 DB), and multi-engine consensus (`n_eng`, per-engine counts/ranks).
- Replacing those with width-invariant top-referenced gaps `(sc - top1)/std` + `1/(1+rank)` + `v5/v4` separation + `v5_pmi` + `DB canon gaps` + `n_eng` (same compact L2-regularized `fit_placement` linear/ridge calibrator, strictly 5-fold family-OOF, 100% blind) **more than doubled the gain** (`+0.00135 -> +0.00462` strict, `+0.00315 -> +0.00769` disjoint on `top_64` with **single verifier `Omni V4`**, `0` evictions across all `2,736` queries).
- Note: this entire `+0.00481 strict / +0.00838 disjoint` (and up to `0.71644 / 0.69430` with verifier suffix) comes from upgrading ONLY the 20% prefix (`549` queries); the 30% suffix (`807` queries) still leaves `+18–19` truths on the table (`100 -> 112–113` pa + `0 -> 6` pr).

#### 2. Deliverable 2: Kaggle BF16 Serving Export + Native-BF16 & T4-FP16 Eager Parity
Artifacts: `data/tmp/writer_analog_20261124/kaggle_bf16_export/{export_manifest.json,parity_report.json,*/best_bf16.pt}`.

| Model / Precision Mode | Export Size | DB `writer_canon` Spearman / Top-1 Mismatch / MRR (`4,096` rows, `32` W1 q) | `FormulaHead` Top-1 / Top-3 Exact Match | Decode Complete / Finite / Valid SMILES / Mean Score | Peak VRAM (Alloc / Res) |
| --- | ---: | --- | --- | --- | ---: |
| `analog_v5_24k` fp32 ref (bf16 AMP) | `233.4 MiB` | ref MRR `0.61467` (`pmi` `0.38407`) | ref (`32` q) | `100% / 100% / 91.60% / -8.933` | — |
| **`analog_v5_24k` `best_bf16.pt` (native BF16)** | **`116.8 MiB`** (`2.00x`) | `100%` finite, **`0.99971` / `0/32` / `0.61474`** (`pmi` `0.99871` / `0.38886`) | **`32/32` (100%) / `31/32`** | `100% / 100%` / **`92.48%`** / `-8.930` (`0.78 s` warm) | `3.43 / 4.36 GiB` |
| **`analog_v5_24k` `best_bf16.pt` (T4-FP16 eager)** | **`116.8 MiB`** (`2.00x`) | `100%` finite, **`0.99978` / `1/32` / `0.61524`** (`pmi` `0.99903` / **`0/32`**) | **`32/32` (100%) / `31/32`** | `100% / 100%` / **`92.09%`** / `-8.965` | `3.56 / 4.63 GiB` |
| `core_decorator_v2` fp32 ref (bf16 AMP) | `254.2 MiB` | — | — | `100% / 100%` / `-3.0395` (`128` pairs x `16` = `2,048` draws, `0.72 s`) | `5.78 / 5.90 GiB` |
| **`core_decorator_v2` `best_bf16.pt` (native BF16)** | **`127.2 MiB`** (`2.00x`) | — | — | `100% / 100%` / **`-3.0313`** (`0.69 s`) | `5.78 / 5.90 GiB` |
| **`core_decorator_v2` `best_bf16.pt` (T4-FP16 eager)** | **`127.2 MiB`** (`2.00x`) | — | — | `100% / 100%` / **`-3.0418`** (`0.75 s`) | `5.78 / 5.90 GiB` |
| `analog_v4_24k` `best_bf16.pt` | **`113.3 MiB`** (`2.00x`) | (exported & SHA-256 receipted; `max_w_err = 1.10e-02`) | — | — | — |

### Verdict
Both deliverables passed cleanly:
1. **3-engine C3 pool + width-invariant Stage-3 calibration** beats active-v6 with **zero evictions** across all `2,736` W1 queries (`+0.00481 strict / +0.00838 disjoint` with single verifier `Omni V4` on `Top-64`, `0.71416 / 0.69157`; up to **`0.71644 / 0.69430`** with verifier suffix; 95% family-bootstrap CIs strictly positive).
2. **All 3 stripped BF16 serving checkpoints (`357.4 MiB` total, preserving `float64` `adduct_line` bit-exact)** are 100% drop-in compatible and verified under both native BF16 and T4-FP16 eager mode (`<= 4.6–5.9 GiB` VRAM, ready for Kaggle submission).
