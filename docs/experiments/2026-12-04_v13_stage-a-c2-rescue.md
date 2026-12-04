---
date: 2026-12-04
line: v13
arm: stage-a-c2-rescue
status: completed
result: "CLEAN NO-GO for Stage-A C2 Shortlist Rescue via SpecEmbed-v3 Analog-Tanimoto DB Retrieval & K=96->128 expansion (ZERO H2, ZERO NIST, ZERO pc_sids, v4_leak_check=0; mlq 32517/32519/32534): Exact canonical metric_key recall proves the Stage-A K=96 (64/16/16) C2 truncation gap is far smaller than feared on timsTOF (W1 EnvNP C2 113/113=100.0% [0 misses]; NP500 482/482=100.0% within ±10ppm [all 18 misses are >10ppm formula misses, 12/18 FH-top3 / 14/18 FH-top5, already rescued 11/12 by v11 FormulaHead+inverse.pt]; W1 C2 1,398/1,420=98.45% and 1,381/1,396=98.93% of e2s/isomers DB truths [only 15 DB misses: 9 in slot_fill >64, 4 off-sf in ranked, 2 charged cations outside SA3|FH3]; H1 142/154=92.21% [12 DB misses: 3 in slot_fill >64, 9 off-sf PubChem-only CHO terpenes/steroids]). Despite blazing 1.31-1.63 ms/q Numba popcount latency (0.52-0.65s/400q), SpecEmbed-v3 Analog-Tanimoto across all 17 arms (max/softmax/cos*tan +/- curated/NP +/- s1_rank) rescued 0/9 off-slot_fill H1 misses and 0/4 off-slot_fill W1 C2 misses (outSF@32=0 everywhere), and only 1-2 H1 total (beaten by s1_rank_only=3/3 inside slot_fill) and 1-4 W1 C2 total (<= +1 beyond K=128) — failing the GO bar (>=+3 H1 or >=+15 W1 C2) on every panel. K=96->128 (96/16/16) recovers only +1 H1 (142->143; s2@96 already gets 143 free), +5 W1 C2 (1398->1403, +0.35%), 0 W1 EnvNP, 0 NP500. Failure locus: Stage-A K=96 misses are severely selection-biased toward low analog-Tanimoto queries (H1 off-sf median MaxTan@16=0.215, 0/12 curated/NP, within-formula ranks 53..1,853; W1 C2 misses median MaxTan@16=0.180, ranks 59..11,120) — high SpecEmbed-v3 analog similarity queries are already captured at 98.9-100% by Stage A."
topics:
  - retrieval-recall
  - shortlist
  - analogs
  - formula-adduct
  - kaggle-serving
  - speed
---

## 2026-12-04: stage-a-c2-rescue (v13)

### Prior Evidence Checked (`casmi.records find`)
- `docs/experiments/2026-11-29_formula-recall_v1.md`: `NP500` has `18` `>10 ppm` formula misses (`10.42–18.81 ppm`), of which `FormulaHead ±20 ppm` rescues `12/18` at `top_k=3` (`14/18` at `top_k=5`); `H1` (`154q` `0%-CE` Orbitrap) has `9` off-shelf (`>500`) C2 misses (`8` matched in `ranked.parquet` at ranks `615–5,358`, all `CHO-only` `in_pubchem`-only where `inv_v3_frag` ranked them `2,761–5,747` and pure-spectral quotas rescued `0/9`).
- `docs/experiments/2026-12-03_v10-native_v11-stagea-upgrade.md`: Batched `FormulaHead ±20 ppm` (`2.93M pkg-v7` index, `2.58 s / 400q`) + Stage-A DB window rescue (`top_k=3, min_prob=0.05`) lifted live `v11` `NP500` `MRR@25` by `+0.01125* SIG` (`0.75794 -> 0.76918`, `R@25 94.4% -> 96.2%`, `30R/10H`), while `SpecGen v3` rescued `0/11` off-slate `H1` misses.
- `docs/experiments/2026-12-04_analogs_specembed-v3-distill.md`: Promoted `SpecEmbed-ANN v3` (`runs/analogs/specembed_ann_v3/best.pt`, `data/cache/specembed_ann_v3_library_open_v2/`) swept `12/12` pure-analog `@16` slices (`W1 EnvNP 0.6062` / `T70 40.80%`, `W1 ALL 0.5845` / `T70 33.85%`, `W1 heavy 0.6708`, `H1 0.4188` / `heavy 0.5115`, `NP500 0.4101` / `heavy 0.4306`).
- `docs/experiments/2026-12-04_v13_sev3-fullstack-verify.md`: Active `v13` champion `configs/v13_hyb_ep1_bundle.json` (`SpecUni 6m + TC-v3 + E2E-v2 + Fwd5-LCE + Fwd4.5 + FormulaHead + IsoDiff-v2 ep1`) operates on frozen Nov-24 Stage-A `slot_fill` (`K=96`, `64/16/16`).

### Question & Scope
Can zero-upload-cost Stage-A C2 shortlist rescue — combining:
1. Exact recall accounting of `slot_fill`, `K=96 (64/16/16)`, `K=128 (96/16/16)`, wide `ranked.parquet`, `data/e2s/isomers`, and `data/db/structures.parquet` (strictly canonical `metric_key`, never raw `ik14`), and
2. **`SpecEmbed-v3` Analog-Tanimoto DB Retrieval** over `data/e2s/isomers` (`casmi-isomers-morgan2` `fp.npy` + `db_to_row.npy` already localized on Kaggle, Numba popcount Tanimoto against top-16 strictly V4-clean `SpecEmbed-v3` analogs, `exclude_keys = v4_blocked | panel_truth`, `v4_leak_check == 0`, tested standalone and fused with curated/NP membership and Stage-1 `ranked.parquet` rank) —

meaningfully rescue C2 truths dropped by frozen Stage-A truncation across `H1` (`154q`), `W1 C2` (`1,420q`), `W1 EnvNP` (`250q`), and `NP500` (`500q`), AND convert those rescues into live `v13_hyb_ep1` `MRR@25` gains (`T4-safe <= 6.0 GiB` VRAM, `<= 10 ms/q` CPU retrieval overhead, zero regression on untouched queries)?

### Falsifiable Pre-Run Predictions & Analytic Compute Budget
1. **Part 1 — Exact Recall Ceiling & Rescue Audit:**
   - **Slate truncation gap (`K=96` `64/16/16` vs `slot_fill` vs `structures.parquet`):**
     - `H1 (154q)`: Expect `~141–145/154` in `slot_fill`, `~138–142/154` in `K=96 (64/16/16)`, with `~3–6` truths sitting inside `slot_fill` beyond member rank `64` (rescuable by `K=128` `96/16/16`) and `~9` truths outside `slot_fill` inside `ranked.parquet` / `e2s/isomers`.
     - `W1 C2 (1,420q)`: Expect `~93–96%` in `slot_fill`, `~89–93%` in `K=96`, leaving `~60–130` C2 truths missing from `K=96` (`~30–60` in `slot_fill` tail `65..end`, `~30–70` outside `slot_fill` in `ranked.parquet` / `e2s/isomers`).
     - `W1 EnvNP (250q, 113 C2)`: Expect `~8–15` C2 misses at `K=96`.
     - `NP500 (500q)`: Expect `~471/500` in `slot_fill` (`18` `>10 ppm` formula misses + `11` within-formula misses), and check how many of the `471` are dropped between `slot_fill` and `K=96 (64/16/16)` (`~5–15`) plus `FormulaHead top_k=3` (`12/18`) vs `top_k=5` (`14/18`).
   - **`SpecEmbed-v3` Analog-Tanimoto DB Rescue (`k_rescue in {8, 16, 24, 32}`):**
     - Because `SpecEmbed-v3` hits `MaxTan@16 = 0.58–0.61` on `W1` (`T70 = 34–41%`) vs `0.4188` on `H1` (`T70 = 6.5%`), predict **stronger rescue on `W1 C2` (`>= 15–35` rescues at `k_rescue=16..32`) and `W1 EnvNP` (`>= 3–8` rescues)** than on `H1` (`~1–4` rescues of the `~12` `K=96` misses, since H1's 9 off-shelf CHO terpenes have 19k–50k isomers and low analog Tanimoto).
     - Combining analog-Tanimoto with curated/NP flags (`in_coconut | in_lotus | curated_flags`) or Stage-1 `ranked.parquet` rank should outperform raw analog-Tanimoto alone by `+15–40%` relative rescue count on `W1 C2` / `NP500`, while remaining neutral or slightly better on PubChem-only `H1` off-shelf misses (`P = 0.75`).
     - **CPU latency:** Scanning `<= 16` packed `uint64[32]` analog FPs against `~5k–20k` isomers via Numba popcount takes `< 2–6 ms/q` (`< 2.5 s / 400q`), easily meeting `<= 10 ms/q`.
   - **Compute & Memory Budget (Part 1):**
     - `SpecEmbed-v3` query encoding + top-32 V4-clean analog retrieval on `H1 (154q) + NP500 (500q) + W1 (2,736q)` = `3,390q`: analytic min ~15 GPU-s / ~1.5 GiB VRAM; predicted ~40s wall, `< 3.0 GiB` VRAM, `< 4.0 GiB` anon (`mlq --priority 2`, `gpuscope --mem 6G --vram 4`).
     - Recall ceiling audit + Numba analog-Tanimoto sweep (`cpujob --mem 12G --threads 4`): analytic min ~45 CPU-s / ~4 GB resident (mmap `fp.npy` + panel tables); predicted ~60–120s wall, `< 6 GB` peak anon.
2. **Part 2 — Live `v13_hyb_ep1` Downstream MRR@25 Verification (GO gate: `>= +3` H1 rescues or `>= +15` W1 C2 rescues):**
   - Rescued DB candidates must enter `CommonKey` cleanly without the missing-`s2`/`f0` handicap (inheriting `(qid, formula) -> f0` and `fh_logp` + live Stage-B physics scores).
   - Predict converting `>= 40–65%` of rescued truths into Top-25 hits with `0` NaNs, `0` dup `metric_key`s, `v4_leak_check == 0`, T4 VRAM `<= 6.0 GiB`, and near-zero regression (`>= -0.0005`) on non-rescued queries.

### Hard Constraints
- STRICTLY ZERO sealed `H2` (`data/splits/h2_frozen_20261127/` never read or touched).
- STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, strict V4 zero-exposure (`v4_leak_check == 0`).

### 2026-12-04 · Measured Results & Verdict (**CLEAN NO-GO**)

Cited receipts (`data/tmp/stage_a_c2_rescue_20261204/prep_gpu_meta.json`, `data/tmp/stage_a_c2_rescue_20261204/part1_audit_report.json`; all temporary `.parquet`/`.py` scratch deleted):
- `mlq 32517` (`c2rescue-prep-gpu`): `SpecEmbed-ANN v3` strictly V4-clean top-32 analogs (`3.31 s`, `2.855 GiB` peak VRAM, `v4_leak_check == 0`) + batched `FormulaHead ±20ppm` (`9.90 s`, `1.124 GiB` peak VRAM) across `3,390q` (`H1 154q` + `NP500 500q` + `W1 2,736q`), total `15.39 s` wall, `2.3 GiB` peak anon.
- `mlq 32519` (`c2rescue-part1-audit`): exact canonical `metric_key` recall audit + 17-arm Numba popcount analog-Tanimoto rescue sweep + warm latency benchmark (`499 s`, peak anon `6.77 GB` of `12G` cap).
- `mlq 32534` (`c2rescue-forensic`): per-miss forensic breakdown on all `12` `H1`, `22` `W1 C2`, and `18` `NP500` `K=96` misses (`27 s`, peak anon `4.27 GB` of `8G` cap).

#### 1. Exact Canonical `metric_key` Recall Ceiling (`slot_fill` vs `K=96` vs `K=128` vs `structures.parquet` / `e2s/isomers`)

| Panel | N | In DB (`structures`) | In `e2s/isomers` | `slot_fill` (ALL) | `slot_fill` (`mem`) | **`K=96 (64/16/16)` `rel`** | `K=96` `s2` | `K=128 (96/16/16)` `rel` | `K=128` `s2` | `K=96` DB Misses (Anatomy) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`H1`** (`0%-CE` Orbitrap) | `154` | `154 (100.0%)` | `154 (100.0%)` | `145 (94.16%)` | `145 (94.16%)` | **`142 (92.21%)`** | `143 (92.86%)` | `143 (92.86%)` | `144 (93.51%)` | **`12`** (`1` in `sf 65..96`, `2` in `sf 97+`, `9` off `sf`; `0/12` NP/curated) |
| **`W1 C2`** (all) | `1,420` | `1,398* (98.45%)` | `1,396 (98.31%)` | `1,408 (99.15%)` | `1,391 (97.96%)` | **`1,398 (98.45%)`** | `1,399 (98.52%)` | `1,403 (98.80%)` | `1,404 (98.87%)` | **`15` DB** (`5` in `sf 65..96`, `4` in `sf 97+`, `4` off `sf` in `ranked`, `2` charged cations outside `SA3\|FH3`) + `7` non-DB (`pc_true=False`) |
| **`W1 EnvNP`** (ALL) | `250` | `250` | `250` | `248 (99.20%)` | `153` (`100%` C1+C2) | **`248 (99.20%)`** | `248 (99.20%)` | `248 (99.20%)` | `248 (99.20%)` | **`2`** (both masked `C3`; **`0` C1/C2 misses**) |
| **`W1 EnvNP C2`** | `113` | `113 (100.0%)` | `113 (100.0%)` | `113 (100.0%)` | `113 (100.0%)` | **`113 (100.0%)`** | `113 (100.0%)` | `113 (100.0%)` | `113 (100.0%)` | **`0`** |
| **`NP500`** | `500` | `500 (100.0%)` | `500 (100.0%)` | `482 (96.40%)` | `478 (95.60%)` | **`482 (96.40%)`** | `482 (96.40%)` | `482 (96.40%)` | `482 (96.40%)` | **`18`** (**`0` within `±10ppm`**! ALL `18` are `>10ppm` formula misses: `12` FH-top3, `+2` FH-top5, `4` no-FH) |

*Note on `W1 C2` (`N=1,420`): `22` queries have `pc_true=False, catalogue_true=False` (mostly quaternary ammonium cations `[N+]` or Se/non-DB structures; `15` are already hit in `K=96` via edit/written/tautomer rows, `7` miss `K=96` and are absent from `e2s/isomers`). Among the `1,396` `W1 C2` truths present in `e2s/isomers`, **`1,381/1,396 (98.93%)`** are already inside `K=96 (64/16/16)`!
*Note on `NP500` `FormulaHead ±20ppm` `top_k=3` vs `top_k=5`: `top_k=3` rescues `12/18` (`482 -> 494/500 = 98.8%`, of which `run_v11_formula_head_and_rescue` + `inverse.pt` already lands `11/12` in `K=96+24` for `+0.01125* SIG` live MRR@25). Extending to `top_k=5` adds only `+2/18` (`qid=565` `fh_rk=4, fh_p=0.046` and `qid=739` `fh_rk=5, fh_p=0.0003`), which requires dropping `min_prob` below `0.001`.

#### 2. `SpecEmbed-v3` Analog-Tanimoto DB Retrieval Sweep (`data/e2s/isomers`, `v4_leak_check == 0`)

| Panel (`elig` DB `K=96` misses in `SA3\|FH3`) | Arm | `@8` | `@16` | `@24` | `@32` | `outSF@16` | `outSF@32` | `>K128@16` | `>K128@32` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H1`** (`elig=12`: `3` in `sf`, `9` off `sf`) | `tan_max16` | `0` | `1` | `1` | `2` | **`0`** | **`0`** | `1` | `1` |
| `H1` | `tan_sm_t10` | `0` | `1` | `2` | `2` | **`0`** | **`0`** | `1` | `1` |
| `H1` | `tan_max16_cur010` | `0` | `1` | `1` | `2` | **`0`** | **`0`** | `1` | `1` |
| `H1` | `tan_sm_t10_s1_020` | `2` | `2` | `2` | `2` | **`0`** | **`0`** | `1` | `1` |
| `H1` | `s1_rank_only` (control) | **`3`** | **`3`** | **`3`** | **`3`** | **`0`** | **`0`** | `2` | `2` |
| **`W1 C2`** (`elig=13`: `9` in `sf`, `4` off `sf`) | `tan_max16` | `0` | `1` | `1` | `1` | **`0`** | **`0`** | `1` | `1` |
| `W1 C2` | `tan_sm_t10` | `0` | `0` | `0` | `0` | **`0`** | **`0`** | `0` | `0` |
| `W1 C2` | `tan_max16_cur010` | `1` | `1` | `1` | `1` | **`0`** | **`0`** | `1` | `1` |
| `W1 C2` | `tan_sm_t10_cur010` | `1` | `2` | `4` | `4` | **`0`** | **`0`** | `0` | `1` |
| `W1 C2` | `s1_rank_only` (control) | `2` | `2` | `2` | `2` | **`0`** | **`0`** | `1` | `1` |
| **`W1 EnvNP C2`** (`elig=0`) | ALL 17 arms | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| **`NP500`** (`elig=12`, ALL `>10ppm` FH-top3) | `tan_max16` | `0` | `1` | `2` | `2` | `1` | `2` | `1` | `2` |
| `NP500` | `tan_sm_t10` | `1` | `2` | `4` | `5` | `2` | `5` | `2` | `5` |
| `NP500` | `tan_sm_t10_cur010` | `4` | `5` | `6` | `6` | `5` | `6` | `5` | `6` |
| `NP500` | *Existing `v11` `FH + inverse.pt`* | — | — | **`11/12`** | — | **`11/12`** | — | **`11/12`** | — |

- **Warm Numba Popcount CPU Latency (`top-16` analogs × top-3 Stage-A formulas over `data/e2s/isomers`):**
  - `H1 (154q, 2,697 isomers/q)`: **`1.529 ms/q`** (`0.612 s / 400q`)
  - `NP500 (500q, 2,348 isomers/q)`: **`1.309 ms/q`** (`0.524 s / 400q`)
  - `W1 C2 (400q, 5,157 isomers/q)`: **`1.627 ms/q`** (`0.651 s / 400q`)
  - Speed is well below `10 ms/q` — **compute is NOT the bottleneck; recall ceiling and retrieval signal are.**

#### 3. Causal Mechanism & Failure Locus
1. **Prediction check (falsified on ceiling size & rescue count):** We predicted `60–130` `W1 C2` misses (`15–35` rescues) and `8–15` `W1 EnvNP` C2 misses. In reality, exact canonical `metric_key` accounting shows Stage A `K=96 (64/16/16)` ALREADY captures **`100.0%` (`113/113`)** of `W1 EnvNP C2`, **`100.0%` (`482/482`)** of `NP500 ±10ppm`, **`98.93%` (`1,381/1,396`)** of `e2s/isomers`-present `W1 C2`, and **`92.21%` (`142/154`)** of `H1`.
2. **Selection bias of Stage-A misses explains `0/9` H1 and `0/4` W1 C2 off-`slot_fill` rescues:**
   - On `H1`'s `9` off-`slot_fill` misses (`q=15, 16, 49, 55, 83, 98, 100, 118, 133`; ALL `9` PubChem-only CHO terpenes/steroids with `in_coconut=False, in_lotus=False, curated=False`), `SpecEmbed-v3` top-1 cosine is high (`0.666–0.821`) due to generic `H2O`/`CO` loss ladders, yet true-molecule `MaxTan@16` against those analogs is only **`0.137–0.365` (median `0.215`)**, placing the truth at within-formula ranks **`53..1,853`** out of `217..2,789` isomers (`q=15: 1385/1668`, `q=16: 74/499`, `q=49: 603/999`, `q=55: 53/217`, `q=83: 451/1573`, `q=98: 204/1295`, `q=100: 424/2789`, `q=118: 613/999`, `q=133: 1853/2393`).
   - On `W1 C2`, the `13` eligible `K=96` misses are similarly the extreme low-analog tail (`median MaxTan@16 = 0.180`, within-formula ranks `59..11,120`, with only one in-`slot_fill` query `q=1471` reaching `MaxTan@16 = 0.556`, rank `16/14,059`). Queries where `SpecEmbed-v3` finds high-Tanimoto analogs are ALREADY captured at `99–100%` by Stage A `K=96`.
   - On `NP500`'s `12` `FormulaHead top_k=3` `>10ppm` misses, `SpecEmbed-v3` Analog-Tanimoto rescues only `1–5/12` at `@16` (`2–6/12` at `@32`), far below the already-deployed `v11` `FormulaHead + inverse.pt` rescuer (`11/12`).
3. **Verdict — CLEAN NO-GO (Part 2 skipped per GO gate):** Neither `SpecEmbed-v3` Analog-Tanimoto DB Retrieval (`0` off-`slot_fill` rescues on `H1` and `W1 C2`, `1–2` total on `H1`, `1–4` total on `W1 C2`) nor `K=96 -> K=128 (96/16/16)` (`+1` H1, `+5` W1 C2 = `+0.35%`, `0` EnvNP, `0` NP500 for `+33%` Stage-B compute) justifies adding complexity or Stage-B cost. The real C2 bottleneck is **within-K=96 ranking** (where `92.2%–100.0%` of truths already sit) plus **`>10ppm` formula rescue** (already solved on `NP500` by `FormulaHead ±20ppm` + `inverse.pt`) and **C3 DB-absent structure generation**.

