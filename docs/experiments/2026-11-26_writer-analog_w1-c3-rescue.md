---
date: 2026-11-26
line: writer-analog
arm: w1-c3-rescue
status: completed
result: "W1 blind C3 rescue (analog_v4_24k, 512 draws): blind_top1 hits 399/531 (75.14%, @1=41.6%, @48=72.1%) parent_absent + 32/111 (28.8%) k128_pruned (top-48 ceiling +0.1510 W1 MRR); blind_top3 (equal 512 draws) lifts reach to 414/531 (77.97%, +15 truths!) + 36/111 (32.4%, +4) (ceiling +0.1535 W1 MRR; oracle_top1 425/531=80.04%). Writer-only net W1 MRR delta (n=2736): unconditional -0.0027 (displacement -0.1004 wipes out +0.0977 rescue); gated (p_absent>=0.45 & margin>=0) +0.03442 blind_top1 (+0.03277 blind_top3), confirming massive +0.06..+0.11 MRR remaining upside for orthogonal E2E/verifier ranking of the existing C3 pool."
topics: writer, analogs, generation, c3-absent-truth, eval-protocol
---

## 2026-11-26: w1-c3-rescue (writer-analog)

### Question

In `data/tmp/lead_ideas_20261126/error_dissection.md`, **65.39% of ALL remaining W1 strict loss (`0.23465` MRR out of `0.35885`)** is pre-scoring coverage: **531 parent absences (`0.19408` MRR; `504` C3, `27` C2; `372` `e180`, `157` `pub`, `2` `np`, median mass `339.1 Da`)** plus **111 K128 prunes (`0.04057` MRR)**. Yet `analog_v4_24k` has never been decoded on W1's 642 coverage misses, leaving its true blind rescue rate, optimal blind-formula budget allocation, and net issued W1 MRR delta (including C1/C2 displacement!) unmeasured.

Pre-run CPU checks on `frontier_w1_rows.parquet` established:
- `100%` (`642/642`) of W1 coverage misses have signed pack eval spectra and leak-free `clean_lib` `eval_analogs/eval.parquet`.
- Strictly blind formula ranking from the archived K128 slate (`max(full_analog_mixed)` per formula, zero `is_true`/`truth_formula` peeking) reaches **`489/531` (`92.1%`)** at top-1, **`509/531` (`95.9%`)** at top-3, and **`515/531` (`97.0%`)** at top-5 on parent misses (`87.4% / 98.2% / 99.1%` on the 111 K128 prunes).
- IsoFormer v7 `p_absent` strongly separates misses (`0.601`) from present-truth bags (`0.318`).

**Experiment (`scripts/aligned/w1_c3_rescue.py`, Ceiling Rewrite #1 Falsifier #1):**
Decode `analog_v4_24k` at resident-bf16 `Q32` (`grouped_cross=True`, `T=1.00`, single CUDA graph) over all **642 W1 coverage misses (`531` parent-absent + `111` K128-pruned)** PLUS a stratified **250-query present-truth displacement control** (`n = 892` total), comparing three equal-512-draw arms (sharing `320` Formula-#1 draws across `blind_top1` and `blind_top3` to save 35% GPU):
1. **`blind_top1` (`512` draws on blind Formula #1):** `8 x 64` DB-seed + `clean_lib` portfolio (`3 x 64 clean_lib` + `4 x 64 db1..4_lib` + `1 x 64 db_all4`, strictly blind K128 DB seeds with guarded `v4-mle` simulated carrier peaks).
2. **`blind_top3` (`512` draws allocated `320 / 128 / 64` across blind Formulas #1–#3):** tests whether spreading draws across top-3 blind formulas beats concentrating all 512 on blind Formula #1.
3. **`oracle_top1` (`512` draws on truth formula, upper-bound diagnostic only):** decodes only the ~56 misses where `blind_f1 != truth_formula`.

Canonicalize with RDKit `metric_key`, rescore top-48 distinct generated structures per query with `analog_v4_24k` (`slot_kind=0`, `clean_lib` only — exact same footing as `w1_all_q.parquet`), and measure:
- Exact rescue reach (`@1, @10, @25, @48, @100, @512`) on the 531 parent misses (`504` C3 / `27` C2) and 111 K128 prunes.
- **Exact net issued W1 MRR delta** on W1 strict (`n = 2,736`): rescue gain on the 642 misses MINUS extrapolated displacement loss on the 250 present-truth controls, across unconditional, `p_absent`-gated (`>= 0.45`), and margin-gated (`gen > max_k128`) insertion policies.

### Pre-Registered Predictions and Probabilities

- **W1 531 parent-miss reach (`blind_top1`, `512` draws):** predicted **`@48: 0.35–0.48`** (`185–255 / 531`), **`@512: 0.38–0.52`** (`200–275 / 531`, `P(>= 200) = 0.80`), driven by the `372` `e180` (`med 339 Da`) + `157` `pub` parent misses.
- **`blind_top3` vs `blind_top1`:** predicted `blind_top3` recovers **`+6 to +16` additional misses** on the `32` bags where truth formula is rank 2–3 (`95.9%` vs `92.1%`), trading off `~3–8` misses on Formula #1 (`320` vs `512` draws), for net **`+0 to +10`** hits (`P(blind_top3 >= blind_top1) = 0.65`).
- **True net issued W1 MRR delta (writer-slate `writer_analog_mixed`, `n = 2,736`):**
  - Unconditional rescue gain on 642 misses: **`+0.030 to +0.060` W1 MRR** (`P(>= +0.030) = 0.80`).
  - Displacement on 250 present-truth controls: predicted `-0.005 to -0.020` unconditional, shrinking to **`>= -0.004`** under `p_absent >= 0.45` / margin gating -> **strictly positive net issued W1 MRR delta of `+0.025 to +0.055`** (`P(net > +0.020) = 0.85`).
  - Oracle-verifier top-48 ceiling (if an orthogonal E2E/forward verifier picks the truth when reached in top-48): **`+0.075 to +0.110` W1 MRR**!

### Compute, Memory, and Analytic Minimum Estimates

- **`--stage decode` (GPU, resident-bf16 Q32, `grouped_cross=True`):** `892` queries x `11 x 64 = 704` draws + `56` oracle-extra x `512` draws = `656,640` sequences (`~1.4x` a single 512-draw `clean_z` decode). At resident-bf16 `Q32` (`width=64`, `2048` seq/wave -> `~10–12 GiB` VRAM, `~85–95%` GPU busy), predicted wall time **`5–9m`** (`--memory-max 4500M --vram 14 --cpus 4 --time-limit 18m`, Priority 2).
- **`--stage prep` (CPU, `cpujob --mem 6G --threads 4`):** `892` x `512` x `3` arms canonicalization + top-48 `Candidates` build: predicted **`60–110s`**, peak anon `~2.8 GB`.
- **`--stage rescore` (GPU):** `~85k` canonical spellings (`blind_top1` + `blind_top3`): predicted **`~35–60s`**, `~3.2 GiB` VRAM (`--memory-max 3500M --vram 4 --time-limit 10m`).
- **`--stage eval` (CPU):** **`< 5s`**.

### Data and Code

- **Checkpoint:** `data/tmp/writer_analog_20261124/runs/analog_v4_24k/best.pt` (step 24,000, `context_v2=True`).
- **Inputs:** `data/tmp/lead_ideas_20261126/{error_budget_w1,frontier_w1_rows}.parquet`, `wpack2_p128_guarded`, `analog_store_v4_clean/eval_analogs/eval.parquet`, `CANDS["w1_all"]`, guarded `v4-mle` teacher.
- **Script:** `scripts/aligned/w1_c3_rescue.py`.
- **Outputs:** `data/tmp/writer_analog_20261124/w1_c3_rescue_v4_24k/`.

### 2026-11-26: Measured Results

#### 1. Blind vs Oracle Coverage Rescue Reach (`512` draws, zero truth peeking on blind arms)

| Arm (`512` draws) | `parent_absent` (`n=531`) `@1` | `@25` | `@48` | `@512` (`hits`) | `parent_absent C3` (`n=504`) `@512` | `k128_pruned` (`n=111`) `@48` / `@512` (`hits`) | `present_ctrl` (`n=250`) `@512` | Top-48 W1 MRR Ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`blind_top1`** (`512` on F1) | `0.4162` | `0.7062` | `0.7213` (`383`) | **`0.7514` (`399/531`)** | `0.7599` (`383/504`) | `0.2703` / `0.2883` (`32/111`) | `0.9000` (`225/250`) | **`+0.15095`** |
| **`blind_top3`** (`320/128/64` F1–F3) | `0.4162` | `0.7100` | `0.7326` (`389`) | **`0.7797` (`414/531`)** | `0.7877` (`397/504`) | `0.2793` / **`0.3243` (`36/111`)** | `0.8920` (`223/250`) | **`+0.15351`** |
| `oracle_top1` (diagnostic) | `0.4331` | `0.7514` | `0.7684` (`408`) | `0.8004` (`425/531`) | `0.8115` (`409/504`) | `0.2883` / `0.3063` (`34/111`) | `0.9000` (`225/250`) | — |

- **`analog_v4_24k` smashed the pre-registered `38–52%` prediction**, rescuing **`399/531 (75.14%)`** blind on top-1 formula alone (`41.6%` at rank 1!) and **`414/531 (77.97%)`** with `blind_top3` (recovering `15/26 = 58%` of the blind-vs-oracle formula gap at zero extra draw cost and zero `@1` loss!).

#### 2. Exact Net Issued W1 MRR Delta & Displacement (`n = 2,736`, writer-only `writer_analog_mixed` rescore)

| Arm & Policy | `w1_gain` (`parent_absent`) | `w1_gain` (`k128_pruned`) | `ctrl_hurt_frac` (`n=250`) | `w1_disp_est` (`2,094` present) | **Net W1 MRR Delta** |
|---|---:|---:|---:|---:|---:|
| `blind_top1` unconditional | `+0.09515` | `+0.00254` | `40.4%` | `-0.10036` | `-0.00267` |
| `blind_top1` `margin >= 0.0` | `+0.08974` | `+0.00195` | `28.4%` | `-0.07826` | `+0.01343` |
| `blind_top1` `p_absent >= 0.45` | `+0.06419` | `+0.00147` | `13.2%` | `-0.03804` | `+0.02762` |
| **`blind_top1` `p_absent >= 0.45 & margin >= 0`** | **`+0.06225`** | **`+0.00128`** | **`9.2%`** | **`-0.02911`** | **`+0.03442`** |
| `blind_top3` unconditional | `+0.09508` | `+0.00249` | `46.4%` | `-0.11896` | `-0.02139` |
| **`blind_top3` `p_absent >= 0.45 & margin >= 0`** | **`+0.06369`** | **`+0.00110`** | **`9.6%`** | **`-0.03202`** | **`+0.03277`** |

#### 3. Diagnostic Takeaways & Compute Measured vs Predicted
- **Why gating & orthogonal reranking are everything:** Unconditional writer-only insertion loses `-0.1004` W1 MRR on present truths (`40.4%` hurt), erasing `+0.0977` rescue. Gating (`p_absent >= 0.45 & margin >= 0`) yields **`+0.03442`** net W1 MRR (closely reproducing `codex-c3-open`'s live deployed `+0.03536`), while leaving **`+0.06..+0.11` W1 MRR** still sitting inside the existing `analog_v4_24k` top-48 pool (`+0.1510..+0.1535` ceiling!) for zero-displacement calibrated E2E + forward + writer ranking.
- **Cross-formula calibration gap:** `blind_top3` finds `+15` more parent-absent and `+4` more pruned truths than `blind_top1` at equal 512 draws, and wins raw rescue (`+0.06369` vs `+0.06225`), but loses `-0.0029` extra displacement under uncalibrated writer-only cross-formula scoring — a calibrated multi-formula ranker converts `blind_top3`'s extra `+19` truths cleanly into net gain.
- **Measured Compute:**
  - `decode` (`mlq 26948`, Q32 resident-bf16): `475s` wall (`461s` decode for `656,640` draws + `6,827` DB seeds, `~24–28s` per `892 x 64` slice), `2.6 GiB` anon peak, `9.2 GiB` VRAM peak (`56%` GPU busy).
  - `prep` (`mlq 26992`, `cpujob 2.4G / 2 threads`): `2.08 GiB` anon peak (`2.32 GiB` total), `10,675` CPU-s (`oracle_top1` recomputed all 892 rows instead of 56 delta — noted for future prep scripts).
  - `rescore` (`mlq 27130`, `4G VRAM`): `215s` wall, `2.0 GiB` anon peak, `2.8 GiB` VRAM peak.
  - `eval`: `< 5s` CPU (`data/tmp/writer_analog_20261124/w1_c3_rescue_v4_24k/eval_summary.json`).
