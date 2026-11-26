---
date: 2026-11-24
line: writer-analog
arm: stage2-v2-modcos-warmstart
status: stopped
result: invalidated for strict C3 admission by P0 embargo audit (414 guarded ROLE_TRAIN scans across 161 owners in cloned v1 carrier bank + 8 guard_keys prior rows + lossless_s0 warm-start); diagnostic 5-panel read showed S1 .7281, np500 .4407 (+.0358), clean_z .4618 (+.0429, z_np mixed-blind +.0084*), boardw .7636, H1 .1819, and revealed Tani<0.3 over-trusting (-.0145) under 10% slot swap -> superseded by 2026-11-24_writer-analog_stage2-v2-clean-certified
topics: writer, architecture, analogs, generation, c3-absent-truth, np-chemistry, likelihood-q, eval-protocol
---

## 2026-11-24: stage2-v2-modcos-warmstart (writer-analog)

### Question

Stage 2 v1 (`2026-11-24_writer-analog_stage2-analog-conditioned-writer.md`, `analog_s0`) proved that carrier-class ModiFinder peak-shift alignment (Channel A) + zero-init gated `ContextAttention` (Channel B) delivers large gains wherever a real analog is retrieved (`np500` `Tani [0.5, 0.7)`: `+.0453` over blind / `+.0691` over `lossless_s0`; `clean_z` `Tani >= 0.7`: `+.0594` over blind / `+.1527` over `lossless_s0`) while causing near-zero harm (`-.002`) when `Tani < 0.3`. Yet `analog_s0` fell short of the lead's `np500 >= +.030` gate (`+.0087` vs `lossless_s0`) and regressed `clean_z`/`boardw` because of two measured bottlenecks:
1. **Retrieval bottleneck:** v1's raw polarity-mixed binned cosine (`data/aligned/neighbours` recipe) retrieved `Tani >= 0.5` on only `18.0%` of `np500` (`top1: 9.4%`) despite `clean_lib` holding a `61.4%` Morgan2-2048 ceiling.
2. **From-scratch blind deficit:** training 9k steps from scratch with `p_drop = 0.5` left `analog_s0 (blind k=0)` behind `lossless_s0` on `Tani < 0.3` queries (`-.0153` on `np500`, `-.0353` on `clean_z`, `-.0068` on `boardw`, `-.0124` on `S1`).

**Hypothesis (`analog_v2`):** Combining two orthogonal upgrades — (1) **`analog_store_v3`** (100% formula-free two-stage carrier-matched 0.01 Da Stein-Scott `mz^0.5 * I^0.5` Stage 1 + exact 1-to-1 bipartite GNPS Modified Cosine & Modified Spectral Entropy with `nm/(nm+2)` peak-count damping + 2-fold OOF `LosslessFPRetriever` + gentle neutral-mass proximity) and (2) **warm-starting from `lossless_s0/best.pt`** (`recipe.init`, continuing `cursor = 9000` with zero batch replay) with raised top-1 analog exposure (`skip=0` 70% vs 33%, slot swap 10% vs 20%, `prefer_non_e180` 25% vs 50%, keeping `p_drop = 0.5` and `EXACT = 0.0`) — will eliminate the `blind` deficit and clear the lead's Stage 2 ranking and C3 generation gates simultaneously.

### Prior Records Consulted (`python -m casmi.records find`)

- `2026-11-23_writer_lossless-evidence-encoder.md`: `lossless_s0` baseline (`S1 .6935`, `np500 .4049`, `clean_z .4188`, `z_np .2695`, `boardw .7609 / .7135`, `H1 .1778 / sf_rr .0688`).
- `2026-11-24_writer-analog_stage1-guided-c3-reach.md`: `lossless_s0 (w=0.0, draws=512)` C3 de novo baseline (`clean_z all` `reach@25 .0786`, `z_np .0539`, `z_other .0880`, `np500 .1980` / C3 MRR@25 `.0815`). Token-level PMI guidance (`w > 0`) falsified -> Stage 2 v2 C3 uses unguided `w = 0.0` + `writer_canon`.
- `2026-11-24_writer-analog_stage2-analog-conditioned-writer.md`: Stage 2 v1 (`analog_s0`) full 5-panel + Tanimoto stratification + `clean_lib` oracle ceiling (`np500 61.4%`, `z_np 49.0%`, `z_other 50.0%`).
- Standalone `LosslessFPRetriever` (`analog_store_v2`, `mlq 25027`, 2-fold OOF, `501 s`, `7.05 GiB` VRAM, `69%` busy) measured `0.038` `top4 >= 0.5` on `np500` alone (lacks precursor-mass / fragment matching), so it is kept strictly as a Stage-1 candidate source + tie-break bonus (`+0.25 * v2_fp`) inside `analog_store_v3`.

### Measured `analog_store_v3` Retrieval Lift (100% Formula-Free, Strict Zero Leakage)

Measured BEFORE any `analog_v2` GPU training step across all 248,812 `clean_lib` molecules (`build_analog_store_v3.py`, `mlq 25106`, strict exclusion of `holdout_z_np500.prior U eval U s1 U H1` and `m_key[r] != m_key[m]`):

| Panel | `v1` `top1 >= 0.5` | **`v3` `top1 >= 0.5`** | `v1` `top4 >= 0.5` | **`v3` `top4 >= 0.5`** | `v1` `top4 >= 0.6` | **`v3` `top4 >= 0.6`** | `v1` `mean` | **`v3` `mean`** |
|---|---|---|---|---|---|---|---|---|
| **`np500` mixed (n=500)** | `.094` | **`.200` (2.13x)** | `.180` | **`.292` (+62%)** | `.080` | **`.132` (+65%)** | `.2816` | **`.3537` (+.072)** |
| **`np500` noe180 (n=500)** | `.094` | **`.168` (+79%)** | `.168` | **`.240` (+43%)** | `.076` | **`.118` (+55%)** | `.2738` | **`.3354` (+.062)** |
| **`clean_z all` (n=738)** | `.1233` | **`.1748` (+42%)** | `.1694` | **`.2127` (+26%)** | `.1247` | **`.1423` (+14%)** | `.3212` | **`.3652` (+.044)** |
| **`clean_z z_np` (n=204)** | `.1176` | **`.1667` (+42%)** | `.1569` | **`.1961` (+25%)** | `.0882` | **`.1078` (+22%)** | `.2917` | **`.3312` (+.040)** |
| **`clean_z z_other` (n=534)** | `.1255` | **`.1779` (+42%)** | `.1742` | **`.2191` (+26%)** | `.1386` | **`.1554` (+12%)** | `.3325` | **`.3782` (+.046)** |
| **`eval` (`w1_all`, first 1k)** | `.275` | **`.456` (+66%)** | `.382` | **`.583` (+53%)** | `.293` | **`.422` (+44%)** | `.4195` | **`.5269` (+.107)** |

Crucially, `analog_store_v3` runs the **exact same 100% formula-free scorer** (`(0.5 * ModCos + 0.5 * ModEnt) * (nm / (nm + 2)) + 0.25 * v2_fp - 0.0005 * min(|dm|, 200)`) on both `train_nb` and every eval panel (`s1`, `eval`, `clean_z`, `np500`, `h1`), eliminating train/eval shift and storing `(mod_cos_damped, mod_ent_damped)` in `sim_frag, sim_loss`.

### Training Protocol (`analog_v2`)

- **Warm-start (`recipe.init`):** `data/tmp/writer_lossless_20261123/runs/lossless_s0/best.pt` (`step=9000`, `cursor=9000`, `seed=0`, EMA weights). Zero-init `peak_analog*` and `ctx_*` modules start as exact identity on `lossless_s0` (`step=0` S1 read verifies exact `.6935` starting point). Stream continues from `cursor = 9000` (zero training batches replayed).
- **Schedule:** `steps = 6000`, `schedule = "cosine"`, `lr = 0.00015`, `muon_lr = 0.0025`, `warmup = 300`, `min_lr_frac = 0.1`, `weight_decay = 0.01`, `muon_wd = 0.05`, `optimizer = "normuon"`, `ema_steps = 500`, `eval_every = 2000`, `log_every = 100`, `workers = 3`, `synth = "data/aligned/synth2"`, `np_share = 0.85`, `holdout = "data/tmp/writer_lossless_20261123/holdout_z_np500.parquet"`, `lossless = true`, `context = 4`, `analog_store = "data/tmp/writer_analog_20261124/analog_store_v3"`.
- **Analog sampling (`wdata.py`):** `p_drop = 0.5`, `EXACT = 0.0`, `skip = 0` with `p = 0.70` (`1`: `0.20`, `2`: `0.10`), per-slot random distractor swap `0.10`, `prefer_non_e180 = 0.25` on `e180` rows, `25%` of `synth` rows receive `1–2` random clean distractors.

### Pre-Registered Predictions and Probabilities

Before any `analog_v2` GPU step (baselines: `lossless_s0` and `analog_s0`):
- **S1 `own_rr_sel` @ 6k (`lossless_s0` `.6935`, `analog_s0` `.6894`):** predicted `.712–.730` (`+.018 to +.036`, `P(>= +.015) = 0.85`); `blind (k=0)` predicted `.692–.702` (`P(>= -.003 vs lossless_s0) = 0.85`).
- **`np500` DB same-formula MRR@25 (`lossless_s0` `.4049`, `analog_s0` `.4136`):**
  - Predicted `analog_mixed` **`.435–.460`** (`+.030 to +.055` vs `lossless_s0`, `P(>= +.030 gate) = 0.65`, `P(>= +.020) = 0.85`).
  - Predicted `mixed - blind` **`+.025–.045`** (`P(>= +.020) = 0.85`) and `mixed - placebo` **`+.020–.040`** (`P(>= +.015) = 0.85`).
  - Predicted `blind` **`.403–.415`** (`P(>= -.005 vs lossless_s0) = 0.90`).
- **`clean_z` bucket RR@25 (`lossless_s0` `.4188` all / `.2695` `z_np`, `analog_s0` `.4132 / .2578`):**
  - Predicted `analog_mixed` **`.430–.445`** (`+.011 to +.026` vs `lossless_s0`, `P(> lossless_s0) = 0.85`); `z_np` **`.282–.302`** (`+.013 to +.033`, `P(> lossless_s0) = 0.80`); `blind` non-regressing (`>= .414`, `P = 0.85`).
- **`boardw +2q` (`lossless_s0` `.7609` raw / `.7135` debumped, `analog_s0` `.7540 / .7067`):**
  - Because `v3` lifted `eval` `top4 >= 0.5` from `38.2% -> 58.3%` and warm-start eliminates the `blind` deficit, predicted `boardw` **`.768–.780` raw** (`+.007 to +.019`, `P(> lossless_s0) = 0.85`, `e180/C2` non-regressing).
- **`H1` CASMI 2022 (`lossless_s0` `.1778` fused / `.0688` same-formula q):**
  - Predicted `H1` same-formula q RR@25 **`.085–.105`** (`+.016 to +.036`, `P(> lossless_s0) = 0.80`) and fused **`.180–.195`** (`P(> lossless_s0) = 0.70`); `top30 < 0.04 SD` on both `np500` and `H1` (`P(< 0.05 SD) = 0.90`).
- **Stage 2 v2 C3 de novo (`w = 0.0`, `draws = 512`, canonical rescore vs DB decoys excluding truth):**
  - **`np500` C3 (`lossless_s0` `reach@25 .1980`, C3 MRR@25 `.0815`):** predicted `reach@25` **`.240–.290`** (`+.042 to +.092`, `P(>= +.04) = 0.80`), C3 MRR@25 **`.105–.140`**, beating `blind` and `placebo` by `>= +.035` (`P = 0.85`).
  - **`clean_z` C3 (`lossless_s0` `all .0786`, `z_np .0539`, `z_other .0880`):** predicted `all` **`.100–.125`** (`+.021 to +.046`), `z_np` **`.075–.105`** (`+.021 to +.051`, `P(> lossless_s0) = 0.85`), beating `blind` and `placebo` cleanly.

### Compute, Memory, and Analytic Minimum Estimates

- **CPU prep (`build_analog_store_v3.py`, `mlq 25106`):** 4 threads, `6 GB` cap (`~1.0–1.5 GB` peak anon), `~15 min` total for all 9 eval panels (35 s) + 248,812 `train_nb`.
- **GPU training (`analog_v2`, 6,000 steps warm-start, `SYNTH_BUCKETS`, `workers=3`, priority 2):**
  - `analog_s0` p3 measured `5.59 steps/s`, `22.2 GiB` VRAM, `6.8 GiB` anon, `82.9%` `gpulog busy`.
  - Analytic minimum for 4,000 + 2,000 steps: `4000 / 5.59 = 716 s` (11.9 min) + `21 s` prewarm + `60 s` S1 evals = **`~13.3 min`** (`p1`), and `2000 / 5.59 = 358 s` (6.0 min) + `40 s` = **`~6.7 min`** (`p2`).
  - Submit 2 chained slices aligned with `eval_every = 2000` via `snap_submit.py`: `analog-v2-p1` (`--until 4000`, `--minutes 19`, `--time-limit 22m`, `--memory-max 10G --vram 23 --cpus 4`) and `analog-v2-p2` (`--until 6000`, `--minutes 11`, `--time-limit 14m`, `--memory-max 10G --vram 23 --cpus 4`). Target `gpulog busy >= 80%`.
- **GPU 5-panel scoring (`score_analog_panels.py`, 3 modes `analog_mixed`, `blind`, `placebo` + `analog_noe180`):** 2 chained leases of `~11 min` each (`--memory-max 4G --vram 4 --cpus 3`, `--time-limit 16m`).
- **GPU C3 de novo decoding + canonical rescoring (`clean_z` & `np500`, `mixed` + `blind` + `placebo`):** `--q-batch 1 --vram 7` (`~5 GiB` VRAM peak, zero-copy `.expand()`) or `--q-batch 2 --vram 14` (`~12.2 GiB` peak), split into `<= 15 min` leases, followed by `cpujob` eval + 1 fast `--rescore-dir` GPU lease (`~4 min`, `--vram 5`).

### 2026-11-24 Diagnostic Results & P0 Embargo Audit (Superseded)

Training (`25205` p1: `83.2%` `gpulog busy`, `6.8G` anon; `25206` p2: `76.8%` `gpulog busy`, `6.7G` anon) and all 4 modes of 5-panel ranking (`25207`, `25209`, `25369`, `25370`, `25408`; `ab_read_full.json`) completed before a P0 strict C3 admission audit by `b61b422b` & Lead `4518d661` caught an upstream scan-level embargo overlap against signed `data/tmp/c3_search_20261124/inputs/guard_rows.npy` (`db3a5384`) and `guard_keys.parquet` (`f544a442`):
- **Audit findings (reproduced to the exact integer):** `414` physical `ROLE_TRAIN` scans across `161` active `clean_lib` donor owners (including `setrank`'s `8` processed-copy scans linked to `3` `np500` identities) survived in `wpack2_p128` and were cloned from `v1`'s carrier bank into `analog_store_v3` (`5,072` `train_nb` lists; top-4 contexts on `1` `clean_z`, `5` `np500`, `27` `W1`), plus `8` active `prior_rows` (`2` in `synth2`) matched `guard_keys.parquet`, and `lossless_s0/best.pt` predated `guard_rows.npy`.
- **Diagnostic-only 5-panel numbers (`analog_v2`, NOT admitted for C3):**
  - S1: `.7281` vs `lossless_s0` `.6935` (`+.0345`; `blind .7230`, `slice - blind = +.0051`).
  - `np500`: `.4407` vs `.4049` (`+.0358 [+.0157, +.0573]`, `top1 .3157`, `top30 0.0456 SD`), `blind .4384`, `placebo .4392` (`mixed - blind = +.0023`, `PMI +.081 [+.009, +.149]`). Stratification revealed why `mixed - placebo` shrank on `np500`: `Tani [0.5, 0.6)` gained `+.0273` and `Tani >= 0.6` gained `+.0144` over `placebo`, while `Tani < 0.3` (n=232) lost `-.0145` because lowering per-slot distractor swap (`0.20 -> 0.10`) caused over-trusting of near-mass false-positive analogs.
  - `clean_z`: `.4618` vs `.4188` (`+.0429 [+.0265, +.0602]`, `mixed - placebo = +.0084 [+.0020, +.0148]`); `z_np` `.2804` (`mixed - blind = +.0084 [+.0020, +.0171]`, `mixed - placebo = +.0094 [+.0017, +.0196]`).
  - `boardw +2q`: `.7636` raw / `.7164` debumped (`+.0027 / +.0029`, `e180/C2 +.0028 / +.0041`).
  - `H1`: fused `.1819` (`+.0041`), `sf_rr .0716` (`+.0097` vs `blind`, `+.0115` vs `placebo`), `top30 0.0018 SD`.
- **Action taken:** Queued `analog_v2` C3 decode jobs `25427–25430` were cancelled; all upstream embargoes (`wpack2_p128_guarded` signed `fit_guard.json` view + zero-taint self-contained `analog_store_v4_clean` + from-scratch 12k `analog_v2_clean` with near-mass `+-30 Da` hard-negative distractors) are executed in `docs/experiments/2026-11-24_writer-analog_stage2-v2-clean-certified.md`.
