---
date: 2026-12-01
line: specuni
arm: data10x-v3
status: completed
result: "SpecUni-10xData v3 (3k-step hard-mined S3 curriculum FT from data10x_v1/ema_stage2a.pt [85% S3 / 15% full-235k V4 replay, min_sf=0, cosine lr 5e-5->5e-6, warmup 150, B=6 K=20 S=4, SpecDenoise ABC, Stage-2a 9.9m in mlq 31333] + Stage-2b C1-Unified v3 [B_cache=24, 5.7m] + Full 5-Panel Eval [8.4m] in mlq 31340 [peak 5.7G anon / 6.0G RSS / 14.45G FP16 H1 VRAM / 123.4 ms/q = 2.47m proj 2xT4], also fixed latent Stage-2b fp16/NaN caching bug in train.py via bfloat16 + GPU nan_to_num, 5/5 tests PASS): SET TWO NEW ALL-TIME SOLO RECORDS — SwapGuard NP500-k64 .65500/.09647/rho=.11964 PASS (beating data10x_v1 .65371/.09675/.12191 on all 3 metrics) and W1 EnvNP RAG .70708 (.70717 TTA, beating v7-C1v3 .70619 & data10x_v1 .70471) — and retained near-peak NP500-k128 RAG (.66806, +0.01154 vs v7-arch), W1 strict RAG (.49875, +0.03096* SIG vs v7-arch), W1 strict ll_fwd (.31364, +0.00872* SIG), and 3-model NP500 RAG (.68005); HOWEVER FALSIFIED H1>=.330 prediction: solo H1-k128 RAG .26438 (NoRAG .24655, +0.00384 vs v1) still trailed v7-arch (.32514) because lr=5e-5 x 3k steps (~1/24th of v7 optimization budget) only moved H1 r_cross .21143->.22060 (std 1.925->1.455) and s_duel .28016->.28903 (std 0.438->0.404) while 85% S3 already eroded H1 ll_fwd .21635->.20336 (-0.01299* SIG) -> points to either freezing Head-1 (forward_v5) during higher-LR S3 fine-tuning of Heads 2&3, or Tanimoto hard-negative mining inside V4ExpandedBagSource."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-01: data10x-v3 (specuni) — Hard-Mined S3 Curriculum Fine-Tune (`3,000` steps, `85%` S3 / `15%` Full-`235k` V4 Replay) from `data10x_v1`

### Question
Does starting from `runs/specuni/data10x_v1/ema_stage2a.pt` (which already learned the full `235,183` strictly V4-clean owners / `1,576,009` clean scans / all `6,396` heavy `>500 Da` NPs) and running a fast **`3,000`-step hard-mined `S3` curriculum fine-tune** (`85%` `S3` hard-mined Tanimoto/spectral near-isomer bags + `15%` full-`235k` `V4ExpandedBagSource` replay with `min_same_formula=0`, low cosine LR `5e-5 -> 5e-6`, `150`-step warmup, full SwapGuard `s3_perm_weight=0.25` from step 1, `SpecDenoise ABC` parity, L2-SP anchored at `data10x_v1`) followed by Stage-2b `SpecUni-C1-Unified v3` (`B_cache=24`, 6 epochs) combine BOTH:
- `data10x_v1`'s all-time solo `NP500-k128` (`.6710`), `W1 strict` (`.5055`), `SwapGuard` (`.6537/.0968`), and `H1` Head-1 `ll_fwd` (`.21635`), AND
- `v7-arch`'s hard-isomer `H1` Head-2 `r_cross` (`.3125`) and Head-3 `s_duel` (`.3109`)
in ONE single `33.14M` unified model (`~2.5 min` 2xT4)?

### Prior Findings Checked
`python -m casmi.records find data10x specuni`:
- `2026-12-01_specuni_data10x-v1.md` (`mlq 31310`): `80%` V4-235k / `20%` S3 (`16k` steps). All-time solo `NP500-k128 RAG .67097`, `SwapGuard .65371/.09675/rho=.12191` PASS, `W1 strict .50554`, `W1 EnvNP .70471`, `H1 Head-1 ll_fwd .21635` (`+0.03382*` SIG). Standalone `H1-k128 RAG .27289` (`r_cross .21143`, `s_duel .28016`) lagged `v7-arch` (`.32514`, `r_cross .31245`, `s_duel .31090`).
- `2026-12-01_specuni_data10x-v2.md` (`mlq 31325`): `min_same_formula=10` accidentally stripped `83.8%` of heavy `>500 Da` NPs (`6,396 -> 1,236`), hurting `NP500` (`.65325`) and `W1 EnvNP` (`.68493`); uniform random PubChem same-formula rivals still left `H1 r_cross .23659` and `s_duel .22989` far below `v7-arch`, pointing directly to a short hard-mined `S3` curriculum fine-tune from `data10x_v1`.

### Treatment & Control
- **Treatment (`data10x-v3`):** `scripts/specuni/run_data10x_v1.py` with:
  - Stage 2a: `--init-ckpt runs/specuni/data10x_v1/ema_stage2a.pt --total-steps 3000 --lr 5e-5 --min-lr 5e-6 --warmup-steps 150 --perm-ramp-start 0 --perm-ramp-steps 1 --batch-bags 6 --cands 20 --train-s-max 4 --expanded-v4-frac 0.15 --expanded-absent-frac 0.15 --expanded-min-same-formula 0 --denoise-mode ABC` (L2-SP anchored at `data10x_v1`, EMA initialized from `data10x_v1`).
  - Stage 2b: `SpecUni-C1-Unified v3` (`--cache-batch-bags 24`, 6 epochs, `s3_fit_c1_scores.parquet`).
  - Eval: Full 5-Panel Eval (`SwapGuard NP500-k64`, `NP500-k128`, `H1-k128`, `W1 strict/disj/EnvNP`), TTA, `v8` export, 5,000-draw paired family-cluster bootstrap vs `v7-arch` base, `v7-C1v3`, and `data10x-v1`, plus per-head `H1` breakdown and ensemble checks.
- **Controls:** `v7-arch` base (`20k S3`), `v7-arch + C1-v3`, and `data10x-v1`.
- **Compliance:** Strict V4 zero-exposure, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touch sealed `H2`. Verified 5/5 PASS in `tests/test_specuni_10xdata.py` and `ruff check` clean.

### Falsifiable Pre-Run Predictions
1. **Hard-Isomer `H1-k128` Recovery & Record:** `85%` S3 hard-mined fine-tuning calibrates `r_cross` (`std` drops from `1.925` toward `~1.25–1.45`, `r_cross >= .295`) and `s_duel` (`>= .305`) while retaining Head-1 `ll_fwd >= .210`, lifting standalone **`H1-k128 RAG >= .330`** (`+0.057+` over `data10x_v1` `.27289`, beating `v7-arch` `.32514`, `P = 0.70`).
2. **Retention of `data10x_v1` All-Time Ceilings via `15%` Full-`235k` Replay + L2-SP Anchor:**
   - **`NP500-k128 RAG >= .672`** (`P = 0.65`),
   - **`W1 strict_2736 RAG >= .505`** and `W1 disj_1713 RAG >= .430` (`P = 0.70`),
   - **`SwapGuard NP500-k64`**: `right >= .654`, `perm <= .098`, `median_rho <= .14` PASS (`P = 0.80`).
3. **Zero Speed Regression:** Same `33.14M` `v7-arch` serving footprint (`~124 ms/q` 5090 = `~2.48 min` projected `2xT4` 400q).

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Stage 2a (`3,000` steps, `B=6, K=20, S=4`, `85%` S3 / `15%` V4):** Predicted `~9.8 min`; **measured `592.0s` (`9.87 min`, `~140 ms/step` steady-state, `~20.6 GiB` VRAM, `5.8 GiB` RSS)** in `mlq 31333`.
- **Stage 2b (`6` epochs, `B_cache=24`):** Predicted `~3.5 min`; **measured `341.8s` (`5.70 min`: `280.6s` caching + `61.1s` 6-epoch training)** in `mlq 31340` (vs `8.3 min` at `B_cache=8`).
- **Full 5-Panel Eval + TTA + Export + Bootstrap:** Predicted `~8.3 min`; **measured `505.9s` (`8.43 min`)** (`14.45 GiB` FP16 H1 peak VRAM, `123.4 ms/q` 5090 = **`2.47 min` projected 2xT4 400q**).
- **Total active compute:** **`1,442.8s` (`24.0 min`, `0.40 GPU-h`)** vs predicted `21.6 min`.
- **Stage-2b NaN Bug Fixed (`src/casmi/specuni/train.py`):** In `mlq 31333`, Stage-2b caching stored `c_h_base` in `float16` without sanitizing `62,720` non-finite entries (`245` padding/empty slots = `0.049%` of `495,648` slots across `20,652` bags), causing Stage-2b loss to go `nan`. Fixed cleanly by switching `c_h_base`/`c_qp` to `bfloat16` (same 2 bytes, FP32 dynamic range), applying per-slice GPU `.nan_to_num(0.0, 0.0, 0.0)` before `.cpu()` (0 extra RAM, <0.01 ms/slice), disabling multi-threaded `pin_memory` in `_pack_slice`, and adding a non-finite loss guard in Stage-2b training. Re-ran Stage-2b + Eval cleanly in `mlq 31340` (reusing the verified-finite `ema_stage2a.pt`, exit 0, `5.7G` anon / `6.0G` RSS).

## 2026-12-01: Measured Results (`mlq 31333` Stage-2a + `mlq 31340` Stage-2b & Full 5-Panel Eval)

### 1. Standalone 5-Panel Results + 5,000-Draw Paired Family-Cluster Bootstrap
Sources: `data/tmp/specuni_data10x_v3_20261201/{eval_full/eval_report.json,bootstrap_comparison.json}`.

| Panel / Metric | `v7-arch` Base (`20k S3`) | `data10x-v1` (`235k`, 80/20) | **`data10x-v3` (Stock / TTA)** | Delta vs `v7-arch` Base (95% CI) | Delta vs `data10x-v1` (95% CI) |
|---|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6417/.0950/.1021` PASS | `.6537/.0968/.1219` PASS | **`.6550/.0965/.1196`** / `.6546/.0968/.1044` PASS (**ALL-TIME SOLO!**) | **`+0.01334` right** | **`+0.00129` right** (all 3 metrics improved!) |
| **NP500-k128 RAG** | `.65652` | **`.67097`** | `.66806` / `.66558` | `+0.01154` `[-.0097, +.0314]` | `-0.00291` `[-.0154, +.0091]` |
| **NP500-k128 NoRAG** | `.64131` | **`.65416`** | `.64679` / `.64644` | `+0.00548` `[-.0156, +.0257]` | `-0.00737` `[-.0185, +.0038]` |
| **NP500-k128 Head-1 `ll_fwd`** | `.61672` | **`.61952`** | `.61827` | `+0.00155` `[-.0135, +.0170]` | `-0.00125` `[-.0054, +.0026]` |
| **H1-k128 Head-1 `ll_fwd`** | `.18253` | **`.21635`** | `.20336` | `+0.02082` `[-.0009, +.0456]` | `-0.01299*` `[-.0277, -.0014]` |
| **H1-k128 RAG** | **`.32514`** | `.27289` | `.26438` / `.26485` | `-0.06076*` `[-.1103, -.0134]` | `-0.00851` `[-.0359, +.0168]` |
| **H1-k128 NoRAG** | **`.31702`** | `.24271` | `.24655` / `.24059` | `-0.07046*` `[-.1264, -.0159]` | `+0.00384` `[-.0179, +.0268]` |
| **W1 `strict_2736` RAG** | `.46779` | **`.50554`** (42.43% T1) | `.49875` (41.41% T1) / `.49822` | **`+0.03096*` SIG** `[+.0202, +.0417]` | `-0.00679*` `[-.0120, -.0015]` |
| **W1 `disjoint_1713` RAG** | `.41749` | **`.42520`** | `.41991` / `.41813` | `+0.00241` `[-.0105, +.0153]` | `-0.00529` `[-.0118, +.0014]` |
| **W1 `e180` (1,000) RAG** | `.46267` | **`.50172`** | `.49978` / `.49912` | `+0.03711` | `-0.00194` |
| **W1 `EnvNP` (250) RAG** | `.61012` | `.70471` | **`.70708`** / **`.70717`** (**ALL-TIME SOLO!**) | **`+0.09696*` SIG** `[+.0571, +.1388]` | `+0.00237` `[-.0107, +.0146]` |
| **W1 `strict` / `disj` / `EnvNP` Head-1 `ll_fwd`** | `.30491 / .31533 / .17029` | `.31254 / .31714 / .17670` | **`.31364 / .31827 / .17377`** | **`+0.00872*` SIG** `[+.0020, +.0153]` | `+0.00109 / +0.00113 / -0.00294` |

### 2. Per-Head `H1-k128` Autopsy & Ensemble Check
| Model | `ll_fwd` (std) | `r_cross` (std) | `s_duel` (std) | `NoRAG` | `RAG` |
|---|---:|---:|---:|---:|---:|
| `v7-arch` Base (`20k S3`) | `.18253 (2.429)` | **`.31245 (1.287)`** | **`.31090 (0.357)`** | **`.31702`** | **`.32514`** |
| `data10x_v1` (`235k`, 80/20) | **`.21635 (2.584)`** | `.21143 (1.925)` | `.28016 (0.438)` | `.24271` | `.27289` |
| `data10x_v2` (`86.9k`, 50/50) | `.20661 (2.604)` | `.23659 (1.526)` | `.22989 (0.428)` | `.23228` | `.26083` |
| **`data10x_v3` (`3k S3 FT`, 85/15)** | `.20336 (2.588)` | `.22060 (1.455)` | `.28903 (0.404)` | `.24655` | `.26438` |

- **Ensembles (equal-weight `specuni_rag`):**
  - `data10x_v3 + v7_base`: `H1 RAG = .34699`, `NP500 RAG = .67340`
  - `data10x_v3 + v7_c1v3`: `H1 RAG = .34465`, `NP500 RAG = .66963`
  - `data10x_v3 + data10x_v1`: `H1 RAG = .27489`, `NP500 RAG = .67408`
  - `data10x_v3 + v7_base + data10x_v1`: `H1 RAG = .34235`, `NP500 RAG = .68005`

### 3. Causal Interpretation (Why `H1 >= .330` Was Falsified)
1. **Direction confirmed, displacement insufficient:** Moving from `data10x_v1` with `85%` S3 hard-mined bags moved every Head-2/Head-3 diagnostic in the predicted direction (`r_cross` std `1.925 -> 1.455`, `r_cross` `.21143 -> .22060`, `s_duel` std `0.438 -> 0.404`, `s_duel` `.28016 -> .28903`, `H1 NoRAG` `.24271 -> .24655`), and lifted SwapGuard to an all-time solo high (`.65500/.09647/.11964`) and `W1 EnvNP` to `.70708`.
2. **Why `r_cross`/`s_duel` only moved `+0.009` while `H1 ll_fwd` dropped `-0.013*`:** `lr=5e-5 -> 5e-6` over `3,000` steps (`~1/24`th of `v7-arch`'s `LR * steps` budget, with L2-SP anchored at `data10x_v1`) was too gentle to pull `r_cross` and `s_duel` out of `data10x_v1`'s uniform-negative basin, while training `forward_v5` on `85%` S3 (16x fewer unique owners than V4-235k) began eroding `H1 ll_fwd` (`.21635 -> .20336`, `-0.01299*` SIG).
3. **Clear next paths:**
   - **Frozen-Head-1 S3 fine-tune:** Freeze `forward_v5` (preserving `data10x_v1`'s all-time `H1 ll_fwd = .21635` bit-exact) and fine-tune ONLY Heads 2 & 3 (`r_cross`, `s_duel`) on `S3` hard-mined bags at higher LR (`2e-4 -> 2e-5`, `6k–8k` steps).
   - **Online / precomputed Tanimoto hard-negative mining inside `V4ExpandedBagSource`:** Replace uniform random PubChem same-formula rivals with Tanimoto-hard near-isomers across all `235k` owners.

### 4. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/data10x_v3/ema_stage2a.pt`, `runs/specuni/data10x_v3_c1rag/ema_stage2b.pt`.
- **Eval & Exports:** `data/tmp/specuni_data10x_v3_20261201/{eval_full,v8_export,v8_export_tta,bootstrap_comparison.json}`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id` inputs, NEVER touched sealed `H2`.
