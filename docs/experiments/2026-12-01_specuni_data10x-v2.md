---
date: 2026-12-01
line: specuni
arm: data10x-v2
status: completed
result: "SpecUni-10xData v2 (v7-arch 33.14M + SpecDenoise ABC + same-formula-rich V4Expanded [min_sf=10 -> 86,902 active owners, sf_target=24, eff_mean_sf=160.28, cf_prob=0.25] + QTOF/Orbitrap rebalancing [qtof=2.5, orbitrap=2.0, timstof=0.5, itft=1.5] + 50/50 S3/V4 mix, ONE 5090 job mlq 31325 [66.7m total: 50.0m Stage-2a + 8.3m Stage-2b + 8.5m Full 5-Panel Eval, peak 8.3G anon / 8.9G RSS / 14.45G FP16 H1 VRAM / 123.6 ms/q = 2.47m proj 2xT4], 5/5 unit tests PASS): PARTIALLY CONFIRMED r_cross calibration fix & SET ALL-TIME W1 Head-1 ll_fwd (.31386 strict [+0.00895* SIG], .31861 disj, .18138 EnvNP) & 3-model NP500-k128 RAG (.68039), but TRAILED data10x-v1 on solo NP500 (.65325 vs .67097), W1 strict (.49617 vs .50554), SG (.64452/.09783 PASS vs .65371/.09675) and STILL trailed v7-arch on solo H1-k128 (.26083 RAG / .23228 NoRAG vs .32514 / .31702; H1 Head-1 ll_fwd .20661 [+0.02408* SIG]). Component + mass-distribution autopsy revealed TWO exact mechanisms: (1) min_same_formula=10 accidentally stripped 83.8% of >500 Da heavy NPs (n_sf>=10 has only 1.42% >500 Da [1,236] vs n_sf<10 4.31% [6,396]), hurting NP500/EnvNP/s_duel; (2) while H1 r_cross std normalized (1.925->1.526) and r_cross rose +0.02516 (.21143->.23659), uniform random PubChem same-formula negatives (vs S3's hard-mined Tanimoto/spectral rivals) still leave r_cross (.23659) & s_duel (.22989) far below v7-arch (.31245/.31090) -> clear next step: Stage-2a on FULL 235k V4 (retaining heavy NPs) followed by short hard-mined S3 fine-tune (or online hard-negative mining)."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-01: data10x-v2 (specuni) — Same-Formula-Rich V4Expanded (`86.9k` Owners, `>=10` Isomers, `6.0x` S3) + QTOF/Orbitrap Rebalancing + `50/50` S3/V4 Mix

### Question
Does fixing the two exact root causes of `data10x-v1`'s standalone `H1-k128` `r_cross` regression (`r_cross` std `1.287 -> 1.925`) —
1. **Same-formula-rich weighting & filtering** (`min_same_formula=10`, `same_formula_weight_target=24`, `cross_formula_prob=0.25`) focusing `V4ExpandedBagSource` on the **`86,902` strictly V4-clean owners with `>=10` same-formula isomers (`86,800` with `>=23`, `6.0x` S3, effective mean `160.28` same-formula rivals)** while retaining all `235,183` owners in the corpus negative pool,
2. **Stronger QTOF/Orbitrap domain rebalancing** (`qtof=2.5, orbitrap=2.0, timstof=0.5, itft=1.5`, shifting effective share from `70.6%` timsTOF to `41.6%` Orbitrap / `13.3%` QTOF / `44.9%` timsTOF) plus a **`50/50` S3 / V4Expanded mix** (up from `20/80`),
while preserving `v7-arch` (`33.14M`), `SpecDenoise ABC` train/Stage-2b/eval parity, and Stage-2b `SpecUni-C1-Unified v3` readout — produce **ONE single `33.14M` unified model (`2.5 min` 2xT4)** that sets all-time solo records across ALL panels simultaneously?

### Prior Findings Checked
`python -m casmi.records find data10x`:
- `2026-12-01_specuni_data10x-v1.md` (`mlq 31310`): `80%` V4-235k / `20%` S3, default domain weights (`timstof=0.85, qtof=1.40, orbitrap=1.15`). Set all-time solo `NP500-k128 RAG .67097` (`+0.01445`), `SwapGuard .65371/.09675/rho=.12191` PASS, `W1 strict .50554` (`+0.03775*`), `W1 e180 .50172`, `H1-k128 Head-1 ll_fwd .21635` (`+0.03382*` SIG), and 3-model `H1 .35258` / 2-model `W1 strict .51973`. Standalone `H1-k128 RAG .27289` trailed `v7-arch` (`.32514`) because `63.1%` of owners lacked `>=23` same-formula isomers (filling bags with easier 10-ppm cross-formula rivals, inflating `r_cross` std `1.287 -> 1.925`) and `70.6%` raw owners were `timsTOF` (`7.0%` QTOF).
- `2026-11-30_specuni_v7-arch.md` & `2026-12-01_specuni_c1-unified-v1.md`: `v7-arch` base (`20k S3`) `NP500 .65652`, `H1 .32514`, `W1 strict .46779`, `W1 disj .41749`, `SG .64166/.09500`; `v7-C1v3` `NP500 .65750`, `H1 .31609`, `W1 strict .49736`, `W1 disj .42448`, `SG .64282/.09508`.

### Treatment & Control
- **Treatment (`data10x-v2`):** `scripts/specuni/run_data10x_v1.py` with `--expanded-v4-frac 0.50 --expanded-absent-frac 0.15 --expanded-min-same-formula 10 --expanded-sf-weight-target 24 --expanded-cross-formula-prob 0.25 --domain-weights qtof=2.5,orbitrap=2.0,timstof=0.5,itft=1.5 --denoise-mode ABC --total-steps 16000 --batch-bags 5 --cands 20 --train-s-max 4`, followed by 6-ep Stage-2b `SpecUni-C1-Unified v3` and Full 5-Panel Eval + TTA + `v8` export + 5,000-draw paired bootstrap vs `v7-arch` base, `v7-C1v3`, and `data10x-v1`.
- **Controls:** `v7-arch` base (`20k S3`), `v7-arch + C1-v3`, and `data10x-v1`.
- **Compliance:** Strict V4 zero-exposure (`77,019` blocked keys, `29,229` blocked owners, `477,600` blocked copy scans + `CLEAN_SERIES`), ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id` inputs, NEVER touch sealed `H2`. Verified 5/5 PASS in `tests/test_specuni_10xdata.py` (including new `test_same_formula_weighting_and_threshold`).

### Falsifiable Pre-Run Predictions
1. **Standalone `H1-k128` Recovery & Record:** Fixing same-formula density (`eff_mean_same_formula = 160.28`, `cross_formula_prob = 0.25`), QTOF/Orbitrap share, and `50/50` S3/V4 mix restores `H1-k128` `r_cross` calibration (std drops from `1.925` toward `~1.30–1.50`) and lifts standalone `H1-k128 RAG >= .330` (`+0.057+` over `data10x-v1` `.27289`, beating `v7-arch` `.32514`) while retaining strong Head-1 `ll_fwd >= .212` (`P = 0.70`).
2. **All-Time Solo Records Across Remaining Panels:**
   - `NP500-k128 RAG >= .672` (`P = 0.65`),
   - `SwapGuard NP500-k64`: `right >= .654`, `perm <= .097`, `median_rho <= .14` PASS (`P = 0.75`),
   - `W1 strict_2736 RAG >= .505` and `W1 disj_1713 RAG >= .435` (`P = 0.65`).
3. **Zero Regression in Speed / Memory:** Same `33.14M` `v7-arch` serving footprint (`~126 ms/q` 5090 = `~2.52 min` projected `2xT4` 400q).

### Analytic Compute & Memory Budget (Predicted vs Measured)
- Directly calibrated from identical `v1` run (`mlq 31310`: `B=5, K=20, S=4`, `16,000` steps, `3,263.6s` Stage-2a + `~450s` Stage-2b + `521.7s` Full 5-Panel Eval = `~4,235s` = `70.6 min`, measured peak `8.1G` anon / `27.2G` train VRAM / `14.45G` FP16 H1 VRAM).
- **Predicted total wall:** `~71 min` (`1.18 GPU-h`); analytic minimum `~69 min` (~97% GPU-compute bound under `MakeFast v2` + async CUDA prefetch + power-of-2 Triton bucketing).
- **Declaration:** `mlq submit --priority 2 --time-limit 90m` + `scripts/host/gpuscope --mem 10G --vram 27` (generous 1.23x headroom over `8.1G` measured anon; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).

## 2026-12-01: Measured Results (`mlq 31325`)

### 1. Gate 0 — Unit Tests (`tests/test_specuni_10xdata.py`) & `ruff check` — PASS (5/5 in 7.34s)
- Added `compute_same_formula_weights` + `test_same_formula_weighting_and_threshold`; all 5 tests PASS (including full 235k strict V4 zero-exposure audit) and `ruff check` clean.
- Live `V4ExpandedBagSource.load` receipt (`2.15s`): `235,183` total V4-clean owners (`1,576,009` scans), `86,902` active owners (`n_sf >= 10`, `86,800` with `>= 23`), `eff_mean_same_formula = 160.28`, effective domain shares: `orbitrap 41.61%`, `qtof 13.30%`, `timstof 44.92%`, `itft 0.16%`.

### 2. Compute & Memory (Predicted vs Measured — `mlq 31325`, exit 0)
- Stage 2a (`16,000` steps, `B=5, K=20, S=4`): **`2,997.6s` (50.0 min)** (faster than `v1`'s `54.4m` and predicted `55m`).
- Full 5-Panel Eval + TTA + Export: **`507.5s` (8.5 min)** (`14.45 GiB` FP16 H1 peak VRAM, `123.6 ms/q` 5090 = **`2.47 min` projected 2xT4 400q**).
- Total job wall: **`4,002.7s` (66.7 min)** vs predicted `71 min`.
- Measured peaks: **`8.3G` anon (`8.9G` RSS)** vs `11G` cap, `3.97` CPU peak.

### 3. Standalone 5-Panel Results + 5,000-Draw Paired Family-Cluster Bootstrap
Sources: `data/tmp/specuni_data10x_v2_20261201/{eval_full/eval_report.json,bootstrap_comparison.json}`.

| Panel / Metric | `v7-arch` Base (`20k S3`) | `data10x-v1` (`235k`, 80/20) | **`data10x-v2` (Stock / TTA)** | Delta vs `v7-arch` Base (95% CI) | Delta vs `data10x-v1` (95% CI) |
|---|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6417/.0950/.1021` PASS | `.6537/.0968/.1219` PASS | **`.6445/.0978/.1478`** / **`.6459/.0981/.1476`** PASS | `+0.00286` right | `-0.00919` right |
| **NP500-k128 RAG** | `.65652` | **`.67097`** | `.65325` / `.65485` | `-0.00326` `[-.0243, +.0178]` | `-0.01771` `[-.0361, +.0000]` |
| **NP500-k128 NoRAG** | `.64131` | **`.65416`** | `.64384` / `.64349` | `+0.00254` `[-.0178, +.0227]` | `-0.01032` `[-.0290, +.0079]` |
| **NP500-k128 Head-1 `ll_fwd`** | `.61672` | **`.61952`** | `.61833` | `+0.00162` `[-.0132, +.0165]` | `-0.00119` `[-.0140, +.0115]` |
| **H1-k128 Head-1 `ll_fwd`** | `.18253` | **`.21635`** | **`.20661`** | **`+0.02408*` SIG** `[+.0045, +.0466]` | `-0.00974` `[-.0315, +.0109]` |
| **H1-k128 RAG** | **`.32514`** | `.27289` | `.26083` / `.25458` | `-0.06431*` `[-.1157, -.0139]` | `-0.01206` `[-.0486, +.0226]` |
| **H1-k128 NoRAG** | **`.31702`** | `.24271` | `.23228` / `.23208` | `-0.08474*` `[-.1392, -.0310]` | `-0.01044` `[-.0441, +.0223]` |
| **W1 `strict_2736` RAG** | `.46779` | **`.50554`** (42.43% T1) | `.49617` (41.30% T1) / `.49598` | **`+0.02837*` SIG** `[+.0179, +.0389]` | `-0.00937*` `[-.0177, -.0008]` |
| **W1 `disjoint_1713` RAG** | `.41749` | **`.42520`** | `.41901` / `.41842` | `+0.00152` `[-.0106, +.0139]` | `-0.00618` `[-.0170, +.0048]` |
| **W1 `e180` (1,000) RAG** | `.46267` | **`.50172`** | `.49250` / `.49289` | `+0.02983` | `-0.00922` |
| **W1 `EnvNP` (250) RAG** | `.61012` | **`.70471`** | `.68493` / `.68543` | **`+0.07481*` SIG** `[+.0320, +.1178]` | `-0.01978` `[-.0430, +.0028]` |
| **W1 `strict` / `disj` / `EnvNP` Head-1 `ll_fwd`** | `.30491 / .31533 / .17029` | `.31254 / .31714 / .17670` | **`.31386 / .31861 / .18138`** (ALL-TIME!) | **`+0.00895*` SIG** `[+.0023, +.0156]` | `+0.00132 / +0.00147 / +0.00467` |

### 4. Ensemble Check
- **`v7_base + data10x_v1 + data10x_v2` (3 models):** `NP500-k128` RAG = **`.68039`** (**ALL-TIME PURE-SPECUNI RECORD**, `+0.00545` over 2-model `.67494` and `+0.02387` over `v7_base` `.65652`); `H1-k128` RAG = `.33768` (vs 2-model `v7+v1` `.34786`).

### 5. Component & Mass-Distribution Autopsy (Why `v2` Disproved the Simple `n_sf` Narrative)
Per-head `H1-k128` breakdown:
- `v7_base`: `ll_fwd=.18253 (std=2.429)` | `r_cross=.31245 (std=1.287)` | `s_duel=.31090 (std=0.357)`
- `d10x_v1`: `ll_fwd=.21635 (std=2.584)` | `r_cross=.21143 (std=1.925)` | `s_duel=.28016 (std=0.438)`
- `d10x_v2`: `ll_fwd=.20661 (std=2.604)` | `r_cross=.23659 (std=1.526)` | `s_duel=.22989 (std=0.428)`

Two exact causal findings:
1. **`r_cross` amplitude calibration was partially fixed, but `min_same_formula=10` stripped 83.8% of heavy NPs:**
   - `H1` `r_cross` std dropped `1.925 -> 1.526` (`NP500`: `1.670 -> 1.330`) and `H1` `r_cross` rose `+0.02516` (`.21143 -> .23659`).
   - However, checking `V4ExpandedBagSource` owner masses revealed:
     - `n_sf >= 10` (`86,902` owners): `median_mass = 329.1 Da`, `p90 = 382.2 Da`, **`>500 Da = 1.422%` (`1,236` owners)**.
     - `n_sf < 10` (`148,281` owners): `median_mass = 333.2 Da`, `p90 = 422.2 Da`, **`>500 Da = 4.313%` (`6,396` owners — 5.2x more heavy molecules!)**.
   - Filtering out `n_sf < 10` discarded 83.8% of heavy `>500 Da` natural products, directly explaining the regressions on `NP500` (`-.0177`), `W1 EnvNP` (`-.0198`), and `H1 s_duel` (`-.0503`).
2. **Unmined uniform PubChem same-formula negatives (vs `S3` hard-mined negatives) are the primary remaining cause of the `H1` `r_cross`/`s_duel` gap:**
   - Even with `eff_mean_same_formula = 160.28`, `cross_formula_prob = 0.25`, QTOF/Orbitrap rebalancing, and `50/50` S3/V4, `H1` `r_cross` (`.23659`) and `s_duel` (`.22989`) remained far below `v7-arch` (`.31245 / .31090`), because `V4ExpandedBagSource` draws **uniform random** same-formula PubChem isomers rather than `S3`'s hard-mined Tanimoto/spectral near-isomers.
   - **Clear next step (`data10x-v3`):** Train Stage-2a on the **FULL `235k` V4** (keeping all `6,396` heavy `>500 Da` NPs that gave `v1` its `.671` NP500 / `.506` W1 / `.216` H1 `ll_fwd`), then run a short **hard-mined `S3` curriculum fine-tune** (e.g., 2k–4k steps at low LR on `S3` hard-mined bags, or online hard-negative mining over V4) so Heads 2 & 3 (`r_cross` + `s_duel`) calibrate on hard near-isomers without losing the `235k` Head-1 physics & representation!

### 6. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/data10x_v2/ema_stage2a.pt`, `runs/specuni/data10x_v2_c1rag/ema_stage2b.pt`.
- **Eval & Exports:** `data/tmp/specuni_data10x_v2_20261201/{eval_full,v8_export,v8_export_tta,bootstrap_comparison.json}`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id` inputs, NEVER touched sealed `H2`.
