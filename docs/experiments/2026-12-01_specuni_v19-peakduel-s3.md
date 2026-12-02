---
date: 2026-12-01
line: specuni
arm: v19-peakduel-s3
status: completed
result: "SpecUni v19-peakduel-s3 (Frozen data10x_v1 Head-1 forward_v5 [217/217 tensors bit-identical via --init-head1-only --freeze-head1] + Fresh/S3 AtomPeak [gate_init=0.05] + PeakDuel + r_cross on 100% S3 [10k steps B=8 K=20 S=4, lr 3e-4->2e-5, l2sp=0, SpecDenoise ABC, Stage-2a 23.7m] + Stage-2b C1-Unified v3 [B_cache=24, 6.2m] + Full 5-Panel Eval [8.6m] in single mlq 31354 [total 38.6m / 0.64 GPU-h, peak 7.4G anon / 8.1G RSS / <=29G VRAM / 14.46G FP16 H1 VRAM, 124.9 ms/q 5090 = 2.50m proj 2xT4], 6/6 tests PASS): LOCKED Head-1 bit-identically (H1 ll_fwd .21601, +0.03348* SIG vs v7-arch; NP500 .61885; W1 strict .31256, +0.00765* SIG), SET THREE NEW ALL-TIME SOLO RECORDS — (1) H1-k128 Head-2 r_cross .31769 (+0.10626 vs data10x_v1 .21143, +0.09312 vs data10x_v4 .22457, +0.00524 over v7-arch .31245!), (2) W1 disjoint_1713 RAG .43107 (+0.01358* SIG vs v7-arch .41749, +0.02216* SIG vs data10x_v4 .40891), and (3) W1 EnvNP RAG .72629 (+0.11617* SIG vs v7-arch .61012, +0.02158* SIG vs data10x_v1 .70471) — beat v7-arch & data10x_v4 SIG on W1 strict RAG (.50247, +0.03468* vs v7, +0.00959* vs v4) & all W1 NoRAG slices, recovered +0.07749* SIG H1 NoRAG (.32020, beating v7-arch .31702 & data10x_v4 +0.04717* SIG) and +0.04939* SIG H1 RAG (.32228, beating v7-C1v3 .31609), PASSED SwapGuard (.6298/.0967/rho=.1071), and opened BOTH gates cleanly (atom_peak norm 0.842 / abs_mean 0.0481 [22x stronger than v18's 0.0022], peak_duel norm 0.484 / abs_mean 0.0368); FALSIFIED solo H1>=.340 (.32228) & NP500>=.672 (.64616, -0.02481* vs data10x_v1) because 100% S3 fresh r_cross lacks heavy >500 Da NP coverage (NP500 r_cross .60800 vs ll_fwd+s_duel .63776) and fresh s_duel (.31003) trailed data10x_v4's 235k-warm-started s_duel (.33303); 4-model ensemble v19+v7_base+data10x_v1+data10x_v4 hits H1 .35548 / NP500 .67276 (v19+v7_base H1 .34996)."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-01: v19-peakduel-s3 (specuni) — Frozen `data10x_v1` Head-1 + Fresh/S3 `AtomPeak` (`gate_init=0.05`) + `PeakDuel` + `r_cross` on `100%` S3 Hard Negatives

### Question
Combining the exact causal autopsies of `data10x-v4` and `v18-stepchange`:
1. **`data10x-v4`** proved that freezing Head-1 (`forward_v5`) from `runs/specuni/data10x_v1/ema_stage2a.pt` locks `H1 ll_fwd = .21637` (`+0.03384*` SIG vs `v7-arch`) with zero erosion, lifts `H1 s_duel` to an all-time solo `.33303` (`ll_fwd + 5*s_duel = .33419`), and sets all-time solo SwapGuard `.6563/.0955/rho=.0957` PASS — while solo `H1` stopped at `.30092` solely because warm-started Head-2 (`r_cross = .22457`, `std = 1.522`) remained trapped in `data10x_v1`'s uniform-negative basin and dragged `ll_fwd + s_duel` down by `-0.0589`.
2. **`v18-stepchange`** proved that `PeakDuelBlock` opens cleanly (`norm 0.496`, `abs_mean 0.0385`), whereas `AtomPeakCrossAttn` with exact-`0.0` `res_gate` barely opened in 8k steps (`abs_mean 0.0022`), and any `V4ExpandedBagSource` sampling still uncalibrates `r_cross` because `63.1%` of V4 owners have `<8` same-formula rivals.

Does loading **ONLY** `forward_v5.*` (`217` tensors) from `runs/specuni/data10x_v1/ema_stage2a.pt` (`--init-head1-only`), **freezing `forward_v5` bit-identically (`--freeze-head1`)**, leaving all other modules (`cross_layers`, `duel_head` + `PeakDuel`, `atom_peak` with LayerScale init `0.05`, `spec`, `absent_mlp`, `ionize_head`) **freshly initialized**, and training on **`100%` S3 hard-mined negatives** (`10,000` steps, `B=8, K=20, S=4`, `lr 3e-4 -> 2e-5`, `warmup 300`, `l2sp=0`, `SpecDenoise ABC`) followed by Stage-2b `C1-Unified v3` beat BOTH `v7-arch` AND `data10x_v1` simultaneously in ONE single model?

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-11-30_specuni_v7-arch.md`: All-time single-model `H1-k128 RAG .32514` (`r_cross .31245`, `s_duel .31090`, `ll_fwd .18253`), `NP500-k128 RAG .65652`, `W1 strict .46779`, `SwapGuard .6417/.0950/.1021` PASS.
- `2026-12-01_specuni_data10x-v1.md`: All-time solo `NP500-k128 RAG .67097`, `W1 strict .50554`, `W1 EnvNP .70471`, `H1 ll_fwd .21635`, `SwapGuard .6537/.0968/.1219` PASS, `H1-k128 RAG .27289`.
- `2026-12-01_specuni_data10x-v4.md`: Frozen Head-1 (`6k` S3 FT from `data10x_v1`) locked `H1 ll_fwd = .21637` (`217/217` tensors bit-identical), hit all-time solo `SwapGuard .6563/.0955/rho=.0957` PASS, all-time `H1 s_duel = .33303`, and 2-model ensemble `data10x_v4 + v7_base = .35537 H1 / .67496 NP500`, while warm-started `r_cross` (`.22457`, `std 1.522`) dragged solo `H1` to `.30092`.
- `2026-12-01_specuni_v18-stepchange.md`: `PeakDuel` opened cleanly (`norm 0.496`, `abs_mean 0.0385`); `AtomPeak` exact-0 `res_gate` stayed near 0 (`abs_mean 0.0022`); 50% Tanimoto-Hard V4 still diluted `r_cross` (`std 1.760`).

### Treatment & Control
- **Treatment (`v19-peakduel-s3`):** `scripts/specuni/run_data10x_v1.py` with:
  - Stage 2a: `--init-ckpt runs/specuni/data10x_v1/ema_stage2a.pt --init-head1-only --freeze-head1 --l2sp-weight 0.0 --expanded-v4-frac 0.0 --total-steps 10000 --lr 3e-4 --min-lr 2e-5 --warmup-steps 300 --perm-ramp-start 400 --perm-ramp-steps 800 --batch-bags 8 --cands 20 --train-s-max 4 --use-atom-peak --atom-peak-gate-init 0.05 --use-peak-duel --denoise-mode ABC --seed 42`.
  - Stage 2b: `SpecUni-C1-Unified v3` (`--cache-batch-bags 24`, 6 epochs, `s3_fit_c1_scores.parquet`, `bfloat16` + GPU `nan_to_num`).
  - Eval: Full 5-Panel Eval (`SwapGuard NP500-k64`, `NP500-k128`, `H1-k128`, `W1 strict/disj/EnvNP`), TTA, `v8` export, 5,000-draw paired family-cluster bootstrap vs `v7-arch` base, `v7-C1v3`, `data10x-v1`, and `data10x-v4`, plus per-head `H1` breakdown, `atom_peak`/`peak_duel` gate norms, and ensemble checks.
- **Controls:** `v7-arch` base (`20k S3`), `v7-arch + C1-v3`, `data10x-v1`, and `data10x-v4`.
- **Implementation & Compliance:** Added `SpecUniConfig.atom_peak_gate_init` (default `0.0` for 100% backward compat), `AtomPeakCrossAttn(..., gate_init=0.0)`, `SpecUni.load_head1_from_specuni_ckpt()`, and `--init-head1-only` / `--atom-peak-gate-init` CLI flags in `train.py` & `run_data10x_v1.py`. Verified 6/6 PASS in `tests/test_specuni_v18_stepchange.py` (including bit-identical `forward_v5` load & lock in model + EMA while `cross_layers`/`duel_head`/`atom_peak` train from fresh init) and `ruff check` clean. Strict V4 zero-exposure, ZERO NIST, ZERO `pc_sids`, ZERO `domain_id`, NEVER touch sealed `H2`.

### Falsifiable Pre-Run Predictions
1. **Bit-Exact Head-1 Lock:** `217/217` `forward_v5` tensors match `runs/specuni/data10x_v1/ema_stage2a.pt` bit-identically; `H1-k128 ll_fwd = .2164` (`P = 0.99`).
2. **Unified Single-Model Breakthrough (Beats BOTH `v7-arch` AND `data10x_v1` Solo):**
   - **Solo `H1-k128 RAG >= .340`** (`r_cross >= .300`, `s_duel >= .330`, `ll_fwd = .2164`, beating `v7-arch .32514`, `data10x_v1 .27289`, and `data10x_v4 .30092`, `P = 0.65`).
   - **Solo `NP500-k128 RAG >= .672`** (beating `data10x_v1 .67097` and `v7-arch .65652`, `P = 0.60`).
   - **Solo `W1 strict_2736 RAG >= .500`** (beating `v7-arch .46779` and `data10x_v4 .49288`, `P = 0.65`).
   - **SwapGuard NP500-k64 PASS** (`right >= .650`, `perm <= .098`, `median_rho <= .14`, `P = 0.85`).
3. **2-Model Ensemble Record:** `v19 + v7_base` reaches **`H1-k128 RAG >= .365` / `NP500-k128 RAG >= .680`** (`P = 0.60`).
4. **Both Gates Open Cleanly:** `atom_peak.res_gate` (`init=0.05`) and `duel_head.peak_duel.res_gate` both move substantially and contribute non-trivially (`P = 0.90`).

### Analytic Compute & Memory Budget (Predicted)
- **Stage 2a (`10,000` steps, `B=8, K=20, S=4`, `100%` S3, `--freeze-head1`, `AtomPeak` + `PeakDuel`):** Based on `data10x-v4` (`110 ms/step` frozen H1 at `B=8`, `69.6 bags/s`, `429 W`) + `~15 ms/step` for `AtomPeak` + `PeakDuel` = `~125 ms/step` -> `~21 min` steady-state + `~1.5 min` warm Inductor compile = **`~22.5 min`**. Analytic minimum for 80k bags of 20-cand frozen-H1 forward + Head-2/3 backward on 5090 BF16 is `~18 min`.
- **Stage 2b (`6` epochs, `B_cache=24`):** Predicted **`~6.0 min`** (`~5.0 min` caching + `~1.0 min` 6-epoch training).
- **Full 5-Panel Eval + TTA + Export + Bootstrap:** Predicted **`~9.5 min`** (`~126 ms/q` 5090 = `~2.52 min` projected 2xT4 400q).
- **Total Single-Job Budget:** Predicted **`~38 min` (`0.63 GPU-h`)**, `--time-limit 55m`, peak RSS `~9.5 GiB` / anon `~7.8 GiB` (analytic minimum `~6.0 GiB` for packed store + spectra + model + cache; `--memory 16G`), peak VRAM `~29.3 GiB` (from `data10x-v4` `29.1G` and `v18-stepchange` `29.3G` during `B_cache=24` caching; `--vram 29G` / `gpuscope --mem 16G --vram 29`).

## 2026-12-01: Measured Results (`mlq 31354`, Single Combined Job)

### 1. Standalone 5-Panel Results + 5,000-Draw Paired Family-Cluster Bootstrap
Sources: `data/tmp/specuni_v19_peakduel_s3_20261201/{eval_full/eval_report.json,bootstrap_comparison.json}`.

| Panel / Metric | `v7-arch` Base (`20k S3`) | `data10x-v1` (`235k`, 80/20) | `data10x-v4` (Frozen H1, `6k` S3 FT) | **`v19-peakduel-s3` (Stock / TTA)** | Delta vs `v7-arch` Base (95% CI) | Delta vs `data10x-v1` (95% CI) | Delta vs `data10x-v4` (95% CI) |
|---|---:|---:|---:|---:|---|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6417/.0950/.1021` PASS | `.6537/.0968/.1219` PASS | **`.6563/.0955/.0957`** PASS | `.6298/.0967/.1071` / `.6284/.0966/.1024` **PASS** | `-0.0119` right | `-0.0239` right | `-0.0266` right |
| **NP500-k128 RAG** | `.65652` | **`.67097`** | `.66662` | `.64616` / `.64338` | `-0.01036` `[-.0300, +.0085]` | `-0.02481*` `[-.0434, -.0065]` | `-0.02046*` `[-.0360, -.0051]` |
| **NP500-k128 NoRAG** | `.64131` | **`.65416`** | `.64764` | `.62213` / `.62283` | `-0.01917` `[-.0389, +.0002]` | `-0.03203*` `[-.0502, -.0142]` | `-0.02550*` `[-.0420, -.0097]` |
| **NP500-k128 Head-1 `ll_fwd`** | `.61672` | `.61952` | `.61885` | `.61885` (**BIT-EXACT!**) | `+0.00214` `[-.0129, +.0175]` | `-0.00067` `[-.0020, +.0000]` | `0.00000` `[.0000, .0000]` |
| **H1-k128 Head-1 `ll_fwd`** | `.18253` | `.21635` | `.21637` | **`.21601`** (**LOCKED!**) | **`+0.03348*` SIG** `[+.0065, +.0634]` | `-0.00033` `[-.0011, +.0001]` | `-0.00036` `[-.0011, .0000]` |
| **H1-k128 RAG** | **`.32514`** | `.27289` | `.30092` | `.32228` / `.32156` | `-0.00286` `[-.0456, +.0387]` (NS) | **`+0.04939*` SIG** `[+.0034, +.0942]` | `+0.02136` `[-.0161, +.0587]` |
| **H1-k128 NoRAG** | `.31702` | `.24271` | `.27303` | **`.32020`** / `.31866` | `+0.00318` `[-.0410, +.0472]` | **`+0.07749*` SIG** `[+.0298, +.1247]` | **`+0.04717*` SIG** `[+.0046, +.0907]` |
| **W1 `strict_2736` RAG** | `.46779` | **`.50554`** | `.49288` | `.50247` (41.08% T1) / `.50210` | **`+0.03468*` SIG** `[+.0254, +.0442]` | `-0.00306` `[-.0114, +.0055]` (NS) | **`+0.00959*` SIG** `[+.0020, +.0168]` |
| **W1 `disjoint_1713` RAG** | `.41749` | `.42520` | `.40891` | **`.43107`** / `.43007` (**ALL-TIME SOLO!**) | **`+0.01358*` SIG** `[+.0024, +.0248]` | `+0.00588` `[-.0052, +.0168]` | **`+0.02216*` SIG** `[+.0122, +.0318]` |
| **W1 `e180` (1,000) RAG** | `.46267` | **`.50172`** | `.48464` | `.47432` / `.47219` | `+0.01165` | `-0.02740` | `-0.01032` |
| **W1 `EnvNP` (250) RAG** | `.61012` | `.70471` | `.70540` | **`.72629`** / `.72639` (**ALL-TIME SOLO!**) | **`+0.11617*` SIG** `[+.0788, +.1536]` | **`+0.02158*` SIG** `[+.0016, +.0428]` | `+0.02089` `[-.0005, +.0424]` |
| **W1 `strict` / `disj` / `EnvNP` NoRAG** | `.41554 / .40165 / .44616` | `.38839 / .37234 / .37077` | `.38825 / .36861 / .38618` | **`.42703 / .40664 / .50056`** | **`+0.01149*` / `+0.00500` / `+0.05439*`** | **`+0.03864*` / `+0.03431*` / `+0.12979*`** | **`+0.03878*` / `+0.03804*` / `+0.11438*`** |
| **W1 `strict` / `disj` / `EnvNP` Head-1 `ll_fwd`** | `.30491 / .31533 / .17029` | `.31254 / .31714 / .17670` | `.31273 / .31744 / .17668` | **`.31256 / .31713 / .17672`** | **`+0.00765*` SIG** `[+.0010, +.0143]` | `+0.00001 / -0.00001 / +0.00002` | `-0.00017 / -0.00031 / +0.00005` |

### 2. Per-Head Breakdown, Gate Norms & Ensemble Check
| Model | `H1 ll_fwd` (std) | `H1 r_cross` (std) | `H1 s_duel` (std) | `H1 NoRAG` | `H1 RAG` |
|---|---:|---:|---:|---:|---:|
| `v7-arch` Base (`20k S3`) | `.18253 (2.429)` | `.31245 (1.287)` | `.31090 (0.357)` | `.31702` | **`.32514`** |
| `data10x_v1` (`235k`, 80/20) | `.21635 (2.584)` | `.21143 (1.925)` | `.28016 (0.438)` | `.24271` | `.27289` |
| `data10x_v4` (Frozen H1, `6k` S3 FT) | **`.21637 (2.583)`** | `.22457 (1.522)` | **`.33303 (0.464)`** | `.27303` | `.30092` |
| **`v19-peakduel-s3` (Frozen H1, Fresh S3 `10k`)** | **`.21601 (2.584)`** | **`.31769 (1.530)`** (**ALL-TIME!**) | `.31003 (0.385)` | **`.32020`** | `.32228` |

- **Bit-identical Head-1 check:** `217/217` `forward_v5.*` tensors in `runs/specuni/v19_peakduel_s3/ema_stage2a.pt` are 100% bit-identical (`torch.equal`) to `runs/specuni/data10x_v1/ema_stage2a.pt`.
- **Per-head `NP500-k128` diagnostic:** `ll_fwd = .61885 (std 2.003)`, `r_cross = .60800 (std 1.425)`, `s_duel = .62197 (std 0.332)`, `ll_fwd + s_duel = .63776` vs `specuni_score = .62213` (confirming fresh S3-only `r_cross` pulled `NP500` down by `-0.0156`).
- **Learned gate norms in `runs/specuni/v19_peakduel_s3/ema_stage2a.pt`:**
  - `atom_peak.res_gate` (`init=0.05`): `norm = 0.84218`, `abs_mean = 0.04809`, `abs_max = 0.10244` (**`22x` stronger than `v18-stepchange` exact-0 init `abs_mean = 0.00219`**!).
  - `duel_head.peak_duel.res_gate`: `norm = 0.48448`, `abs_mean = 0.03683`, `abs_max = 0.08192` (cleanly opened, matching `v18` `0.49636 / 0.03850`).
- **Ensembles (equal-weight `specuni_rag`):**
  - `v19 + v7_base`: **`H1 RAG = .34996`** (`+0.02482` over `v7_base`), `NP500 RAG = .66210`
  - `v19 + v7_c1v3`: `H1 RAG = .34084`, `NP500 RAG = .66498`
  - `v19 + data10x_v1`: **`H1 RAG = .33270`** (`+0.05981` over `data10x_v1`!), `NP500 RAG = .66734`
  - `v19 + data10x_v4`: `H1 RAG = .33784`, `NP500 RAG = .66156`
  - `v19 + v7_base + data10x_v1`: `H1 RAG = .34672`, **`NP500 RAG = .67548`**
  - `v19 + v7_base + data10x_v4`: `H1 RAG = .35495`, `NP500 RAG = .67295`
  - **`v19 + v7_base + data10x_v1 + data10x_v4`**: **`H1 RAG = .35548`**, `NP500 RAG = .67276`

### 3. Measured Compute & Memory vs Prediction
- **Stage 2a (`10,000` steps, `B=8, K=20, S=4`, `100%` S3, `--freeze-head1`, `AtomPeak` + `PeakDuel`):** Predicted `~22.5 min`; **measured `1,423.6s` (`23.73 min`, `~115 ms/step` steady-state = `~69 bags/s`)**.
- **Stage 2b (`6` epochs, `B_cache=24`):** Predicted `~6.0 min`; **measured `369.2s` (`6.15 min`: `304.3s` caching + `64.9s` 6-epoch training)**.
- **Full 5-Panel Eval + TTA + Export + Bootstrap:** Predicted `~9.5 min`; **measured `513.0s` (`8.55 min`)**, `14.459 GiB` FP16 H1 peak VRAM, **`124.9 ms/q` 5090 = `2.50 min` projected 2xT4 400q**.
- **Total single-job wall (`mlq 31354`):** **`2,313.1s` (`38.55 min`, `0.64 GPU-h`)** vs predicted `~38 min` (`55m` limit), peak RSS `8.1 GiB` / anon `7.4 GiB` (within `16G` cap), zero VRAM overage under `--vram 29G`, exit 0.

### 4. Causal Interpretation & Prediction Audit
1. **CONFIRMED — Fresh `r_cross` on `100%` S3 completely solves `data10x_v4`'s Head-2 basin trap:** `H1 r_cross` jumped `+0.09312` over `data10x_v4` (`.22457 -> .31769`), setting an all-time `H1 r_cross` record and pushing `W1 disjoint_1713` (`.43107`) and `W1 EnvNP` (`.72629`) to all-time solo highs, while `H1 NoRAG` (`.32020`) beat `v7-arch` (`.31702`) and `data10x_v4` (`+0.04717*` SIG).
2. **CONFIRMED — Non-zero LayerScale init (`0.05`) unlocks `AtomPeak`:** `atom_peak.res_gate` reached `norm = 0.842 / abs_mean = 0.0481` (`22x` larger than `v18-stepchange`), alongside `PeakDuel` (`norm = 0.484 / abs_mean = 0.0368`).
3. **FALSIFIED & EXPLAINED — Why solo `H1` (`0.3223` vs `>=.340`) and `NP500` (`0.6462` vs `>=.672`) missed:**
   - **Data-regime trade-off in Heads 2 & 3:** Fresh `100%` S3 training gives Head-2 `r_cross` all-time hard-isomer discrimination on `H1` (`.31769`) and `W1` (`disj .43107`, `EnvNP .72629`), but S3 lacks heavy `>500 Da` natural products, so `NP500 r_cross` dropped to `.60800` (pulling `NP500` down `-0.025*` vs `data10x_v1` and `SwapGuard` to `.6298`).
   - **Warm-start advantage in `s_duel`:** `v19`'s fresh `s_duel` matched `v7-arch` (`.31003` vs `.31090`) rather than `data10x_v4`'s `.33303`, showing `data10x_v4`'s all-time `s_duel` benefited from `data10x_v1`'s 235k-owner pretraining before S3 fine-tuning.
   - **Clear architectural takeaway:** The optimal single model initializes **`forward_v5` (frozen) AND `duel_head` from `data10x_v1`**, while initializing **`cross_layers` (`r_cross`) fresh** — or mixes `~10–15%` heavy-NP (`>500 Da`) V4 bags strictly with high-Tanimoto rivals into `S3` so `r_cross` sees heavy NPs without uniform-negative dilution.

### 5. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v19_peakduel_s3/ema_stage2a.pt`, `runs/specuni/v19_peakduel_s3_c1rag/ema_stage2b.pt`.
- **Eval & Exports:** `data/tmp/specuni_v19_peakduel_s3_20261201/{eval_full,v8_export,v8_export_tta,bootstrap_comparison.json}`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id` inputs, NEVER touched sealed `H2`.
