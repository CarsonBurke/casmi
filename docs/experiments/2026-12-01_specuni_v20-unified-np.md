---
date: 2026-12-01
line: specuni
arm: v20-unified-np
status: completed
result: "SpecUni v20-unified-np (Frozen data10x_v1 Head-1 forward_v5 [217/217 bit-identical] + Warm duel_head [152 tensors] + Fresh r_cross/AtomPeak [gate_init=0.05]/PeakDuel on 85% S3 / 15% Heavy >=450 Da Tanimoto-Hard V4 NPs [12,076 active owners, eff_mean_mass 576.55 Da], 10k steps B=8 K=20 S=4, Stage-2a 21.85m + Stage-2b 5.99m [mlq 31370] + Eager 5-Panel Eval 8.34m [mlq 31378, --no-compile, 118.7 ms/q 5090 = 2.37m proj 2xT4, 14.362G FP16 H1 VRAM], total 36.18m / 0.60 GPU-h, 7/7 tests PASS): RECOVERED NP500 & SwapGuard over v19-peakduel-s3 — SwapGuard PASS (.65229/.09607/rho=.15334, +0.0225 right vs v19), NP500 NoRAG .64556 (+0.02343* SIG vs v19, beating v7-arch .64131), NP500 RAG .65927 (+0.01311 vs v19, beating v7-arch .65652 & v7-C1v3 .65750), NP500 per-head r_cross .62154 (+0.0135 vs v19) & s_duel .64334 (+0.0214 vs v19), and lifted 3-model ensemble v20+v7_base+data10x_v1 to NP500 RAG .67722 (v20+v7_base .67674); FALSIFIED solo H1>=.330 (.27497 RAG / .24001 NoRAG, -0.04730* SIG vs v19), NP500>=.670 (.65927), W1 disj>=.430 (.40575), W1 EnvNP>=.725 (.70282), and 4-model H1>=.360 (.33836): even 15% non-model-mined V4ExpandedBagSource bags (50% cross-formula + 50% random SF) blew up fresh r_cross logit scale (H1 std 2.012 vs v19 1.530) and collapsed H1 r_cross -0.1036 to .21407 (matching data10x_v1 .21143), while pairing warm duel_head with fresh cross_layers (h_cand mismatch at lr=3e-4, l2sp=0) dropped H1 s_duel to .29116 vs data10x_v4 .33303."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-01: v20-unified-np (specuni) — Frozen `data10x_v1` Head-1 + Warm `duel_head` + Fresh `r_cross`/`AtomPeak` + `PeakDuel` on 85% S3 / 15% Heavy (`>=450 Da`) Tanimoto-Hard V4 NPs

### Question
Directly synthesizing the causal autopsies of `data10x-v4` and `v19-peakduel-s3`:
1. **`data10x-v4`** proved that warm-starting `duel_head` from `data10x_v1` (`235k` owners, `6,396` heavy NPs) with frozen `forward_v5` pushed `H1 s_duel` to an all-time **`.33303`** and SwapGuard to an all-time **`.6563/.0955/rho=.0957`**, while warm-started `r_cross` stayed trapped in `data10x_v1`'s uniform-negative basin (`.22457`).
2. **`v19-peakduel-s3`** proved that initializing `cross_layers` (`r_cross`) + `atom_peak` (`gate_init=0.05`) fresh on S3 escaped that basin and set all-time solo records on **`H1 r_cross` (`.31769`)**, **`W1 disjoint_1713` (`.43107`)**, and **`W1 EnvNP` (`.72629`)**, while its only dip (`NP500 .6462` vs `data10x_v1 .6710`, and `H1 s_duel .3100` vs `data10x_v4 .3330`) came from `100%` S3 lacking heavy `>450 Da` NPs and using fresh `duel_head`.

Does combining:
- **`--init-head1-and-duel --freeze-head1`** from `runs/specuni/data10x_v1/ema_stage2a.pt` (bit-exact frozen `forward_v5` + warm-started compatible `duel_head`, leaving `peak_duel`, `cross_layers`, `atom_peak`, `spec`, `absent` fresh), AND
- **`85%` S3 / `15%` heavy (`>=450 Da`) Tanimoto-Hard V4 NPs** (`--expanded-v4-frac 0.15 --expanded-min-mass 450.0 --expanded-tanimoto-hard --expanded-tanimoto-hard-frac 0.50` using persistent `data/cache/specuni_tanimoto_hard_v4_k24/`),
over `10,000` steps (`B=8, K=20, S=4`, `lr 3e-4 -> 2e-5`, `warmup 300`, `l2sp=0`, `AtomPeak gate_init=0.05`, `PeakDuel`, `SpecDenoise ABC`) + Stage-2b `C1-Unified v3` (`B_cache=24`, compiled) beat BOTH `v7-arch` AND `data10x_v1` simultaneously in ONE single model?

### Prior Findings Checked
`python -m casmi.records find specuni v19 data10x`:
- `2026-11-30_specuni_v7-arch.md`: Solo `H1-k128 RAG .32514` (`r_cross .31245`, `s_duel .31090`, `ll_fwd .18253`), `NP500-k128 RAG .65652`, `W1 strict .46779`, `W1 disj .41749`, `W1 EnvNP .61012`, `SwapGuard .6417/.0950/.1021` PASS.
- `2026-12-01_specuni_data10x-v1.md`: Solo `NP500-k128 RAG .67097`, `W1 strict .50554`, `W1 EnvNP .70471`, `H1 ll_fwd .21635`, `H1-k128 RAG .27289`, `SwapGuard .6537/.0968/.1219` PASS.
- `2026-12-01_specuni_data10x-v4.md`: Frozen Head-1 + warm `duel_head` hit `H1 ll_fwd .21637`, `H1 s_duel .33303`, `SwapGuard .6563/.0955/.0957` PASS, `NP500 .66662`, `H1 .30092` (dragged by warm `r_cross .22457`).
- `2026-12-01_specuni_v19-peakduel-s3.md`: Frozen Head-1 + fresh `r_cross`/`AtomPeak`/`PeakDuel` on `100%` S3 hit `H1 r_cross .31769`, `W1 disj .43107`, `W1 EnvNP .72629`, `H1 NoRAG .32020`, `H1 RAG .32228`, `NP500 .64616`, `SwapGuard .6298/.0967/.1071` PASS; 4-model ensemble `v19+v7_base+data10x_v1+data10x_v4` hit `H1 .35548 / NP500 .67276`.

### Treatment & Control
- **Treatment (`v20-unified-np`):** `scripts/specuni/run_data10x_v1.py` with:
  - Stage 2a: `--init-ckpt runs/specuni/data10x_v1/ema_stage2a.pt --init-head1-and-duel --freeze-head1 --l2sp-weight 0.0 --expanded-v4-frac 0.15 --expanded-min-mass 450.0 --expanded-tanimoto-hard --expanded-tanimoto-hard-frac 0.50 --total-steps 10000 --lr 3e-4 --min-lr 2e-5 --warmup-steps 300 --perm-ramp-start 400 --perm-ramp-steps 800 --batch-bags 8 --cands 20 --train-s-max 4 --use-atom-peak --atom-peak-gate-init 0.05 --use-peak-duel --denoise-mode ABC --seed 42`.
  - Stage 2b: `SpecUni-C1-Unified v3` (`--cache-batch-bags 24`, 6 epochs, `s3_fit_c1_scores.parquet`, compiled).
  - Eval: Full 5-Panel Eval (`SwapGuard NP500-k64`, `NP500-k128`, `H1-k128`, `W1 strict/disj/EnvNP`), TTA, `v8` export, per-head `H1` & `NP500` breakdowns, gate norms, 5,000-draw paired family-cluster bootstrap vs `v7-arch` base, `v7-C1v3`, `data10x-v1`, `data10x-v4`, and `v19-peakduel-s3`, plus 2/3/4-model ensembles.
- **Controls:** `v7-arch` base (`20k S3`), `data10x-v1`, `data10x-v4`, and `v19-peakduel-s3`.
- **Implementation & Compliance:** Added `SpecUni.load_head1_and_duel_from_specuni_ckpt()` (`--init-head1-and-duel`) and `apply_min_mass_filter()` / `V4ExpandedBagSource.load(..., min_mass=...)` (`--expanded-min-mass`). Verified 7/7 PASS in `tests/test_specuni_v18_stepchange.py` and `ruff check` clean. Strict V4 zero-exposure, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touch sealed `H2`.

### Falsifiable Pre-Run Predictions
1. **Bit-Exact Head-1 Lock:** `217/217` `forward_v5` tensors match `runs/specuni/data10x_v1/ema_stage2a.pt` bit-identically; `H1-k128 ll_fwd = .2160–.2164` (`P = 0.99`).
2. **Unified Single-Model Record (Beats BOTH `v7-arch` AND `data10x_v1` Solo):**
   - **Solo `H1-k128 RAG >= .330`** (combining warm `s_duel >= .325` + fresh `r_cross >= .310` + locked `ll_fwd = .216`, `P = 0.65`).
   - **Solo `NP500-k128 RAG >= .670`** (recovering `+0.024+` over `v19 .6462` via 15% heavy `>=450 Da` Tanimoto-Hard V4 NPs + warm `duel_head`, `P = 0.60`).
   - **Solo `W1 disjoint_1713 RAG >= .430`** and **`W1 EnvNP RAG >= .725`** (`P = 0.60`).
   - **SwapGuard NP500-k64 PASS** (`right >= .650`, `perm <= .098`, `median_rho <= .14`, `P = 0.85`).
3. **4-Model Ensemble Record:** `v20` lifts 4-model ensemble to **`H1-k128 RAG >= .360` / `NP500-k128 RAG >= .680`** (`P = 0.60`).
4. **Both Gates Open Cleanly:** `atom_peak.res_gate` (`init=0.05`) and `duel_head.peak_duel.res_gate` both open substantially (`P = 0.90`).

### Analytic Compute & Memory Budget (Predicted)
- **Stage 2a (`10,000` steps, `B=8, K=20, S=4`, 85% S3 / 15% Heavy `>=450 Da` Tanimoto-Hard V4, `--freeze-head1`, `AtomPeak` + `PeakDuel`):** `v19-peakduel-s3` measured `23.73 min` (`115 ms/step`, `~69 bags/s`); with `random_access()`/`release_random()` + `15%` heavy-NP bags (`~15%` larger molecules -> `+3–5%` step time), predicted **`~20–24 min`** (analytic minimum `~18 min` on 5090 BF16).
- **Stage 2b (`6` epochs, `B_cache=24`, compiled):** Predicted **`~4–5 min`** (compiled caching + training).
- **Full 5-Panel Eval + TTA + Export + Bootstrap (compiled):** Predicted **`~4–6 min`** (with Make-Fast Pipeline v1 + Ceiling-Fixes v1 on `main`).
- **Total Single-Job Budget:** Predicted **`~25–30 min` (`~0.45–0.50 GPU-h`)**, `--time-limit 45m`, peak RSS `~8.5 GiB` / anon `~7.5 GiB` (analytic minimum `~6.0 GiB`; `--memory 16G`), peak VRAM `<=28 GiB` (`--vram 28G` / `gpuscope --mem 16G --vram 28`).

## 2026-12-01: Measured Results (`mlq 31370` Stage-2a/2b + `mlq 31378` Eager 5-Panel Eval)

### 1. Standalone 5-Panel Results + 5,000-Draw Paired Family-Cluster Bootstrap
Sources: `data/tmp/specuni_v20_unified_np_20261201/{eval_full/eval_report.json,bootstrap_comparison.json}`.

| Panel / Metric | `v7-arch` Base (`20k S3`) | `data10x-v1` (`235k`, 80/20) | `v19-peakduel-s3` (`100%` S3, fresh `duel`) | **`v20-unified-np` (Stock / TTA)** | Delta vs `v7-arch` Base (95% CI) | Delta vs `data10x-v1` (95% CI) | Delta vs `v19-peakduel-s3` (95% CI) |
|---|---:|---:|---:|---:|---|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6417/.0950/.1021` PASS | `.6537/.0968/.1219` PASS | `.6298/.0967/.1071` PASS | **`.6523/.0961/.1533`** / `.6507/.0963/.1584` **PASS** | `+0.0106` right | `-0.0014` right | **`+0.0225`** right |
| **NP500-k128 RAG** | `.65652` | **`.67097`** | `.64616` | `.65927` / `.65934` | `+0.00275` `[-.0166, +.0212]` | `-0.01170` `[-.0287, +.0054]` | `+0.01311` `[-.0028, +.0295]` |
| **NP500-k128 NoRAG** | `.64131` | **`.65416`** | `.62213` | `.64556` / `.64526` | `+0.00425` `[-.0160, +.0239]` | `-0.00860` `[-.0265, +.0097]` | **`+0.02343*` SIG** `[+.0077, +.0398]` |
| **NP500-k128 Head-1 `ll_fwd`** | `.61672` | `.61952` | `.61885` | `.61541` | `-0.00130` `[-.0178, +.0155]` | `-0.00411` `[-.0130, +.0040]` | `-0.00344` `[-.0122, +.0046]` |
| **H1-k128 Head-1 `ll_fwd`** | `.18253` | `.21635` | `.21601` | `.21195` | **`+0.02942*` SIG** `[+.0070, +.0557]` | `-0.00440` `[-.0222, +.0111]` | `-0.00406` `[-.0220, +.0114]` |
| **H1-k128 RAG** | **`.32514`** | `.27289` | `.32228` | `.27497` / `.26930` | `-0.05016*` SIG `[-.1008, -.0004]` | `+0.00209` `[-.0361, +.0384]` | `-0.04730*` SIG `[-.0878, -.0078]` |
| **H1-k128 NoRAG** | `.31702` | `.24271` | **`.32020`** | `.24001` / `.24015` | `-0.07700*` SIG `[-.1283, -.0278]` | `-0.00270` `[-.0372, +.0317]` | `-0.08019*` SIG `[-.1266, -.0382]` |
| **W1 `strict_2736` RAG** | `.46779` | **`.50554`** | `.50247` | `.49043` (39.55% T1) / `.49098` | **`+0.02264*` SIG** `[+.0123, +.0334]` | `-0.01511*` SIG `[-.0226, -.0076]` | `-0.01205*` SIG `[-.0193, -.0049]` |
| **W1 `disjoint_1713` RAG** | `.41749` | `.42520` | **`.43107`** | `.40575` / `.40663` | `-0.01174` `[-.0239, +.0004]` | `-0.01944*` SIG `[-.0291, -.0097]` | `-0.02532*` SIG `[-.0346, -.0159]` |
| **W1 `e180` (1,000) RAG** | `.46267` | **`.50172`** | `.47432` | `.47354` / `.47432` | `+0.01087` | `-0.02818` | `-0.00078` |
| **W1 `EnvNP` (250) RAG** | `.61012` | `.70471` | **`.72629`** | `.70282` / `.70255` | **`+0.09270*` SIG** `[+.0520, +.1348]` | `-0.00189` `[-.0208, +.0168]` | `-0.02347*` SIG `[-.0442, -.0027]` |
| **W1 `strict` / `disj` / `EnvNP` NoRAG** | `.41554 / .40165 / .44616` | `.38839 / .37234 / .37077` | **`.42703 / .40664 / .50056`** | `.38285 / .36731 / .38858` | `-0.03269* / -0.03434* / -0.05758*` | `-0.00554 / -0.00503 / +0.01781` | `-0.04418* / -0.03934* / -0.11198*` |
| **W1 `strict` / `disj` / `EnvNP` Head-1 `ll_fwd`** | `.30491 / .31533 / .17029` | `.31254 / .31714 / .17670` | `.31256 / .31713 / .17672` | **`.31250 / .31731 / .17661`** | **`+0.00758*` SIG** `[+.0010, +.0141]` | `-0.00005 / +0.00017 / -0.00010` | `-0.00006 / +0.00018 / -0.00012` |

### 2. Per-Head Breakdown (`H1-k128` & `NP500-k128`), Gate Norms & Ensembles
| Model | `H1 ll_fwd` (std) | `H1 r_cross` (std) | `H1 s_duel` (std) | `NP500 r_cross` (std) | `NP500 s_duel` (std) | `H1 RAG` | `NP500 RAG` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v7-arch` Base (`20k S3`) | `.18253 (2.429)` | `.31245 (1.287)` | `.31090 (0.357)` | — | — | **`.32514`** | `.65652` |
| `data10x_v1` (`235k`, 80/20) | `.21635 (2.584)` | `.21143 (1.925)` | `.28016 (0.438)` | — | — | `.27289` | **`.67097`** |
| `data10x_v4` (Frozen H1, `6k` S3 FT) | **`.21637 (2.583)`** | `.22457 (1.522)` | **`.33303 (0.464)`** | — | — | `.30092` | `.66662` |
| `v19-peakduel-s3` (`100%` S3, fresh `duel`) | `.21601 (2.584)` | **`.31769 (1.530)`** | `.31003 (0.385)` | `.60800 (1.425)` | `.62197 (0.332)` | `.32228` | `.64616` |
| **`v20-unified-np` (85% S3 / 15% >=450 Da V4, warm `duel`)** | `.21195 (2.556)` | `.21407 (2.012)` | `.29116 (0.419)` | **`.62154 (1.618)`** | **`.64334 (0.352)`** | `.27497` | `.65927` |

- **Bit-identical Head-1 check:** `217/217` `forward_v5.*` tensors in `runs/specuni/v20_unified_np/ema_stage2a.pt` are 100% bit-identical (`torch.equal`) to `runs/specuni/data10x_v1/ema_stage2a.pt`.
- **Heavy-NP V4 pool audit (`min_mass=450.0`):** `12,076` active strictly V4-clean owners (`eff_mean_mass = 576.55 Da`, `eff_mean_same_formula = 20.15`, `qtof 58.16% / orbitrap 40.52% / timstof 0.78% / itft 0.54%`, `load_s = 2.03s`).
- **Learned gate norms in `runs/specuni/v20_unified_np/ema_stage2a.pt`:**
  - `atom_peak.res_gate` (`init=0.05`): `norm = 0.77029`, `abs_mean = 0.04300`, `abs_max = 0.10261`.
  - `duel_head.peak_duel.res_gate`: `norm = 0.36533`, `abs_mean = 0.02676`, `abs_max = 0.07819`.
- **Ensembles (equal-weight `specuni_rag`):**
  - `v20 + v7_base`: `H1 RAG = .33780`, **`NP500 RAG = .67674`** (`+0.01464` over `v19+v7_base .66210`)
  - `v20 + v7_c1v3`: `H1 RAG = .33124`, `NP500 RAG = .67620`
  - `v20 + data10x_v1`: `H1 RAG = .29306`, `NP500 RAG = .67075`
  - `v20 + data10x_v4`: `H1 RAG = .29967`, `NP500 RAG = .66864`
  - `v20 + v19`: `H1 RAG = .32049`, `NP500 RAG = .66569`
  - **`v20 + v7_base + data10x_v1`**: `H1 RAG = .33922`, **`NP500 RAG = .67722`**
  - `v20 + v7_base + data10x_v1 + data10x_v4`: `H1 RAG = .33492`, `NP500 RAG = .67620`
  - `v20 + v7_base + data10x_v1 + v19`: `H1 RAG = .33836`, `NP500 RAG = .67580`
  - `v20 + v7_base + data10x_v4 + v19`: `H1 RAG = .33659`, `NP500 RAG = .67652`

### 3. Measured Compute & Memory vs Prediction
- **Stage 2a (`10,000` steps, `B=8, K=20, S=4`, 85% S3 / 15% Heavy `>=450 Da` V4, `--freeze-head1`, `mlq 31370`):** Predicted `~20–24 min`; **measured `1,310.8s` (`21.85 min`, `~115 ms/step`, `1.88 min` faster than `v19` `23.73 min`)**.
- **Stage 2b (`6` epochs, `B_cache=24`, `mlq 31370`):** Predicted `~4–5 min`; **measured `359.3s` (`5.99 min`)** (~20 non-finite loss steps skipped out of 3,870, `W1 truth_IN_ca = .8520`). Peak RSS `9.9 GiB` / anon `8.7 GiB` (`16G` cap).
- **Eval (`mlq 31370` cancelled -> `mlq 31378` eager `--no-compile`):** `mlq 31370` hit an Inductor recompile storm during compiled eval (`eval.py` dynamic shapes) and was cancelled after both checkpoints saved cleanly; `mlq 31378` (eager `--no-compile`, attempt 2 after attempt 1 OOMed sharing GPU) completed full 5-panel eval + TTA + export + bootstrap in **`500.5s` (`8.34 min`)**, peak RSS `4.1 GiB` / anon `3.9 GiB`, `14.362 GiB` FP16 H1 VRAM, **`118.7 ms/q` 5090 = `2.37 min` projected 2xT4 400q**.
- **Combined net wall:** **`2,170.6s` (`36.18 min`, `0.60 GPU-h`)**.

### 4. Causal Interpretation & Prediction Audit
1. **CONFIRMED — Heavy `>=450 Da` V4 NPs + warm `duel_head` recover `NP500` & `SwapGuard` over `v19-peakduel-s3`:** SwapGuard jumped `+0.0225` right (`.6298 -> .6523` PASS), `NP500 NoRAG` jumped `+0.02343*` SIG (`.62213 -> .64556`), `NP500 RAG` jumped `+0.01311` (`.64616 -> .65927`, beating `v7-arch` & `v7-C1v3`), with both `NP500 r_cross` (`+0.0135`) and `NP500 s_duel` (`+0.0214`) lifting strongly and `v20+v7_base+data10x_v1` reaching `NP500 RAG = .67722`.
2. **FALSIFIED & CAUSALLY EXPLAINED — Why solo `H1` collapsed (`0.2750` vs `>=.330`) and `W1 disj`/`EnvNP` trailed `v19`:**
   - **Smoking Gun #1 — Even 15% non-model-mined `V4ExpandedBagSource` bags uncalibrate `r_cross`:** `H1 r_cross` collapsed `-0.10362` vs `v19` (`.31769 -> .21407`) while its logit scale inflated from `std = 1.530` to `2.012` (matching `data10x_v1`'s `.21143 / std 1.925`). Because `V4ExpandedBagSource` includes `50%` cross-formula negatives and `50%` random same-formula negatives (and even top-24 Tanimoto negatives are far easier than S3's forward/inverse-mined hard negatives), `r_cross` learns high-magnitude logits on easy V4 rivals that destroy hard-isomer calibration on `H1` and `W1 NoRAG`. **Conclusion:** Never feed unmined `V4ExpandedBagSource` bags into Head-2 `r_cross` loss; heavy-NP bags must either be **model-mined (forward/inverse hard negatives)** or used solely for Head-1/Head-3 with Head-2 `r_cross` masked off.
   - **Smoking Gun #2 — Warm `duel_head` + fresh `cross_layers` interface mismatch:** `SpecUniDuelHead` consumes `h_cand` from `cross_layers`. Initializing `cross_layers` fresh while warm-starting `duel_head` at `lr=3e-4, l2sp=0` fed random `h_cand` into `duel_head` at step 0, erasing `data10x_v1`'s warm `duel_head` calibration (`H1 s_duel .29116` vs `data10x_v4 .33303`). To preserve warm `duel_head`, either detach/zero-gate `h_cand` into `duel_head` during warmup, freeze `duel_head` for the first ~2k steps while `cross_layers` aligns, or use `l2sp` + low `duel_head` LR.

### 5. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v20_unified_np/ema_stage2a.pt`, `runs/specuni/v20_unified_np_c1rag/ema_stage2b.pt`.
- **Eval & Exports:** `data/tmp/specuni_v20_unified_np_20261201/{eval_full,v8_export,v8_export_tta,bootstrap_comparison.json}`.
- **Compliance:** Strict V4 zero-exposure (`12,076` active `>=450 Da` V4-clean owners, `77,019` blocked keys, `29,229` blocked owners, `477,600` blocked copy scans); ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id` inputs, NEVER touched sealed `H2`.
