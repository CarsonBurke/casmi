---
date: 2026-12-02
line: specuni
arm: v24-v7arch-zeroce-pf3
status: completed
result: "NO-GO for v10-RC2/v11: SpecUni v24-v7arch-ZeroCE-PF3 (Frozen v7-arch Head-1 forward_v5 [217/217 bit-identical] + v21 Zero-CE/PeakDuel/AtomPeak/MassCal recipe [10k steps 100% S3, 23.21m] + Stage-2b C1PeakFormer v3 [--c1-gate-scale 8.0 --c1-lr-scale 1.5, 5.61m] + Full 5-Panel Eval + TTA [8.43m, 120.7 ms/q 5090 = 2.41m proj 2xT4, 14.374G FP16 H1 VRAM] + Zero-CE Diag [2.76m] in mlq 31464 [40.12m total, 0.67 GPU-h, peak 7.5G anon / 8.1G RSS / 29.1G VRAM], 0 NaNs, SwapGuard .62711/.09435/rho=.10794 PASS): achieved exact Zero-CE invariance (H1-ZeroCE .27193 vs normal .27081 [+0.00112], NP500-ZeroCE .63133 vs .63192 [-0.00058], NP500-ZeroCE ll_fwd .61229 > v21 .60358) and built reusable V4-clean C1PeakFormer v3 Stage-2b cache (data/tmp/specuni_stage2b_pf3_cache); HOWEVER severely underperformed both v7_c1v3 and v21_pf2 standalone across all panels (H1-k128 RAG .27081 vs v7_c1v3 .31609 [-0.04527* SIG] / v21_pf2 .31914 [-0.04833* SIG]; NP500-k128 RAG .63192 vs .65750 [-0.02558* SIG] / .65762 [-0.02570* SIG]; W1 strict .47001 [37.65% T1] vs .49736 [-0.02735* SIG] / .50393 [-0.03392* SIG]), and FAILED the ensemble partner gate: v21_pf2 + v24_pf3 scored H1 .31692 (-0.04057* SIG vs v21_pf2+v7_c1v3 .35749), NP500 .65741 (-0.00910 vs .66650), W1 strict .49868 (-0.01808* SIG vs .51676), and H1-ZeroCE .31692 (-0.00202 vs solo v21_pf2 .31894). Root cause: v7-arch Head-1 was trained 20k steps on 100% S3 (memorizing S3 fit bags), so freezing it and training fresh Head-2/3 on those exact same 20k S3 bags starved r_cross (.3117->.2341 H1) and s_duel (.3077->.2456 H1) of residual errors, whereas data10x_v1 Head-1 (only 3.2k S3 steps / 80% 235k V4Expanded) had not memorized S3."
topics: architecture, forward-model, neural-ranker, analogs, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-02: v24-v7arch-zeroce-pf3 (specuni) — Frozen Independent `v7-arch` Head-1 + `v21` Zero-CE / `PeakDuel` / `AtomPeak(0.05)` / `MassCal` Recipe (`100%` S3) + Stage-2b `C1PeakFormer v3`

### Question
In `docs/experiments/2026-12-02_specuni_v22-d10xv3-zeroce.md`, `v22` (frozen `data10x_v3` Head-1) failed the 2-model diversity gate with `v21_pf2` because `data10x_v3` was a 3k-step low-LR fine-tune *from* `data10x_v1` (same Head-1 basin: `mean L2 diff = 0.0122`, `max = 0.1346`). By contrast, blending `v21_pf2 + v7_c1v3` (genuinely independent `v7-arch` Head-1 trained from scratch on `20k` S3: `mean L2 diff = 0.2583`, `max = 2.2838` vs `v21`, 21x further apart) surged to **`H1-k128 RAG = 0.35749` (`+0.03835*` SIG vs solo `v21_pf2 .31914`)** and **`NP500-k128 RAG = 0.66650` (`+0.00889`)**.

However, `v7_c1v3` currently lacks `LatentCEEstimator`, `ce_drop_prob=0.45`, `use_mass_self_cal`, `AtomPeak(0.05)`, `PeakDuel`, `SpecDenoise ABC` train-time parity, and `C1PeakFormer v3` Stage-2b (`+39.5%` rel cross-polarity AP, `+41%` high-conf TPs, `0/2,736` SwapGuard FP). Applying `v21`'s exact winning Stage-2a recipe onto **`v7-arch`'s independent frozen Head-1** (`runs/specuni/v7_arch/ema_stage2a.pt`, bit-identical 217/217 `forward_v5.*` tensors to `v7_arch_c1_unified_v3/ema_stage2b.pt`, whose `ll_fwd` already improved monotonically under `SpecDenoise ABC` in `2026-12-01_spec-denoise_v1.md`) followed by Stage-2b on **`C1PeakFormer v3`** (`runs/c1_matcher/peakformer_v3/best.pt`) tests whether **`SpecUni v24-v7arch-ZeroCE-PF3`**:
1. Achieves full Zero-CE invariance (`0 NaNs`, `|H1-ZeroCE - H1-Normal| <= 0.008`, `|NP500-ZeroCE - NP500-Normal| <= 0.008`) while matching or beating `v7_c1v3` standalone across `W1`, `NP500-k128`, `H1-k128`, and `SwapGuard`, AND
2. Strictly beats `v7_c1v3` as `v21_pf2`'s independent ensemble partner: **`v21_pf2 + v24_pf3`** > **`v21_pf2 + v7_c1v3`** (`H1 .35749`, `NP500 .66650`) and lifts `Zero-CE` blends over solo `v21_pf2` (`H1-ZeroCE .31894`, `NP500-ZeroCE .65961`).

### Prior Findings Checked
`python -m casmi.records find v21 v7_arch peakformer_v3 stage2b_pf2` + direct inspection:
- `2026-12-02_specuni_v22-d10xv3-zeroce.md`: `v21_pf2 + v7_c1v3` = `H1 .35749 (+0.03835* SIG)` / `NP500 .66650 (+0.00889)`, whereas `v21_pf2 + v22_pf2` regressed (`H1 .31068`, `NP500 .64858`) due to shared `data10x_v1` Head-1 basin.
- `2026-12-02_specuni_stage2b-pf2-v1.md`: 7-site `CE<=0.0` sentinel fix verified bit-exact; `v21_zeroce_peakduel_pf2` (`H1 RAG .31914`, `NP500 RAG .65762`, `W1 strict .50393 [41.74% T1]`, `W1 disj .42836`, `W1 EnvNP .70715`, `W1 C1_175 .63571`, `W1 truth_IN_ca .85009`, `SwapGuard .64643/.09819/rho=.12469 PASS`).
- `2026-12-01_spec-denoise_v1.md`: `SpecDenoise ABC` monotonically improved `v7-arch` Head-1 `ll_fwd` (`NP500 +0.00343* SIG`, `[M+Na]+ +0.01556`, `SwapGuard head1_fwd_right +0.00371`, cleaner `median_rho .1194 -> .1046`) and `v7-arch` RAG across all 3 main panels.
- `2026-12-02_c1-matcher_peakformer-v3.md`: `C1PeakFormer v3` (`runs/c1_matcher/peakformer_v3/best.pt`, V4-clean `data/library_gnps 404k`, symmetric mixed-pol aug) beats `v2` on standard W1 (`data10x_v1 .51015 vs .50942`, `data10x_v3 .50553 vs .50464`, `win_rate 82.56% vs 81.67%`) and live-parity `library_gnps + xpol` (`AP .65787 vs .63458`, `xpol AP +39.5% rel`, `0/2,736` SwapGuard FP).

### Treatment & Control
- **Treatment (`v24-v7arch-zeroce-pf3`):** One single `mlq` GPU job (`scripts/specuni/run_data10x_v1.py`):
  - Step 0: Build reusable V4-clean **`C1PeakFormer v3`** Stage-2b cache in `data/tmp/specuni_stage2b_pf3_cache/` (`s3_fit` `35,245` cand-bags, `w1` `9,305` cand-bags remapped from `data/tmp/c1_peakformer_v3_20261202/w1_c1_scores.parquet`, `np500_k128` `184` cand-bags, `h1_k128` `40` cand-bags) using `runs/c1_matcher/peakformer_v3/best.pt` (fixed `run_stage2b_pf2.py` to match `w1_existing` to `c1_ckpt` so `peakformer_v3` never silently reuses `v2` W1 scores).
  - Step 1 (Stage-2a): `--init-ckpt runs/specuni/v7_arch/ema_stage2a.pt --init-head1-only --freeze-head1 --l2sp-weight 0.0 --expanded-v4-frac 0.0 --total-steps 10000 --lr 3e-4 --min-lr 2e-5 --warmup-steps 300 --perm-ramp-start 400 --perm-ramp-steps 800 --batch-bags 8 --cands 20 --train-s-max 4 --use-atom-peak --atom-peak-gate-init 0.05 --use-peak-duel --use-latent-ce --ce-drop-prob 0.45 --ce-aux-weight 0.10 --use-mass-self-cal --denoise-mode ABC --seed 42` -> `runs/specuni/v24_v7arch_zeroce/ema_stage2a.pt`.
  - Step 2 (Stage-2b `PF3`): 6 epochs, eager, `--cache-batch-bags 24`, **`--c1-gate-scale 8.0 --c1-lr-scale 1.5`** (calibrated per `2026-12-02_v10-native_rc2-precheck.md` to eliminate nuclear `+10..+21` C1 FP spikes on live `404k library_gnps + xpol`), reading `data/tmp/specuni_stage2b_pf3_cache/s3_fit_c1_scores.parquet` -> `runs/specuni/v24_v7arch_zeroce_pf3/ema_stage2b.pt`.
  - Step 3 (Full 5-Panel Eval): `--no-compile --rag-eval --tta --c1-cache-dir data/tmp/specuni_stage2b_pf3_cache`.
  - Step 4 (Paired Bootstrap & Diagnostics): 5,000-draw paired family-cluster bootstrap vs `v7_c1v3`, `v7_base`, `data10x_v1`, `v19`, plus per-head breakdown and gate norms.
  - Step 5 (Unsealed Zero-CE Diagnostic): `H1-ZeroCE` & `NP500-ZeroCE` (`mask_zero_ce=True`) for `v24_pf3` (with PF3 cache) vs `v21_pf2` (with PF2 cache).
  - Post-eval CPU analysis: Full W1 slice comparison (`strict_2736`, `disj_1713`, `EnvNP`, `C1_175`, `C2_1420`, `C3_1141`, `truth_IN_ca`, `e180`), direct 2-model blend **`v21_pf2 + v24_pf3`** vs **`v21_pf2 + v7_c1v3`** across `H1`, `NP500`, `W1`, and `Zero-CE`, plus bit-exact `217/217` Head-1 lock verification.
- **Controls:** `v7_arch_c1_unified_v3` (`data/tmp/specuni_c1_unified_20261201/eval_full`) and `v21_zeroce_peakduel_pf2` (`data/tmp/specuni_stage2b_pf2_20261202/v21_zeroce_peakduel_pf2/eval_full`).
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO `pc_sids`, ZERO `domain_id`, NEVER touch sealed `H2`. Pre-run `tests/test_specuni_v21_zeroce.py` 3/3 PASS; pre-run `freeze_head1()` verified 217/217 `forward_v5.*` tensors bit-identical to `runs/specuni/v7_arch/ema_stage2a.pt` (`7,721,383` frozen params).

### Falsifiable Pre-Run Predictions
1. **Bit-Exact Head-1 Lock:** `217/217` `forward_v5.*` tensors in `runs/specuni/v24_v7arch_zeroce/ema_stage2a.pt` match `runs/specuni/v7_arch/ema_stage2a.pt` bit-identically (`torch.equal`, `P = 0.99`), with `NP500 ll_fwd ~ .620`.
2. **Standalone Upgrade over `v7_c1v3` & Strong `H1`/`W1`/`NP500`:**
   - `H1-k128 RAG >= .330`, `NP500-k128 RAG >= .655`, `W1 strict_2736 RAG >= .500`, `SwapGuard NP500-k64 PASS` (`right >= .642`, `perm <= .100`, `rho <= .14`).
3. **Zero-CE Invariance:** `0 NaNs`, `|H1-ZeroCE - H1-Normal| <= 0.008`, `|NP500-ZeroCE - NP500-Normal| <= 0.008`, `NP500-ZeroCE RAG >= .650`.
4. **Ensemble Diversity Gate (`v21_pf2 + v24_pf3` vs `v21_pf2 + v7_c1v3`):**
   - `v21_pf2 + v24_pf3` achieves **`H1-k128 RAG >= .358`** (beating `v21_pf2 + v7_c1v3 .35749`), **`NP500-k128 RAG >= .667`**, and **`H1-ZeroCE >= .350` / `NP500-ZeroCE >= .665`**.

### Analytic Compute & Memory Budget (Predicted)
- **Step 0 (`C1PeakFormer v3` cache build):** `~45s` GPU (`< 3 GiB` VRAM, `~6 GiB` RSS).
- **Step 1 (Stage-2a, `10,000` steps, `B=8 K=20 S=4`, `100%` S3, `--freeze-head1`, `torch.compile`):** `~24.2–24.5 min` (analytic min `~19 min`).
- **Step 2 (Stage-2b `PF3`, 6 epochs, `B_cache=24`, eager, cached C1):** `~5.6 min`.
- **Step 3 (Full 5-Panel Eval + TTA + Export + Bootstrap, `--no-compile` eager):** `~8.4 min`.
- **Step 5 (Unsealed Zero-CE Diagnostic):** `~2.8 min`.
- **Total Single-Job Budget:** Predicted **`~42.5 min` (`0.71 GPU-h`)**, `--time-limit 60m`, `--cpus 4`, `--memory 16G` (predicted peak `~7.6 GiB` anon / `~8.2 GiB` RSS, analytic min `~6.0 GiB`), `--vram 29G` / `gpuscope --mem 16G --vram 29`.

## 2026-12-02: Measured Results (`mlq 31464`) — **NO-GO for `v10-RC2` / `v11`**

### 1. Standalone 5-Panel & Zero-CE Results (`v24_v7arch_zeroce_pf3` vs `v7_c1v3` & `v21_pf2`)
Sources: `data/tmp/specuni_v24_v7arch_zeroce_20261202/{eval_full/eval_report.json,bootstrap_comparison.json,zeroce_diagnostic.json,diversity_and_pf3_analysis.json}`.

| Panel / Metric | `v7_c1v3` (20k joint S3) | `v21_zeroce_peakduel_pf2` | **`v24_v7arch_zeroce_pf3` (Stock / TTA)** | Delta vs `v7_c1v3` (95% CI) | Delta vs `v21_pf2` (95% CI) |
|---|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6424/.0952/.1194` PASS | `.6464/.0982/.1247` PASS | **`.62711/.09435/.10794`** / `.62732/.09496/.09526` **PASS** | `-0.0153` right, PASS | `-0.0193` right, PASS |
| **NP500-k128 RAG** | `.65750` | **`.65762`** | `.63192` / `.63537` | **`-0.02558*` SIG** `[-.0436, -.0085]` | **`-0.02570*` SIG** `[-.0472, -.0036]` |
| **NP500-k128 NoRAG** | **`.64096`** | `.63962` | `.61700` / `.61786` | `-0.02396` | `-0.02261` `[-.0447, +.0002]` |
| **NP500-ZeroCE RAG** (`CE = NaN/0.0`) | — | **`.65961`** (`+0.0020`) | `.63133` (`-0.00058` vs norm, `0 NaN`) | — | **`-0.02828*` SIG** `[-.0499, -.0064]` |
| **H1-k128 RAG** | `.31609` | **`.31914`** | `.27081` / `.26845` | **`-0.04527*` SIG** `[-.0856, -.0078]` | **`-0.04833*` SIG** `[-.0919, -.0061]` |
| **H1-k128 NoRAG** | **`.31672`** | `.29783` | `.24885` / `.25195` | `-0.06787` | **`-0.04899*` SIG** `[-.0964, -.0050]` |
| **H1-ZeroCE RAG** (`CE = NaN/0.0`) | — | **`.31894`** (`-0.0002`) | `.27193` (`+0.00112` vs norm, `0 NaN`) | — | **`-0.04700*` SIG** `[-.0909, -.0046]` |
| **W1 `strict_2736` RAG** | `.49736` (`40.61%` T1) | **`.50393`** (`41.74%` T1) | `.47001` (`37.65%` T1) / `.46960` | **`-0.02735*` SIG** `[-.0354, -.0193]` | **`-0.03392*` SIG** `[-.0428, -.0252]` |
| **W1 `disj_1713` RAG** | `.42448` (`33.92%` T1) | **`.42836`** (`34.44%` T1) | `.39071` (`29.71%` T1) / `.39025` | **`-0.03377*` SIG** `[-.0440, -.0237]` | **`-0.03765*` SIG** `[-.0494, -.0260]` |
| **W1 `EnvNP` (250) RAG** | `.70619` (`60.40%` T1) | **`.70715`** (`61.20%` T1) | `.67175` (`57.60%` T1) / `.67226` | **`-0.03443*` SIG** `[-.0666, -.0029]` | **`-0.03540*` SIG** `[-.0642, -.0074]` |
| **W1 `C1_175` RAG** | **`.63685`** (`52.57%` T1) | `.63571` (`53.14%` T1) | `.59858` (`49.71%` T1) / `.59688` | `-0.03827` `[-.0784, +.0023]` | **`-0.03713*` SIG** `[-.0667, -.0067]` |
| **W1 `truth_IN_ca` RAG** | `.82814` (`73.84%` T1) | **`.85009`** (`78.47%` T1) | `.83112` (`75.98%` T1) / `.83086` | `+0.00298` `[-.0162, +.0226]` | **`-0.01897*` SIG** `[-.0352, -.0030]` |
| **W1 `e180` (1,000) RAG** | `.46563` (`38.70%` T1) | **`.48527`** (`41.60%` T1) | `.44864` (`36.20%` T1) / `.44723` | **`-0.01699*` SIG** `[-.0286, -.0057]` | **`-0.03663*` SIG** `[-.0505, -.0233]` |

### 2. Per-Head Breakdown, Bit-Exact Lock & Gate Norms
- **Bit-identical Head-1 check:** `217/217` `forward_v5.*` tensors in `runs/specuni/v24_v7arch_zeroce/ema_stage2a.pt` are 100% bit-identical (`torch.equal`) to `runs/specuni/v7_arch/ema_stage2a.pt`.
- **Per-head `H1-k128`:**
  - `v7_c1v3` (20k joint S3): `ll_fwd = .18237`, **`r_cross = .31170`**, **`s_duel = .30773`**, `score = .31672`, `rag = .31609`.
  - `v21_pf2` (frozen `data10x_v1` Head-1): `ll_fwd = .21450`, `r_cross = .28409`, **`s_duel = .33288`**, `score = .29783`, `rag = .31914`.
  - **`v24_pf3` (frozen `v7_arch` Head-1):** `ll_fwd = .18626` (`+0.00389` over `v7_c1v3` via ABC), **`r_cross = .23409` (`-0.07761` vs `v7_c1v3`!)**, **`s_duel = .24559` (`-0.06214` vs `v7_c1v3`, `-0.08729` vs `v21_pf2`!)**, `score = .24885`, `rag = .27081`.
- **Per-head `NP500-k128`:**
  - `v7_c1v3`: `ll_fwd = .61685`, `r_cross = .62782`, `s_duel = .63563`.
  - `v21_pf2`: `ll_fwd = .61163`, `r_cross = .63385`, `s_duel = .64216`.
  - **`v24_pf3`:** `ll_fwd = .61681` (tied `v7_c1v3`, `+0.00518` over `v21_pf2`; and on `NP500-ZeroCE`, `v24 ll_fwd = .61229` vs `v21 .60358`, `+0.00871`), **`r_cross = .60935` (`-0.01847` vs `v7_c1v3`)**, **`s_duel = .61567` (`-0.01996` vs `v7_c1v3`)**.
- **Gate norms:** `atom_peak.res_gate` (`norm=0.77596`, `abs_mean=0.04514`, `abs_max=0.09474`); `duel_head.peak_duel.res_gate` (`norm=0.40275`, `abs_mean=0.03168`, `abs_max=0.06099`).

### 3. Diversity & Ensemble Blend Analysis (`v21_pf2 + v24_pf3` vs `v21_pf2 + v7_c1v3`)
| Blend (`specuni_rag` equal-weight) | `H1-k128 RAG` | `NP500-k128 RAG` | `H1-ZeroCE` / `NP500-ZeroCE` | `W1 strict / disj / EnvNP / C1_175 / truth_IN_ca` |
|---|---:|---:|---|---|
| Solo `v21_pf2` (control) | `.31914` | `.65762` | `.31894` / `.65961` | `.50393 / .42836 / .70715 / .63571 / .85009` |
| **`v21_pf2 + v7_c1v3`** (raw) | **`.35749`** (`+0.03835*` SIG) | **`.66650`** (`+0.00889`) | — | **`.51676 / .44393 / .73205 / .66062 / .86091`** |
| **`v21_pf2 + v24_pf3`** (raw) | `.31692` (**`-0.04057*` SIG** vs `v21+v7`) | `.65741` (`-0.00910` vs `v21+v7`) | `.31692` (`-0.0020`) / `.65996` (`+0.0004`) | `.49868 / .42037 / .71064 / .62936 / .85312` |
| **`v21_pf2 + v24_pf3`** (global_sd) | `.31649` (`-0.04042*` SIG vs `v21+v7`) | `.65629` (`-0.01019` vs `v21+v7`) | `.31649` / `.65857` | — |
| `v21_pf2 + v24_pf3 + v7_c1v3` (raw) | `.33440` (`-0.02309*` SIG vs `v21+v7`) | `.65848` (`-0.00802` vs `v21+v7`) | — | — |
| `v21_pf2 + v24_pf3 + data10x_v1_pf2` | `.32576` (`+0.00661` vs `v21`) | `.67038` (`+0.01276` vs `v21`) | — | — |

### 4. Measured Compute & Memory vs Prediction (`mlq 31464`)
- **Step 0 (`C1PeakFormer v3` cache build, done in cancelled warmup `mlq 31444` and reused in `31464`):** **`26.2s`** GPU (`s3_fit 22.84s`, `w1` remapped from `c1_peakformer_v3_20261202`, `np500 2.97s`, `h1 0.43s`).
- **Step 1 (Stage-2a, `10k` steps, `B=8 K=20 S=4`, `torch.compile`):** Predicted `~24.4 min`; **measured `1,392.5s` (`23.21 min`)**.
- **Step 2 (Stage-2b `PF3`, 6 epochs, `B_cache=24`, eager, `--c1-gate-scale 8.0 --c1-lr-scale 1.5`):** Predicted `~5.6 min`; **measured `336.8s` (`5.61 min`)**.
- **Step 3 (Full 5-Panel Eval + TTA + Export + Bootstrap, `--no-compile` eager):** Predicted `~8.4 min`; **measured `506.0s` (`8.43 min`)**, `14.374 GiB` FP16 H1 peak VRAM, **`120.7 ms/q` 5090 = `2.41 min` proj 2xT4 400q**.
- **Step 5 (Unsealed Zero-CE Diagnostic, `v24_pf3` & `v21_pf2`):** Predicted `~2.8 min`; **measured `165.6s` (`2.76 min`)**.
- **Total (`mlq 31464`, exit 0):** **`2,407.3s` (`40.12 min`, `0.67 GPU-h`)** vs predicted `42.5 min`; peak RSS **`8.1 GiB`** / anon **`7.5 GiB`** (within `16G` cap), peak VRAM **`29.1 GiB`**.

### 5. Causal Diagnosis & Decision (**NO-GO for `v10-RC2` / `v11`**)
1. **Predictions 1 & 3 CONFIRMED:** `217/217` Head-1 weights bit-exact to `v7_arch/ema_stage2a.pt`; `0 NaNs` and near-exact Zero-CE invariance (`H1` `+0.00112`, `NP500` `-0.00058`); `SwapGuard PASS` (`.62711/.09435/rho=.10794`).
2. **Predictions 2 & 4 FALSIFIED — Mechanistic Root Cause (Residual Starvation on an S3-Memorized Frozen Head-1):**
   - `v24`'s frozen `v7_arch` Head-1 (`ll_fwd`) actually matched or beat `v7_c1v3` (`H1 .18626 vs .18237`, `NP500 .61681 vs .61685`). The **entire** `-0.045` H1 / `-0.026` NP500 / `-0.027` W1 collapse occurred in **freshly trained Head-2 (`r_cross`) and Head-3 (`s_duel`)**: `H1 r_cross` plunged `.31170 -> .23409` (`-0.0776`) and `H1 s_duel` plunged `.30773 -> .24559` (`-0.0621`, `-0.0873` below `v21_pf2`).
   - **Why `freeze_head1` worked for `v21` (`data10x_v1`) but failed catastrophically for `v24` (`v7_arch`):**
     - `data10x_v1` was trained `80%` on 235k-owner `V4Expanded` and only `20% * 16k = 3,200` steps on S3 (so its frozen Head-1 had NOT memorized S3's 20,658 fit bags, leaving rich residual errors for `v21`'s fresh `r_cross` and `PeakDuel` to learn from).
     - `v7_arch` was trained `100%` on S3 for **`20,000` steps** — its `forward_v5` **memorized S3's 20k fit bags** (Stage-2a `list` loss immediately collapsed to `~0.12` on S3 fit bags). Freezing an S3-memorized Head-1 and training fresh Head-2/3 on those exact same 20k S3 bags starved `r_cross` and `PeakDuel` of residual gradient, producing severely underfitted OOD heads.
     - By contrast, `v7_c1v3` trained Head-1 + Head-2/3 **jointly from scratch** for 20k steps so Head-2/3 co-adapted with Head-1 before Head-1 memorized S3.
3. **Verdict & Next Direction:** **NO-GO for `v10-RC2` / `v11`.** Keep `v7_c1v3` (NOT `v24_pf3`) as `v21_pf2`'s independent ensemble partner (`v21_pf2 + v7_c1v3`: `H1 .35749`, `NP500 .66650`, `W1 strict .51676`). To create a genuine Zero-CE + PeakDuel + PF3 independent partner for `v21_pf2`, either:
   - Train a **fresh joint-from-scratch** Zero-CE + PeakDuel + MassCal trunk (no frozen S3-memorized Head-1, e.g. `v7-arch` joint 20k S3 or an independent 235k-owner `data10x` seed/architecture like `d384`), OR
   - Retrain `v7_arch/ema_stage2a.pt`'s **Stage-2b ONLY** on `data/tmp/specuni_stage2b_pf3_cache` (`--c1-gate-scale 8.0 --c1-lr-scale 1.5`) to give `v7_arch` calibrated `C1PeakFormer v3` Stage-2b without destroying its strong joint-trained Head-2/3!

### 6. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v24_v7arch_zeroce_pf3/ema_stage2b.pt` (and `runs/specuni/v24_v7arch_zeroce/ema_stage2a.pt`).
- **Reusable V4-Clean `C1PeakFormer v3` Stage-2b Cache:** `data/tmp/specuni_stage2b_pf3_cache/{s3_fit_c1_scores,w1_c1_scores,np500_c1_scores,h1_c1_scores}.parquet`.
- **Retained Reports:** `data/tmp/specuni_v24_v7arch_zeroce_20261202/{c1_cache_stats.json,eval_full/eval_report.json,bootstrap_comparison.json,zeroce_diagnostic.json,diversity_and_pf3_analysis.json}` (heavy parquets/exports cleaned).
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO `pc_sids`, ZERO `domain_id`, NEVER touched sealed `H2`.
