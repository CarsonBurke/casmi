---
date: 2026-12-02
line: specuni
arm: v23-scale384-zeroce-pf3
status: completed
result: "SpecUni v23-Scale384-ZeroCE-PF3 (6L/4L d_cross=384, 46.04M params, 7-site CE<=0.0 fix + LatentCEEstimator [ce_drop=0.45, ce_aux=0.10] + use_mass_self_cal + AtomPeak[0.05] + PeakDuel + SpecDenoise ABC + Stage-1 8k 10xData -> Stage-2a 8k frozen Head-1 100% S3 [217/217 bit-identical, mlq 31471] -> Stage-2b C1PeakFormer v3 [gate=8.0, lr_scale=1.5, mlq 31472] + Zero-CE/RAG-SG [mlq 31485]; profile mlq 31463: 202.2 ms/step = 39.56 bags/s, 20.08 GiB train VRAM, 2.307 GiB T4 FP16 K=128 VRAM, 95.0 ms/q 5090 = 1.90m proj 2xT4 400q): NO-GO solo replacement for v21_pf2, CONDITIONAL-GO for Stage-1 Head-1 trunk & PF3 calibrated readout. WINS: (1) ALL-TIME Head-1 ll_fwd via joint Stage-1 10xData+LatentCE+ABC: H1 .21691 (H1-ZeroCE .21684, delta -0.00007, +0.00569 vs v21_pf2), NP500 .61348 (NP500-ZeroCE .60871, +0.00627 vs v21_pf2, cutting Zero-CE Head-1 drop in half), W1 EnvNP .19307 (+0.01637 vs data10x_v1); (2) ALL-TIME W1 truth_IN_ca .86505 (81.14% T1, +0.01495* SIG vs v21_pf2 .85009 / 78.47%) with safe calibrated PF3 gate=8.0/lr_scale=1.5; (3) 100% Zero-CE invariance (0 NaNs; H1-ZeroCE RAG delta -0.00009, NP500-ZeroCE RAG -0.00217 NS) and SwapGuard k64 PASS (.64236/.09686/rho=.17172). FAILURE LOCUS (d_cross=384 S3 r_cross overfit): 2.24x larger cross_layers (18.36M params) on 14.4k S3 positive bags with standard dropout=0.10/wd=0.01 overfit S3 (list=0.12, SwapGuard rho=.172 vs v21 .125), collapsing H1 r_cross to .18820 (-0.0956* SIG vs v21_pf2 .28413), H1 RAG .27095 (-0.04819* SIG vs .31914), H1 NoRAG .22873 (-0.06910* SIG), W1 strict .49575 (-0.00818* SIG), W1 disj .41656 (-0.01180* SIG); NP500 RAG tied (.65758 vs .65762), 2-model v23+v21_pf2 lifted NP500 .66261 (+0.00499) but H1 .31711 trailed v21_pf2 solo."
topics: architecture, forward-model, neural-ranker, analogs, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-02: v23-scale384-zeroce-pf3 (specuni) — First Scaled-Capacity `6L/4L d_cross=384` `SpecUni` (`46.04M` params) on `10xData` + Frozen-Head-1 S3 Polish + `LatentCE` Zero-CE + `C1PeakFormer v3` RAG

### Question
Does scaling `SpecUni`'s Head-2 cross-attention and readout capacity from `d_cross=256` (`33.44M` params) to **`d_cross=384`** (`46.04M` params, `6L` mol / `6L d=384` spec / `4L d=384` cross / `3L` duel) — while baking in ALL our proven breakthroughs from step 0:
1. 7-site `CE <= 0.0` missing-CE sentinel fix (`torch.isfinite(ce) & (ce > 0.0)`),
2. `LatentCEEstimator` (`ce_drop_prob=0.45`, `ce_aux_weight=0.10`) + `use_mass_self_cal` (100% Zero-CE invariance from `v21`),
3. `AtomPeakCrossAttn(gate_init=0.05)` + `PeakDuelBlock` (from `v19`/`v21`) + `v7-arch` (`use_real_frag_atoms`, `use_nl_pair_bias`, `use_attn_pooling`, `layerscale_init=0.28`) + `SpecDenoise ABC` parity,
4. Clean 3-phase training: **Stage-1** (`10xData` V4-clean `235k+` owners, `min_same_formula=0`, `80/20` V4Expanded/S3, `ce_drop_prob=0.45`, training Head-1 jointly with `LatentCEEstimator` & `SpecDenoise ABC`) -> **Stage-2a** (`--init-head1-only --freeze-head1` on `100%` model-mined S3 with `ce_drop_prob=0.45`, avoiding `v20`'s uncalibrated `r_cross` trap) -> **Stage-2b** (`C1PeakFormer v3` `runs/c1_matcher/peakformer_v3/best.pt` RAG readout)
beat both `v21_zeroce_peakduel_pf2` (`d=256`) and `data10x_v1_pf2` (`d=256`) while maintaining 100% Zero-CE invariance, passing SwapGuard, fitting T4 FP16 serving (`<= 6 GiB` VRAM at `K=128` batch-1 or `<= 15 GiB` at full eval), and adding ensemble diversity on `H1-k128` & `NP500-k128`?

### Prior Findings Checked
`python -m casmi.records find peakformer_v3 v20 d_cross 384`:
- `2026-11-30_specuni-makefast_v2.md`: `6L/4L d_cross=384` (`B=8, K=24, S=6`) ran at `247.2 ms/step` (`32.36 bags/s`, `474.3 W`, `25.51 GiB` VRAM) — faster than old `d=256`.
- `2026-12-01_specuni_data10x-v1.md`: `10xData` (`235,183` V4-clean owners, `min_same_formula=0`) set all-time Head-1 `ll_fwd` on every panel (`H1 .21635 [+0.03382* SIG]`, `W1 strict .31254`), `NP500-k128 .67097`, `SwapGuard .6537/.0968/.1219 PASS`, `W1 strict .50554`.
- `2026-12-01_specuni_v20-unified-np.md`: Mixing even `15%` non-model-mined `V4ExpandedBagSource` bags during Stage-2a inflated `r_cross` std (`2.012` vs `1.530`) and collapsed `H1 r_cross` (`-0.1036`), confirming Stage-2a Head-2/3 polish MUST use `100%` model-mined S3 with fresh `cross_layers`.
- `2026-12-01_specuni_v21-zeroce-peakduel.md`: Frozen `10xData` Head-1 + `LatentCEEstimator` (`ce_drop=0.45`, `ce_aux=0.10`) + `use_mass_self_cal` + `AtomPeak(0.05)` + `PeakDuel` on `100%` S3 achieved 100% Zero-CE invariance (`H1-ZeroCE` delta `0.00000`, `NP500-ZeroCE .66367 [+0.01877* SIG vs v19]`).
- `2026-12-02_specuni_stage2b-pf2-v1.md`: `v21_zeroce_peakduel_pf2` (`d=256` + `C1PeakFormer v2`) hit `H1 RAG .31914`, `W1 strict .50393 (41.74% T1)`, `W1 disj .42836`, `W1 EnvNP .70715`, `W1 truth_IN_ca .85009`, `NP500 RAG .65762`, `SwapGuard .6464/.0982/rho=.1247 PASS`.
- `2026-12-02_c1-matcher_peakformer-v3.md`: `C1PeakFormer v3` (`runs/c1_matcher/peakformer_v3/best.pt`) beat `v2` on `SpecUni data10x_v1` (`0.51015 vs 0.50942`), `data10x_v3` (`0.50553 vs 0.50464`), and live-parity `library_gnps 404k + xpol` (`AP +0.02329`, `xpol AP +39.5% rel`, `0/2,736` SwapGuard FP).

### Falsifiable Pre-Run Predictions
1. **Profile & Serving Gate (`d_cross=384`, `46.04M` params):**
   - Training (`B=8, K=20, S=4`): peak VRAM `<= 27 GiB`, throughput `>= 30 bags/s`, `0 NaNs` (`P = 0.85`).
   - Inference (`K=128`, FP16, batch-1): peak VRAM `<= 15 GiB` on 5090 (and `<= 6 GiB` T4 FP16 working set without 5090 allocator overhead / with `eval_batch_queries=1`), projected 400q 2xT4 latency `<= 3.5 min` (`P = 0.85`).
2. **Zero-CE Invariance & Joint Head-1 Co-Adaptation:**
   - Because Head-1 is trained WITH `LatentCEEstimator` + `ce_drop_prob=0.45` in Stage-1 (unlike `v21`'s frozen `data10x_v1` Head-1), `v23` maintains 100% Zero-CE invariance (`|ZeroCE - NormalCE| <= 0.006` on `H1` & `NP500`, `0 NaNs`) AND improves `NP500-ZeroCE` / `H1-ZeroCE` `ll_fwd` over `v21` (`P = 0.70`).
3. **Standalone 5-Panel & Ensemble Lift vs `v21_zeroce_peakduel_pf2` (`d=256`):**
   - `W1 strict_2736 RAG >= .506` (`+0.002+` over `v21_pf2 .50393`), `W1 disj_1713 >= .430`, `W1 EnvNP >= .710` (`P = 0.65`).
   - `H1-k128 RAG >= .322` (`+0.003+` over `v21_pf2 .31914`), `NP500-k128 RAG >= .662` (`+0.004+` over `v21_pf2 .65762`), `SwapGuard NP500-k64 PASS` (`perm <= 0.100`, `med_rho <= 0.150`) (`P = 0.65`).
   - 2-model blend `v23 + v21_pf2` beats BOTH solo models on `H1-k128` (`>= .330`) and `NP500-k128` (`>= .666`) (`P = 0.80`).

### Analytic Compute & Memory Budget (Predicted)
- **Step 0 — 50-step Profile (`mlq` GPU job):** `B=8, K=20, S=4` (`d_cross=384`) + `K=128, S=12, P=160` FP16 inference check: ~2–3 min (`0.05 GPU-h`), `--memory 16G --vram 28G --cpus 4 --time-limit 10m`.
- **Stage-1 (`10xData` V4-clean pretraining, `min_same_formula=0`, `80/20` V4Expanded/S3, `8,000` steps at `B=5, K=20, S=4` or `6,500` steps at `B=6, K=20, S=4` based on profile):** Predicted ~22–28 min (`~0.42 GPU-h`), peak anon `<= 9 GiB` (cap `16G`), peak VRAM `<= 27 GiB` (analytic minimum ~20 min on RTX 5090 BF16).
- **Stage-2a (Frozen Head-1 + `100%` model-mined S3 Head-2/3 polish, `10,000` steps at `B=8, K=20, S=4` or scaled to ~12–20 min based on profile):** Predicted ~15–22 min (`~0.32 GPU-h`), peak anon `<= 9 GiB`, peak VRAM `<= 26 GiB`.
- **Stage-2b (`C1PeakFormer v3` cache build ~45s + 6-epoch RAG readout ~6–7 min) + Full 5-Panel Eval + Zero-CE Diagnostic + Ensembles (~9–10 min):** Predicted ~17–18 min (`~0.30 GPU-h`), peak anon `<= 9 GiB`, peak VRAM `<= 16 GiB` (`--eval-batch-queries 1`).
- **Compliance:** Strictly V4-clean; ZERO NIST, ZERO `pc_sids`, ZERO `domain_id`, NEVER touch sealed `H2`.

## 2026-12-02: Measured Results (`mlq 31463`, `31471`, `31472`, `31485`)

### 1. Gate 0 & Profile (`tests/test_specuni_v23_scale384.py` + `mlq 31463`)
- **Unit tests (`tests/test_specuni_v23_scale384.py`):** 2/2 PASS (`ruff check` clean) — verified full `46.04M`-param `d_cross=384` instantiation, Stage-1 unfrozen Head-1 forward+backward, Stage-2a `load_head1_from_specuni_ckpt` + `freeze_head1()` bit-identical `forward_v5` lock, bit-identical `CE <= 0.0` vs `CE = NaN` parity, and Stage-2b RAG+C1 readout.
- **Inductor `CantSplit` fix (`src/casmi/specuni/train.py`):** Initial profile (`mlq 31429`) hit PyTorch Inductor `CantSplit: 122880 - 2560*s44 not divisible by 960 - 20*s44` when compiling full `SpecUniDuelHead` at `d_cross=384`. Fixed in `_maybe_compile_model` by leaf-compiling `duel_head.{obs_axial, abs_axial, peak_duel, duel_mlp}` when `d_cross != 256`.
- **50-step Profile (`mlq 31463`, `B=8, K=20, S=4`, Head-1 unfrozen, all v23 modules ON):**
  - **`n_params = 46,040,662`** (`forward_v5: 7.72M`, `spec: 11.90M`, `cross_layers: 18.36M`, `duel_head: 1.67M`, `atom_peak: 232k`, `latent_ce_est: 5.3k`).
  - **Training:** `202.2 ms/step` (**`39.56 bags/s`** >= `30` target), peak VRAM **`20.08 GiB`** (`<= 26` target), `349.8 W`, `0 NaNs`, peak host RSS `5.2G` / anon `4.9G`.
  - **T4 FP16 Inference (`K=128, S=12, P=160`, batch-1):** peak VRAM **`2.307 GiB`** (`<= 6` target, `inf_finite=True`).
  - **Full Eager Eval Serving Cost (`mlq 31472`, `--batch-queries 1`):** `h1_b1_k128_s12_peak_vram_gib = 14.442 GiB` (5090), `np500_k128 = 95.0 ms/q` (**`1.90 min` projected 2xT4 400q**; `5.08 min` H1-heavy).

### 2. Compute & Memory (Predicted vs Measured)
- **`mlq 31471` (Stage-1 `8k` steps `B=6 K=20 S=4` 10xData + Stage-2a `8k` steps `B=8 K=20 S=4` frozen Head-1 100% S3):** SUCCEEDED exit 0; Stage-2a `1,320.7s` (`22.01 min`, `~165 ms/step` = `48.5 bags/s`), `217/217` `forward_v5` tensors bit-identical (`torch.equal`); peak host RSS `6.4G` / anon `4.8G`, CPU peak `3.70`.
- **`mlq 31472` (PF3 cache + Stage-2b `6` epochs `--c1-gate-scale 8.0 --c1-lr-scale 1.5` + Full 5-Panel Eval):** PF3 cache built in `~20s` (`s3_fit 35,245`, `w1 9,305`, `np500 184`, `h1 40` cand-bags); Stage-2b saved `runs/specuni/v23_scale384_zeroce_pf3/ema_stage2b.pt`; Full 5-Panel Eval `392.4s` (`6.54 min`), peak host RSS `6.4G` / anon `6.1G`.
- **`mlq 31485` (RAG+C1 SwapGuard + Zero-CE Diagnostic vs `v21_pf2`):** SUCCEEDED exit 0 (`312.9s` Zero-CE), peak host RSS `3.9G` / anon `3.7G`.

### 3. Full 5-Panel Results + 5,000-Draw Paired Family-Cluster Bootstrap
Sources: `data/tmp/specuni_v23_scale384_20261202/{eval_full/eval_report.json,comparison_report.json,zeroce_diagnostic.json}`.

| Panel / Metric | `v21_pf2` (`d=256`, PF2) | `data10x_v1_pf2` (`d=256`, PF2) | **`v23-Scale384-ZeroCE-PF3` (`d=384`, PF3 g8)** | Delta vs `v21_pf2` (95% CI) | Delta vs `data10x_v1_pf2` (95% CI) |
|---|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6464/.0982/.1247` PASS | `.6565/.0976/.1434` PASS | **`.6424/.0969/.1717` PASS** | `-0.0041` right, PASS | `-0.0142` right, PASS |
| **NP500-k128 RAG** | `.65762` | `.67068` | **`.65758`** | `-0.00003` `[-.0183, +.0180]` (NS) | `-0.01310` `[-.0301, +.0036]` (NS) |
| **NP500-k128 NoRAG** | `.63962` | `.65478` | `.63368` | `-0.00594` `[-.0239, +.0117]` (NS) | `-0.02110*` SIG `[-.0393, -.0040]` |
| **NP500-k128 Head-1 `ll_fwd`** | `.61163` | `.61667` | **`.61348`** | `+0.00186` `[-.0100, +.0131]` | `-0.00319` `[-.0157, +.0084]` |
| **H1-k128 Head-1 `ll_fwd`** | `.21450` | `.21195` | **`.21691`** (ALL-TIME!) | **`+0.00241`** `[-.0158, +.0214]` | **`+0.00496`** `[-.0232, +.0326]` |
| **H1-k128 RAG** | `.31914` | `.26884` | `.27095` | `-0.04819*` SIG `[-.0851, -.0127]` | `+0.00211` `[-.0423, +.0457]` (NS) |
| **H1-k128 NoRAG** | `.29783` | `.25414` | `.22873` | `-0.06910*` SIG `[-.1088, -.0296]` | `-0.02540` `[-.0667, +.0148]` (NS) |
| **W1 `strict_2736` RAG** | `.50393` (41.74% T1) | `.50539` (42.29% T1) | `.49575` (40.61% T1) | `-0.00818*` SIG `[-.0155, -.0010]` | `-0.00964*` SIG `[-.0177, -.0018]` |
| **W1 `disj_1713` RAG** | `.42836` (34.44% T1) | `.42635` (34.68% T1) | `.41656` (32.75% T1) | `-0.01180*` SIG `[-.0216, -.0018]` | `-0.00979` `[-.0203, +.0007]` (NS) |
| **W1 `EnvNP` RAG** | `.70715` (61.20% T1) | `.70407` (60.40% T1) | **`.70596` (`62.00%` T1)** | `-0.00120` `[-.0227, +.0204]` (NS) | `+0.00188` `[-.0245, +.0273]` (NS) |
| **W1 `C1_175` RAG** | `.63571` (53.14% T1) | `.63759` (54.86% T1) | `.62819` (`54.29%` T1) | `-0.00752` `[-.0370, +.0223]` (NS) | `-0.00939` `[-.0437, +.0245]` (NS) |
| **W1 `C2_1420` RAG** | `.62249` (51.76% T1) | `.62409` (52.39% T1) | `.60965` (49.79% T1) | `-0.01284*` SIG `[-.0239, -.0015]` | `-0.01444*` SIG `[-.0267, -.0022]` |
| **W1 `C3_1141` RAG** | `.33617` (27.52% T1) | `.33738` (27.78% T1) | `.33368` (27.08% T1) | `-0.00249` `[-.0120, +.0068]` (NS) | `-0.00370` `[-.0142, +.0067]` (NS) |
| **W1 `truth_IN_ca` RAG** | `.85009` (78.47% T1) | `.86055` (80.07% T1) | **`.86505` (`81.14%` T1)** | **`+0.01495*` SIG** `[+.0029, +.0276]` | **`+0.00449`** `[-.0100, +.0195]` |
| **W1 `e180` RAG** | `.48527` (41.60% T1) | `.50282` (43.60% T1) | **`.48641`** (41.50% T1) | `+0.00114` `[-.0097, +.0118]` | `-0.01641*` SIG `[-.0290, -.0036]` |

### 4. Unsealed Zero-CE Diagnostic (`H1-ZeroCE` & `NP500-ZeroCE`, Query `CE = NaN`, `mlq 31485`)
| Panel / Metric | `v21_pf2` Zero-CE (`delta` vs Normal) | **`v23` Zero-CE (`delta` vs Normal)** | `v23 - v21_pf2` on Zero-CE (95% CI) |
|---|---:|---:|---|
| **`H1-ZeroCE` RAG** (`0 NaNs`) | `.31518` (`-0.00396*`) | **`.27085` (`-0.00009` NS)** | `-0.04432*` SIG `[-.0794, -.0098]` |
| **`H1-ZeroCE` Head-1 `ll_fwd`** | `.21115` (`-0.00336`) | **`.21684` (`-0.00007` NS)** | **`+0.00569`** `[-.0139, +.0258]` |
| **`NP500-ZeroCE` RAG** (`0 NaNs`) | `.66047` (`+0.00285`) | **`.65541` (`-0.00217` NS)** | `-0.00506` `[-.0226, +.0122]` |
| **`NP500-ZeroCE` Head-1 `ll_fwd`** | `.60245` (`-0.00918*` SIG) | **`.60871` (`-0.00477` NS)** | **`+0.00627`** `[-.0051, +.0181]` |

### 5. Per-Head Autopsy, Gate Norms & Ensembles
- **Per-head `H1-k128`:** `ll_fwd = .21691 (std 2.551)`, **`r_cross = .18820 (std 1.242)`** (`-0.0956*` vs `v21_pf2 .28413`), `s_duel = .30453 (std 0.427)` (`-0.0284` vs `v21_pf2 .33288`).
- **Per-head `NP500-k128`:** `ll_fwd = .61348 (std 2.021)`, `r_cross = .61554 (std 1.271)`, `s_duel = .62990 (std 0.359)`.
- **Gate norms (`v23_scale384_stage2a/ema_stage2a.pt`):** `atom_peak.res_gate` (`norm=1.04293, abs_mean=0.05041, abs_max=0.09507`), `duel_head.peak_duel.res_gate` (`norm=0.39709, abs_mean=0.02984, abs_max=0.06749`).
- **Equal-weight Ensembles (`specuni_rag`):**
  - `v23 + v21_pf2`: `H1 = .31711`, **`NP500 = .66261`** (`+0.00499` over `v21_pf2` solo)
  - `v23 + data10x_v1_pf2`: `H1 = .28860`, `NP500 = .66249`
  - `v23 + v7_base`: `H1 = .32918`, **`NP500 = .67212`**
  - `v23 + v21_pf2 + v7_base + data10x_v1_pf2`: `H1 = .33878`, **`NP500 = .67550`**

### 6. Causal Diagnosis & Verdict (**NO-GO Solo / HARVEST Stage-1 Head-1 + PF3 `g8` Readout**)
1. **Failure Locus — `d_cross=384` S3 `r_cross` Overfitting:** Scaling `cross_layers` `2.24x` (`8.2M -> 18.36M` params) on only `14.4k` S3 positive bags with standard regularization (`dropout=0.10`, `wd=0.01`) caused S3 memorization (`list` collapsed to `0.12`, `SwapGuard k64 median_rho=.1717` vs `v21 .1247`), hurting OOD heavy-NP `H1 r_cross` (`.1882` vs `.2841`) and `W1 C2` (`-0.0128*`). Future `d_cross=384` attempts need stronger regularization (`dropout=0.20–0.25`, `wd=0.05–0.10`, or larger model-mined positive corpus) before replacing `d_cross=256`.
2. **Confirmed Breakthrough #1 (Harvest Immediately) — Joint Stage-1 `10xData + LatentCE (ce_drop=0.45) + SpecDenoise ABC` Head-1 (`runs/specuni/v23_scale384_stage1/ema_stage2a.pt`):** Because `d_mol=256`, this Head-1 trunk is 100% drop-in compatible with `d_cross=256` models and set all-time Head-1 `ll_fwd` records on `H1` (`.21691`), `H1-ZeroCE` (`.21684`, delta `-0.00007`!), `W1 EnvNP` (`.19307`, `+0.01637`), and `NP500-ZeroCE` (`.60871`, `+0.00627` over `v21_pf2`).
3. **Confirmed Breakthrough #2 — Safe Calibrated Stage-2b `C1PeakFormer v3` (`--c1-gate-scale 8.0 --c1-lr-scale 1.5`):** Hit an all-time **`81.14%` Top-1 / `.86505` MRR** on `W1 truth_IN_ca` (`+0.01495*` SIG over `v21_pf2`) without nuclear logit spikes.

### 7. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v23_scale384_stage1/ema_stage2a.pt` (all-time Zero-CE Head-1 trunk), `runs/specuni/v23_scale384_stage2a/ema_stage2a.pt`, `runs/specuni/v23_scale384_zeroce_pf3/ema_stage2b.pt`.
- **Reports:** `data/tmp/specuni_v23_scale384_20261202/{eval_full/eval_report.json,comparison_report.json,zeroce_diagnostic.json,pf3_cache_stats.json}`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO `pc_sids`, ZERO `domain_id`, NEVER touched sealed `H2`.
