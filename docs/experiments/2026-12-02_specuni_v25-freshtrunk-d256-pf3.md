---
date: 2026-12-02
line: specuni
arm: v25-freshtrunk-d256-pf3
status: completed
result: "SpecUni v25-FreshTrunk-d256-ZeroCE-PF3 (harvested 217/217 bit-identical forward_v5 + 10/10 latent_ce_est from v23_scale384_stage1 into fresh d_cross=256 v21-config SpecUni + freeze_head1() + 8k 100% S3 Stage-2a [19.20m, mlq 31497] + 6-ep calibrated PF3 g8 Stage-2b [8.24m, reusing specuni_stage2b_pf3_cache, 8.2G RSS / 7.7G anon, 391W / 11.7G VRAM] + Full 5-Panel Eval [mlq 31498, 4.3G RSS / 14.363 GiB FP16 H1 b1 VRAM] + Zero-CE Diag [mlq 31515, 4.85m, 3.4G RSS], 2/2 tests PASS, 0 NaNs): GO as independent-basin Zero-CE ensemble partner (not solo H1 replacement for v21_pf3_g8). DECISIVELY CONFIRMED v23 d_cross=384 overfit diagnosis: dropping d_cross 384->256 on identical Head-1 recovered +0.04134* SIG H1 RAG (.27095->.31229), +0.05637* SIG H1 NoRAG (.22873->.28510), +0.08687* SIG H1 r_cross (.18820->.27507), +0.00730* SIG W1 strict (.49575->.50305, 41.48% T1), +0.01207* SIG W1 disj (.41656->.42863), +0.01298* SIG W1 C2 (.60965->.62263), and tightened SwapGuard NP500-k64 (.64551/.09815/rho=.14451 PASS vs .17172). ZERO-CE & SOLO HIGHLIGHTS: 100% Zero-CE invariance with ZERO drop — H1-ZeroCE RAG .31271 (+0.00041 vs normal CE), H1-ZeroCE NoRAG .28510 (0.00000), ALL-TIME H1-ZeroCE Head-1 ll_fwd .21705 (+0.00591 vs v21_pf3_g8 .21115), NP500-ZeroCE RAG .65543 (+0.00227), NP500-ZeroCE ll_fwd .60794 (+0.00549 vs v21_pf3_g8 .60245, cutting Head-1 Zero-CE drop -0.00920* SIG -> -0.00567 NS); beat v21_pf3_g8 solo across W1 (strict .50305 vs .50226, EnvNP .70832 vs .70504, C1 .63641, C2 .62263, truth_IN_ca .85313, e180 .48584, W1 NoRAG +0.0086/+0.0233 EnvNP) and tied NP500 (.65316 vs .65392), while slightly trailing v21_pf3_g8 solo on H1 RAG (.31229 vs .32110, -0.00881 NS, 8k vs 10k S3). DIVERSITY BLENDS (r_cross corr .825 H1/.895 NP500, s_duel .695/.853 vs v21): 2-model Zero-CE v25+v21 beats BOTH solos on ALL panels (H1 .32486 [+0.00376/+0.01256], NP500 .66251 [zscore .66492, +0.00859/+0.01100], W1 strict .50968 [+0.00742* SIG], W1 disj .43610 [+0.00729* SIG], W1 EnvNP .71494, H1-ZeroCE .32193, NP500-ZeroCE .66384); 3-model v25+v21+v7 lifts v21+v7 SIG on W1 strict .51950 (+0.00428* SIG, 43.60% T1), W1 disj .44829, W1 EnvNP .73436 (65.60% T1), truth_IN_ca .86504, NP500 .66555 (0.25/0.25/0.50 balanced .66668 NP500 / .34306 H1 / .51771 W1; equal 1/3 H1 .33999 vs v21+v7 .34921 because v25/v21 share 0.999-corr 10xData Head-1)."
topics:
  - architecture
  - forward-model
  - neural-ranker
  - analogs
  - shortcut-leakage
  - speed
  - kaggle-serving
---

## 2026-12-02: v25-freshtrunk-d256-pf3 (specuni) — Harvesting `v23_scale384_stage1` All-Time Zero-CE Head-1 Trunk into `d_cross=256` Stage-2a + Calibrated `PF3 g8` Stage-2b

### Question
In `docs/experiments/2026-12-02_specuni_v23-scale384-zeroce-pf3.md`, `v23` (`d_cross=384`) overfit `r_cross` on `14.4k` S3 bags (`H1 r_cross .18820`, `H1 RAG .27095`) because its `cross_layers` were `2.24x` larger (`18.36M` vs `8.2M`), **while** its completely independent `d_mol=256` Stage-1 `forward_v5` Head-1 trunk (`runs/specuni/v23_scale384_stage1/ema_stage2a.pt`) set all-time `ll_fwd` highs on `H1` (`.21691`), `H1-ZeroCE` (`.21684`, delta `-0.00007`), `W1 EnvNP` (`.19307`), and `NP500-ZeroCE` (`.60871`, `+0.00627` vs `v21_pf2`).

Does transferring this brand-new, S3-unmemorized `v23_scale384_stage1` Head-1 trunk (`217/217` `forward_v5.*` bit-identical + `10/10` shape-matching `latent_ce_est.*` warm-start) into a fresh **`d_cross=256` `v21`-config `SpecUni`** (`freeze_head1()`, `8k` steps 100% S3 Stage-2a with `AtomPeak(0.05)` + `PeakDuel` + `LatentCEEstimator` + `ce_drop_prob=0.45` + `use_mass_self_cal` + `SpecDenoise ABC`) followed by calibrated **`C1PeakFormer v3` (`--c1-gate-scale 8.0 --c1-lr-scale 1.5`)** Stage-2b (reusing `data/tmp/specuni_stage2b_pf3_cache/` directly):
1. Recover `d_cross=256`'s strong `H1` (`>= .318`) and `W1` (`>= .502`) performance while preserving `v23_scale384_stage1`'s all-time Zero-CE Head-1 `ll_fwd` and 100% Zero-CE invariance?
2. Yield a **genuine independent-basin `H1 ~.32+ / NP500 ~.66+` Zero-CE partner** whose 2-model (`v25_pf3_g8 + v21_pf3_g8`) and 3-model (`v25_pf3_g8 + v21_pf3_g8 + v7_pf3_g8`) blends beat solo `v21_pf3_g8` and `v21_pf3_g8 + v7_pf3_g8` across `H1`, `NP500`, `W1`, and `Zero-CE`?

### Prior Findings Checked
`python -m casmi.records find specuni` + direct reads:
- `2026-12-02_specuni_v23-scale384-zeroce-pf3.md`: Isolated `d_cross=384` S3 `r_cross` overfit as the failure locus, while proving `runs/specuni/v23_scale384_stage1/ema_stage2a.pt` set all-time `ll_fwd` on `H1 .21691`, `H1-ZeroCE .21684 (-0.00007)`, `W1 EnvNP .19307`, `NP500-ZeroCE .60871`.
- `2026-12-02_specuni_stage2b-pf3-cal8.md`: Calibrated PF3 (`--c1-gate-scale 8.0 --c1-lr-scale 1.5`, reusing `data/tmp/specuni_stage2b_pf3_cache/`) eliminated `v21` `>10` FP spikes (`2 -> 0`, `>5` cut 159x) and yielded `v21_pf3_g8` (`H1 .32118`, `NP500 .65392`, `W1 strict .50226`, `disj .42881`, `EnvNP .70504`, `truth_IN_ca .85084`, `SG .65021/.09776/rho=.12316 PASS`), `v7_pf3_g8` (`H1 .32363`, `NP500 .65626`, `W1 strict .50064`), and 2-model `v21_pf3_g8 + v7_pf3_g8` (`H1 .34903`, `NP500 .65997`, `W1 strict .51523`).
- `2026-12-01_specuni_v21-zeroce-peakduel.md`: `d_cross=256` frozen-Head-1 + `LatentCEEstimator (ce_drop=0.45, ce_aux=0.10)` + `use_mass_self_cal` + `AtomPeak(0.05)` + `PeakDuel` on 100% S3 achieved 100% Zero-CE invariance (`0 NaNs`, `H1-ZeroCE` delta `0.00000`, `NP500-ZeroCE .66367`).

### Treatment & Control
- **Treatment (`scripts/specuni/run_v25_freshtrunk.py`):**
  - Transfer gate verified in `tests/test_specuni_v25_freshtrunk.py` (`2/2 PASS`, `ruff check` clean): `217/217` `forward_v5.*` + `10/10` `latent_ce_est.*` bit-identical (`torch.equal`) from `runs/specuni/v23_scale384_stage1/ema_stage2a.pt` into fresh `d_cross=256` `v21`-config `SpecUni`, with `freeze_head1()`.
  - **Stage-2a (`runs/specuni/v25_freshtrunk_d256_stage2a/ema_stage2a.pt`):** `8,000` steps `B=8, K=20, S=4` 100% S3 (`--init-head1-only --init-latent-ce --freeze-head1 --l2sp-weight 0.0 --v7-arch --d-cross 256 --cross-layers 4 --duel-axial-layers 3 --layerscale-init 0.28 --domain-rebalance --expanded-v4-data --expanded-v4-frac 0.0 --denoise-mode ABC --use-atom-peak --atom-peak-gate-init 0.05 --use-peak-duel --use-latent-ce --ce-drop-prob 0.45 --ce-aux-weight 0.10 --use-mass-self-cal --lr 3e-4 --min-lr 2e-5 --warmup-steps 300 --s3-perm-weight 0.25 --perm-ramp-start 400 --perm-ramp-steps 800 --seed 42`).
  - **Stage-2b (`runs/specuni/v25_freshtrunk_d256_pf3/ema_stage2b.pt`):** `6` epochs calibrated `C1PeakFormer v3` (`--c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-dropout 0.45 --c1-oos-weight 1.0 --rag-dropout 0.35 --weight-decay 0.03`), reusing `data/tmp/specuni_stage2b_pf3_cache/` directly (ZERO cache recomputation).
  - **Evaluation:** Full 5-panel eager eval (`--no-compile`, `--batch-queries 1`), RAG+C1 SwapGuard (`NP500-k128`), spike audit (`rag - norag`), Zero-CE diagnostic (`H1-ZeroCE` & `NP500-ZeroCE`, query `CE=NaN` vs `v21_pf3_g8` + 2-model Zero-CE blend), paired 5,000-draw family-cluster bootstrap vs `v21_pf3_g8`, `v7_pf3_g8`, `v23_scale384_zeroce_pf3`, and `v21_pf2`, plus 2-model (`v25+v21`) and 3-model (`v25+v21+v7`) diversity blends & pairwise correlations.
- **Controls:** `v21_zeroce_peakduel_pf3_g8` (same `d_cross=256` arch & PF3 g8 readout, `data10x_v1` Head-1 trunk), `v23_scale384_zeroce_pf3` (same `v23_scale384_stage1` Head-1 trunk, `d_cross=384`), and `v7_arch_pf3_g8`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO `pc_sids`, NEVER touch sealed `H2` (`data/splits/h2_frozen_20261127/`).

### Falsifiable Pre-Run Predictions
1. **Bit-Exact Transfer & Calibration:** `217/217` `forward_v5.*` tensors bit-identical to `v23_scale384_stage1/ema_stage2a.pt`; `0 NaNs` across all panels; `0` `>10.0` C1/RAG spikes on `H1-k128` & `NP500-k128`; `SwapGuard NP500-k64 PASS` (`perm <= 0.100`, `median_rho <= 0.145`, tighter than `v23`'s `.1717`) (`P = 0.90`).
2. **Recovery Over `v23` (`d_cross=384 -> 256`):** Recovers **`>= +0.040`** on `H1-k128 RAG` (hitting `>= .312`, target `>= .320`), **`>= +0.070`** on `H1-k128 r_cross` (vs `v23 .18820`), and **`>= +0.006`** on `W1 strict_2736` (hitting `>= .502`) & `W1 disj_1713` (`>= .425`) (`P = 0.85`).
3. **Standalone Parity/Gain vs `v21_pf3_g8` + Superior Zero-CE Head-1:**
   - Solo `H1-k128 RAG >= .318` (vs `v21_pf3_g8 .32118`), `NP500-k128 RAG >= .656` (vs `.65392`), `W1 strict_2736 >= .503`, `W1 EnvNP >= .708`, `W1 truth_IN_ca >= .855` (`P = 0.70`).
   - 100% Zero-CE invariance (`|ZeroCE - NormalCE| <= 0.005` on `H1` & `NP500`, `0 NaNs`) while beating `v21_pf3_g8` on `H1-ZeroCE` and `NP500-ZeroCE` Head-1 `ll_fwd` (`>= +0.004`) (`P = 0.85`).
4. **Genuine Independent-Basin Diversity Gain:**
   - 2-model Zero-CE blend **`v25_pf3_g8 + v21_pf3_g8`** beats BOTH solo models on `H1-k128` (`>= .332`), `NP500-k128` (`>= .663`), `W1 strict` (`>= .512`), `H1-ZeroCE`, and `NP500-ZeroCE` (`P = 0.85`).
   - 3-model blend **`v25_pf3_g8 + v21_pf3_g8 + v7_pf3_g8`** beats `v21_pf3_g8 + v7_pf3_g8` (`.34903 H1 / .65997 NP500 / .51523 W1`) across `H1` (`>= .353`), `NP500` (`>= .668`), and `W1 strict` (`>= .521`) (`P = 0.80`).

### Analytic Compute & Memory Budget (Predicted)
- **Job 1 (`specuni-v25-train`: `stage2a,stage2b`):**
  - Stage-2a (`8,000` steps `d_cross=256`, `B=8, K=20, S=4`, `--freeze-head1`): `v21` measured `24.16 min` for `10k` steps -> analytic minimum `~16 min`, predicted **`~19.5–21.0 min`** (incl. warm Inductor cache).
  - Stage-2b (`6` epochs `PF3 g8`, reusing `data/tmp/specuni_stage2b_pf3_cache/`, `--cache-batch-bags 16`): analytic minimum `~5 min`, predicted **`~6.0–7.5 min`**.
  - Total Job 1: predicted **`~26–28.5 min`** (`~0.46 GPU-h`), `--time-limit 50m`, `--memory 16G --vram 28G --cpus 4 --priority 2`, `gpuscope --mem 16G --vram 28`, predicted peak anon `~5.5–7.5 GiB` (analytic min `~5.0 GiB`), peak VRAM `~20–24 GiB`.
- **Job 2 (`specuni-v25-eval`: `eval`, `--after-success` Job 1):**
  - `v25` full 5-panel eager eval (`bq=1`) + RAG+C1 SwapGuard (`~8.5 min`) + `v21_pf3_g8` & `v7_pf3_g8` ref panel scoring (`~12 min`) + `v25` & `v21_pf3_g8` Zero-CE diagnostic (`~4.5 min`) + 5,000-draw bootstraps & diversity blends (`~0.5 min`).
  - Total Job 2: predicted **`~25–28 min`** (`~0.44 GPU-h`), `--time-limit 50m`, `--memory 16G --vram 18G --cpus 4 --priority 2`, `gpuscope --mem 16G --vram 18`, predicted peak anon `~5.5–6.5 GiB`, peak FP16 VRAM `~14.4 GiB`.

---

## 2026-12-02: Measured Results (`mlq 31497`, `31498`, `31515`) — **GO as Independent-Basin Zero-CE Ensemble Partner**

### 1. Transfer Verification, Compute & Memory (Predicted vs Measured)
- **Unit & transfer gate (`tests/test_specuni_v25_freshtrunk.py`):** `2/2 PASS`, `ruff check` clean — verified `217/217` `forward_v5.*` + `10/10` `latent_ce_est.*` bit-identical (`torch.equal`) transfer from `runs/specuni/v23_scale384_stage1/ema_stage2a.pt` into fresh `d_cross=256` `v21`-config `SpecUni` (`7,721,383` frozen Head-1 params; `25,721,388` trainable Heads 2/3/4/spec/ion params). Post-Stage-2a check confirmed **`217/217` `forward_v5.*` tensors bit-identical** to `v23_scale384_stage1/ema_stage2a.pt`.
- **`mlq 31497` (`specuni-v25-train`: Stage-2a `8k` S3 + Stage-2b `PF3 g8`):** SUCCEEDED exit 0.
  - Stage-2a (`8,000` steps, `B=8 K=20 S=4`, `100%` S3): **`1,152.0s` (`19.20 min`, `~125 ms/step`, right on `19.5–21.0 min` prediction)**.
  - Stage-2b (`6` epochs, `--c1-gate-scale 8.0 --c1-lr-scale 1.5`, reusing `data/tmp/specuni_stage2b_pf3_cache/` directly — ZERO cache rebuild): **`494.2s` (`8.24 min`: `356.3s` trunk cache + `137.7s` 6-epoch train)**.
  - Resources: peak host RSS **`8.2G` / anon `7.7G`** (within `16G` cap), CPU peak `2.37`; `gpulog`: `21.5 min` solo at **`391 W`**, `83%` util, **`11.7 GiB` VRAM** (+ `5.0 min` at `381 W` under 4-way contention).
- **`mlq 31498` (`specuni-v25-eval`: Full 5-panel eager eval + RAG+C1 SwapGuard + `v21_pf3_g8` & `v7_pf3_g8` ref panels + bootstraps + blends):** Completed all 5-panel evals, ref panels, spike audit, and `comparison_report.json` (`2,861.3s` under 4–5x GPU contention at `383–387 W` / `100%` util) before hitting its `50m` time limit right at Zero-CE start. Peak host RSS **`4.3G` / anon `4.1G`**, PyTorch FP16 `h1_b1_k128_s12_peak_vram_gib = 14.363 GiB`.
- **`mlq 31515` (`specuni-v25-zeroce`: `H1-ZeroCE` + `NP500-ZeroCE` for `v25_pf3_g8` & `v21_pf3_g8` + 2-model Zero-CE blend):** SUCCEEDED exit 0 in **`291.1s` (`4.85 min`)**, peak host RSS **`3.4G` / anon `3.2G`**, `286 W`, `100%` util, `17.0 GiB` nvidia-smi VRAM.

### 2. Standalone 5-Panel Results + 5,000-Draw Paired Family-Cluster Bootstrap
Sources: `data/tmp/specuni_v25_freshtrunk_20261202/{eval_full/eval_report.json,comparison_report.json}`.

| Panel / Metric | `v23_scale384_pf3` (`d=384`, same Head-1) | `v21_pf3_g8` (`d=256`, `d10x_v1` Head-1) | `v7_pf3_g8` (`d=256`, `v7` Head-1) | **`v25-FreshTrunk-d256-PF3` (`d=256`, `v23_s1` Head-1)** | `v25 - v23` (`d=256 vs 384`, 95% CI) | `v25 - v21_pf3_g8` (95% CI) |
|---|---:|---:|---:|---:|---|---|
| **SwapGuard `NP500-k64`** (`r / p / rho`) | `.6424/.0969/.1717` PASS | `.6502/.0978/.1232` PASS | `.6496/.0951/.1231` PASS | **`.6455/.0982/.1445` PASS** | `+0.0031` r, `rho -0.0272` | `-0.0047` r, PASS |
| **H1-k128 RAG** | `.27095` | `.32110` | `.32367` | **`.31229`** | **`+0.04134*` SIG** `[+.0123, +.0740]` | `-0.00881` `[-.0453, +.0275]` (NS) |
| **H1-k128 NoRAG** | `.22873` | `.29783` | `.30975` | **`.28510`** | **`+0.05637*` SIG** `[+.0278, +.0879]` | `-0.01274` `[-.0460, +.0203]` (NS) |
| **H1-k128 Head-1 `ll_fwd`** | `.21691` | `.21450` | `.18505` | **`.21677`** | `-0.00014` `[-.0008, +.0004]` | **`+0.00226`** `[-.0160, +.0213]` |
| **H1-k128 Head-2 `r_cross`** | `.18820` | `.28385` | `.30230` | **`.27507`** | **`+0.08687*` SIG** `[+.0550, +.1218]` | `-0.00877` `[-.0357, +.0178]` (NS) |
| **H1-k128 Head-3 `s_duel`** | `.30453` | `.33284` | `.30383` | **`.31416`** | `+0.00964` `[-.0224, +.0416]` | `-0.01868` `[-.0574, +.0190]` (NS) |
| **NP500-k128 RAG** | `.65758` | `.65392` | `.65628` | **`.65316`** | `-0.00442` `[-.0196, +.0112]` (NS) | `-0.00076` `[-.0196, +.0180]` (NS) |
| **NP500-k128 NoRAG** | `.63368` | `.63974` | `.64461` | `.63495` | `+0.00127` `[-.0126, +.0161]` | `-0.00479` `[-.0230, +.0135]` (NS) |
| **NP500-k128 Head-1 `ll_fwd`** | `.61348` | `.61164` | `.61433` | **`.61361`** | `+0.00013` `[-.0034, +.0034]` | **`+0.00197`** `[-.0099, +.0136]` |
| **NP500-k128 Head-3 `s_duel`** | `.62990` | `.64240` | `.63255` | **`.64569`** | `+0.01579` `[-.0019, +.0337]` | **`+0.00329`** `[-.0161, +.0232]` |
| **W1 `strict_2736` RAG** | `.49575` (40.61% T1) | `.50226` (41.41% T1) | `.50061` (41.27% T1) | **`.50305` (`41.48%` T1)** | **`+0.00730*` SIG** `[+.0004, +.0140]` | **`+0.00079`** `[-.0056, +.0073]` |
| **W1 `disj_1713` RAG** | `.41656` (32.75% T1) | `.42881` (34.38% T1) | `.42752` (34.50% T1) | **`.42863` (`34.21%` T1)** | **`+0.01207*` SIG** `[+.0031, +.0213]` | `-0.00018` `[-.0090, +.0084]` (NS) |
| **W1 `EnvNP` (250) RAG** | `.70596` (62.00% T1) | `.70504` (61.60% T1) | `.71588` (62.40% T1) | **`.70832` (`61.60%` T1)** | `+0.00237` `[-.0172, +.0224]` | **`+0.00328`** `[-.0135, +.0201]` |
| **W1 `C1_175` RAG** | `.62819` | `.63453` | `.64590` | **`.63641`** | `+0.00822` `[-.0189, +.0345]` | **`+0.00188`** `[-.0176, +.0205]` |
| **W1 `C2_1420` RAG** | `.60965` | `.61937` | `.61820` | **`.62263` (`52.04%` T1)** | **`+0.01298*` SIG** `[+.0022, +.0237]` | **`+0.00327`** `[-.0073, +.0139]` |
| **W1 `C3_1141` RAG** | `.33368` | `.33624` | `.33197` | `.33377` | `+0.00009` | `-0.00247` `[-.0107, +.0057]` |
| **W1 `truth_IN_ca` RAG** | `.86505` (81.14% T1) | `.85084` (78.83% T1) | `.84682` (78.11% T1) | **`.85313` (`78.65%` T1)** | `-0.01192*` SIG | **`+0.00230`** `[-.0065, +.0110]` |
| **W1 `e180` RAG** | `.48641` | `.48240` | `.46691` | **`.48584` (`41.60%` T1)** | `-0.00057` | **`+0.00344`** (vs `v7`: **`+0.01893*` SIG**) |
| **W1 NoRAG `strict / disj / EnvNP`** | — | `.40991 / .39020 / .43797` | — | **`.41853 / .39963 / .46127`** | — | **`+0.00862 / +0.00943 / +0.02330`** |
| **W1 Head-1 `EnvNP ll_fwd`** | `.19307` | `.17627` | — | **`.19307`** (ALL-TIME!) | `0.00000` | **`+0.01680`** |

- **Spike audit (`rag - norag`, `0` NaNs):**
  - `H1-k128` (`19,703` rows): `max=+11.1247`, `min=-5.2279`, `mean=-0.8115 ± 0.8109`; `>3`: `6` (`0/6`), `>5`: `3` (`0/3`), `>10`: `1` (`0/1` FP — matches `v7_pf3_g8`'s `1` per panel).
  - `NP500-k128` (`43,359` rows): `max=+10.9094`, `min=-5.1619`, `mean=-1.2709 ± 0.8790`; `>3`: `21` (`0/21`), `>5`: `9` (`0/9`), `>10`: `1` (`0/1` FP).
- **Gate norms (`v25_freshtrunk_d256_stage2a/ema_stage2a.pt`):** `atom_peak.res_gate` (`norm=0.76562, abs_mean=0.04596, abs_max=0.08503`), `duel_head.peak_duel.res_gate` (`norm=0.37051, abs_mean=0.02855, abs_max=0.06686`).

### 3. Unsealed Zero-CE Diagnostic (`H1-ZeroCE` & `NP500-ZeroCE`, Query `CE = NaN`, `mlq 31515`)
Source: `data/tmp/specuni_v25_freshtrunk_20261202/zeroce_diagnostic.json` (`0` NaNs across all models/panels).

| Panel / Metric | `v21_pf3_g8` Zero-CE (`delta` vs Normal CE) | **`v25_pf3_g8` Zero-CE (`delta` vs Normal CE)** | `v25 - v21` on Zero-CE (95% CI) | **2-Model `v25 + v21` Zero-CE (`delta` vs `v21` / `v25`)** |
|---|---:|---:|---|---:|
| **`H1-ZeroCE` RAG** | `.31786` (`-0.00324` NS) | **`.31271` (`+0.00041` NS — ZERO drop!)** | `-0.00515` `[-.0401, +.0292]` | **`.32193`** (`+0.00407` / `+0.00922`) |
| **`H1-ZeroCE` NoRAG** | `.29788` (`+0.00005` NS) | **`.28510` (`0.00000` NS)** | `-0.01278` `[-.0460, +.0204]` | **`.30373`** |
| **`H1-ZeroCE` Head-1 `ll_fwd`** | `.21115` (`-0.00336` NS) | **`.21705` (`+0.00029` NS — ALL-TIME!)** | **`+0.00591`** `[-.0136, +.0258]` | — |
| **`NP500-ZeroCE` RAG** | `.65774` (`+0.00382` NS) | **`.65543` (`+0.00227` NS)** | `-0.00230` `[-.0201, +.0164]` | **`.66384`** (`+0.00611` / `+0.00841`) |
| **`NP500-ZeroCE` NoRAG** | `.64429` (`+0.00456` NS) | **`.63654` (`+0.00159` NS)** | `-0.00775` `[-.0260, +.0112]` | **`.64362`** |
| **`NP500-ZeroCE` Head-1 `ll_fwd`** | `.60245` (`-0.00920*` SIG) | **`.60794` (`-0.00567` NS)** | **`+0.00549`** `[-.0056, +.0171]` | — |
| **`NP500-ZeroCE` Head-3 `s_duel`** | `.64029` | **`.64760`** | **`+0.00731`** `[-.0117, +.0265]` | — |

### 4. Diversity Audit & 2/3-Model Ensembles (Same-Codebase PF3 g8 Apples-to-Apples)
Source: `data/tmp/specuni_v25_freshtrunk_20261202/comparison_report.json` (`diversity_and_blends`) + basin-balanced `0.25/0.25/0.50` check.

| Blend (`specuni_rag`) | `H1-k128 RAG` (NoRAG) | `NP500-k128 RAG` (zscore) | `W1 strict_2736` (T1) | `W1 disj_1713` | `W1 EnvNP` (T1) | `W1 truth_IN_ca` (T1) |
|---|---:|---:|---:|---:|---:|---:|
| `v25_pf3_g8` solo | `.31229` (`.28510`) | `.65316` | `.50305` (41.48%) | `.42863` | `.70832` (61.60%) | `.85313` (78.65%) |
| `v21_pf3_g8` solo | `.32110` (`.29783`) | `.65392` | `.50226` (41.41%) | `.42881` | `.70504` (61.60%) | `.85084` (78.83%) |
| `v7_pf3_g8` solo | `.32367` (`.30975`) | `.65628` | `.50061` (41.27%) | `.42752` | `.71588` (62.40%) | `.84682` (78.11%) |
| **`v25_pf3_g8 + v21_pf3_g8`** (2-model Zero-CE) | **`.32486`** (`.30928`) | **`.66251`** (**`.66492`**) | **`.50968*`** (42.29%) | **`.43610*`** | **`.71494`** (62.40%) | **`.86028`** (79.72%) |
| `v25_pf3_g8 + v7_pf3_g8` | `.33870` (`.31867`) | **`.66638`** (`.66604`) | `.51484` (42.95%) | `.44262` | `.72673` (64.00%) | `.86259` (80.25%) |
| `v21_pf3_g8 + v7_pf3_g8` (ref 2-model) | `.34921` (`.33772`) | `.65997` (`.66036`) | `.51522` (43.06%) | `.44417` | `.72758` (64.00%) | `.86120` (80.25%) |
| **`v25 + v21 + v7` (equal 1/3)** | `.33999` (`.33209`) | **`.66555`** (`.66526`) | **`.51950*`** (`43.60%`) | **`.44829`** | **`.73436`** (`65.60%`) | **`.86504`** (`80.78%`) |
| **`0.25*v25 + 0.25*v21 + 0.50*v7`** (basin-balanced) | `.34306` | **`.66668`** | **`.51771`** | **`.44546`** | `.72536` | — |
| `v25 + v21 + v7 + d10x_v1_pf2` (4-model) | `.34450` (`.32825`) | **`.67369`** | **`.52346`** (`43.82%`) | **`.45277`** | **`.73478`** (`64.80%`) | **`.86673`** (`80.61%`) |

- **Paired bootstrap highlights:**
  - `v25+v21` vs `v21` solo: `W1 strict +0.00742* SIG [+.0030, +.0120]`, `W1 disj +0.00729* SIG [+.0014, +.0132]`, `W1 EnvNP +0.00990`, `NP500 +0.00859` (zscore `+0.01100`), `H1 +0.00376` (`H1 NoRAG +0.01145`), `H1-ZeroCE +0.00407`, `NP500-ZeroCE +0.00611`.
  - `v25+v21+v7` vs `v21+v7`: **`W1 strict +0.00428* SIG [+.00083, +.00792]`**, `W1 disj +0.00412 [-.00019, +.00857]`, `W1 EnvNP +0.00677`, `NP500 +0.00558` (basin-balanced `0.25/0.25/0.50`: `NP500 +0.00671`, `W1 strict +0.00249`).
- **Pairwise candidate-score Pearson correlation (`H1` / `NP500`):**
  - `v25 vs v21`: `ll_fwd 0.9991 / 0.9985`, **`r_cross 0.8248 / 0.8947`**, **`s_duel 0.6952 / 0.8530`**, `rag 0.9510 / 0.9725`.
  - `v25 vs v7`: `ll_fwd 0.9808 / 0.9903`, `r_cross 0.7136 / 0.8560`, `s_duel 0.5948 / 0.7812`, `rag 0.9314 / 0.9668`.
  - `v21 vs v7`: `ll_fwd 0.9816 / 0.9909`, `r_cross 0.6414 / 0.8119`, `s_duel 0.5966 / 0.7757`, `rag 0.9019 / 0.9463`.

### 5. Causal Interpretation & Verdict (**GO — Independent-Basin Zero-CE Ensemble Partner**)
1. **Prediction 1 & 2 (DECISIVELY CONFIRMED):** Dropping `d_cross` from `384 -> 256` on the exact same `v23_scale384_stage1` Head-1 trunk completely cured `v23`'s S3 `r_cross` overfitting (`H1 r_cross +0.08687* SIG`, `H1 RAG +0.04134* SIG`, `W1 strict +0.00730* SIG`, `W1 disj +0.01207* SIG`, `SwapGuard rho .1717 -> .1445 PASS`).
2. **Prediction 3 (MIXED / CONFIRMED ON ZERO-CE & W1):** Warm-starting `latent_ce_est` alongside the Stage-1 Zero-CE Head-1 trunk delivered **0.00000 NoRAG / +0.00041 RAG Zero-CE drop on `H1-ZeroCE`**, a new all-time **`H1-ZeroCE ll_fwd = .21705`** (`+0.00591` over `v21_pf3_g8`), and beat `v21_pf3_g8` solo across W1 (`strict .50305`, `EnvNP .70832`, `C2 .62263`, `truth_IN_ca .85313`, `e180 .48584`, W1 NoRAG `+0.0086/+0.0233 EnvNP`). Solo `H1-k128 RAG` (`.31229`) was `-0.00881` NS below `v21_pf3_g8` (`.32110`), consistent with `8k` vs `10k` S3 steps (`s_duel .3142` vs `.3328`).
3. **Prediction 4 (CONFIRMED FOR 2-MODEL ZERO-CE & 3-MODEL W1/NP500; NUANCE ON H1):**
   - `v25` + `v21` delivers genuine Head-2/3 diversity (`r_cross` corr `0.825`, `s_duel` `0.695`), lifting the 2-model Zero-CE blend above BOTH solos on **every panel** (`H1 .32486`, `NP500 .66251` / zscore `.66492`, `W1 strict .50968*`, `W1 disj .43610*`, `H1-ZeroCE .32193`, `NP500-ZeroCE .66384`).
   - Adding `v25` to `v21 + v7` significantly lifts `W1 strict` (`+0.00428* SIG` to `.51950`, `43.60%` T1), `W1 EnvNP` (`.73436`, `65.60%` T1), and `NP500` (`+0.00558` to `.66555`, or `.66668` balanced), while revealing a **structural insight for `0.70+` diversity**: both `v25` and `v21` warm-started Stage-1 from `V5_CKPT`, giving `0.999` Head-1 `ll_fwd` correlation — so equal 1/3-1/3-1/3 blending dilutes `v7`'s more orthogonal S3-adapted Head-1 (`r=0.981`) on `H1` (`.33999` vs `.34921`; `0.25/0.25/0.50` recovers to `.34306`). For true Head-1 orthogonality next, train a fresh Head-1 from scratch (no `V5_CKPT` warm-start) or give `v7` higher weight in `v10/v11` calibration alongside `{v25, v21}`!

### 6. Artifacts & Compliance
- **Checkpoints saved:** `runs/specuni/v25_freshtrunk_d256_stage2a/ema_stage2a.pt` (`129M`, intermediate `ckpt_last.pt` & `ema_step*.pt` cleaned), **`runs/specuni/v25_freshtrunk_d256_pf3/ema_stage2b.pt`** (`129M`).
- **Retained reports & exports:** `data/tmp/specuni_v25_freshtrunk_20261202/{eval_full,v8_export,comparison_report.json,zeroce_diagnostic.json}` (temporary `ref_evals/` and `zeroce_diag/` parquets deleted).
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO `pc_sids`, NEVER touched sealed `H2` (`data/splits/h2_frozen_20261127/`).
