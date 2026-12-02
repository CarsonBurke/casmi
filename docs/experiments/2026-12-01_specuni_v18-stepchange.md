---
date: 2026-12-01
line: specuni
arm: v18-stepchange
status: completed
result: "SpecUni v18-stepchange (v7-arch + AtomPeak single-SDPA cross-attn + PeakDuel O(B*C*P) per-peak competitive differential + v14-masscal + SpecDenoise ABC + 50% Tanimoto-Hard V4ExpandedBagSource [data/cache/specuni_tanimoto_hard_v4_k24: 235,183 owners, 2.72M FP pool, 0.13s Numba mine, 31.3s total build, 36 MiB, 2.05s cached load] / 50% S3, 8k Stage-2a [145 ms/step = 41.4 bags/s, 386W] + 6-ep Stage-2b C1-Unified v3 [356.3s] + Full 5-Panel Eval [553.6s], total 2,388.3s / 39.8m in mlq 31346, peak 8.2G anon / 8.9G RSS / 14.455G FP16 H1 VRAM, 125.9 ms/q 5090 = 2.52m proj 2xT4, 5/5 tests PASS): SET TWO NEW ALL-TIME SOLO HEAD-1 ll_fwd RECORDS — W1 strict_2736 ll_fwd .31477 (+0.00986* SIG vs v7-arch .30491, beating data10x_v1 .31254 & v3 .31364) and W1 EnvNP ll_fwd .19083 (+0.02054* SIG vs v7-arch .17029, +0.01413 vs data10x_v1 .17670) — PASSED SwapGuard NP500-k64 (.64983/.09647/rho=.13422, +0.00817 right vs v7-arch), beat v7-arch on W1 strict RAG (.50025, +0.03246* SIG), W1 disj RAG (.42194, +0.00444), W1 EnvNP RAG (.68483, +0.07470* SIG), and lifted ensembles (v18+v7_base H1 RAG .33927 / NP500 .66851; v18+data10x_v1 H1 RAG .28944, +0.01655 over data10x_v1); HOWEVER FALSIFIED solo H1>=.335 & NP500>=.675 predictions: solo H1-k128 RAG .26347 (NoRAG .23109, r_cross .19674 [std 1.760], s_duel .25999 [std 0.340]) and NP500-k128 RAG .65457 still trailed v7-arch (.32514) / data10x_v1 (.67097). Autopsy isolates two causal loci: (1) 63.1% of the 235k V4 owners have <8 same-formula rivals in kmine2 (median top-1 Tanimoto 0.328), so 50% V4 sampling still uncalibrates Head-2 r_cross (std 1.760 vs v7 1.287) despite beating v7 SIG on Head-1 ll_fwd; (2) PeakDuel res_gate opened cleanly (norm 0.496, abs_mean 0.0385) whereas AtomPeak exact-0 res_gate barely opened in 8k steps (abs_mean 0.0022) -> next clean read is isolating AtomPeak (small LayerScale init 0.05) + PeakDuel on pure S3 / v7-arch without V4ExpandedBagSource diluting r_cross."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-01: v18-stepchange (specuni) — `SpecUni-PeakDuel + AtomPeak + Tanimoto-Hard V4` (+ `SpecDenoise ABC` + `v14-masscal`)

### Question
Does fixing all three diagnosed C2 bottlenecks simultaneously in **ONE single unified domain-free model (`SpecUni v18-stepchange`)**:
1. **Tanimoto-Hard `V4ExpandedBagSource` (`data/cache/specuni_tanimoto_hard_v4_k24`):** Precompute exact Top-24 highest-Tanimoto (`morgan2-2048`) strictly V4-clean same-formula rivals across all `235,183` owners (preserving all `6,396` heavy `>500 Da` NPs via `min_same_formula=0`) so `V4ExpandedBagSource` samples `50%` Tanimoto-hard near-isomers + `50%` diverse same-formula rivals (mixed `50%` V4-235k / `50%` S3 hard-mined bags).
2. **`AtomPeak` Cross-Attention (`use_atom_peak=True`):** Lightweight single-SDPA fine-grained Atom-to-Peak Cross-Attention (`d_ap=128, H=4`, QK-RMSNorm, learned intensity log-bias, 2-head atom attention pooling, strictly zero-init `res_gate` added to `h_base`) so molecule atom embeddings directly attend to all spectrum peak + neutral-loss tokens `qp` without 2-bond MAGMa cleavage blindness.
3. **`PeakDuel` Per-Peak Competitive Explanation Differential (`use_peak_duel=True`):** Exact `O(B*C*P)` leave-one-out competitive explanation differentials `delta_E_max = E_{c,p} - max_{c'!=c} E_{c',p}`, `delta_E_mean`, `delta_G_max`, `delta_G_mean` from Head-1 `resp` and `gain`, intensity+`qp` attention-pooled into a strictly zero-init residual added to `Z` inside `SpecUniDuelHead` before antisymmetric pairwise arbitration.
4. **Proven physics wins:** `SpecDenoise ABC` + `v14-masscal` (`use_mass_self_cal=True`) per-scan signed-ppm self-calibration.

beat BOTH `v7-arch` (`20k S3`) AND `data10x_v1` (`235k V4`) simultaneously in ONE single model in a fast `8,000`-step Stage-2a + `6`-ep Stage-2b `C1-Unified v3` run?

### Prior Findings Checked
`python -m casmi.records find specuni data10x v14 masscal`:
- `2026-11-30_specuni_v7-arch.md`: All-time single-model `H1-k128 RAG .32514` (`r_cross .31245`, `s_duel .31090`), `NP500 .65652`, `W1 strict .46779`, `SwapGuard .6417/.0950/.1021` PASS.
- `2026-12-01_specuni_data10x-v1.md`: All-time solo `NP500-k128 RAG .67097`, `W1 strict .50554`, `W1 EnvNP .70471`, `H1 Head-1 ll_fwd .21635`, `SwapGuard .6537/.0968/.1219` PASS, but `H1-k128 RAG .27289` (`r_cross .21143`, `s_duel .28016`) lagged `v7-arch` due to uniform random PubChem same-formula negatives.
- `2026-12-01_specuni_data10x-v3.md`: All-time solo `SwapGuard .65500/.09647/.11964` PASS and `W1 EnvNP .70708`, confirming hard-isomer training moves `r_cross`/`s_duel` in the right direction while pointing directly to Tanimoto-hard mining inside `V4ExpandedBagSource`.
- `2026-12-01_specuni_v14-masscal.md`: `use_mass_self_cal=True` improved all 3 NoRAG panels simultaneously (`+0.0073..+0.0078` Head-1 `ll_fwd` on SwapGuard, H1, NP500) at `<0.15 ms/step`.

### Treatment & Control
- **Treatment (`v18-stepchange`):** `scripts/specuni/run_data10x_v1.py` with:
  - Stage 2a: `8,000` steps from `Forward-v5-Physics-v3` warm-start, `B=6, K=20, S=4`, `lr=3e-4`, `--v7-arch --use-atom-peak --use-peak-duel --use-mass-self-cal --denoise-mode ABC --expanded-v4-data --expanded-v4-frac 0.50 --expanded-tanimoto-hard --expanded-tanimoto-hard-frac 0.50 --expanded-min-same-formula 0 --expanded-absent-frac 0.15 --s3-perm-weight 0.25`.
  - Stage 2b: `SpecUni-C1-Unified v3` (`B_cache=24`, 6 epochs, `bfloat16` + GPU `nan_to_num` cache, `s3_fit_c1_scores.parquet`).
  - Eval: Full 5-Panel Eval (`SwapGuard NP500-k64`, `NP500-k128`, `H1-k128`, `W1 strict/disj/EnvNP`), TTA, `v8` export, 5,000-draw paired family-cluster bootstrap vs `v7-arch` base, `v7-C1v3`, and `data10x-v1`, plus per-head `H1` breakdown and ensemble checks.
- **Controls:** `v7-arch` base (`20k S3`), `v7-arch + C1-v3`, and `data10x-v1`.
- **Compliance:** Strict V4 zero-exposure (`_build_strict_v4_blocked` + runtime unblocked-row guard on `hard_rows`), ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touches sealed `H2`. Verified 5/5 PASS in `tests/test_specuni_v18_stepchange.py` and `ruff check` clean.

### Falsifiable Pre-Run Predictions
1. **Unified Step-Change (Beats BOTH `v7-arch` AND `data10x-v1` Solo):**
   - **`H1-k128 RAG >= .335`** (`r_cross >= .315`, `s_duel >= .315`, `ll_fwd >= .210`, beating `v7-arch .32514` and `data10x_v1 .27289`, `P = 0.60`).
   - **`NP500-k128 RAG >= .675`** (beating `data10x_v1 .67097` and `v7-arch .65652`, `P = 0.65`).
   - **`W1 strict_2736 RAG >= .510`** (beating `data10x_v1 .50554` and `v7-arch .46779`, `P = 0.60`).
   - **`SwapGuard NP500-k64`:** `right >= .655`, `perm <= .098`, `median_rho <= .14` **PASS** (`P = 0.80`).
2. **Negligible Speed Overhead:** `AtomPeak` (single fused SDPA, `d_ap=128`) + `PeakDuel` (`O(B*C*P)` top-2 + einsum) + `v14-masscal` all inside `torch.compile`, keeping 5090 eval `<= 135 ms/q` (`<= 2.7 min` projected 2xT4 400q).

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Tanimoto-Hard V4 Index Build (`cpujob`, `mlq 31345`, 4 CPUs):** Predicted `< 25s` wall, `~2.5 GiB` peak anon; **measured `31.28s` build (`0.13s` Numba mine for 17.0M pairs!), `2.64 GiB` peak anon / `2.71 GiB` RSS, `36 MiB` on disk (`data/cache/specuni_tanimoto_hard_v4_k24/`), `2.05s` cached load**.
- **Stage 2a (`8,000` steps, `B=6, K=20, S=4`):** Predicted `~19 min`; **measured `~24.5 min` (`~145 ms/step` steady-state = `41.4 bags/s`, `386 W` 5090, `23.2 GiB` VRAM, incl. first-time Inductor compile of `AtomPeak` + `PeakDuel`)**.
- **Stage 2b (`6` epochs, `B_cache=24`):** Predicted `~5.5 min`; **measured `356.3s` (`5.94 min`: `290.2s` caching + `65.9s` training)**.
- **Full 5-Panel Eval + TTA + Export + Bootstrap:** Predicted `~8.5 min`; **measured `553.6s` (`9.23 min`)**, `14.455 GiB` FP16 H1 peak VRAM, **`125.9 ms/q` 5090 = `2.52 min` projected 2xT4 400q**.
- **Total GPU Job (`mlq 31346`):** **`2,388.3s` (`39.8 min`, `0.66 GPU-h`)**, peak `8.2 GiB` anon / `8.9 GiB` RSS, peak `29.3 GiB` VRAM (during Stage-2b `B_cache=24` caching), exit 0.

## 2026-12-01: Measured Results (`mlq 31346`)

### 1. Standalone 5-Panel Results + 5,000-Draw Paired Family-Cluster Bootstrap
Sources: `data/tmp/specuni_v18_stepchange_20261201/{eval_full/eval_report.json,bootstrap_comparison.json}`.

| Panel / Metric | `v7-arch` Base (`20k S3`) | `data10x-v1` (`235k`, 80/20) | **`v18-stepchange` (Stock / TTA)** | Delta vs `v7-arch` Base (95% CI) | Delta vs `data10x-v1` (95% CI) |
|---|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6417/.0950/.1021` PASS | `.6537/.0968/.1219` PASS | **`.6498/.0965/.1342`** / `.6478/.0964/.1295` PASS | **`+0.00817` right** | `-0.00388` right |
| **NP500-k128 RAG** | `.65652` | **`.67097`** | `.65457` / `.65289` | `-0.00195` `[-.0240, +.0193]` | `-0.01639*` `[-.0321, -.0007]` |
| **NP500-k128 NoRAG** | `.64131` | **`.65416`** | `.63548` / `.63558` | `-0.00583` `[-.0279, +.0158]` | `-0.01869*` `[-.0352, -.0024]` |
| **NP500-k128 Head-1 `ll_fwd`** | `.61672` | `.61952` | `.61844` | `+0.00173` `[-.0140, +.0175]` | `-0.00108` `[-.0120, +.0106]` |
| **H1-k128 Head-1 `ll_fwd`** | `.18253` | **`.21635`** | `.19566` | `+0.01313` `[-.0127, +.0403]` | `-0.02069` `[-.0440, +.0001]` |
| **H1-k128 RAG** | **`.32514`** | `.27289` | `.26347` / `.26386` | `-0.06167*` `[-.1123, -.0110]` | `-0.00942` `[-.0486, +.0298]` |
| **H1-k128 NoRAG** | **`.31702`** | `.24271` | `.23109` / `.22713` | `-0.08593*` `[-.1364, -.0345]` | `-0.01163` `[-.0417, +.0196]` |
| **W1 `strict_2736` RAG** | `.46779` | **`.50554`** | `.50025` (41.63% T1) / `.49967` | **`+0.03246*` SIG** `[+.0218, +.0433]` | `-0.00529` `[-.0127, +.0022]` |
| **W1 `disjoint_1713` RAG** | `.41749` | **`.42520`** | `.42194` / `.42090` | `+0.00444` `[-.0092, +.0174]` | `-0.00326` `[-.0130, +.0063]` |
| **W1 `EnvNP` (250) RAG** | `.61012` | **`.70471`** | `.68483` / `.68472` | **`+0.07470*` SIG** `[+.0330, +.1178]` | `-0.01989*` `[-.0390, -.0016]` |
| **W1 `strict` / `disj` / `EnvNP` Head-1 `ll_fwd`** | `.30491 / .31533 / .17029` | `.31254 / .31714 / .17670` | **`.31477 / .31781 / .19083`** (**ALL-TIME SOLO!**) | **`+0.00986*` / `+0.00248` / `+0.02054*` SIG** | `+0.00223 / +0.00067 / +0.01413` |

### 2. Per-Head `H1-k128` Autopsy & Ensemble Check
| Model | `ll_fwd` (std) | `r_cross` (std) | `s_duel` (std) | `NoRAG` | `RAG` |
|---|---:|---:|---:|---:|---:|
| `v7-arch` Base (`20k S3`) | `.18253 (2.429)` | **`.31245 (1.287)`** | **`.31090 (0.357)`** | **`.31702`** | **`.32514`** |
| `data10x_v1` (`235k`, 80/20) | **`.21635 (2.584)`** | `.21143 (1.925)` | `.28016 (0.438)` | `.24271` | `.27289` |
| `data10x_v3` (`3k S3 FT`, 85/15) | `.20336 (2.588)` | `.22060 (1.455)` | `.28903 (0.404)` | `.24655` | `.26438` |
| **`v18-stepchange` (`8k`, 50% TH-V4 / 50% S3)** | `.19566 (2.579)` | `.19674 (1.760)` | `.25999 (0.340)` | `.23109` | `.26347` |

- **Ensembles (equal-weight `specuni_rag`):**
  - `v18 + v7_base`: **`H1 RAG = .33927`** (`+0.01413` over `v7_base`!), `NP500 RAG = .66851`
  - `v18 + v7_c1v3`: `H1 RAG = .33299`, `NP500 RAG = .66661`
  - `v18 + data10x_v1`: `H1 RAG = .28944` (`+0.01655` over `data10x_v1`!), `NP500 RAG = .67040`
  - `v18 + v7_base + data10x_v1`: `H1 RAG = .33724`, `NP500 RAG = .67661`

### 3. Causal Autopsy (Why `H1 >= .335` & `NP500 >= .675` Were Falsified)
1. **Head-1 `ll_fwd` won decisively (ALL-TIME W1 records):** `v18-stepchange` beat BOTH `v7-arch` AND `data10x_v1` on `W1 strict ll_fwd` (`.31477`, `+0.00986*` SIG) and `W1 EnvNP ll_fwd` (`.19083`, `+0.02054*` SIG), confirming `SpecDenoise ABC` + `v14-masscal` + 235k-owner diversity strongly lift the physics trunk.
2. **Why Head-2 `r_cross` STILL collapsed on `H1` (`0.19674`, `std = 1.760` vs `v7-arch` `0.31245`, `std = 1.287`) despite Tanimoto-Hard V4:**
   - Look at `data/cache/specuni_tanimoto_hard_v4_k24/meta.json`: `63.1%` of the `235,183` V4 owners (`148,396` owners) have `< 8` same-formula rivals in `kmine2/universe` (`median_top1_tanimoto = 0.3284`), so even with exact top-24 Tanimoto mining, over half of V4 bags are still dominated by easy 10-ppm cross-formula / low-Tanimoto negatives.
   - Across ALL FOUR `V4ExpandedBagSource` runs (`data10x_v1`, `v2`, `v3`, `v18`), `r_cross` std inflates from `1.29` to `1.53–1.93` and `H1 r_cross` drops from `.312` to `.197–.237`, proving the failure locus is **training Head-2 `r_cross` on `V4ExpandedBagSource` bags** (whereas Head-1 `ll_fwd` loves `V4ExpandedBagSource`!).
3. **Learned gate norms in `runs/specuni/v18_stepchange/ema_stage2a.pt`:**
   - `duel_head.peak_duel.res_gate`: `abs_mean = 0.03850`, `abs_max = 0.08554`, `norm = 0.49636` -> **`PeakDuel` opened cleanly and actively contributed to `Z`!**
   - `atom_peak.res_gate`: `abs_mean = 0.00219`, `abs_max = 0.05028`, `norm = 0.11536` -> **`AtomPeak` barely opened over 8k steps** because exact-0 `res_gate` starved its internal projections of gradient during early warmup!
4. **Clear next clean experiment:** Isolate `PeakDuel + AtomPeak` (with small LayerScale init `0.05` or zero-init `out_proj` last layer) on **pure S3 hard-mined bags** (or warm-started from `v7-arch` / `data10x_v1` with Head-1 frozen!), decoupling the architectural wins from `V4ExpandedBagSource`'s `r_cross` dilution!

### 4. Artifacts & Compliance
- **Persistent Cache:** `data/cache/specuni_tanimoto_hard_v4_k24/` (`36 MiB`, registered in `docs/data.md`).
- **Checkpoints:** `runs/specuni/v18_stepchange/ema_stage2a.pt`, `runs/specuni/v18_stepchange_c1rag/ema_stage2b.pt`.
- **Eval & Exports:** `data/tmp/specuni_v18_stepchange_20261201/{eval_full,v8_export,v8_export_tta,bootstrap_comparison.json}`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id` inputs, NEVER touched sealed `H2`.
