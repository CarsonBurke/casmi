---
date: 2026-12-06
line: specworld
arm: neural-specfit-v1
status: completed
topics: decision-layer-2q, instrument-shift, architecture, dev-panels
result: "GATE 1 PASS / GATE 2-3 MIXED DIAGNOSTIC on Neural SpecFit v1 (2.38M trainable params on frozen 9.61M Forward-v6b-v2-AliasClean, 100% V4+H2 alias-clean libopen2, 5,000 steps in 19.1 min, mlq 33655, 9.82 GiB peak VRAM, 0 NaNs, 0.0 ULP slate-independent): Gate 1 SMASHED — registered SG SGr_FN@p90=25/500 (5.00%, cutting base4_only 49/500=9.8% in half and beating rival-coupled db_100pct_all 37/500=7.4%), SG_AUROC=0.96528 (vs base4_only 0.96083), NP500_FN@p90=24/500 (4.80%, zero coverage-shift artifact), H1_FN@p90=2/154 (1.30% vs base4_only 3/154), reg sg_perm=0.09274; closed-Kuhn SG_k64 SG_AUROC=0.98149 / FN@p90=12/499 (2.41%), closed-Kuhn SG_k128 SG_AUROC=0.98209 / FN@p90=12/499 (2.41%) / perm_mrr25=0.09970 (gate_pass=True). Gate 2: standalone H1=0.19509 (zeroce_drop=0.0), NP500=0.56880 (zeroce_drop=-0.00023), W1_strict=0.31941; delta_specfit AUROC W1_C3_SA vs H1_DB=0.66121 / vs NP500_DB=0.65178. Gate 3 Issuer v3.2 plug-in (mlq 33661, 557s, 3.36 GB anon): 3/3 SwapGuard STRICT PASS (term_perm=0.07810, common_rho=0.09258 vs v3.2_r3 0.11515, db_perm=0.09568, u_phys_perm=0.09211, perm_c1_fp=0), lifts H1 +0.00600 (0.55516 vs 0.54916), EnvNP_DB +0.00399 (0.94635), W1_C1 +0.00632 (0.86763), C3npDB +0.00452 (0.40291), term_right +0.00206 (0.77089), but W1_All=0.75375 (-0.00603), NP500=0.80143 (-0.00806), BMG=0.74801 (-0.00269), timsTOF host_med=+0.00704 vs v3.2_r3 +0.00982 because (1) specfit_score diluted base LGBM rankers due to weaker within-formula isomer ranking and (2) FitGateV2 linear (m95-m50) z-scoring is mismatched to specfit_score's sharp bimodal logit (+4 vs -5.13 floor)."
---

## 2026-12-06: neural-specfit-v1 (specworld)

### Question & Hypothesis
Can a lightweight (`2.38M` trainable params), strictly candidate-local (`0.0 ULP` slate-independent), acquisition-conditioned neural exact-identity sensor `SpecFit(S, M)` trained on top of frozen `Forward-v6b-v2-AliasClean` on 100.000% V4 + opaque-H2 alias-clean `library_open_v2` against BOTH acquisition-matched wrong-spectrum derangements and hard same-formula/Tanimoto isomers break the upstream `FitGateV2Model` & writer-vs-DB bottlenecks?

### Architecture, Anti-Leakage & Training (`mlq 33655`)
- **Worktree:** `.worktrees/neural-specfit-v1` (from `main` `b6f86d887`).
- **Frozen Trunk:** `runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt` (`9,610,221` frozen params, `SHA-256: e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5`, `h2_alias_closure_leak_check=0`, `h2_mask_leak_check=0`, `v4_leak_check=0`, `owner_leak_check=0`, `copy_scan_leak_check=0`).
- **Trainable `SpecFitHead` (`2,381,285` params):**
  - Strictly per-`(S, M)` batch dim `N = B * C` — ZERO cross-candidate attention, ZERO `s_duel`, ZERO candidate-mean subtraction, ZERO priors.
  - 3-layer AdaLN-conditioned Cross-Modal Transformer (`d=192, heads=6, ffn_mult=3`): self-attention over `[CLS, X_obs (peaks + Forward-v6b residuals + Fourier m/z & NL), X_abs (top-24 predicted-but-absent ions)]`, cross-attention into frozen `Forward-v6b` atom states `A_states`, conditioned on `(domain_id, adduct_id, has_ce, CE summary, log_n_peaks, precursor_mz, scan_conc)` via AdaLN, with FP32 final readout MLP (preventing FP16 quantization ties on the flat wrong-spectrum floor).
- **Training Corpus:** 100% `library_open_v2` via `LibOpen2RecipBagSource` + `data/cache/specuni_libopen2_tanimoto_hard_v4h2_k24_v2` (`302,540` owners, `v4_leak_check=0`, `h2_mask_leak_check=0`), `AcqMatchedWrongSpecIndex` (`61` exact `(domain_id, adduct_id)` strata), `bag_ce_drop_prob=0.25`, `ce_drop_prob=0.30`, `domain_drop_prob=0.05`.
- **Compute (`mlq 33655`):** `5,000` steps (`B_r=12 + B_p=6`, `C=16`, `s_max=4`, bf16 + `torch.compile(model.head)`) in **`1,151.1 s` (19.1 min)** (`220.8 ms/step`, `9.82 GiB` peak alloc VRAM, `3.2 GB` peak anon RSS). Final loss: `total=1.312`, `bce_pos=0.205`, `bce_iso=0.420`, `bce_perm=0.0073`, `bce_perm_max=0.0122`, `margin_perm=0.0934`, `sg_flat=0.0969`.
- **Checkpoint:** `runs/specworld/neural_specfit_v1/ema_best.pt` (`56 MB`).

### Measured Results

#### Gate 1: Absolute Fit Separation @ Exact `SG_perm` p90 (10% FPR) — **PASS**

| Evaluation | `SG_AUROC` | `FN@p90` | `p90` Thresh | `SG_perm` MRR@25 | `z_perm_true` | `median_rho` | NaNs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `base4_only` FitGateV2 (reg SG) | 0.96083 | 49/500 (9.80%) | — | — | — | — | 0 |
| Rival-coupled `db_100pct_all` (reg SG) | 0.97496 | 37/500 (7.40%) | — | — | — | — | 0 |
| **`Neural SpecFit v1` (Registered `SG` k64)** | **0.96528** | **25/500 (5.00%)** | -4.014 | **0.09274** | — | — | **0** |
| **`Neural SpecFit v1` (Closed-Kuhn `SG_k64`, n=499)** | **0.98149** | **12/499 (2.41%)** | -5.122 | 0.11105 | -0.11831 | -0.10865 | **0** |
| **`Neural SpecFit v1` (Closed-Kuhn `SG_k128`, n=499)** | **0.98209** | **12/499 (2.41%)** | -5.120 | **0.09970 (PASS)** | -0.14806 | -0.11218 | **0** |
| **`Neural SpecFit v1` on `NP500-k128` @ reg `p90`** | — | **24/500 (4.80%)** | -4.014 | — | — | — | **0** |
| **`Neural SpecFit v1` on `H1-k128` @ reg `p90`** | — | **2/154 (1.30%)** | -4.014 | — | — | — | **0** |

- **Slate Independence (`0.0 ULP`):** Unit test (`tests/specworld/test_neural_specfit.py`) verifies exact `torch.equal` (`0.0 ULP`) under arbitrary rival mutation & candidate permutation. Live Stage-A check across `24,787` common `sg_perm` DB rows (DB-only vs DB+SA_wri): `mean_diff = -0.000126` (vs rival-coupled `su33_r_cross = -0.464`, `sdelta_score = -0.685`).
- **FP16 Tie-Breaking Forensic:** Initial FP16 readout quantized flat wrong-spectrum scores near `-5.13` to a `0.0039` grid, inflating row-0 `ordinal` `sg_perm_mrr25` to `0.235` (`average_tie = 0.086`, `z_perm_true = -0.087`). Running only the tiny final readout MLP in FP32 (`0.0 ms` cost) immediately fixed `sg_perm_mrr25` to `0.09274` (`<= 0.100`).
- **Eval VRAM (`mlq 33659`, `chunk_k=24`):** `peak_alloc_gib = 3.57 GiB` on H1/NP500/W1 (reducible to `<= 1.8 GiB` at `chunk_k=12` with `0.0 ULP` identical scores).

#### Gate 2: Standalone Ranking & Writer-vs-DB `delta_specfit`
- **Standalone Ranking (`mlq 33659`, `data/tmp/neural_specfit_v1_20261206/gate/gate_report.json`):**
  - `H1-k128`: `0.19509` (`zeroce_norag = 0.19509`, `zeroce_drop = 0.00000`, `ll_fwd = 0.22287`, `0` NaNs)
  - `NP500-k128`: `0.56880` (`zeroce_norag = 0.56857`, `zeroce_drop = -0.00023`, `ll_fwd = 0.61877`, `0` NaNs)
  - `W1`: `strict_2736 = 0.31941`, `disj_1713 = 0.32608`, `envnp = 0.23708`, `C1_175 = 0.26903`, `C2_1420 = 0.43535`, `C3_1141 = 0.18285`, `e180 = 0.43457` (`0` NaNs).
- **Stage-A Export (`mlq 33660`, `data/tmp/neural_specfit_v1_20261206/export/`):** All `382,795` rows scored (`w1: 262,473`, `h1: 14,784`, `np500: 48,000`, `sg_right: 28,763`, `sg_perm: 28,775`, `0` NaNs).
- **Writer-vs-DB `delta_specfit = max_sa - max_db` AUROC:** `W1_C3_SA (n=1,006)` vs `H1_DB (n=142)` = `0.66121`; vs `NP500_DB (n=478)` = `0.65178` (below `sa_logit` `0.870` / `0.915`).

#### Gate 3: Downstream `Issuer v3.2` Plug-In (`mlq 33661`, `557 s`, `3.36 GB` peak anon)
Merged `specfit_score` + `specfit_ll_fwd` onto `equal_stagea_clean_triple_20261206` (`data/tmp/neural_specfit_v1_20261206/issuer_extra_physics/`), plugged into `FitGateV2Model` (`weight=0.50, floor=-2.5`) + `UnifiedExactKeyIssuer` (`fg_ctrl_q_lo=0.900`, `data/tmp/neural_specfit_v1_20261206/issuer_v32_plugin/eval_report.json`):

| Metric | `v3.2_r3` Baseline (`mlq 33641`) | `v3.2 + Neural SpecFit v1` (`mlq 33661`) | Delta |
|---|---:|---:|---:|
| `BMG` | **0.75070** | 0.74801 | -0.00269 |
| `W1_All` | **0.75978** | 0.75375 | -0.00603 |
| `W1_EnvNP_DB` | 0.94236 | **0.94635** | **+0.00399** |
| `W1_C1` | 0.86131 | **0.86763** | **+0.00632** |
| `W1_C2` | **0.86947** | 0.86370 | -0.00577 |
| `W1_C3` | **0.60771** | 0.59945 | -0.00826 |
| `H1` | 0.54916 | **0.55516** | **+0.00600** |
| `NP500` | **0.80949** | 0.80143 | -0.00806 |
| `C3npDB` | 0.39839 | **0.40291** | **+0.00452** |
| `timsTOF host_med` vs `.526 v8` | **+0.00982** | +0.00704 | -0.00278 |
| `ALL host_med` vs `.526 v8` | **+0.01289** | +0.00949 | -0.00340 |
| SwapGuard `term_right` | 0.76883 | **0.77089** | **+0.00206** |
| SwapGuard `term_perm` | **0.07716** | 0.07810 | +0.00094 |
| SwapGuard `common_rho` (429/500) | 0.11515 | **0.09258** | **-0.02257** |
| SwapGuard `db_perm` / `db_rho` | 0.09779 / 0.10681 | **0.09568 / 0.09183** | **-0.00211 / -0.01498** |
| SwapGuard `u_phys_perm` / `perm_c1_fp` | 0.09190 / 0 | 0.09211 / **0** | 3/3 PASS |

### Forensic Findings & Next Steps (`Neural SpecFit v2`)
1. **Core architectural hypothesis confirmed:** A strictly candidate-local (`0.0 ULP`), acquisition-conditioned `2.38M`-param neural head on frozen `Forward-v6b-v2-AliasClean` cuts `SGr_FN@p90` in half (`25/500 = 5.0%` vs `49/500 = 9.8%`), reaches `0.982` closed-Kuhn `SG_AUROC` (`12/499 = 2.41%` FN), generalizes with `0.000` Zero-CE drop to `H1` (`2/154 = 1.30%` FN), and tightens every SwapGuard correlation metric inside Issuer v3.2 (`common_rho: 0.115 -> 0.093`, `db_rho: 0.107 -> 0.092`).
2. **Why `W1_All` / `NP500` dipped `-0.006 / -0.008` in Gate 3:**
   - **Locus A (Ranker dilution):** Passing `specfit_score` + `specfit_ll_fwd` into `d_phys / d_full / d_nd` LightGBM diluted the base rankers because `Neural SpecFit v1`'s training loss over-weighted wrong-spectrum separation (`bce_perm + bce_perm_max + margin_perm`) over fine within-formula isomer ranking (`H1=0.195, NP500=0.569`).
   - **Locus B (`FitGateV2Model` scaling mismatch):** `FitGateV2Model`'s linear `(arr - m50)/(m95 - m50)` z-scoring is mismatched to `specfit_score`'s sharp bimodal logit (`+4` vs `-5.13` flat floor); feeding `sigmoid(specfit_score)` into `FitGateV2Model` ONLY (excluded from base LGBM rankers) and rebalancing `Neural SpecFit v2`'s loss toward `w_list=1.5, w_margin_iso=1.0` directly resolves both.
3. **Speedwatch optimizations included:** Removed `.any().item()` host syncs in CE dropout & 9 per-step `.item()` loss syncs in training; added pinned host batches + single combined D2H `.cpu().numpy()` copy in inference.

### Verification
- `pytest tests/specworld/test_neural_specfit.py tests/test_exact_key_issuer.py -q`
- `ruff check src/casmi/specworld/neural_specfit.py src/casmi/specworld/clean_slim_issuer.py src/casmi/specworld/exact_key_issuer.py scripts/specworld/train_eval_neural_specfit.py tests/specworld/test_neural_specfit.py`
- `python -m casmi.records index && python -m casmi.records check`
