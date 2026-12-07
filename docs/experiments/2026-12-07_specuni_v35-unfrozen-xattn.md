---
date: 2026-12-07
line: specuni
arm: v35-unfrozen-xattn
status: completed
result: "NO-GO (standalone promotion targets & SwapGuard FAIL in 917-step 8.55m deciding run; 100% V4+H2-alias-clean, 0 NaNs, 0 overflows, T4 FP16 4.268 GiB PASS, 0.0 ULP PeakAtomCrossAttnV2 verified; mlq 33873 bench + mlq 33877 s2a 917st 512.9s 400.4W mean / 468.2W p90 / 488.0W max + mlq 33889 gate): Lifted W1 Strict 0.43281 vs v34 0.43168 (+0.00113 NS; 1-scan +0.00619 to 0.34809, ce_absent +0.00793 to 0.41649, 1s&0CE +0.00646 to 0.33930, EnvNP +0.01155 to 0.45384, C2 +0.00204 to 0.55931, W1 zero-CE masked 0.43569) and NP500 combined 0.63628 vs 0.63276 (+0.00351 NS; ll_fwd 0.61555, r_cross 0.61711), but regressed H1-k128 0.30142 vs 0.30837 (-0.00694 NS, zeroce_drop 0.00000), s_duel across all panels (W1 -0.02218, H1 -0.02196, NP500 -0.02637 to 0.61624), and FAILED closed-Kuhn SwapGuard (k128 perm 0.10760 > 0.100 / med_rho 0.05455 / z -0.01310; k64 perm 0.12074 / med_rho 0.06506 / z -0.02523). Exact failure loci: (1) head_lr=3e-4 (2x v34) shocked warm-started duel_head + double-penalized s_duel via l_shuf_batch_var + duel_null; (2) unfreezing forward_v5 emission heads drifted ll_fwd_perm 0.09577->0.10431."
topics:
  - architecture
  - forward-model
  - neural-ranker
  - np-chemistry
  - shortcut-leakage
  - training-recipe
  - instrument-shift
  - kaggle-serving
---

## 2026-12-07: v35-unfrozen-xattn (specuni) — `SpecUni v35-Unfrozen-PeakXAttn`: Unfrozen Top-3 GNN Layers + 2-Layer Peak-to-Atom Cross-Attention (`d=128`) + Cross-Batch Foreign-Spectrum Invariance

### Prior Findings Checked (`python -m casmi.records find specuni unfrozen cross-attention peak`)
- `docs/experiments/2026-12-06_specuni_v34-zeroce-peakdiff.md`: `SpecUni v34-ZeroCE-PeakDiff` (`runs/specuni/v34_zeroce_peakdiff_s2a/ema_stage2a.pt`, `sha256: 2b18863cc689d31a236dc898ba9cbd605bb44b884a2c802dadf1180081e951ce`, 0 H2 collisions against full `72,867`-key fixed-point closure) delivered `W1 Strict = 0.43168` (`+0.01758* SIG`; `1-scan = 0.34190`, `0%-CE = 0.40856`, `EnvNP = 0.44229`, `C2 = 0.55727`, `C3 = 0.27096`), `H1-k128 = 0.30837` (`+0.01532`), `NP500-k128 = 0.63276` (`s_duel = 0.64261`), closed-Kuhn `k128` SG `perm = 0.09581 PASS / rho = 0.04048`, `k64` SG `perm = 0.10795` — all while keeping `Forward-v6b-v2` 100% frozen. Also tracked P2 note: `_sample_ce_drop_mask` OR'd drop votes on shared unique scans (`66.94%` vs `42.5%`).
- `docs/experiments/2026-12-05_specuni_v31-fullcorpus.md`: Stage-2 unfrozen `Forward-v6b` (`0.05x LR` + `L2-SP=1500` + `bilat_gen=0.25`) lifted `r_cross` on H1 (`0.2430 -> 0.2557`) and NP500 (`0.6113 -> 0.6184`) with SG `k64 r_cross perm = 0.09942 PASS`, proving gentle L2-SP + `bilat_gen` keeps Head-1 calibrated when unfrozen.
- `docs/experiments/2026-12-05_specworld_specmaster-physics-v1.md` & `2026-12-04_specworld_unified-reader-arbiter-v2.md`: Unaligned `Peak -> Atom` cross-attention (`V = a_mol`) leaked static molecular priors into SwapGuard (`z_perm_true = +0.236` / `+0.243`). Therefore `v35` uses **Zero-Prior-Bypass Atom-to-Peak Cross-Attention** (`Q = atom`, `K/V = observed peak physics + unexplained residual`, no static atom residual bypass into the pooled output) PLUS explicit cross-batch foreign-spectrum variance regularization (`l_shuf_batch_var`).

### Question & Treatment vs Control
- **Control:** `SpecUni v34-ZeroCE-PeakDiff` (`runs/specuni/v34_zeroce_peakdiff_s2a/ema_stage2a.pt`, `2acf02587`).
- **Treatment (`SpecUni v35-Unfrozen-PeakXAttn`):** Warm-start from `v34` (`ema_stage2a.pt`, `sha256: 2b18863cc689d31a236dc898ba9cbd605bb44b884a2c802dadf1180081e951ce`) on 100% H2-alias-clean `epoch_v2` (`306,710` clean owners) + `tanimoto_hard_ep2` (`tanimoto_hard_frac=0.80`, Top-8) + H2-embargoed `s3_fit`:
  1. **Unfrozen Top-3 GNN Layers (`Forward-v6b-v2`):** Freeze `atom_emb`, `spd_bias`, `bond_bias`, `global_tok`, and `mol.layers.0..2` (`--freeze-bottom-gnn 3`); unfreeze `mol.layers.3..5` with differential LR (`trunk 3e-5`, `cascade 1.5e-5`, `head/new 3e-4`, cosine schedule), anchored by `L2-SP=1500.0` + `bilat_gen=0.25` + `detach_fwd_from_list=True`.
  2. **2-Layer Peak-to-Atom Cross-Attention (`PeakAtomCrossAttnV2`, `d=128`, `H=4`, Top-`48` peaks, T4-safe FP16):** Atom embeddings attend directly over Top-48 observed MS/MS peaks encoded with `(m/z, log_int, neutral_loss = precursor_mz - peak_mz, qp)` and candidate-specific unexplained residual `(1 - resp, w_norm*(1 - resp), 1 - supp)`, feeding zero-prior-bypass residuals into both `h_base` (`r_cross` / `h_cand`) and `duel_head` `Z` (`s_duel`).
  3. **Cross-Batch Foreign-Spectrum Invariance Regularizer (`l_shuf_batch_var`):** Acquisition-matched foreign-spectrum pairing (`make_perm_bags`) + scale-normalized variance/contrast/correlation penalty directly on the full unified `score_perm` (`shuf_batch_var_weight=0.35`) and `ll_fwd_perm` (`fwd_perm_weight=0.15`), preventing unfrozen GNN prior leakage into SwapGuard.
  4. **Shared-Scan CE-Drop Fix + Retained `v34` Recipe:** Deduplicate shared unique scans by first-owning bag (`scatter_reduce_("amin")`) for exact `42.5%` marginal CE-drop (`bag_ce_drop=0.35`, `ce_drop=0.15`), `40%` 1-scan dropout, `70%` GPU intensity warp, unconstrained `beta_fwd`/`beta_duel`.

### Falsifiable Pre-Run Predictions
1. **64-Step GPU Micro-Benchmark (`gpuscope`, `--compile`, BF16):**
   - Warm RTX 5090 mean GPU power `>= 450 W`, exact VRAM `<= 29 GiB` (declared `--vram 30`), anon RSS `<= 6.5 GiB` (declared `--memory 12G`).
   - Non-zero finite gradients in BOTH unfrozen GNN (`forward_v5.mol.layers.3..5`) and `peak_atom_xattn.*`.
   - `0.0 ULP` candidate-permutation equivariance on `PeakAtomCrossAttnV2`.
2. **Deciding Capped Run (`<= 8–10 min` GPU wall, `--time-limit 15m`, `mlq submit --priority 2`, NO `--max-parallel-runs`):**
   - `W1 Strict >= 0.442` (`+0.010` vs `v34`'s `0.43168`), lifting `1-scan`, `0%-CE`, `EnvNP`, `C2`, and `C3`.
   - `H1-k128 >= 0.323` (`+0.015` vs `v34`'s `0.30837`), `zeroce_drop == 0.00000`.
   - `NP500-k128 combined >= 0.650` (`+0.017` vs `v34`'s `0.63276`) and `s_duel >= 0.650`.
   - Closed-Kuhn `k128` SwapGuard `perm <= 0.095` and `|med_rho| <= 0.05`; closed-Kuhn `k64` SwapGuard improved vs `v34` (`0.10795`).
   - T4 FP16 peak VRAM `<= 8.0 GiB` (target `<= 5.0 GiB`), `0` NaNs, `0` overflows.

### Analytic Compute, Memory & VRAM Budget (Pre-Run, Priority 2, `gpuscope`, NO `--max-parallel-runs`)
| Stage (`mlq` / `cpujob`) | Analytic Min | Predicted Wall | `--time-limit` | Min / Pred RSS | `--memory` | Pred / Decl VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Unit tests + ruff + records check (`cpujob`, 2 threads) | `5 s` | `10–20 s` | `3m` | `0.8 / 1.5 GiB` | `4G` | `0G` |
| 64-step GPU micro-benchmark (`compile`, `gpuscope`) | `35 s` | `90–140 s` | `10m` | `4.5 / 6.0 GiB` | `12G` | `24–28 / 29G` |
| Capped `v35` deciding training run (`<= 9 min` wall, `compile`) | `8 min` | `8.5–9.5 min` | `15m` | `4.5 / 6.0 GiB` | `12G` | `24–28 / 29G` |
| Standalone Gate Eval (`cap120k + ck=24`, SG k64/k128, H1, NP500, W1) | `15 min` | `20–25 min` | `40m` | `4.0 / 5.5 GiB` | `10G` | `14–17 / 18G` |

### Compliance & Zero-Exposure Contract
- **STRICTLY ZERO sealed `H2` access** (`data/splits/h2_frozen_20261127/` never touched).
- **100.000% V4 + Opaque-H2 Alias-Clean:** warm-started from `v34` (`ema_stage2a.pt`, `0` collisions against full `72,867`-key fixed-point H2 closure), trained strictly on `epoch_v2` (`306,710` clean owners) + `tanimoto_hard_ep2` + H2-embargoed `s3_fit`.
- **STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `in_library`.**

### 2026-12-07 Measured Results & Forensic Post-Run Audit

#### 1. Provenance & Invariants (`mlq 33873`, `33877`, `33889`)
- **Trained Checkpoint (`917` steps, `B=12`, `grad-ckpt`, `compile`, `mlq 33877`):** `runs/specuni/v35_unfrozen_xattn_s2a/ema_stage2a.pt` (`SHA-256: 7bd289fa4dcda5497ebcbd10dbcf310c21ac7e1c4cd862243f9b12b0c09ec625`).
- **Warm-Start Provenance:** `runs/specuni/v34_zeroce_peakdiff_s2a/ema_stage2a.pt` (`SHA-256: 2b18863cc689d31a236dc898ba9cbd605bb44b884a2c802dadf1180081e951ce`, `217/217` `forward_v5` tensors matched `Forward-v6b-v2-AliasClean`, `0` H2 alias-closure collisions across `epoch_v2` `306,710` owners, `tanimoto_hard_ep2`, and H2-embargoed `s3_fit`).
- **Invariants & Weight Movement:**
  - `PeakAtomCrossAttnV2` exact **`0.0 ULP`** permutation equivariance (`perm_max_abs_diff_h = 0.0`, `perm_max_abs_diff_duel = 0.0`), `fp16_k128_finite = true`.
  - Bottom-3 GNN layers + embeddings (`48` tensors): `frozen_bottom_gnn_max_diff = 0.0` (100% intact).
  - Top-3 GNN layers (`forward_v5.mol.layers.3..5`, `36` tensors): `top_gnn_max_diff = 0.002449`, `top_gnn_l2_delta = 0.707718` (verified gradient flow & adaptation).
  - `peak_atom_xattn`: `res_gate_h` mean abs `0.05 -> 0.042382`, `res_gate_duel` mean abs `0.05 -> 0.046117`.

#### 2. Standalone Gate Comparison vs `SpecUni v34-ZeroCE-PeakDiff` (`cap120k + chunk_k=24`)
| Panel / Metric | `v34-ZeroCE-PeakDiff` (`2acf02587`) | **`v35-Unfrozen-PeakXAttn` (`917st`)** | Delta (`v35 - v34`) |
|---|---:|---:|---:|
| **W1 Strict (`2,736`) `specuni_score`** | `0.43168` | **`0.43281`** | `+0.00113` NS (`CI95 [-0.00701, +0.00917]`) |
| — `W1 0%-CE masked (2,736)` | — | **`0.43569`** | `EnvNP 0%-CE = 0.48713` |
| — `W1 1-scan (n=757)` | `0.34190` | **`0.34809`** | **`+0.00619`** |
| — `W1 ce_absent (n=878)` | `0.40856` | **`0.41649`** | **`+0.00793`** |
| — `W1 1-scan & 0%-CE (n=435)` | `0.33284` | **`0.33930`** | **`+0.00646`** |
| — `W1 EnvNP / C2 / C3 / Disj` | `0.44229 / 0.55727 / 0.27096 / 0.42030` | `0.45384 / 0.55931 / 0.26646 / 0.41499` | **`+0.01155` / `+0.00204`** / `-0.00450` / `-0.00531` |
| — `W1 r_cross / s_duel` | `0.38308 / 0.48063` | `0.37302 / 0.45845` | `-0.01006 / -0.02218` |
| **H1-k128 (`0%-CE` Orbitrap) `score`** | `0.30837` | `0.30142` | `-0.00694` NS (`CI95 [-0.04779, +0.03430]`, `zeroce_drop 0.00000`) |
| — `H1 ll_fwd / r_cross / s_duel` | `— / 0.23642 / 0.36169` | `0.18931 / 0.23192 / 0.33973` | `— / -0.00450 / -0.02196` |
| **NP500-k128 `score` / `ll_fwd` / `r_cross` / `s_duel`** | `0.63276 / — / 0.61701 / 0.64261` | **`0.63628`** / **`0.61555`** / **`0.61711`** / `0.61624` | **`+0.00351`** NS / `—` / `+0.00010` / `-0.02637` |
| **Closed-Kuhn `k128` SwapGuard (`451/499`)** | `0.63203 / 0.09581 PASS / rho 0.04048` | `0.63555 / 0.10760 FAIL / rho 0.05455 / z -0.01310` | `perm +0.01179` (`ll_fwd 0.10431`, `r_cross 0.11277`, `s_duel 0.12983`) |
| **Closed-Kuhn `k64` SwapGuard (`451/499`)** | `0.64616 / 0.10795 FAIL / rho 0.04048` | `0.64243 / 0.12074 FAIL / rho 0.06506 / z -0.02523` | `perm +0.01279` (`ll_fwd 0.12718`, `r_cross 0.13200`, `s_duel 0.14753`) |
| **T4 FP16 Peak Alloc VRAM (`<= 8.0 GiB`)** | `4.249 / 4.099 GiB` | **`4.268 GiB` PASS** (`H1 4.250 / NP500 4.101 / W1 4.268`) | `+0.019 GiB` (`0` NaNs, `0` overflows) |

#### 3. Exact Failure Loci & Next-Step Diagnosis
1. **Failure Locus 1 (`s_duel` regression `-0.022` to `-0.026` across W1/H1/NP500):** `head_lr = 3e-4` (`2x` higher than `v34`'s `1.5e-4`) shocked the already-converged `v34` `duel_head` and `cross_layers` weights, while `l_shuf_batch_var` (`0.35`) penalized `score_perm` (containing `1.02 * s_duel_perm`) on top of `duel_null_weight = 1.0`.
2. **Failure Locus 2 (SwapGuard `perm` drift `+0.01179` on `k128`):** Unfreezing `forward_v5`'s fragment emission heads (`frag_set`, `item_out`, `obs`) drifted `ll_fwd_perm` from `0.09577` (`v34` frozen) to `0.10431` (`v35`), while `r_cross_perm` rose `0.10494 -> 0.11277`.
3. **Actionable takeaway for `v36`:** Keep `forward_v5` emission heads frozen (unfreeze ONLY `mol.layers.3..5`), set `head_lr_scale = 0.25` (`7.5e-5`) on warm-started `cross_layers`/`duel_head` while keeping fresh `peak_atom_xattn.` at `3e-4`, and mean-center `delta_z_duel` cleanly inside `SpecUniDuelHead`.

#### 4. Compute Telemetry
| Job (`mlq`) | Stage | Wall | GPU Power / Util | Peak VRAM / Anon RSS |
|---|---|---:|---:|---:|
| `33873` | 64-step micro-benchmark (`B=16`, `grad-ckpt`, cold compile) | `223.3 s` | `p90 452.1 W / max 478.2 W` (`230.3 W` incl. compile) | `30.39 GiB` / `5.7 GB` |
| `33877` | Capped `v35` deciding run (`917` steps, `B=12`, `grad-ckpt`, `compile`) | `512.9 s` (`8.55 m`, `2.35 st/s` steady) | **`400.4 W` mean / `433.7 W` p50 / `468.2 W` p90 / `488.0 W` max** (`86.3%` util) | `31.04 GiB` / `5.3 GB` |
| `33889` | Standalone Gate Eval (`SG k64/k128`, `H1`, `NP500`, `W1`, `cap120k`) | `1852.5 s` (`30.9 m`) | co-scheduled | `4.268 GiB` FP16 alloc / `4.3 GB` |
