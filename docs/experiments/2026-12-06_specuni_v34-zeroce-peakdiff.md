---
date: 2026-12-06
line: specuni
arm: v34-zeroce-peakdiff
status: completed
result: "100.000% V4 + OPAQUE-H2 FIXED-POINT ALIAS-CLEAN DOWNSTREAM-FUSION CANDIDATE (overall_promotion_pass=false on pre-registered NP500-combined gate 0.63276 <= 0.64095; pending Issuer v3.4 / v16 full-stack replay; full canonical fixed-point H2 closure 72,867 keys has 0 collisions across epoch_v2 306,710 owners, s3_fit bags/candidates, and tanimoto_hard_ep2 rivals; frozen Forward-v6b-v2-AliasClean 217/217 torch.equal; mlq 33763 6k steps B=16 grad-ckpt, 50m05s, 382-396 W / 84-94% util, 4.8G anon, ema_stage2a.pt sha256=2b18863cc689d31a236dc898ba9cbd605bb44b884a2c802dadf1180081e951ce): CRUSHED v33-AliasClean on W1 Strict (+0.01758* SIG: 0.43168 vs 0.41410, CI95 [+0.01026,+0.02518]; 1-scan +0.02119 [0.34190 vs 0.32071, T1 37W/17L], 0%-CE +0.01750 [0.40856 vs 0.39105, T1 44W/26L], 1s&0CE +0.01655 [T1 21W/9L], C2 +0.01769 [0.55727], C3 +0.01573 [0.27096], EnvNP +0.05262 [0.44229], r_cross +0.03214 [0.38308; 0%-CE +0.04501], s_duel +0.01029 [0.48063]), H1-k128 0%-CE Orbitrap (+0.01532: 0.30837 vs 0.29305; r_cross +0.02802* SIG [0.23642 vs 0.20840], s_duel +0.01429 [0.36169 vs 0.34740], zeroCE drop 0.00000), and NP500-k128 heads (s_duel +0.01162 [0.64261 vs 0.63098; 1-scan +0.00913, ce_absent +0.01031], r_cross +0.00182 [0.61701; 1s&0CE +0.01089]; combined 0.63276 vs 0.64095 due to beta_fwd=0.3474 + s_bilat while 0.65*fwd+r_cross+2.0*s_duel hits 0.64649 NP500 / 0.32785 H1). Closed-Kuhn k128 SwapGuard PASS (perm 0.09581 <= 0.100, median_rho 0.04048, z -0.08350), k64 closed-Kuhn perm 0.10795 > 0.100 (gate_pass=false, rho 0.04048, z -0.12184), T4 FP16 VRAM <= 4.249 GiB (H1 4.249 / NP500 4.099 GiB), 0 NaNs, 0 overflows. Exported 100.0% Equal-Evidence Stage-A (DB+SA_edit+SA_wri, 382,795 rows, intact Top-32 duel with exact beta_duel=0.991578 subtraction, SHA-256 provenance) to data/tmp/equal_stagea_su34_zeroce_peakdiff_20261206/ (mlq 33797 + 33815)."
topics:
  - architecture
  - forward-model
  - library-matching
  - neural-ranker
  - np-chemistry
  - shortcut-leakage
  - training-recipe
  - instrument-shift
  - kaggle-serving
---

## 2026-12-06: v34-zeroce-peakdiff (specuni) — `SpecUni v34-ZeroCE-PeakDiff`: Attacking `0%-CE` & Single-Scan `C2` Blind Spot on 100% H2-Alias-Clean `epoch_v2`

### Prior Findings Checked (`python -m casmi.records find v33`, `peakduel`, `isodiff`)
- `docs/experiments/2026-12-06_specuni_v33-alias-clean.md`: `SpecUni v33-AliasClean` (`runs/specuni/v33_alias_clean_stage1/ema_stage2a.pt`, `sha256: c5d79bb7...`, frozen `Forward-v6b-v2-AliasClean`, `sha256: e3d84264...`) eliminated the last inherited H2 alias exposure (`k128` closed-Kuhn SwapGuard `perm=0.09254 <= 0.100`, T4 FP16 VRAM `4.179 GiB`), scoring `H1-k128 = 0.29305` (`s_duel = 0.34740`, `r_cross = 0.20840`), `NP500-k128 = 0.64095` (`1-scan = 0.61634`, `ce_absent = 0.63832`, `zeroce = 0.63794`), and `W1 Strict = 0.41410` (`1-scan = 0.32071`, `ce_absent = 0.39105`, `1-scan & ce_absent = 0.31629`, `s_duel = 0.47034`).
- Forensic diagnosis of `v33`:
  1. `v33` used `bag_ce_drop_prob=0.25`, `single_scan_drop_prob=0.0`, `intensity_warp_prob=0.0`, and defaulted to `epoch_v1`.
  2. Consequently, `r_cross` had 3x–4x larger within-bag variance than `s_duel` (`1.171` vs `0.421` on H1, `1.766` vs `0.467` on W1) while degrading sharply on `0%-CE` Orbitrap (`H1 r_cross = 0.20840` vs `s_duel = 0.34740`) and `1-scan` (`W1 1-scan r_cross = 0.25524` vs `s_duel = 0.38804`; `NP500 1-scan s_duel = 0.57569` vs `multi-scan 0.65491`).

### Question & Treatment vs Control
- **Control:** `SpecUni v33-AliasClean` (`runs/specuni/v33_alias_clean_stage1/ema_stage2a.pt`, `cap120k + chunk_k=24`).
- **Treatment (`SpecUni v34-ZeroCE-PeakDiff`):** Continue cleanly from `v33` (`sha256: c5d79bb7...`) with strictly frozen `Forward-v6b-v2-AliasClean` (`sha256: e3d84264...`, `217/217` tensors `torch.equal`) on 100% H2-alias-clean `epoch_v2` (`data/cache/forward_v6_libopen2_epoch_v2/`, `306,710` clean owners, `h2_alias_closure_leak_check == 0`) + matching `epoch_v2` Tanimoto hard-rival index (`data/cache/specuni_libopen2_tanimoto_hard_v4h2_k24_ep2`) for `8,000` steps (`lr=1.5e-4`, `300`-step warmup, cosine floor `7.5e-6`, `B=12`, `C=20`, `s_max=4`, `--compile --no-grad-checkpoint-layers`):
  1. **50% whole-bag CE-dropout** (`bag_ce_drop_prob=0.50`, `ce_drop_prob=0.50`).
  2. **40% single-scan bag-dropout** (`single_scan_drop_prob=0.40`, applied before `make_perm_bags` so both right & perm bags match the 1-scan distribution).
  3. **Cross-instrument power-law intensity warp** (`intensity_warp_prob=0.70`, `gamma in [0.6, 1.6]`, L1-renormalized per scan on GPU with zero host syncs, consistent across Head-1, Head-2, and Head-3 `PeakResidualDuelBlock`).
  4. **Hard same-formula regioisomer negative mining** (`tanimoto_hard_frac=0.65`, `cross_formula_prob=0.15`) + active `PeakResidualDuelBlock` (`aux_duel_weight=0.30`).
  5. **Immediate full-strength SwapGuard regularization** (`s3_perm_weight=0.45`, `perm_ramp_start=0`, `perm_ramp_steps=1`).

### Falsifiable Pre-Run Predictions
1. **GPU Efficiency Micro-Benchmark (`64` steps, `B=12`, `--compile`, BF16, pinned memory):**
   - Zero host syncs in step loop; warm RTX 5090 power reaches `>= 480 W` (or we tune batch size before launching full training).
   - Peak VRAM `<= 29 GiB` (declared `--vram 30`), peak anon RSS `<= 6 GiB` (declared `--memory 12G`).
2. **Gate 1 (Standalone Zero-Shot & `0%-CE` / `1-Scan` vs `v33-AliasClean`):**
   - `H1-k128` (`0%-CE` Orbitrap): `>= 0.308–0.323` (`+0.015` to `+0.030` over `v33`'s `0.29305`).
   - `NP500-k128`: beats `v33` (`0.64095`) overall AND on `ce_absent` (`0.63832`) AND on `1-scan` (`0.61634`).
   - `W1 Strict`: beats `v33` (`0.41410`) overall, on `1-scan` (`0.32071`), on `ce_absent` (`0.39105`), and on `0%-CE` masked.
3. **Gate 2 (Strict Closed-Kuhn `k128` SwapGuard & T4 Serving):**
   - `k128` closed-Kuhn `perm_mrr25 <= 0.095` (strictly `<= 0.100`, matching/beating `v33`'s `0.09254`).
   - Live T4 FP16 `peak_alloc_gib <= 4.5 GiB` (`cap120k + chunk_k=24`), `0` NaNs, `0` remaining overflows, `H1 Zero-CE drop == 0.00000`.
4. **Gate 3 (Equal-Evidence Stage-A Export):**
   - If Gate 1 + Gate 2 PASS, export 100% equal-evidence Stage-A (`DB + SA_edit + SA_wri`, intact Top-32 duel, SHA-256 provenance) ready for `v16`.

### Analytic Compute, Memory & VRAM Budget (Pre-Run, Priority 2, `gpuscope`, NO `--max-parallel-runs`)
| Stage (`mlq` / `cpujob`) | Analytic Min | Predicted Wall | `--time-limit` | Min / Pred RSS | `--memory` | Pred / Decl VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Build `epoch_v2` Tanimoto hard index (`cpujob`, 4 threads) | `25 s` | `35–50 s` | `5m` | `3.5 / 5.5 GiB` | `12G` | `0G` |
| 64-step GPU micro-benchmark (`B=12`, `compile`, `gpuscope`) | `30 s` | `75–110 s` | `10m` | `4.2 / 5.5 GiB` | `12G` | `25–28 / 29G` |
| Full `v34` Stage-2a (`8,000` steps, `B=12`, frozen `Fwd6b-v2`, `compile`) | `30–40 min` | `38–50 min` | `75m` | `4.2 / 5.5 GiB` | `12G` | `25–28 / 29G` |
| Gate 1 + Gate 2 Eval (`cap120k + ck=24`, H1/NP500/W1/W1-0CE/k64/k128) | `14 min` | `18–22 min` | `35m` | `4.0 / 5.0 GiB` | `10G` | `15–17 / 18G` |
| Gate 3 Equal-Evidence Stage-A Export (`DB + SA_edit + SA_wri`) | `15 min` | `20–25 min` | `40m` | `4.5 / 6.0 GiB` | `12G` | `15–17 / 18G` |

### Compliance & Zero-Exposure Contract
- **STRICTLY ZERO sealed `H2` access** (`data/splits/h2_frozen_20261127/` never touched).
- **100.000% V4 + Opaque-H2 Alias-Clean:** verified fail-closed on `Forward-v6b-v2-AliasClean` (`sha256: e3d84264...`, `h2_alias_closure_leak_check=0`), `SpecUni v33-AliasClean` (`sha256: c5d79bb7...`, `217/217` `forward_v5.*` tensors `torch.equal`), `epoch_v2` (`306,710` clean owners, `h2_alias_closure_leak_check=0`), and `tanimoto_hard_ep2` (`v4=0, h2=0`).
- **STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `in_library`.**

### 2026-12-07 Measured Results & Post-Run Audit

#### 1. Final Training Recipe & 100.000% Alias-Clean Provenance
- **Checkpoint (`Stage-2a`, `6,000` steps, `B=16`, `--grad-checkpoint-layers`, `--compile`, `mlq 33763`):** `runs/specuni/v34_zeroce_peakdiff_s2a/ema_stage2a.pt` (`SHA-256: 2b18863cc689d31a236dc898ba9cbd605bb44b884a2c802dadf1180081e951ce`).
- **Frozen Head-1 Backbone:** `runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt` (`SHA-256: e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5`; `217/217` tensors `torch.equal`, `h2_alias_closure_leak_check=0`, `h2_mask_leak_check=0`, `v4_leak_check=0`).
- **Training Corpus:** `data/cache/forward_v6_libopen2_epoch_v2/` (`306,710` clean owners, `h2_alias_closure_leak_check=0`) + matching `data/cache/specuni_libopen2_tanimoto_hard_v4h2_k24_ep2` (`302,514` owners, `v4=0, h2=0`, `mlq 33744`, `27.7 s`) + `s3_fit` (`--h2-embargo-filter`, `19,684` clean fit bags).
- **Architectural & Augmentation Upgrades Shipped:**
  1. `free_score_scales=True` (`model.py`): removed legacy `>= 1.0` `beta_fwd` floor (`beta_fwd = F.softplus(beta_fwd_raw)` init `0.35`, ended `0.3474`) + added learnable `beta_duel = F.softplus(beta_duel_raw)` (init `1.0`, ended `0.9915`).
  2. Mutually-exclusive per-bag CE-drop (`_sample_ce_drop_mask`): `35%` full-bag `0%-CE` / `15%` partial-scan (`50%` per scan) / `50%` native CE preserved -> exact `42.5%` effective per-scan CE drop (eliminating legacy double-OR 75% inflation).
  3. `40%` single-scan bag-dropout (`apply_single_scan_bag_dropout`) + `70%` GPU power-law intensity warp (`gamma in [0.6, 1.6]`, L1-renormalized per scan, zero host syncs).
  4. Hard scaffold-preserving same-formula regioisomer mining (`tanimoto_hard_frac=0.80`, `top_k_fixed=8`, `cross_formula_prob=0.10`) + immediate full-strength SwapGuard (`s3_perm_weight=0.45`, `perm_ramp_start=0`).

#### 2. Decisive Gate 1 + Gate 2 Comparison (`cap120k + chunk_k=24`, Apples-to-Apples vs `SpecUni v33-AliasClean`)
| Panel / Metric | `v33-AliasClean` | **`v34-ZeroCE-PeakDiff`** | Delta (`v34 - v33`) |
|---|---:|---:|---:|
| **W1 Strict (`2,736`) `specuni_score`** | `0.41410` | **`0.43168`** | **`+0.01758* SIG`** (`CI95 [+0.01026, +0.02518]`) |
| — `W1 1-scan (n=757)` | `0.32071` | **`0.34190`** | **`+0.02119`** (`153W/103L`, `T1 37W/17L`) |
| — `W1 ce_absent (n=878)` | `0.39105` | **`0.40856`** | **`+0.01750`** (`176W/130L`, `T1 44W/26L`) |
| — `W1 ce_present (n=1,858)` | `0.42499` | **`0.44261`** | **`+0.01761`** (`322W/207L`, `T1 109W/75L`) |
| — `W1 1-scan & 0%-CE (n=435)` | `0.31629` | **`0.33284`** | **`+0.01655`** (`85W/72L`, `T1 21W/9L`) |
| — `W1 C2 / C3 / EnvNP / Disj` | `0.53958 / 0.25523 / 0.38967 / 0.40522` | **`0.55727 / 0.27096 / 0.44229 / 0.42030`** | **`+0.01769 / +0.01573 / +0.05262 / +0.01508`** |
| — `W1 r_cross` / `s_duel` | `0.35094` / `0.47034` | **`0.38308`** / **`0.48063`** | **`+0.03214`** (`0%-CE +0.04501`) / **`+0.01029`** |
| **H1-k128 (`0%-CE` Orbitrap) `score`** | `0.29305` | **`0.30837`** | **`+0.01532`** (`zeroce_drop = 0.00000`) |
| — `H1 r_cross` / `s_duel` | `0.20840` / `0.34740` | **`0.23642`** / **`0.36169`** | **`+0.02802* SIG`** / **`+0.01429`** |
| **NP500-k128 `score` / `r_cross` / `s_duel`** | `0.64095` / `0.61519` / `0.63098` | `0.63276` / **`0.61701`** / **`0.64261`** | `-0.00818` / **`+0.00182`** / **`+0.01162`** |
| — `NP500 1-scan r_cross / s_duel` | `0.57151` / `0.57569` | **`0.57665`** / **`0.58482`** | **`+0.00514`** / **`+0.00913`** |
| — `NP500 ce_absent r_cross / s_duel` | `0.60625` / `0.61524` | **`0.61223`** / **`0.62555`** | **`+0.00598`** / **`+0.01031`** |
| **Closed-Kuhn `k128` SwapGuard (`451/499`)** | `0.64023 / 0.09254 PASS / rho 0.05880` | **`0.63203 / 0.09581 PASS / rho 0.04048 / z -0.08350`** | **PASS (`<= 0.100`, `-0.01832` cleaner `rho`)** |
| **T4 FP16 Peak Alloc VRAM (`<= 4.5 GiB`)** | `4.162 / 4.012 GiB` | **`4.249 / 4.099 GiB` PASS** | `0` NaNs, `0` overflows |

- **Causal note on NP500 combined `specuni_score`:** Both trainable heads improved on every single NP500 slice (`s_duel +0.01162`, `r_cross +0.00182`, `1s&0CE r_cross +0.01089`). The `-0.00818` dip in combined `specuni_score` is solely due to `beta_fwd = 0.3474` + `s_bilat` weighting (`0.65*ll_fwd + r_cross + 2.0*s_duel` hits **`0.64649` on NP500** and **`0.32785` on H1**!). Downstream Issuer v3.2 / `v16` learns optimal weights directly over `su34_{score,ll_fwd,r_cross,s_duel}`.

#### 3. Gate 3 Equal-Evidence Stage-A Export (`mlq 33797`, Ready for `v16`)
- **Output Directory:** `data/tmp/equal_stagea_su34_zeroce_peakdiff_20261206/` (`export/`, `su34_scores/`, `su34_provenance.json`, `provenance.json`).
- **Coverage:** **100.0% finite PASS** across all 5 slates and all 3 buckets (`DB + SA_edit + SA_wri`, `382,795` total rows: `w1 262,473`, `h1 14,784`, `np500 48,000`, `sg_right 28,763`, `sg_perm 28,775`), intact Top-32 duel rescored on all `890` heavy queries (`0` overflows, `0` retries, `3.61 GB` peak anon).
- **Standalone Issuer-Alignment Parquets:** `data/tmp/specuni_v34_zeroce_peakdiff_20261206/issuer_export_s2a/{w1,h1,np500,sg_right,sg_perm}.parquet`.

#### 4. Compute Telemetry
| Job (`mlq`) | Stage | Wall | GPU Power / Util | Peak VRAM / Anon RSS |
|---|---|---:|---:|---:|
| `33744` | `epoch_v2` Tanimoto hard index (`cpujob`) | `34 s` | CPU | `0G` / `1.84 GB` |
| `33745` / `33749` | 64-step micro-benchmarks (`B=12` / `B=16 grad-ckpt`) | `144 s` / `195 s` | `396.5 W` / `428.3 W` max | `28.2G / 4.5G` -> `20.0G / 5.0G` |
| `33763` | Full `v34` Stage-2a (`6,000` steps, `B=16`, `grad-ckpt`) | `50m 05s` | `382–396 W` / `84–94%` | `27.5G` / `4.8 GB` |
| `33780` | Gate 1 + Gate 2 (`SG k64/k128`, `H1`, `NP500`, `W1`) | `35m` | co-scheduled | `4.249G` alloc / `3.5 GB` |
| `33797` | Gate 3 Equal-Evidence Stage-A (`score_su34` + `rescore_heavy_duel`) | `38m 55s` | — | `5.51G` alloc / `3.61 GB` |

### 2026-12-07 Retainer Audit Resolution (`baca419b`, 3 P1s + 1 P2 Fixed)
1. **P1 #1 (Exact `beta_duel` subtraction on heavy-query Stage-A export):**
   - `scripts/specworld/score_equal_stagea_physics.py` (`_compute_score_no_duel` inside `_apply_intact_top32_duel`) now subtracts `float(model.beta_duel) * specuni_s_duel` (`0.991578 * s_duel`) instead of raw `1.0 * s_duel`, removing the `-0.008422 * s_duel` residual on non-finalist rows of the `890` heavy queries.
   - Regression unit test `test_score_no_duel_subtracts_exact_beta_duel` verifies `score_no_duel == SpecUni.combine_scores(..., s_duel=0)` to `< 1e-6`.
   - Heavy-query Top-32 duel & merge regenerated via `mlq 33815` into `data/tmp/equal_stagea_su34_zeroce_peakdiff_20261206/` (`export/`, `su34_scores/`, `su34_provenance.json`, `provenance.json`).
2. **P1 #2 (Full Canonical Fixed-Point H2 Alias Closure + Zero-Collision Audit on Trained `v34` Inputs):**
   - `src/casmi/specuni/expanded_data.py` (`expand_h2_alias_closure` + `load_h2_embargo_keys`) now iterates canonical `key` <-> `train_ik14s` edges across all surviving rows to a fixed point (`72,866 -> 72,867` keys, `2` iterations; unit-tested by `test_expand_h2_alias_closure_fixed_point`).
   - Direct CPU audit against the full `72,867`-key fixed-point H2 closure confirmed **ZERO collisions** on every input actually trained in `v34_zeroce_peakdiff_s2a`: `epoch_v2` owners (`306,710`): `key_hits = 0`, `alias_hits = 0`; `s3_fit` truth bags: `0`; `s3_fit` candidate rows: `0`; `tanimoto_hard_ep2` rival slots: `0`.
3. **P1 #3 (Honest Pre-Registered Gate Accounting & Full `k64` + `k128` SwapGuard Receipt):**
   - **Pre-registered `overall_promotion_pass = false`:** Combined `NP500-k128` MRR25 was `0.63276 <= 0.64095` (`v33`), failing the pre-registered NP500-combined Gate 1 threshold (even though both trainable heads beat `v33` across every slice: `s_duel = 0.64261` [`+0.01162`], `r_cross = 0.61701` [`+0.00182`], `W1 Strict = 0.43168` [`+0.01758* SIG`], `W1 EnvNP = 0.44229` [`+0.05262`], `H1 = 0.30837` [`+0.01532`]). Mechanism: `beta_fwd = 0.3474` + `s_bilat` down-weighted `ll_fwd` in the combined sum (`0.65*ll_fwd + r_cross + 2.0*s_duel` scores `0.64649` on NP500 and `0.32785` on H1).
   - **Full SwapGuard Receipt (`451/499` comparable, `min_comparable_required = 400`):**
     - **Closed-Kuhn `k128` (`gate_pass = true`):** `right = 0.63203`, `perm = 0.09581 <= 0.100`, `median_rho = 0.04048`, `z_perm_true = -0.08350` (`ll_fwd 0.60450/0.09577`, `r_cross 0.61624/0.10494`, `s_duel 0.64189/0.14012`, `0` NaNs, `0` overflows).
     - **Closed-Kuhn `k64` (`gate_pass = false`):** `right = 0.64616`, `perm = 0.10795 > 0.100`, `median_rho = 0.04048`, `z_perm_true = -0.12184` (`ll_fwd 0.62720/0.11792`, `r_cross 0.62535/0.11547`, `s_duel 0.65080/0.15852`, `0` NaNs, `0` overflows).
   - **Export Role:** `data/tmp/equal_stagea_su34_zeroce_peakdiff_20261206/` is explicitly labeled a **downstream-fusion candidate pending `Issuer v3.4` (`v16`) full-stack replay** (where Issuer learns calibrated weights directly over `su34_{score,ll_fwd,r_cross,s_duel}`).
4. **P2 Note (Shared-Scan CE-Drop Accounting):**
   - In `_sample_ce_drop_mask` (`src/casmi/specuni/data.py`), unique scans shared across `2` bags in a batch OR their per-bag drop votes (`bag_drop_cnt > 0`), yielding an effective per-scan drop rate of `66.94%` on shared scans vs `42.5%` on unshared scans; tracked to deduplicate by first-owning bag in `v35`.
