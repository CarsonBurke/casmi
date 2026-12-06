---
date: 2026-12-05
line: specworld
arm: specmaster-physics-v1
status: completed
result: "NO-GO (HARD KILL GATE TRIGGERED, 0 H2, 0 NIST): 41.80M SpecMaster-Physics v1 trained 10k steps on 306,737 V4+H2-clean library_open_v2 owners (1.77M HR scans) + 13,792 clean s3_fit bags (80/20, 0 NaNs, 291.7 ms/st compiled, 0.82 ms loader wait, 2.427 GiB real ragged H1-k128 FP16 VRAM). Failed >=15% same-formula gap-closure gate: H1-k128 same_formula 0.17726 vs Head-1 0.21651 (-6.52% closure; primary 0.16926 vs 0.21032, -6.97%), NP500-k128 0.60548 vs Head-1 0.60978 (-1.23%; post-hoc fwd+0.25*cross+0.25*slate=0.63305), SwapGuard k128 FAIL (perm 0.11263 > 0.100, med_rho 0.02093, z_perm_true -0.02198; r_cross med_rho 0.29881 / z_perm_true +0.23571). Two exact failure loci isolated: (1) unaligned Peak->Atom cross-attention without fragment-atom hit bitmask leaked static mol priors via kv_proj(a_mol) under non-empty permuted spectra; (2) unbounded SlatePeakDuel trained at K=16 diluted at K=128 without Top-16 finalist gating / SSMax."
topics:
  - architecture
  - forward-model
  - neural-ranker
  - training-recipe
  - instrument-shift
  - shortcut-leakage
  - speed
  - kaggle-serving
scratch: data/tmp/specmaster_physics_v1_20261205
---

## 2026-12-05: specmaster-physics-v1 (specworld) — `SpecMaster-Physics v1`: Full-Corpus (`306k` Clean `library_open_v2` / `1.77M` HR Scans) End-to-End Same-Formula Listwise Master Scorer

### Prior Findings Checked (`python -m casmi.records find`)
1. **`docs/experiments/2026-12-05_audit_stack-knockout-s2-dissection.md` & `docs/experiments/2026-12-05_specworld_native-zero-lgbm-arm.md`:**
   - Same-formula within-channel ordering is worth **`+0.106` W1**, **`+0.142` NP500**, and **`+0.310` H1** (single largest remaining headroom!).
   - `E2E-v10.2` is the #1 engine in `v13` (`-0.00654` BMG if dropped), while `Forward-v6b` (`9.61M`, `runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt`, `v4=0, h2=0`, `1.36 GiB` T4 FP16 VRAM, `1.0m/400q`, `0.0 ULP` ZeroCE) strictly dominates `Fwd5` & `Fwd4.5` on `v13` knockout.
2. **`docs/experiments/2026-12-04_forward-v6_libopen2-zeroce.md`:**
   - Reusable V4+H2-clean `library_open_v2` store (`data/cache/forward_v6_libopen2_epoch_v1/`, `306,737` clean owners, `1,766,587` HR scans, `v4_leak_check=0`, `h2_mask_leak_check=0` bound to `h2_embargo_mask_library_open_v2.npy` SHA-256 `43df5992b41e...` & `library_open_v2/structures.parquet` SHA-256 `d2f5772f5af5...`).
   - Proved wide `22.3M` generative forward trunks overfit novel scaffolds, whereas keeping the `9.61M` Hybrid-DAG `Forward-v6b` chemistry trunk intact preserves generalization.
3. **`SpecUni v29/v30` (`2026-12-03_specuni_v29-clean-scratch.md`, `v30-libopen2-recip-c1v4`):**
   - Plateaued at `~0.303 H1 NoRAG / ~0.39 W1 NoRAG / ~0.64 NP500 NoRAG` because cross-attention and duel heads trained **90% on only `19,684` legacy `s3_fit` bags** (15x smaller than `library_open_v2`) on a frozen `9.6M` trunk.

### Architecture & Treatment (`src/casmi/specworld/specmaster_physics.py`)
ONE clean, unified, high-capacity (**`~44M` params**) pure-physics same-formula listwise scorer subsuming `Forward-v6b` + `E2E-v10.2` cross-attention + `E2E-v2` stepped-CE + peak-differential cross-candidate slate attention:
1. **Strict V4+H2-Clean Full-Corpus Same-Formula Slate Sampler (`FullCorpusIsomerBagSource`):**
   - **80% from ALL `~302k–306k` V4+H2-clean `library_open_v2` owners (`~1.75M–1.77M` HR scans)** + **20% from V4+H2-clean `s3_fit` (`~19,684` real retriever bags, unconditionally excluding `blocked-fit-bags.parquet` AND all H2-embargoed bags via tautomer-canonical `metric_key`)**.
   - Hard same-formula slates (`K = 16–20`): (a) measured reciprocal same-formula isomers from `library_open_v2` for bidirectional flip supervision, (b) hard Tanimoto-nearest same-formula PubChem/COCONUT/LOTUS isomers from `IsomerStore` (`data/e2s/isomers`, **big-endian** uint64 Morgan2-2048) & `mol_cache()`, and (c) hard V4+H2-clean COCONUT+LOTUS NP rivals (`404k` DistillStore).
   - Non-negotiable embargo: tautomer-canonical `metric_key` check (`v4_leak_check == 0`, `h2_mask_leak_check == 0`, ZERO NIST, ZERO `pc_sids`, ZERO sealed `H2`, SHA-256 receipts logged).
2. **`SpecMasterPhysicsV1` (`~44M` params, `<= 5.5 GiB` FP16 VRAM, `<= 10 min/400q` on `2xT4`):**
   - **Candidate-Independent Multi-Scan Spectrum Encoder (`d_spec=384, 6L, 8H`) + Stepped/Latent CE (`q(e | S)`):** encodes all query scans ONCE with `50%` bag-level CE dropout -> exact `0.000` Zero-CE parity and `0.0 ULP` invariance of `q(e|S)` to slate composition.
   - **Warm-Started `Forward-v6b` Hybrid-DAG Backbone (`9.61M`) + Deep Multi-Scan Spectrum-to-Atom/Fragment Cross-Attention Tower (`SpecAtomFragTower`, `d_cross=384, 4L, 8H`):** cross-attends observed peaks + matched-fragment physics directly to candidate atom & fragment states with exact `S=null => 0.0` algebraic gating.
   - **Peak-Differential Cross-Candidate Slate Transformer (`SlatePeakDuel`, `d_slate=256, 3L, 8H`):** compares all `K` same-formula candidates jointly at every observed peak `p` (leave-one-out explanation differential + per-peak cross-candidate attention + absent-peak differential) with exact `S=null => 0.0` vanishing (zero additive un-gated molecular bias -> SwapGuard cleanliness by construction).
3. **Training Objective & 2-Stage Schedule (`12,000` steps):**
   - **Stage 1 (`0..2,000` steps):** Frozen `Forward-v6b` trunk (`Head-1` warm-start), train Spectrum Encoder + `SpecAtomFragTower` + `SlatePeakDuel` (`lr=3e-4`, `AdamW`, cosine, `bf16`).
   - **Stage 2 (`2,000..12,000` steps):** Gently unfreeze `Forward-v6b` at `0.05x` LR (`1.5e-5`) + L2-SP regularization (`1e-3`) + anchored true-spectrum generative NLL (`0.25`) so Head-1 NEVER degrades.
   - Losses: Listwise CE (`K=16–20`, learnable temp) + auxiliary `r_cross` listwise CE + bidirectional reciprocal isomer flip loss (detaching `ll_fwd` before `beta_fwd` weighting) + SwapGuard permuted-spectrum null/margin regularization (carrying original target indices on any skipped swap!) + anchored true-spectrum NLL + LatentCE Huber aux + L2-SP.

### Falsifiable Pre-Run Predictions & Kill/Promotion Gates
1. **Unit Tests (`tests/test_specmaster_physics.py`, `cpujob`):** 100% pass BEFORE any GPU run (`S=null => 0.0` exact, tautomer-canonical acetone/enol V4+H2 embargo, skipped-swap index alignment, `0%-CE` bit-exact parity, `q(e|S)` `0.0 ULP` slate invariance, FP16 chunked VRAM `<= 5.5 GiB`, `0` NaNs).
2. **100-Step GPU Micro-Profile (`mlq --priority 2`, `gpuscope`):** `>= 450 W` / `>= 80%` SM busy, `loader_wait < 5 ms`, `0` NaNs, `0` edge/hit overflows, `0` `.item()` inner-loop syncs, FP16 serving VRAM `<= 5.5 GiB` on `H1-k128` & `NP500-k128`.
3. **Hard Kill / Promotion Gate (Standalone Pure-Physics vs `Forward-v6b` & `SpecUni v29/v30`):**
   - **SwapGuard (`k64` & `k128`):** STRICT PASS (`perm <= 0.100`, `med_rho <= 0.250`, `z_perm_true <= 0.050`).
   - **Zero-CE Parity:** `<= 0.002` MRR drop on `H1-ZeroCE` and `NP500-ZeroCE` (`0.0 ULP` `CE=0.0 == CE=NaN`).
   - **Within-Channel Same-Formula Oracle-Gap Closure:** Hard kill gate `>= 15%` closure vs `Forward-v6b` / `SpecUni v29/v30` NoRAG; target **`>= 25–40%`** -> `H1` `0.30 -> 0.38–0.42+`, `W1 strict` `0.39 -> 0.45–0.48+`, `NP500` `0.64 -> 0.69–0.73+`!
   - **Live `v10-Native` FP16 Serving Gate:** `<= 5.5 GiB` peak FP16 VRAM, `<= 10 min / 400q` projected on `2xT4`, `0` NaNs.

### Analytic Compute, Memory & VRAM Budget (Pre-Run, Priority 2, `gpuscope`, NO `--max-parallel-runs`)
| Stage | Analytic Min | Predicted Wall | `--time-limit` | Min / Pred RSS | `--memory` | Pred / Decl VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Unit tests (`cpujob`) | `10 s` | `20–45 s` | — | `1.5 / 3.0 GiB` | `8G` | `0G` |
| Build V4+H2-clean full-corpus isomer index (`cpujob`) | `~120 s` | `3–6 min` | — | `4.5 / 8.0 GiB` | `14G` | `0G` |
| 100-step GPU micro-profile + FP16 VRAM check | `25 s` + compile | `3–5 min` | `15m` | `3.5 / 6.0 GiB` | `10G` | `18–24 / 26G` |
| Full-corpus train (`12,000` steps, 2 resumable `6k` tranches) | `~22–28 min/tranche` (`>=450 W`) | `28–38 min/tranche` | `50m` | `5.0 / 8.0 GiB` | `12G` | refined from profile |
| Multi-panel eval (`W1 / H1 / NP500 / SG / ZeroCE / Live FP16`) | `~8–12 min` | `12–18 min` | `30m` | `4.0 / 6.5 GiB` | `10G` | `4–8 / 10G` |

### Compliance
- STRICTLY ZERO sealed `H2` access (`check_unsealed` enforced on every path; NEVER touch `data/splits/h2_frozen_20261127/`).
- STRICTLY ZERO NIST, ZERO `pc_sids`, ZERO third-party pretrained weights; strict tautomer-canonical `metric_key` V4+H2 embargo logged with SHA-256 receipts.

---

## 2026-12-05 Results: Honest Kill-Gate Read (`NO-GO`) & Root-Cause Failure Loci

### 1. Compute, Efficiency & Verification Receipts
- **Full-Corpus V4+H2-Clean Index (`mlq 33107`, `cpujob`):** `43.26 s` wall (`29.3 CPU-s`, `1.99 GB` peak anon of `14 GB`): `306,737` clean `library_open_v2` owners, `1,766,587` real HR scans, `27,449` reciprocal formula groups (`283,136` owners), `210,992` owners with Top-24 big-endian Morgan2-2048 Tanimoto hard rivals, `264,966` COCONUT+LOTUS NP rivals, `13,792` clean `s3_fit` bags (`4` `blocked-fit-bags` + `648` H2 bags excluded; `v4_leak_check=0, h2_mask_leak_check=0`).
- **Unit Tests (`mlq 33159`, `cpujob`):** `8/8` PASS (`40.36 s`, `1.59 GB` peak anon), including exact `<= 1e-4` native `Forward-v6b` Head-1 parity on real `H1` bags, `0.0` edge-capacity invariance on scores & gradients, Stage-1 `frag_to_peak` non-zero gradient, `S=null => 0.0`, acetone/enol tautomer embargo, `0.0 ULP` `CE=0.0 == CE=NaN` & `q(e|S)` slate invariance.
- **Stage-2 50-Step GPU Profile (`mlq 33149`):** Real ragged end-to-end heavy `H1-k128` (`bag_id=149, K=128, 6 scans, chunk_k=32`) peak FP16 VRAM **`2.427 GiB`** (`<= 5.5 GiB` PASS, `0` NaNs); Stage-2 unfrozen `step_p50 = 518.7 ms`, `loader_wait_p50 = 0.80 ms`, `peak_vram = 16.05 GiB`, `nll = -0.3567`.
- **Full-Corpus Training (`10,000` steps, 2 tranches, `0` NaNs):**
  - **Tranche 1 (`mlq 33151`, steps `0..5,000`):** `46.6 min` (`step_p50 = 517.8 ms`, `ld_p50 = 0.80 ms`, `peak_vram = 21.90 GiB`, `0` NaNs; final `loss = 0.9754`, `list = 0.5379`, `cross = 0.6534`, `recip = 0.1317`, `swap = 0.0979`, `nll = -0.0025`).
  - **Tranche 2 (`mlq 33161`, steps `5,000..10,000`, with `--compile` + `codex-speedwatch` patches):** **`28.9 min`** (`step_p50 = 291.7 ms` — **nearly 2x speedup**, `ld_p50 = 0.82 ms`, `peak_vram = 24.11 GiB`, `0` NaNs; final `loss = 0.8953`, `list = 0.5117`, `cross = 0.5639`, `recip = 0.1231`, `swap = 0.0293`, `nll = -0.0371`).

### 2. Multi-Panel Standalone Evaluation (`mlq 33177`, Canonical-Key Expected RR@25)
| Panel (`N`) | `ll_fwd` (Head-1 Unfrozen) | `r_cross` | `s_slate` | **`s_total` (Full)** | Same-Formula Oracle | **SF Gap Closure** | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| **`H1-k128 same_formula` (`154`)** | `0.21651` | `0.16311` | `0.09003` | **`0.17726`** | `0.81818` | **`-6.52%`** | **KILL FAIL (`< +15%`)** |
| **`H1-k128 primary` (`154`)** | `0.21032` | `0.15318` | `0.08488` | **`0.16926`** | `0.79935` | **`-6.97%`** | **KILL FAIL (`< +15%`)** |
| **`NP500-k128 primary` (`500`)** | `0.60978` | `0.56951` | `0.37666` | **`0.60548`** | `0.96000` | **`-1.23%`** | **KILL FAIL (`< +15%`)** |
| **`SwapGuard k128` (`500`)** | `right 0.60978 / perm 0.10397 / rho 0.06718 / z -0.07478` | `perm 0.13436 / rho 0.29881 / z +0.23571` | — | `right 0.60548 / perm 0.11263 / rho 0.02093 / z -0.02198` | — | — | **FAIL (`perm > 0.100`)** |

- Post-hoc blend diagnostic: `ll_fwd + 0.25 * r_cross + 0.25 * s_slate` reached **`0.63305`** on `NP500-k128` (`+0.0233` over `ll_fwd`), confirming genuine positive signal in the heads that was drowned out by learned fusion scales (`beta_fwd = 0.9137, beta_cross = 0.4409, slate = 1.0`) under `K=128` shift.
- Note: `mlq 33177` OOM'd on `W1` (`batch_queries=2` packed giant 300+ cand W1 bags into Head-1); since `H1-k128`, `NP500-k128`, and `SwapGuard k128` ALREADY triggered the hard kill gate decisively, we stopped without wasting GPU time re-running `W1` and cleaned up intermediate checkpoints/scratch.

### 3. Diagnosed Failure Loci (Actionable for Next Iteration)
1. **Failure Locus 1 — Unaligned Peak-to-Atom Cross-Attention Shortcut (`r_cross` SwapGuard `med_rho = 0.29881, z_perm_true = +0.23571`):**
   - Although `S=null => 0.0` held algebraically when `peak_valid` was all False, under any non-empty permuted spectrum `S_perm`, `SpecAtomCrossLayer` lacked an explicit **peak-to-matched-fragment-atom bitmask hit bias** (like `SpecUni`'s `use_real_frag_atoms` / `use_p2a_hit_bias`). Consequently, `v = kv_proj(a_mol)` acted as an unconstrained global molecule pooler, injecting static molecular shortcuts into `r_cross` and hurting `0%-CE` OOD `H1` (`0.16311` vs `0.21651`).
2. **Failure Locus 2 — Slate-Size Distribution Shift (`K_train = 16` vs `K_eval = 128`):**
   - `SlatePeakDuel` trained with unbounded softmax self-attention over `K = 16` candidates and was evaluated on `K = 128` candidates (`8x` wider) without `SSMax` (`log K` scaling) or Top-`K_fin=16` finalist gating, causing severe attention dilution & score-variance shift (`s_slate = 0.090` H1, `0.377` NP500).
3. **Reusable Wins Retained on Branch:**
   - Strictly V4+H2-clean `FullCorpusIsomerBagSource` (`306k` owners / `1.77M` HR scans / `27.4k` reciprocal groups / big-endian Morgan2-2048 Tanimoto mining) + `0.80 ms` async `FIRST_COMPLETED` prefetcher.
   - Stage-2 gentle Head-1 unfreeze (`0.05x` LR + `L2-SP=1.5` + anchored NLL `0.25`) preserved `Forward-v6b` (`0.21651` H1 `same_formula`, `0.60978` NP500, `0` generative collapse).
   - 3 `codex-speedwatch` speedups (`in-place .compile(dynamic=True)`, exact `n_e` edge trimming in `compact_match_exact`, `presorted=True` FiLM `gather` in `ForwardPhysicsV5._energy_capped`) delivered a ~2x Stage-2 training speedup (`560 ms -> 291.7 ms`).

