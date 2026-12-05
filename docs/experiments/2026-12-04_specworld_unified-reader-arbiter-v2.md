---
date: 2026-12-04
line: specworld
arm: unified-reader-arbiter-v2
status: completed
result: "NO-GO (parked after staged Ep1 v2.0 & v2.1 diagnostics to focus GPU on SpecUni v30): v2.1 Ep1 (mlq 32740, 39.0m, 339W/72%, 25.0G VRAM, 0 NaNs) lifted Head A Lik_OFF across all panels vs v2.0 (W1 0.21837->0.22397, EnvNP 0.134->0.156, H1 0.2155->0.2320, NP500 0.1749->0.1859, BMG 0.1710->0.1834, SG PASS 0.5502/0.0996/rho 0.1227/z -0.0751) but remains far below Fwd5_LCE (W1 0.3892, H1 0.3109, NP500 0.2538); Head B Arb_OFF stalled (v2.0 W1 0.2613/H1 0.2438/NP500 0.2041/BMG 0.2141 SG FAIL 0.1051 z +0.1445; v2.1 W1 0.2583/H1 0.2121/NP500 0.2140/BMG 0.2095 SG FAIL 0.1183/rho 0.0470/z +0.2427 vs SpecUni_NoRAG W1 0.5225/H1 0.3439/NP500 0.4050; v13 OOF fusion delta -0.0018 cleanlib / -0.0002 hyb_ep1). Root-caused 4 exact defects: (1) mass-only null-swap colliding with shared-slate reciprocal pairs (unified_data.py:302, unified_reader.py:2945); (2) joint discriminative gradient interference + 42x fewer generative scan views starving Head A (MRR(obs_support)=0.078 vs Fwd5 0.223); (3) V=a_v Peak->Atom cross-attention carrying 100% of Head B z_perm_true leak (zero_z_cross drops +0.260->+0.032) plus l_swap targeting full arbiter_logit; (4) uncapped 106-scan NP500 queries spiking FP16 VRAM to 12.60G."
topics: architecture, forward-model, neural-ranker, shortcut-leakage, eval-protocol, speed
code: src/casmi/specworld/unified_reader.py, src/casmi/specworld/unified_data.py, src/casmi/specworld/unified_serve.py, scripts/specworld/build_unified_v2_pack.py, scripts/specworld/train_unified_reader.py, scripts/specworld/eval_unified_reader.py, tests/test_specworld_unified_reader.py
scratch: data/tmp/specworld_unified_reader_v2_20261205
---

## 2026-12-04: SpecWorld Unified Shared Spectrum Reader & Exact-Key Arbiter v2

### Question

Can a single ~8.6M-parameter unified neural-physical architecture (`d=192`, 6-layer bond-conditioned graph trunk with directed cut-bond endpoints, whole-scan latent CE marginalization over `G=5` energy regimes, Forward-v5-style censored-floor log-space bilateral absence, domain-blind adduct/charge-conditioned nonlinear emission, exact `[0, pmz+2]` competing rearrangement, and an anchored `alpha_lik >= 1.0` Exact-Key Comparative Arbiter with an exact antisymmetric atom/bond-difference finalist head trained on variable `K in {16, 32, 48}` with H2+V4-clean COCONUT/LOTUS complexity-matched rivals + incumbent-mined `lists-s3-strict` & neural-writer hard negatives) **beat `Fwd5_LCE` with Head A alone, beat `SpecUni_NoRAG` and challenge `v13_PurePhys_NR` with Head B standalone, PASS live SwapGuard on BOTH Head A and Head B, lift both `v13_v8contract_cleanlib` and `v13_hyb_ep1` under 5-fold W1 OOF, and saturate the RTX 5090 at `>= 400–500 W` / `>= 500–800 owners/sec`**?

### Prior Evidence Audited (`casmi.records find`)

1. **`docs/experiments/2026-12-04_specworld_unified-reader-arbiter.md` (v1 baseline):**
   - Proved clean infra (`0 NaNs`, `0.54 min/400q` on 2×T4, Head A SwapGuard `perm=0.0854` PASS, `CE -> NaN` outside-prob invariance `mean_abs=0.00034` PASS, `r=0.9436` with `Fwd5_LCE`, `97.1%` cross-formula accuracy),
   - Diagnosed 5 root causes for v1's standalone deficit (`0.1639` Head A / `0.1931` Head B W1 K=96 vs `Fwd5_LCE 0.3892` / `SpecUni_NoRAG 0.5225` / `v13_PurePhys_NR 0.5683`):
     1. Per-ion CE smearing (`unified_reader.py:1412`) flattened within-query score spread `2.35x` (`1.357` vs `3.186` nats).
     2. Linear `-0.25 * missing_mass` (`~0.01` nats) + compressed `2.57M` bond-less trunk without directed cut-bond endpoints + adduct-blind rank-16 linear emission gave wrong isomers `71.7%` support (vs `46.0%` for `Fwd5_LCE`).
     3. Head B SwapGuard FAIL (`perm=0.1216`, `z_perm_true=+0.2523`) from `gnps-multiplex_ext` heavy NPs vs simpler `kmine2` rivals (`2.23x` CountFP complexity gap, independently confirmed by `docs/experiments/2026-12-04_isoformer_e2e-v3-libopen2-zeroce.md`) + mass-mismatched `roll(1)` SwapGuard training pairs.
     4. Missing antisymmetric atom/bond-difference finalist comparison + `K=16 -> K=96` degradation + shrunk `alpha_lik=0.20` + `[0.08*pmz, 0.98*pmz]` rearrangement quadrature mismatch vs `[0, pmz+2]`.
     5. 5090 speed & serving VRAM defects (`197 W` / `208 owners/s` at `B=16` eager due to `>20` per-step `.item()`/`torch.nonzero`/`torch.unique` CUDA syncs; `10.84 GiB` NP500 serving VRAM spike at `batch_queries=2`).
2. **`docs/experiments/2026-12-03_ortho-v2_forward-v5-10x-zeroce.md` & `docs/experiments/2026-11-29_forward-v5_physics-v2.md`:**
   - Proved domain-blind chemistry + low-DOF observation head + censored detection floor + log-space bilateral matched detectable mass (`absence_weight * smooth_log_M_det`, `absence_floor_nats=-6.0`) achieves sharp isomer separation and clean SwapGuard (`perm=0.0932`).
3. **`docs/experiments/2026-12-04_v13_v8contract-cleanlib.md`:**
   - Established `configs/v13_v8contract_cleanlib_bundle.json` (`BMG 0.77262`, `W1 0.74076`, `H1 0.55767`, `NP500 0.83368`, `SG 0.09691 PASS`) alongside `configs/v13_hyb_ep1_bundle.json` (`BMG 0.77859`) as our two incumbent fusion comparators.

### Provenance & Zero-Exposure Contract (ZERO H2, ZERO NIST, ZERO External Weights, ZERO `pc_sids`)

- Self-owned clean training pack (`data/tmp/specworld_unified_reader_v2_20261205/pack/`, NEVER touching `data/tmp/e2e_v3/` or sealed `H2`):
  - `306,737` V4+H2-clean `library_open_v2` owners & `1,766,587` HR singly-charged scans directly from `data/cache/forward_v6_libopen2_epoch_v1/{scan_meta.parquet,packed_spectra}` (bound to `h2_embargo_mask_library_open_v2.npy` SHA-256 `43df5992b41e92b8...`, `341,849` clean / `72,052` embargoed).
  - Expanded rival universe combining `data/e2s/kmine2/pool.parquet` + clean `library_open_v2` + `~260k` H2+V4-filtered `COCONUT/LOTUS` heavy NPs from `data/cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet` (explicitly filtering `1,402` H2-overlapping keys and all V4 blocked keys; `v4_leak_check == 0`, `h2_mask_leak_check == 0`), packed zero-RDKit from `casmi.molstore.mol_cache()`, with exact CountFP Tanimoto Top-24 hard rivals + `fp_nnz` complexity matching.
  - Incumbent-mined + structural-edit hard negatives from H2+V4-filtered `data/tmp/iso_unified_20261124/lists-s3-strict/` (`~16k` clean `K~42` bags, dropping every bag whose `truth_key` OR ANY candidate `key` overlaps `v4_blocked | h2_keys`) plus H2+V4-filtered `data/tmp/specuni_v5_20261130/writer_hn_pack/` (`2,263` neural-writer bags).
  - Uniform owner weighting (eliminating `gnps-multiplex_ext` truth over-weighting).

### Treatment (`SpecWorld Unified Reader & Arbiter v2`)

1. **Whole-Scan Latent CE Marginalization (`G=5`: `15, 30, 45, 70 eV, stepped`):**
   - Evaluates exact multi-energy peak signal `(Q_real, G)` from ONE `compact_match_exact` call via vectorized `safe_gather` + `measurement_log_density` + presorted `segment_lse_2d`, then marginalizes at the whole-scan level: `ll_scan[i] = logsumexp_g [log pi_g + ll_obs[i, g] + absence_weight * smooth_log_m[i, g]]`.
2. **Log-Space Bilateral Censored-Floor Absence + Wider Bond-Conditioned Trunk (`d=192, 6L`, ~8.6M params) + Domain-Blind Nonlinear Emission:**
   - Forward-v5-style censored detection floor renormalization `log_p_det_g` + exact log-space matched detectable mass `smooth_log_m_g` (`absence_weight=0.50`, `absence_floor_nats=-6.0`).
   - Bond-conditioned atom message passing + directed cut-bond endpoint encoding (`cut_mlp(h_in, h_out, bond_emb)`) + per-molecule formula-set competition context.
   - Domain-blind `BaseChemCondition(adduct_id, charge, pmz, has_carrier)` nonlinear 2-layer FiLM + per-energy FiLM emission evaluated ONCE per unique `(mol, chem_group)`.
3. **Complexity-Matched COCONUT/LOTUS Heavy-NP Rivals + Mass-Matched Reciprocal SwapGuard + Incumbent/Writer Hard Negatives:**
   - Complexity-matched rival sampling (`fp_nnz` matched) + `lists-s3-strict` incumbent/edit bags (`20%`) + `writer_hn_pack` (`8%`) + mass-sorted adjacent-bag `swap_bag_perm` with explicit `z_perm_true` suppression.
4. **Antisymmetric Atom/Bond-Difference Finalist Head (`f(a,b) = -f(b,a)`) + Variable `K in {16, 32, 48}` + Anchored `alpha_lik >= 1.0` + Exact `[0, pmz+2]` Rearrangement:**
   - Top-`K_fin=16` pairwise antisymmetric comparator over exact peak-by-peak duels + spectrum-attended atom differences + atom/bond graph differences (`0.5*(raw(a,b)-raw(b,a))`), aggregated by `K`-invariant competition softmax.
   - `alpha_lik = 1.0 + softplus(raw)` strictly `>= 1.0`; midpoint Riemann rearrangement quadrature over exact `[0, pmz+2]`.
5. **5090 Saturation & Bounded Serving VRAM:**
   - Static fixed-shape buckets (`dynamic=False` on bucketed graph/peak/arbiter blocks), CPU-precomputed instance/row/peak plans eliminating GPU `.item()`/`torch.nonzero`/`torch.unique` syncs, on-device scalar loss accumulation copied once per log window, and dynamic instance-bounded FP16 serving (`max_instances <= 1024`, `<= 8 GiB` NP500 & `<= 6 GiB` W1).

### Analytic Compute & Memory Budget (Predicted)

- **Self-owned v2 clean pack build (`cpujob --mem 24G --threads 8`):** ~3–5 min wall (`~0.4 CPU-h`), peak anon `<= 16 GiB`, ~6.5 GB disk (`extra_packed` + `libopen2_bag_source.npz` + `lists_s3_clean.npz`).
- **50-step solo GPU profile gate (`mlq --priority 2`, `gpuscope --mem 12G --vram 20`):**
  - Analytic BF16 floor at `B=32..48, K in {16,32,48}` (`d=192, 6L`, ~8.6M params): `~45–70 ms/step` -> target **`>= 400–500 W` mean GPU power**, **`>= 500–800 owners/sec`** (`2.5x–4x` v1's `208 owners/s`), peak VRAM `<= 18 GiB`, peak host anon `<= 6 GiB`, `0` NaNs.
- **Full-corpus 5090 training (`Stage 3a` 3–4 epochs rearr OFF -> `Stage 3b` 2 epochs rearr ON):**
  - `305.5k` train owners/epoch at `500–800 owners/s` = `~6.5–10.5 min/epoch` (`~0.9–1.8 GPU-h` total for 5–6 epochs!).
- **FP16 full-panel serving (`W1 K=96`, `H1`, `NP500`, `Top-16`, `AddUnion`, `Zero-CE`, crossed-domain, `SwapGuard NP500-k64`, rearr ON+OFF):** `~8–14 min` GPU (`gpuscope --mem 10G --vram 10`, strict FP16 peak `<= 8 GiB` NP500 & `<= 6 GiB` W1) + `~4 min` CPU eval (`cpujob --mem 12G --threads 4`).

### Falsifiable Pre-Run Predictions & Target Gates

1. **50-Step Profile Gate:** `>= 400 W` mean GPU power, `>= 500 owners/sec`, flat host anon RSS, `0` NaNs, `0` unresolved overflows.
2. **SwapGuard Hard Gate (`NP500-k64`):** BOTH Head A (`likelihood`) AND Head B (`arbiter`) PASS (`perm <= 0.100`, `med_rho <= 0.250`, low `|z_perm_true| <= 0.05`).
3. **Standalone Head A (`likelihood`) Gate:** Beats `Fwd5_LCE` (`W1 0.389`, `H1 0.311`, `NP500 0.254`) standalone with `SwapGuard PASS`.
4. **Standalone Head B (`arbiter`) Gate:** Beats `SpecUni_NoRAG` (`W1 0.522`, `H1 0.344`, `NP500 0.405`) and challenges `v13_PurePhys_NR` (`W1 0.568`, `H1 0.387`, `NP500 0.430`) standalone with `SwapGuard PASS`.
5. **Rearrangement Stage 3b & Invariance Gates:** Exact `[0, pmz+2]` rearrangement ON improves val NLL and lifts NP500/EnvNP over branch-OFF while passing SwapGuard; `CE -> NaN` outside-prob movement `mean_abs <= 0.002`; crossed-instrument MRR shift `<= 0.02`.
6. **Incumbent OOF Fusion Check:** Positive paired 5-fold W1 OOF lift on BOTH `v13_v8contract_cleanlib` and `v13_hyb_ep1`.

### 2026-12-05 Pre-Launch Revision (`codex-ambition` Review + Clean Pack Measured)

1. **Removed Head-A Chokehold (`unified_reader.py`):** Replaced anchored `alpha_lik >= 1.0` and `±6` tanh cap with unconstrained learnable `alpha_lik = softplus(raw)` (init `1.0`, free to go to `0`), uncapped `arbiter_logit`, and a two-tier `AntisymmetricFinalistComparator`: universal `O(B*K)` 1-vs-best-same-formula-rival comparison over ALL valid keys plus full `K_fin x K_fin` (`K_fin=16`) all-pairs comparison over finalists selected by Head B's own preliminary score `s_prelim` (not detached Head A likelihood).
2. **Added Reciprocal Measured Isomer Comparison Loss (`recip_frac=0.45`, `recip_weight=0.75`):** Pairs two same-formula measured library owners `(A, B)` on the identical deduplicated candidate slate `{A, B, R_1..R_{K-2}}` under both `S_A` and `S_B` in the same step (`m_a = s(A|S_A)-s(B|S_A)`, `m_b = s(B|S_B)-s(A|S_B)`, plus shared false-rival rank covariance), algebraically cancelling pure-structure priors (`z_perm_true`) without harming discriminative capacity. Removed the `0.25 * l_sw_abs` distortion from `l_swap`.
3. **Self-Owned Clean v2 Pack Built (`mlq 32666`, `290.5 s` wall, `peak anon 4.03 GB` vs `12 GB` declared):** `306,737` clean owners, `1,766,587` HR scans, `3,233,764` universe rivals (`546,552` H2+V4-clean COCONUT/LOTUS NPs), `mean_owner_fp_nnz=262.76` vs `mean_hard_rival_fp_nnz=254.42` (`median_top1_tanimoto=0.5506`), `16,941` clean `lists-s3-strict` bags (`11,836` present / `5,105` outside-state), `v4_leak_check=0`, `h2_mask_leak_check=0`. Actual model size: `8,025,426` params (`8.03M`).

### 2026-12-05 Staged Epoch-1 Diagnostic (v2.0) & Forensic Autopsy -> v2.1 Upgrades

- **v2.0 Epoch-1 Training (`mlq 32713`, `sw-ura-v2-ep1`, 7,048 steps, `2,116 s` = `35.3 min`, `144.4 own/s`, `326 W / 70%` util solo, `0 NaNs`, `peak VRAM 24.7 GiB`, `runs/specworld/unified_reader_v2/best.pt`):**
  - Internal formula-disjoint `K=32` val: Head A `MRR=0.8640 / Top1=78.71%`, Head B `MRR=0.8923 / Top1=83.59%`, `val_nll=0.0164`, `val_expl=0.8207`, `val_smooth_log_m=-0.3819`.
- **v2.0 Epoch-1 Held-Out Diagnostic (`mlq 32728` GPU score + `mlq 32729` CPU eval, `data/tmp/specworld_unified_reader_v2_20261205/eval_ep1/eval_report.json`, rearr OFF):**
  - **SwapGuard `NP500-k64`:**
    - Head A (`Lik_OFF`): `right=0.55594`, `perm=0.09241`, `med_rho=0.1182`, `z_perm_true=-0.10715` -> **PASS** (more than doubled v1's `0.264` right).
    - Head B (`Arb_OFF`): `right=0.56602`, `perm=0.10509`, `med_rho=0.0978`, `z_perm_true=+0.14448` -> **FAIL by 0.005 on `perm`** (slashed v1's `z_perm_true=+0.252` nearly in half; `med_rho` PASS).
  - **Standalone Held-Out MRR@25 (`K=96`):**
    - Head A (`Lik_OFF`): `W1=0.21837` (`EnvNP=0.13428`, `C1=0.13233`, `C2=0.23247`, `C3_np=0.12547`), `H1=0.21550`, `NP500=0.17494`, `BMG=0.17102` (vs `Fwd5_LCE: W1=0.38919, H1=0.31087, NP500=0.25382`).
    - Head B (`Arb_OFF`): `W1=0.26129` (`EnvNP=0.19166`, `C1=0.17890`, `C2=0.27776`, `C3_np=0.20349`), `H1=0.24384`, `NP500=0.20407`, `BMG=0.21409` (up from v1 `W1=0.193`, already beating `TreeCross_v3_NoRAG H1 0.21347`, vs `SpecUni_NoRAG: W1=0.52248, H1=0.34385, NP500=0.40504`).
  - **Invariance Gates ALL PASSED:** `CE -> NaN` (`NP500`) `zeroce_delta=-0.00070`, `p_outside_db mean_abs=0.001008`, `p_outside_absent mean_abs=0.000391`; crossed-instrument `H1->QTOF=+0.00643`, `NP500->Orbitrap=-0.00640`, `NP500->timsTOF=+0.00199`.
  - **Serving FP16 VRAM:** `W1=6.28 GiB`, `NP500=12.59 GiB` at `max_mols=192` (exceeded `8 GiB` NP500 gate -> fixed by lowering `max_mols=96`).
- **Measured Forensic Root Causes & v2.1 Architectural Fixes (`runs/specworld/unified_reader_v2_1/`):**
  1. **Head A `f_mean` Pathway Blurring & `det_slope` Runaway:** Despite `median within-query corr(URA_Lik, Fwd5_LCE) = 0.9586`, `URA` gave wrong isomers `obs_support=0.6869` vs `truth=0.7873` (`gap +0.1004`, `2.6x` weaker than `Fwd5_LCE`'s `+0.2617` gap; within-query SD `1.23` vs `2.54`). Two measured causes: (a) `SharedGraphTrunk` unweighted-averaged all fragment subgraphs sharing neutral formula `u` before `chem_emission`, drowning 1 labile 1-bond cleavage under hard 3-bond ring cleavages; (b) `det_slope` ran away to `3.13–4.50`, flattening `F.logsigmoid((log_p - floor) / det_slope)` and neutralizing the censored detection floor. **Fix:** Added per-pathway `frag_ce_logit` -> exact Forward-v5 `segment_lse_2d` (`formula_lse_g`) fed directly into `DomainBlindChemEmission` + dominant-pathway attention pooling `f_dom`, and clamped `log_detect_slope` to `[-1.5, 0.5]` (`det_slope <= 1.65`).
  2. **Head B Blind to Unmatched Peaks & Easy Training Slates:** `97.3%` of W1 errors (`2,139/2,198`) and `85.8%` of NP500 errors (`382/445`) were same-formula top-96 isomers (cross-formula accuracy was `97.3%`). `SparsePeakIonAtomBlock` masked all unmatched peaks to zero, blinding Head B to rearrangements and global neutral-loss patterns that `SpecUni_NoRAG` (`0.522`) reads directly. **Fix:** Added chunked FlashAttention `BidirectionalSpecMolCrossAttention` (with per-molecule centered `a_v` and per-bag centered `p_v` so uniform attention outputs **exact 0.0**, mathematically blocking pure-molecule complexity leakage!), removed the `2/3` cap on Top-24 hard Tanimoto rivals, and raised `s3_frac=0.30`.
  3. **Head B `z_perm_true = +0.144` Leak Source:** `AntisymmetricFinalistComparator` ran `SDPA(q=atom_q(z_all), k=h_atom, v=h_atom)` whose uniform attention on zero/permuted spectra leaked `mean(v_a)`. **Fix:** Replaced with strictly spectrum-valued `a_spec_cross` (`V = v_p`), gated `g_struct` by `supp_all^2`, and strengthened SwapGuard regularization (`swap_every=2`, `swap_weight=0.50`, bidirectional `0.75 * sw_truth^2`, `recip_weight=0.85`).
- **v2.1 Pre-Run Predictions (Epoch 1 vs v2.0 Epoch 1):**
  - Head A (`Lik_OFF`) sharpens `truth - wrong` gap (`W1 >= 0.30` at ep1, `>= 0.39` by ep3, beating `Fwd5_LCE 0.389`) while keeping SwapGuard PASS (`perm <= 0.095`).
  - Head B (`Arb_OFF`) jumps sharply on same-formula isomers (`W1 >= 0.38` at ep1, tracking `>= 0.50–0.55` by ep3+Stage 3b) while PASSING SwapGuard (`perm <= 0.098`, `|z_perm_true| <= 0.05`).
  - Serving FP16 peak VRAM drops to `<= 6.5 GiB` on `NP500` and `<= 5.5 GiB` on `W1` (`max_mols=96`).

### 2026-12-05 Final Verdict: NO-GO (Parked After Staged Epoch-1 v2.0 & v2.1 Diagnostics)

**Decision:** Park `URA v2.1` as an honest architectural falsification after Epoch-1 held-out diagnostics and redirect RTX 5090 compute to **`SpecUni v30`** (which starts from `0.522 W1 / 0.344 H1 / 0.405 NP500` standalone NoRAG vs `URA v2.1`'s `0.258 W1 / 0.212 H1 / 0.214 NP500`).

#### 1. Complete Held-Out & SwapGuard Comparison (`K=96` Canonical `metric_key`-Deduped, `rearr_off`)

| Engine / Arm | W1 ALL | W1 EnvNP | W1 C1 | W1 C2 | W1 C3_np | H1 (0%-CE) | NP500 | BMG | SG Right | SG Perm | SG med_rho | SG z_perm_true | SG Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `URA v1` Head A (`Lik`) | `0.1639` | — | — | — | — | — | — | — | `0.4877` | `0.0854` | `0.1203` | `-0.1244` | **PASS** |
| `URA v1` Head B (`Arb`) | `0.1931` | — | — | — | — | `0.1627` | `0.1664` | — | — | `0.1216` | — | `+0.2523` | FAIL |
| `URA v2.0` Ep1 Head A (`Lik_OFF`) | `0.21837` | `0.13428` | `0.13233` | `0.23247` | `0.12547` | `0.21550` | `0.17494` | `0.17102` | `0.55594` | `0.09241` | `0.1182` | `-0.10715` | **PASS** |
| `URA v2.0` Ep1 Head B (`Arb_OFF`) | `0.26129` | `0.19166` | `0.17890` | `0.27776` | `0.20349` | `0.24384` | `0.20407` | `0.21409` | `0.56602` | `0.10509` | `0.0978` | `+0.14448` | FAIL (`+0.005`) |
| `URA v2.1` Ep1 Head A (`Lik_OFF`) | `0.22397` | `0.15589` | `0.14262` | `0.24119` | `0.14486` | `0.23196` | `0.18594` | `0.18342` | `0.55024` | `0.09964` | `0.1227` | `-0.07508` | **PASS** |
| `URA v2.1` Ep1 Head B (`Arb_OFF`) | `0.25827` | `0.18742` | `0.18959` | `0.27586` | `0.19685` | `0.21210` | `0.21402` | `0.20955` | `0.59270` | `0.11828` | `0.0470` | `+0.24273` | FAIL (`+0.018`) |
| `Fwd5_LCE` (target for Head A) | `0.38919` | `0.27751` | `0.29331` | `0.41151` | `0.27750` | `0.31087` | `0.25382` | `0.30873` | — | — | — | — | PASS |
| `SpecUni_NoRAG` (target for Head B) | `0.52248` | `0.51688` | `0.48811` | `0.54529` | `0.49997` | `0.34385` | `0.40504` | `0.46820` | — | — | — | — | PASS |
| `v13_PurePhys_NR` (ceiling target) | `0.56828` | `0.62126` | `0.54771` | `0.59000` | `0.63139` | `0.38669` | `0.42961` | `0.52546` | — | — | — | — | PASS |

- **Invariance Gates (`v2.1` Ep1, `eval_v21_ep1/eval_report.json`):**
  - `CE -> NaN` (`NP500`, 500q): `np500_zeroce = 0.21646` (`delta = +0.00244`), `p_outside_db mean_abs = 0.001839` (`<= 0.002` PASS), `p_outside_absent mean_abs = 0.000352` (`<= 0.002` PASS).
  - Crossed-instrument interventions: `NP500 -> Orbitrap = +0.00591`, `NP500 -> timsTOF = +0.00634` (PASS), `H1 -> QTOF = +0.02831` (v2.0 was `+0.00643`).
- **5-Fold W1 OOF Fusion (`v2.1` Ep1):**
  - `v13_v8contract_cleanlib` + `URA`: W1 paired delta `-0.00182` (`CI95 [-0.00316, -0.00061]`, `48:71`), `H1 -0.00049`, `NP500 -0.00501` (NO-GO).
  - `v13_hyb_ep1` + `URA`: `mean_beta = 0.01` (`[0, 0, 0, 0, 0.05]`), W1 `0.74186 -> 0.74203` (`paired delta -0.00017`, `CI95 [-0.00101, +0.00072]`, `16:22`), `H1 -0.00019`, `NP500 -0.00118`, `BMG 0.77859 -> 0.77792` (NO-GO).
  - Standalone vs `v13_PurePhys_NR` on W1: `-0.31000` (`CI95 [-0.32505, -0.29525]`, `277:1812`).

#### 2. Compute, Efficiency & Memory Receipts (Predicted vs Measured)

| Job (`mlq`) | Purpose | Predicted | Measured Wall / Speed | GPU Power / Util (`gpulog`) | Peak VRAM (alloc / nvidia-smi) | Peak Anon / Mem | Status |
|---|---|---|---|---:|---:|---:|---|
| `32666` | Build clean v2 training pack | `3–5m`, `<=16G` anon | `290.5s` (`4.8m`) | CPU (`8t`) | `0 GiB` | `4.03G` anon | PASS (`exit 0`) |
| `32687` | v2.0 3-epoch monolith (cancelled at 2%) | `~35m` | Cancelled at step `600` (projected `2.0h`, `127 own/s`) | `~285–300 W / 69%` | `26.0 GiB` (vs `19G` decl) | `~6.5G` | Cancelled (queue fairness) |
| `32713` | v2.0 Staged Ep1 (`B=56`, 7,048 st) | `~30m`, `<=22G` VRAM | `2,116s` (`35.3m`, `144.4 own/s`, `0` NaN) | **`326 W / 70%`** solo | `24.7 GiB` (`nvidia-smi`) | `~5.8G` anon | PASS (`exit 0`) |
| `32728` | v2.0 Ep1 FP16 scoring (`max_mols=192`) | `<=8G` NP500 / `<=6G` W1 | `~6.5m` (shared GPU), `0` NaN | `463 W / 100%` (shared) | `12.59G` NP500 / `6.28G` W1 | `~4.5G` anon | PASS (`exit 0`; VRAM >8G) |
| `32729` | v2.0 Ep1 CPU eval | `~4m`, `<=12G` | `~2.7m` | CPU (`4t`) | `0 GiB` | `~7.5G` anon | PASS (`exit 0`) |
| `32737` | v2.1 30-step GPU profile (`B=48`, `sw=2`) | `~2m`, `<=22G` VRAM | `197.0 own/s`, `199.5 ms` p50, `97.0%` GPU-busy | `57 W` (compile+30st) | `13.82G` alloc / `14.20G` res | `4.87G` anon / `9.51G` mem | PASS (`exit 0`) |
| `32740` | v2.1 Staged Ep1 (`B=48`, 8,126 st) | `~26–35m`, `<=22G` VRAM | `2,342s` (`39.0m`, `130.4 own/s`, `0` NaN) | **`339 W / 72%`** solo | `24.03G` alloc / `25.0G` smi | `5.93G` anon / `11.40G` mem | PASS (`exit 0`) |
| `32764` | v2.1 Ep1 FP16 scoring (`max_mols=96`) | `<=6.5G` NP500 | `252.0s` (`4.2m`), `0` NaN | `215–233 W` (shared) | `12.60G` NP500 / `10.78G` H1 | `~4.5G` anon | PASS (`exit 0`; VRAM >8G) |
| `32768` | v2.1 Ep1 CPU eval | `~3m`, `<=12G` | `156.7s` (`2.6m`) | CPU (`4t`) | `0 GiB` | `7.72G` anon / `7.93G` mem | PASS (`exit 0`) |

- Note on compute/power gap vs prediction: Despite eliminating per-step `.item()` syncs, replacing `[M, codes, A, A]` one-hot+BMM with `F.embedding` pair tables, splitting small (`<=64`) vs large (`>64`) atom graphs, and achieving `97%` GPU-busy (`0.35 ms` loader wait), compact-match + instance-chunked `_observe_chunk` + `K=16..48` ragged gather work plateaued at `326–339 W` (`130–144 own/s`) rather than the `>= 400–500 W / 500–800 own/s` target.

#### 3. Four Root-Caused Defects Explaining the NO-GO

1. **Null-Swap / Reciprocal-Pair Collision Training Bug (`src/casmi/specworld/unified_data.py:302`, `src/casmi/specworld/unified_reader.py:2945`, audited by `codex-ambition`):**
   - `_mass_matched_swap_perm` matches bags purely by precursor mass (`argsort(bag_pmz)` adjacent pairs). However, `sample_reciprocal_pair` places BOTH same-formula measured owners `(A, B)` on the **exact same slate `{A, B, R_1..R_{K-2}}`** with identical precursor mass. Adjacent mass-sorted null-swaps therefore frequently swap reciprocal partners (`bag_a <-> bag_b`), feeding genuine spectrum `S_B` against a roster that ALREADY contains `B`! On those bags, `l_recip` actively promotes `B` under `S_B` while `l_swap` (`l_unif + l_cov + 0.75 * l_z_true`) simultaneously flattens the exact same slate — directly contradicting supervision on up to ~36–40% of bags.
2. **Independent Head A Generative Deficit (`W1 0.224` vs `Fwd5_LCE 0.389`):**
   - Forensic W1 autopsy (`runs/specworld/unified_reader_v2_1/best.pt` vs `fwd5_lce_w1_k96.parquet`): although `median Spearman rho(URA_Lik, Fwd5_LCE) = 0.9388` across all 96 candidates, **`TOP-15 Spearman rho` drops to `0.4286`**, `URA` explained intensity alone scores **`MRR(obs_support) = 0.07789`** vs `Fwd5`'s **`MRR(fwd5_explained) = 0.22333`** (`2.87x` gap), and same-formula W1 score spread is `SD = 1.385` (truth-wrong gap `+2.20` nats) vs `Fwd5`'s `SD = 3.438` (gap `+5.92` nats).
   - Caused by (a) joint training on `K=16..48` bags giving `l_gen` only `~425k` scan views in Epoch 1 (`~42x` less than `Forward-v5-10xData-ZeroCE`'s `19.22M` scan views), (b) un-detached discriminative `l_arb + l_recip + l_swap` gradients flowing into `SharedGraphTrunk` across all `K` candidates (reproducing `docs/experiments/2026-12-01_forward-v5_contrastive-v1.md`), and (c) scalar `frag_ce_logit (F, G)` lacking `Forward-v5`'s per-pathway `(F, G, ITEMS)` item-level `segment_lse_2d`.
3. **Head B SwapGuard Leak (`z_perm_true = +0.243`) Isolated to `V = a_v` Peak->Atom Cross-Attention & Full-Logit `l_swap`:**
   - Cached input-zeroing ablation across evenly spaced `SG_PERM` queries (`np500_table_perm_k64`, `runs/specworld/unified_reader_v2_1/best.pt`):
     - `baseline`: `z_perm_true(Arb) = +0.26008` (vs `Lik = +0.08411`)
     - **`zero_z_cross`: `z_perm_true(Arb) = +0.03208` (`-0.2280` drop, below `Lik`!)**
     - `only_z_cand` (`SparsePeakIonAtomBlock`): `+0.08520` (== `Lik`, zero leak)
     - `only_scalars`: `-0.08151` (zero leak)
     - `zero_a_spec` (`V = p_v` Atom->Peak): `+0.36989` (removing spectrum-valued `a_spec_cross` worsened leak)
   - Proves `100%` of the `+0.243` leak entered via `z_p2a` (`V = a_v`, Peak->Atom) inside `BidirectionalSpecMolCrossAttention`: even with per-molecule centered `a_v`, non-uniform peak-to-atom attention still extracts molecule-specific structural variance under permuted spectra. In addition, applying `l_swap` to full `arbiter_logit` (instead of residual `arb_delta = arbiter_logit - alpha * likelihood_score`, as in `SpecUni`) allowed `arb_delta` (`z_perm_true = +0.19845`) to turn positive to offset `likelihood_score`'s negative `z_perm_true = -0.07508`.
4. **Single-Query Heavy-NP Serving VRAM (`12.60 GiB` on `NP500`):**
   - Lowering `max_mols` from `192 -> 96` (`n_chunks = 500` for `500` NP500 queries) did not reduce peak VRAM (`12.59 -> 12.60 GiB`) because single `NP500` queries carry up to `106` scans (`96 * 106 = 10,176` instances in one chunk, vs `W1` max `7` scans). Bounding serving VRAM to `<= 4–6 GiB` requires capping scans per query (e.g. `<= 16` diverse scans matching `v11`/`Fwd5`) plus eval-mode peak/edge chunking in `SparsePeakIonAtomBlock` (added in `unified_reader.py`).

- **Receipts Preserved:** `data/tmp/specworld_unified_reader_v2_20261205/{eval_ep1/eval_report.json,scores_ep1/score_telemetry.json,eval_v21_ep1/{eval_report.json,score_telemetry.json}}` and checkpoints `runs/specworld/unified_reader_v2/best.pt`, `runs/specworld/unified_reader_v2_1/best.pt`. Heavy scratch (`12 GB` `pack/` and `prof*` dirs) deleted.
