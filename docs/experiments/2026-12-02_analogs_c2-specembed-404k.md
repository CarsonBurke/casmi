---
date: 2026-12-02
line: analogs
arm: c2-specembed-404k
status: completed
topics:
  - analogs
  - library-matching
  - decision-layer-2q
  - kaggle-serving
  - speed
result: "NO-GO on SpecEmbed-ANN v1 (404k library_gnps) as a Tanimoto c2 donor source; GO on explicit hinge-thresholded FlashEntropySearch Tanimoto (ana_tan, withhold_own=True, t_min=0.30, w_ana_tan=0.15) inside v10-Native. Audit showed existing v10-Native q is the C3 writer log-likelihood (98.7% H1 / 99.8% NP500 finite) with zero explicit Tanimoto analog channel. Under strict V4 zero-exposure (v4_blocked | truth_keys), SpecEmbed-ANN v1 suffers an exact-mass shortcut via p_mz+p_nl=pmz (s1_p50=0.951-0.954 on 100% of queries; 93% <=500Da / 58% >500Da top-32 donors are same-mass isomers with mean max-Tanimoto 0.234 vs Flash 0.403), yielding near-random standalone MRR@25 (H1 0.03418-0.04736, NP500 0.03378-0.05026), failing SwapGuard (median_rho 0.48-0.75 at t_min=0, 0.29-0.59 at t_min=0.30-0.40), and hurting v10-Native on both panels (-0.00262 H1 / -0.00296 NP500). In contrast, adding explicit Flash32 Tanimoto (max_st, withhold_own=True, hinge t_min=0.30, w=0.15, s1_thresh=0.50; 0.038-0.054 ms/q = ~21 ms/400q) strictly improves all three unsealed panels: H1 0.62012->0.62574 (+0.00562, T1 52.60%->53.25%), NP500 0.74638->0.74831 (+0.00193, T1 64.80%->65.20%), and SwapGuard right 0.66519->0.66923 (+0.00404) / perm 0.09567 / rho 0.12727 PASS (standalone rho 0.08156)."
---

## 2026-12-02: c2-specembed-404k (analogs)

### Audit Finding & Question
1. **Audit of `q` in `v10-Native` (`src/casmi/v10_native/serve.py`):**
   - `q` in `slot_fill.parquet` / `scored_slate.parquet` is the C3 autoregressive writer's conditional log-likelihood `log P_writer(SMILES | spectrum)` (finite on `98.70%` of H1 queries, `99.80%` of NP500 queries; p50 `-17.0` / `-20.7`), `prior` is `log P_writer(SMILES)`, and `pmi = q - prior`.
   - `serve_v10_native` already runs `SpecEmbed-ANN v1` (`data/cache/specembed_ann_v1_library_gnps/`, `403,932` Zero-NIST keys) + `FlashEntropySearch` union retrieval (`build_union_rag_hits`, `0.72–1.19 s`) to feed `LibrarySidecar`, **but `allocate_v10_native_slots` previously had ZERO explicit structural-Tanimoto spectral-analog score**.
2. **Question:** Does adding a fast, vectorized, zero-RDKit-per-row structural-Tanimoto analog scoring channel (`casmi.analogs_c2`) using `SpecEmbed-ANN v1` (`403,932` Zero-NIST `data/library_gnps` keys) vs `FlashEntropySearch` vs their union (strict V4 zero-exposure `v4_blocked | truth_keys`, `withhold_own=True`):
   - Beat `FlashEntropySearch` Tanimoto standalone on `H1` (`154q`) and `NP500` (`500q`)?
   - Pass strict **SwapGuard** (`NP500-k64`, `perm <= 0.100`, `median_rho <= 0.250`)?
   - Improve `v10-Native` (`cal_pi`: `pi_bias=-2.40, w_hm_adv=0.35`) on BOTH unsealed `H1` and `NP500` without panel trade-offs, at near-zero Kaggle 2xT4 latency?

### Pre-Run Hypotheses & Predictions
1. Predicted `q_se404` (`SpecEmbed-ANN v1` on `404k`) would beat `q_flash` standalone on `NP500` (`+0.03` to `+0.10` MRR@25) and pass SwapGuard (`median_rho < 0.15`) under sharp similarity weighting. *(Refuted — exact root cause isolated below.)*
2. Predicted candidate structural hubness (`T ~ 0.10–0.25` against unrelated donors) could raise SwapGuard `median_rho` if unweighted mean Tanimoto was used. *(Confirmed — and solved cleanly via hinge thresholding `t_eff = max(0, T - t_min)` with `t_min = 0.30`.)*
3. Compute estimate: `< 90 s` CPU (`cpujob`, 4 CPUs, 8 GB cap, 0 VRAM), analytic minimum `< 1 s` for Numba Tanimoto.

### 2026-12-02 · Measured Results (Unsealed Panels ONLY: `H1`, `NP500`, `SwapGuard`; ZERO sealed `H2` access)
Script: `scripts/analogs/eval_c2_specembed_404k.py` (`cpujob` mlq `31432`, `71 s` wall, `4.50 GB` peak anon, `0` VRAM, `v4_leak_check = 0`).

#### 1. Standalone Tanimoto Analog Ranking (`withhold_own=True`, strict V4 zero-exposure `v4_blocked | truth_keys`)

| Donor Source & Agg | `H1` (`154q`) MRR@25 (T1 / T5) | `NP500` (`500q`) MRR@25 (T1 / T5) | Standalone `SwapGuard` `median_rho` | Tanimoto Latency |
| :--- | :---: | :---: | :---: | :---: |
| `flash32` `max_st` (`t_min=0.00`) | `0.12014` (`4.54% / 19.48%`) | `0.16327` (`7.20% / 25.40%`) | `0.25974` (`right 0.395 / perm 0.110`) | `0.038–0.054 ms/q` |
| `flash32` `wmean_sm` (`t_min=0.00`) | `0.12577` (`5.20% / 20.78%`) | `0.14859` (`6.00% / 21.60%`) | `0.42581` (`right 0.374 / perm 0.101`) | `0.038–0.054 ms/q` |
| `flash32` `blend` (`t_min=0.00`) | `0.11240` (`3.25% / 18.18%`) | `0.17139` (`7.60% / 25.40%`) | `0.32578` (`right 0.411 / perm 0.103`) | `0.038–0.054 ms/q` |
| `flash32` `max_st` (`t_min=0.30`) | `0.116+` (`act_q=84%+`) | `0.162+` (`act_q=79%+`) | **`0.08156`** (**3.2x lower!**) | `0.038–0.054 ms/q` |
| `flash32` `max_st` (`t_min=0.35`) | `0.11030` (`4.54% / 16.88%`) | `0.16207` (`6.80% / 26.00%`) | **`0.07178`** | `0.038–0.054 ms/q` |
| `se64` `max_st` (`t_min=0.00`) | `0.03418` (`0.65% / 3.25%`) | `0.03378` (`0.20% / 5.40%`) | `0.47991` (**FAIL**) | `0.123–0.151 ms/q` |
| `se64` `max_st` (`t_min=0.35`) | `0.04736` (`0.65% / 5.84%`) | `0.04810` (`0.80% / 5.80%`) | `0.58671` (**FAIL**) | `0.123–0.151 ms/q` |
| `se64` `wmean_sm` (`t_min=0.00`) | `0.03064` (`0.00% / 3.25%`) | `0.02950` (`0.60% / 3.80%`) | `0.74607` (**FAIL**) | `0.123–0.151 ms/q` |
| `union64_32` `max_st` (`t_min=0.35`) | `0.09206` (`3.90% / 12.34%`) | `0.12216` (`3.80% / 19.20%`) | — | — |

**Exact Root Cause of `SpecEmbed-ANN v1` Failure on Tanimoto `c2`:**
- Even with coarse `min_period=50 Da` on `glob_mass_enc`, `SpecEmbed-ANN v1` encodes `p_mz` and `p_nl = pmz - p_mz` with `min_period=0.02 Da`, so `p_mz + p_nl = pmz` leaks exact precursor mass into the `1.0 * L_nce` exact-molecule InfoNCE objective.
- Consequently, `cos(z_q, z_d)` saturates at `s1_p50 = 0.954` (H1) / `0.951` (NP500) on `100%` of queries by retrieving **same-mass (`±1.5 Da`) isomers** (`93%` same-mass on `<=500 Da` NP500 queries, `58%` on `>500 Da`), whose mean max-Tanimoto to truth under strict V4 embargo is only **`0.234`** (vs `FlashEntropySearch`'s shifted-mass hybrid search **`0.403`**).
- Those random same-mass donors cause severe candidate structural hubness (`SwapGuard median_rho = 0.48–0.75`) and drown out real `Flash` analogs when unioned (`union64_32` trails `flash32` on both panels).
- **Actionable takeaway for future `SpecEmbed-ANN v2`:** To unlock true `404k` neural analog Tanimoto scoring, train a dedicated analog head with **zero exact-mass InfoNCE** (`L_nce` removed or mass-disjoint negatives only) and neutral-loss / fragment-shift invariance so `cos(z_q, z_d)` cannot shortcut on `p_mz + p_nl = pmz`.

#### 2. `v10-Native` Integration & Live `SwapGuard` (`NP500-k64`)

| Configuration (`v10-Native` `rc1` slate + `cal_pi`) | `H1` (`154q`) MRR@25 (T1) | `NP500` (`500q`) MRR@25 (T1) | `SwapGuard` (`SpecUni + ana_tan`: `right / perm / rho`) |
| :--- | :---: | :---: | :---: |
| Baseline (`w_ana_tan = 0.0`) | `0.62012` (`52.60%`) | `0.74638` (`64.80%`) | `0.66519 / 0.09520 / 0.12314 PASS` |
| + `se64` `max_st` (`w=0.15`, best `se64` arm) | `0.61750` (`-0.00262`) | `0.74342` (`-0.00296`) | *(NO-GO: hurts both panels + fails SG)* |
| + `union64_32` `wmean_sm` (`t_min=0.30, w=0.25`) | `0.61821` (`-0.00191`) | `0.75061` (`+0.00423`) | *(NO-GO: trades H1)* |
| + `flash32` `wmean_sm` (`t_min=0.00, w=0.25, th=0.50`) | `0.62531` (`+0.00519`, `53.25%`) | `0.75132` (`+0.00494`, `65.80%`) | `0.67031 / 0.09816 / 0.13525 PASS` |
| + **`flash32` `max_st` (`t_min=0.30, w=0.15, th=0.50`, Shipped)** | **`0.62574` (`+0.00562`, `53.25%`)** | **`0.74831` (`+0.00193`, `65.20%`)** | **`0.66923 / 0.09567 / 0.12727 PASS`** |

### Decision & Implementation
- **NO-GO** on replacing `c2` donor retrieval with `SpecEmbed-ANN v1` (`se64` or `union64_32`) for Tanimoto scoring.
- **GO** on adding the explicit, hinge-thresholded `FlashEntropySearch` Tanimoto analog channel (`casmi.analogs_c2`, `agg="max_st"`, `t_min=0.30`, `withhold_own=True`, `w_ana_tan=0.15`, `ana_s1_thresh=0.50`, `ana_s1_scale=0.10`) into `src/casmi/v10_native/serve.py`: strictly improves **H1 (`+0.00562`)**, **NP500 (`+0.00193`)**, and **SwapGuard right (`+0.00404`)** with minimal `perm` drift (`+0.00047`, `0.09567 <= 0.100`) and `~21 ms` / 400q CPU latency (`0` extra GPU VRAM, `0` per-row RDKit).
- Added unit tests in `tests/test_analogs_c2.py` (withhold-own self-masking, hinge `t_min` hubness zeroing, SwapGuard permutation inversion, and `v10-Native` `allocate_v10_native_slots` gating & zero-weight invariance).
- Scratch under `data/tmp/c2_specembed_404k_20261202/` deleted after recording.
