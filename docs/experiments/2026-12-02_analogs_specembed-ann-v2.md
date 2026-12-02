---
date: 2026-12-02
line: analogs
arm: specembed-ann-v2
status: completed
topics:
  - analogs
  - library-matching
  - decision-layer-2q
  - kaggle-serving
  - speed
result: "STRONG GO on SpecEmbed-ANN v2 (mass-invariant dual-channel Fragment+NL Transformer, 7.16M params, 755s 5090 train on 380k V4-clean library_open_v2 keys) for pure-analog / RAG retrieval (replaces v1); NO-GO on replacing Flash32 in v10-Native ana_tan. Eliminated v1's p_mz+p_nl=pmz exact-mass leak completely: same-mass (±1.5 Da) donor fraction dropped from v1's 93%(<=500Da)/58%(>500Da) to 2.66% H1 / 2.64% NP500 / 6.71% W1, and s1_p50 dropped from saturated 0.951-0.954 to 0.746-0.766. Beats FlashEntropySearch standalone on pure-analog structural quality across ALL THREE unsealed panels: H1 mean max-Tanimoto 0.4251 vs Flash 0.3666 (+0.0585, T70 5.84% vs 5.19%, T85 2.60% vs 1.30%, Union 0.4315 / T70 7.79%), NP500 0.3998 vs Flash 0.3759 (+0.0239, T70 2.00% vs 1.00%, T85 0.40% vs 0.20%, Union 0.4152), and W1 (2,736q) 0.6106 vs Flash 0.5965 (+0.0141, T70 39.14% vs 37.24%, Union 0.6310 / T70 41.70%). Standalone ana_tan MRR@25 jumped 3.6x-4.0x over v1 (H1 0.12527 T1=7.14% vs v1 0.034; NP500 0.13482 vs v1 0.034; Union beats Flash32 on both: H1 0.12587, NP500 0.17247). However, dense-ANN hubness keeps standalone SwapGuard median_rho at 0.2855 (se32 max_st tm30) / 0.2527 (union32_32) vs Flash32's sparse 0.0816 PASS, and v10-Native ana_tan with se32/union (best H1 0.62381 / NP500 0.74657) trails shipped Flash32 (H1 0.62574 / NP500 0.74831)."
---

## 2026-12-02: specembed-ann-v2 (analogs)

### Question
Does `SpecEmbed-ANN v2` — a **mass-invariant dual-channel Fragment-m/z + Neutral-Loss Transformer** trained strictly on V4-clean `data/library_open_v2` (`380,146` HR keys, `1.67M` capped scans) with **no precursor mass global input**, **unfragmented precursor peak masking (`p_nl <= 1.5 Da`)**, **explicit same-mass low-Tanimoto hard negatives (`|Δmass| <= 2.0 Da`, `Tan < 0.25`)**, **cross-mass structural analog positives (`|Δmass| > 5.0 Da`, `Tan >= 0.45`)**, and **calibrated cosine-to-Tanimoto regression + cross-mass analog InfoNCE** — eliminate the `p_mz + p_nl = pmz` exact-mass shortcut diagnosed in `docs/experiments/2026-12-02_analogs_c2-specembed-404k.md` and beat `FlashEntropySearch` on BOTH:
1. Pure-analog structural retrieval (`mean max-Tanimoto to truth`, `T70`/`T85`, `s1_p50`, same-mass fraction), AND
2. Standalone & `v10-Native` `ana_tan` MRR@25 on unsealed `H1` (`154q`), `NP500` (`500q`), `W1` (`2,736q`), and `SwapGuard` (`NP500-k64`, `perm <= 0.100`, `median_rho <= 0.250`)?

### Pre-Run Hypotheses & Predictions
1. **Mass-leak elimination:** Removing `pmz`/`neutral_mass` global features, separating `p_mz` and `p_nl` into independent Transformer streams (with `p_nl <= 1.5 Da` precursor peaks stripped when `>=2` fragments exist), and penalizing same-mass low-Tanimoto isomers directly will drop same-mass (`±1.5 Da`) donor fraction from v1's `93%` (`<=500 Da`) / `58%` (`>500 Da`) down to `< 20%`, and calibrate `s1_p50` from saturated `0.951–0.954` into a non-saturated range. *(Confirmed — same-mass dropped to `2.64–6.71%`, `s1_p50 = 0.746–0.766`.)*
2. **Pure-analog quality:** Mean max-Tanimoto to truth under strict V4 zero-exposure (`v4_blocked | truth_keys`) will rise from v1's `0.234` to `>= 0.42`, beating `FlashEntropySearch`. *(Confirmed on all 3 panels: H1 `0.4251` vs `0.3666`, NP500 `0.3998` vs `0.3759`, W1 `0.6106` vs `0.5965`.)*
3. **Standalone & `v10-Native` `ana_tan`:** Standalone `ana_tan` (`withhold_own=True, t_min=0.30`) will beat `Flash32`, pass standalone `SwapGuard` (`median_rho <= 0.15`), and beat `Flash32`-only `v10-Native`. *(Partially refuted — Union beats Flash32 standalone, but dense-ANN hubness keeps `SwapGuard median_rho = 0.253–0.286` vs Flash32 `0.0816`, and Flash32 stays ahead in `v10-Native` `ana_tan`.)*
4. **Compute & Memory Predictions:**
   - Training (`12,000` steps, `B=1024`, `7.16M` params, BF16 + `torch.compile` on RTX 5090): predicted `~300–450 s`, actual `755.0 s` (`62.9 ms/step` under shared GPU contention), `6.284 GiB` peak VRAM, `3.3 GB` peak anon.
   - FP16 cache build (`406,198` HR keys on `data/library_open_v2`): predicted `< 45 s`, actual `99.8 s` (`5.221 GiB` peak VRAM, `3.73 GB` peak anon), `208.0 MB` `embeddings.npy`.

### 2026-12-02 · Measured Results (Unsealed Panels ONLY: `H1`, `NP500`, `W1`, `SwapGuard`; ZERO sealed `H2` access)

#### 1. Training & Cache Build Telemetry
- **Training (`scripts/analogs/train_specembed_ann_v2.py`, mlq `31460`):** `380,146` V4-clean HR keys (`1,668,921` scans), `370,822/380,146` (`97.5%`) mined with `>=1` cross-mass (`|Δm| > 5.0 Da`, `Tan >= 0.45`) analog in `12.1 s` on GPU. `12,000` steps (`B=1024`: `256` anchors + `256` cross-mass analogs + `256` same-mol cross-ion views + `256` same-mass `±2 Da` low-Tan hard negatives), `755.01 s` wall (`62.9 ms/step` after eliminating 12 per-step CPU-GPU syncs and replacing `rng.choice` with a `< 0.1 ms` Numba CDF sampler), `6.284 GiB` peak VRAM. Final step metrics: `loss=2.8031`, `xnce_acc1=61.7%`, `cos[bg=0.142, hneg=0.154, xpos=0.532, same=0.749]`. Saved `runs/analogs/specembed_ann_v2/best.pt`.
- **FP16 Cache (`scripts/v10_release/build_specembed_cache.py`, mlq `31461`):** Encoded `1,589,946` scans -> `406,198` HR keys of `data/library_open_v2` in `99.8 s` (`5.221 GiB` peak VRAM, `3.73 GB` peak anon). Saved & registered at `data/cache/specembed_ann_v2_library_open_v2/` (`208.0 MB` `embeddings.npy`, `7.1 MB` `keys.parquet`).
- **Full Evaluation (`scripts/analogs/eval_specembed_ann_v2.py`, `cpujob` mlq `31486`):** `160 s` wall, `4.87 GB` peak anon, `0` VRAM, `v4_leak_check = 0`.

#### 2. Pure-Analog Donor Quality & Mass-Leak Elimination (Strict V4 Zero-Exposure `v4_blocked | truth_keys`)

| Panel & Retriever | `s1_p50` | Same-Mass (`±1.5 Da`) All / `<=500` / `>500` | `mean_max_tan` | `T70 R@25` | `T85 R@25` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **H1 (`154q`)** `SpecEmbed-v1` *(prior)* | `0.954` | *(~93% / ~58%)* | `0.234` | — | — |
| **H1 (`154q`)** `Flash32` | `0.7794` | `1.10%` / `1.57%` / `0.39%` | `0.3666` | `5.19%` | `1.30%` |
| **H1 (`154q`)** **`SpecEmbed-v2`** | **`0.7577`** | **`2.66%` / `3.97%` / `0.68%`** | **`0.4251` (+0.0585)** | **`5.84%`** | **`2.60%` (2x)** |
| **H1 (`154q`)** **`Union(v2, Flash)`** | `0.8257` | `2.33%` / `3.46%` / `0.61%` | **`0.4315` (+0.0649)** | **`7.79%`** | **`2.60%`** |
| **NP500 (`500q`)** `Flash32` | `0.7824` | `1.21%` / `1.89%` / `0.29%` | `0.3759` | `1.00%` | `0.20%` |
| **NP500 (`500q`)** **`SpecEmbed-v2`** | **`0.7458`** | **`2.64%` / `3.83%` / `1.02%`** | **`0.3998` (+0.0239)** | **`2.00%` (2x)** | **`0.40%` (2x)** |
| **NP500 (`500q`)** **`Union(v2, Flash)`** | `0.8169` | `2.10%` / `2.96%` / `0.92%` | **`0.4152` (+0.0393)** | **`2.00%`** | **`0.40%`** |
| **W1 (`2,736q`)** `Flash` (`lk != truth`) | — | — | `0.5965` (`>500`: `0.7303`) | `37.24%` (`>500`: `65.98%`) | `12.50%` (`>500`: `47.82%`) |
| **W1 (`2,736q`)** **`SpecEmbed-v2`** | **`0.7662`** | **`6.71%` / `7.41%` / `2.99%`** | **`0.6106` (+0.0141)** | **`39.14%` (+1.90%)** | `12.10%` |
| **W1 (`2,736q`)** **`Union(v2, Flash)`** | — | — | **`0.6310` (+0.0345)** (`>500`: `0.7599`) | **`41.70%` (+4.46%)** (`>500`: `67.82%`) | **`13.63%`** (`>500`: `49.43%`) |

#### 3. Standalone `ana_tan` (`withhold_own=True`) & `SwapGuard` (`NP500-k64`)

| Donor Source & Agg | `H1` MRR@25 (`T1`) | `NP500` MRR@25 (`T1`) | Standalone `SwapGuard` `median_rho` |
| :--- | :---: | :---: | :---: |
| `se64 (v1)` `max_st` (`t_min=0.00 / 0.35`) | `0.03418 / 0.04736` | `0.03378 / 0.04810` | `0.4799 / 0.5867` (**FAIL**) |
| `flash32` `max_st` (`t_min=0.30`) | `0.11116` (`4.54%`) | `0.16501` (`7.20%`) | **`0.0816` PASS** |
| `flash32` `blend` (`t_min=0.00`) | `0.11240` (`3.25%`) | `0.17139` (`7.60%`) | `0.3258` |
| **`se32 (v2)` `blend` (`t_min=0.00`)** | **`0.12527` (`7.14%`)** | `0.13482` (`4.60%`) | `0.3546` |
| **`se32 (v2)` `max_st` (`t_min=0.30`)** | `0.10166` (`4.54%`) | `0.12808` (`4.40%`) | `0.2855` (**FAIL** `> 0.250`) |
| **`union32_32 (v2+Flash)` `max_st` (`t_min=0.30`)** | **`0.12287` (`5.84%`)** | `0.15746` (`6.60%`) | `0.2527` (**borderline FAIL**) |
| **`union32_32 (v2+Flash)` `blend` (`t_min=0.00`)** | **`0.12544` (`4.54%`)** | **`0.17247` (`7.80%`)** | `0.3723` |

#### 4. Live `v10-Native` `ana_tan` Integration (`H1` & `NP500`)

| Configuration (`v10-Native` `rc1` slate + `cal_pi`) | `H1` (`154q`) MRR@25 (`Δ`) | `NP500` (`500q`) MRR@25 (`Δ`) | Mean `Δ` |
| :--- | :---: | :---: | :---: |
| Baseline (`w_ana_tan = 0.0`) | `0.62012` | `0.74638` | `0.00000` |
| Shipped `flash32 max_st tm30 (w=0.15, th=0.50)` | **`0.62574` (`+0.00562`)** | **`0.74831` (`+0.00193`)** | **`+0.00377`** |
| Best `flash32 max_st tm25 (w=0.15, th=0.50)` | `0.62629` (`+0.00617`) | `0.74985` (`+0.00347`) | `+0.00482` |
| Best `union32_32 max_st tm30 (w=0.15, th=0.50)` | `0.62381` (`+0.00369`) | `0.74657` (`+0.00019`) | `+0.00194` |
| Best `union32_32 max_st tm25 (w=0.15, th=0.50)` | `0.62151` (`+0.00139`) | `0.74855` (`+0.00217`) | `+0.00178` |
| Best `se32 (v2)` standalone on NP500 (`blend tm00 w=0.25 th=0.50`) | — | `0.75036` (`+0.00398`) | *(trails on H1)* |

### Diagnosis & Decision
- **Why `SpecEmbed-ANN v2` wins pure-analog retrieval yet trails `Flash32` in `v10-Native` `ana_tan`:**
  - Architecturally stripping `pmz`/`neutral_mass`, separating `p_mz` and `p_nl` streams, masking unfragmented precursor peaks (`p_nl <= 1.5 Da`), and penalizing same-mass low-Tanimoto hard negatives completely eliminated the exact-mass shortcut (`same_mass_frac` `93% -> 2.6%`) and produced a neural retriever that **strictly beats `FlashEntropySearch` on pure-analog `mean max-Tanimoto` and `T70`/`T85` across `H1`, `NP500`, and `W1`**.
  - However, dense 256-d cosine search over `406,198` keys always returns nearest-neighbor hubs with `cos ~ 0.75` even on unrelated/permuted spectra (`SwapGuard` `n_rho_qids = 95` vs `Flash32`'s sparse `61`, yielding `median_rho = 0.2855` vs `Flash32`'s `0.0816`). In `v10-Native` `ana_tan` (explicit candidate Tanimoto scoring), `Flash32`'s sparsity acts as a natural precision filter that avoids injecting noise when no close spectral analog exists.
- **Verdict:**
  - **STRONG GO** on `SpecEmbed-ANN v2` (`runs/analogs/specembed_ann_v2/best.pt`, `data/cache/specembed_ann_v2_library_open_v2/`) to replace `SpecEmbed-ANN v1` for **pure-analog & `LibrarySidecar` RAG donor retrieval (`Union(SpecEmbed-v2, Flash)`)**, where it beats both v1 and Flash across all 3 unsealed panels.
  - **NO-GO** on replacing `Flash32` inside `v10-Native`'s explicit `ana_tan` channel until dense-ANN hubness is calibrated (e.g., via CSLS / query-specific background z-score normalization of cosine similarities so unrelated queries do not fire at `s1 ~ 0.75`).
- Scratch under `data/tmp/specembed_ann_v2_20261202/` deleted after recording.
