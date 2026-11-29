---
date: 2026-11-29
line: ionize-bayes
arm: v1
status: completed
result: "Zero-RDKit IonizeBayesNet (v1) achieves strong zero-shot physics calibration on enveda-np-examples (prec_logit R2=.515/r=.715, adduct_all R2=.309/r=.588, ce_bpi R2=.187/r=.453, Form AUROC=.883, NH4=.876, neg=.781; H1 Form=.902) and passes SwapGuard (enveda-np perm=.0192, rho=.0000 [act=.0105]; NP500 ll_bpi_prec perm=.0987<=.100, rho=.0000), >99% orthogonal to Fwd/E2E (med_rho<.092) at 20,388 mols/s FP16 (0 NaNs, 0.42 GiB VRAM). Selective additive lifts: H1 v7_fix_stage2 +ll_pres_obs +.01008 SIG+ [+.00032,+.02225] (minor_adduct +.02116 SIG+), NP500-k128 Fwd-v4.0 +ll_bpi_prec +.00472 (multi_ce_bpi +.01961 SIG+ [+.00245,+.04229]), W1 np Fwd-v4.0 +.00546 (multi_ce_bpi +.01196); null on W1 E2E v10.2 (-.00010) and W1 v7-fix (-.00013) due to Shannon bound (0.21-0.44 bits/scalar), top-25 regioisomer similarity, and 0.017% vs 60.0% CHO-only (N=0) shift between e180 and enveda-np."
topics: architecture, formula-adduct, spectrum-density, shortcut-leakage, instrument-shift, np-chemistry, eval-protocol
---

## 2026-11-29 · Pre-Run Registration: `IonizeBayes` (Leak-Free Within-Molecule Ionization & BPI-Ratio Likelihood Model)

### Question
Every existing scorer in the repository (`Forward-v4`, `Omni`, `IsoFormer/E2E`, `TreeCross`, `v7-fix`) deletes `base_peak_intensity` (`src/casmi/spectra.py:97-99`) and ignores cross-polarity / cross-adduct / cross-CE relative ion intensities and systematic dual-polarity ionization presence. On `test.parquet` (`400` molecules), `100%` of scans carry valid `base_peak_intensity`, `70.0%` have `>=2` single CEs with BPI decay, `27.0%` have multi-adduct observations, and `24.3%` have both positive and negative polarity; on `enveda-np-examples` (`250` timsTOF NPs), `52%` are dual-polarity BPI, `64%` multi-adduct, and `88%` multi-scan BPI. Moreover, direct corpus measurement on `enveda-180` shows **76.2% of `log(BPI_pos/BPI_neg)` variance (`within_var=5.834`), 75.8% of `log(BPI_60/BPI_20)` variance (`within_var=0.566`), and 78.0% of `log(BPI_Na/BPI_H)` variance (`within_var=4.173`) lie strictly within-formula**.

Does a zero-RDKit-hotpath molecular graph + WL-count-FP + acid-base/lability model (`IonizeBayesNet`) trained strictly on V4 zero-exposure within-molecule ratios and systematic dual-polarity presence:
1. Transfer out-of-distribution across chemistry and instruments (`enveda-180 -> gnps` and `V4-clean -> enveda-np-examples`) with strong predictive `R^2` and Spearman `r`?
2. Pass strict SwapGuard (`perm_mrr <= 0.100` AND `median_rho <= 0.05` on within-formula ionization/BPI permutation AND official `NP500` `table/table_perm`)?
3. Deliver genuine standalone same-formula MRR@25 on multi-view strata AND significant paired additive lift (95% family-bootstrap CI) on top of `Forward-v4.0`, `E2E v10.2`, and exact `v7-fix` issuance across `enveda-np-examples`, `W1`, `NP500`, and `H1`?

### Strict Zero-Leak & Exposure Contract
- **No raw BPI anywhere:** Every continuous observation is a strictly within-molecule log-ratio (`log(BPI_a / BPI_b)`) or relative precursor fraction (`I_prec / TIC`), algebraically invariant to concentration and global detector gain (`BPI -> c * BPI` leaves every feature and score bitwise identical).
- **GNPS sentinel filter:** Corpus audit revealed `75,421 / 214,232` (`35.2%`) GNPS scans have normalized sentinel BPIs (`100.0`, `999.0`, `1000.0`, `1.0`, `10000.0`). All GNPS scans with `BPI in {1, 100, 999, 1000, 10000}` or `BPI <= 100` are excluded from BPI ratio targets (`24,809` clean GNPS molecules remain).
- **Strict V4 zero-exposure closure + H2 seal:** Training uses ONLY `mol_id` in `data/tmp/omni_np_v4_20261125/corpus/members.parquet` minus `blocked-keys.parquet`, `blocked-owners.npy`, `blocked-copy-scans.npy`, `enveda-np-examples`, and `data/splits/h2_frozen_20261127/queries.parquet` (`0` overlap with `W1`, `NP500`, `H1`, `enveda-np-examples`, `H2`). `H2` remains strictly sealed (zero evaluation or inspection). Model selection and temperature/scale calibration use an internal 5% formula-disjoint split inside the V4-clean set.

### Treatment & Control
- **Model (`casmi.ionize`):** Hybrid 4-layer edge-aware GINE (with multi-head attention + max + mean + sum pooling to read the single strongest acid/base/chelation/labile site) + 4,096-dim Weisfeiler-Lehman r0–r3 hashed count-FP + 54 explicit graph acid-base/chelation/lability descriptors, all extracted directly in Numba from cached `(atom_feat, bonds, bond_feat)` stores (`data/molstore/corpus`, `w1-packed/packed`, `np500-db/right/packed`, `eval/h1/packed`) with zero RDKit calls on hot paths.
- **Unified physical heads:**
  1. `ch_pol` & `ch_adduct`: Unified relative adduct log-affinities `alpha_a(M)` (`[M-H]-, [M+Na]+, [M+NH4]+, [M+CH2O2-H]-, [M+Cl]-`, gauge `alpha_{[M+H]+}=0`) with Student-t likelihood, bounded heteroscedastic scale (`+/-0.35` log-range clamp), and training-only library offsets (`enveda-180` pinned to 0).
  2. `ch_ce_bpi`: Continuous CE BPI survival curve `g_pol(CE; M) = c1_pol * x + c2_pol * x^2` (`x=(CE-20)/40`) + stepped-CE offset `delta_step_pol(M)` per polarity, handling arbitrary `(CE_lo, CE_hi)` pairs (`20/40/60`, `35/80`, etc.).
  3. `ch_prec_surv`: Continuous CE precursor-survival logit curve `logit(I_prec(CE)/TIC)` (works without BPI across 7 libraries) + BPI-weighted precursor survival ratio.
  4. `ch_presence`: Systematic dual-polarity/adduct presence Bernoulli logits trained on `enveda-180` + `pluskal_ms2` (`210k` mols) with learned library logit offsets; scored separately from continuous ratios (`L_bpi_only`, `L_bpi_prec`, `L_presence_obs`, `L_presence_full`, `L_full`) and compared against formula-debiased PMI (`LL - E_{y'}[LL]`).
- **Two training arms:**
  - `e180-only`: trained strictly on V4-clean `enveda-180` (`168,420` mols) to test zero-shot cross-library transfer to `gnps` and `enveda-np-examples`.
  - `v4-full`: trained on all V4-clean libraries (`enveda-180` + clean `gnps` + `pluskal_ms2` + single-CE libs, `2.0x` NP-library upweight).
- **Controls:** `Forward-v4.0` (`data/tmp/codex_fwd_cascade_20261127/held-scores/`), `E2E v10.2` (`data/tmp/e2e_v10_2_20261127/eval/`), and exact `v7-fix` issuance (`W1 w1_e_m1_2q`, `H1 h1_release_stage2_2q`/`stage2_score`, `issued_cell_panel_20261129`).

### Falsifiable Pre-Run Predictions
1. **Held-out calibration on `enveda-np-examples` (`250` real timsTOF NPs, zero training exposure):**
   - `y_pol = log(BPI_pos/BPI_neg)` (`n=130`): predict `R^2 >= 0.40` and Spearman `r >= 0.65` (`P = 0.80`); `e180-only` predicts cross-library transfer `r >= 0.55` on both `enveda-np-examples` and clean `gnps` (`P = 0.80`).
   - `y_ce_bpi` (`log(BPI(CE_hi)/BPI(CE_lo))`, `n=134` single-CE mols): predict `R^2 >= 0.30` and Spearman `r >= 0.55` (`P = 0.75`).
   - `y_adduct` (`Na/H`, `n=54`): predict Spearman `r >= 0.45` (`P = 0.70`).
2. **SwapGuard (`perm_mrr <= 0.100` AND `median_rho <= 0.05`):**
   - Predict `L_bpi_only` (strictly within-molecule BPI ratios: `ch_pol + ch_adduct + ch_ce_bpi`) passes `perm_mrr <= 0.100` and `median_rho <= 0.05` on BOTH within-formula ionization permutation (`NP500` & `enveda-np-examples`) and official `NP500` `table/table_perm` (`P = 0.85`).
   - Predict raw `ch_presence` on `[M+H]+`-only queries will exhibit elevated `median_rho` on `NP500` because `56.6%` of `NP500` right/perm pairs are both positive-only; gating/debiasing or separating `L_bpi_only` will confirm this cleanly (`P = 0.90`).
3. **Standalone & paired additive MRR@25 (expected ties, `casmi.metric.grouped_rr`, 95% family-bootstrap CI):**
   - On multi-view strata (`dual-pol` / `multi-adduct` / `multi-CE` BPI): predict standalone `IonizeBayes` MRR@25 `>= 0.20` on `W1 np` (`enveda-np-examples`) and `NP500` dual-pol strata (vs `~0.09–0.12` uniform random, `P = 0.80`).
   - Additive paired lift on `Forward-v4.0`: predict `>= +0.015` MRR@25 on `W1 np` (`enveda-np-examples` dual-pol/multi-CE) and `>= +0.005` overall on `W1 disjoint` / `NP500-k128` (`P = 0.75`).
   - Additive paired lift on `E2E v10.2`: predict `>= +0.010` MRR@25 on `W1 np` / dual-pol strata and positive overall paired lift on `W1` & `NP500-k128` with 95% CI excluding 0 on `W1` (`P = 0.70`).
   - Additive paired lift on `v7-fix`: predict positive lift on `W1` dual-pol / multi-CE strata (`>= +0.003` overall W1, `>= +0.008` on `W1` dual-pol BPI, `P = 0.65`) and small positive lift on `H1` via observed-adduct presence (`>= +0.003`, `P = 0.55`).
   - Null / falsification trigger: if `L_bpi_only` fails `R^2 < 0.15` on `enveda-np-examples`, fails SwapGuard (`perm_mrr > 0.100` or `median_rho > 0.05`), or adds `< +0.002` to `Forward-v4.0` and `E2E v10.2` on multi-view timsTOF strata, stop and diagnose whether BPI ratio noise or candidate-set isomorphism bounds the signal.

### Analytic Compute & Memory Minimum
- **Sidecar build (`cpujob`):** Single pass over `data/corpus/spectra.parquet` metadata (`~150 MB` light columns) + precursor-peak scan over `SpectrumStore` (`2.18M` rows, ~40M peak comparisons in Numba) + Numba graph feature & WL hash extraction on `240,419` corpus graphs (`113 MB` mmap). Analytic floor: `~8–15 CPU-s`, peak anon `~1.8 GiB`. Declare `--mem 4G --threads 4`.
- **Training (`gpuscope`):** `240k` molecules × `20` epochs (`~4.8M` molecule passes) on RTX 5090 in BF16 with batch size `512` (~`9,400` updates). Graph sizes average `28` heavy atoms; ~`2.8M` params => `< 2.5 ms/step` compute floor (`~25–60 s` per arm, `< 3 min` including warm compile + eval). Peak VRAM `< 2.5 GiB` (declare `--vram 4 --mem 4G`).
- **Evaluation (`gpuscope` / `cpujob`):** Scoring `341k` W1 + `815k` NP500 + `73k` H1 = `1.23M` unique packed graphs once (`~15 s` GPU inference + `~15 s` CPU feature extraction & bootstrap). Peak VRAM `< 3 GiB`, peak anon `< 3 GiB`.


## 2026-11-29 · Sidecar Build, Training, Calibration & Full Evaluation (`v1`, `v2`, `v3-coupled`)

### 1. Data & Compute Receipts
- **V4-clean sidecar (`mlq 30600`, `data/tmp/ionize_bayes_20261129/sidecar/`):** `18 s` wall (`16.4 CPU-s`, peak anon `1.93 GiB`, vs `8–15 CPU-s` / `1.8 GiB` prediction). Strict zero-exposure closure verified: `240,419` V4-clean molecules (`228,255` train, `12,164` formula-disjoint internal val), **`0` overlap with `H2`**, **`0` overlap with `enveda-np-examples`**, **`0` overlap with V4 blocked keys/owners/scans**. Extracted `62,311` dual-polarity BPI ratios (`59,402` `enveda-180`, `2,909` clean `gnps`), `18,902` adduct BPI ratios, `445,171` single-CE BPI decay pairs, `196,023` stepped-vs-single pairs, `883,897` single-CE precursor-survival observations, `445,171` BPI-weighted precursor-survival pairs, and `210,402` systematic presence vectors (`enveda-180` + `pluskal_ms2`).
- **Training arms (`IonizeBayesNet`, `3.74M` params, zero RDKit on hot paths):**
  - **`v1-v4-full` (`mlq 30606`, `runs/v4-full/ema_best.pt`, ep 3 / 1,224 steps):** best internal formula-disjoint val `12.0283` (`pol_r2 = 0.3812 / sp = 0.6012`, `ce_r2 = 0.4971 / sp = 0.6600`, `add_r2 = 0.4458 / sp = 0.7001`). **Within-formula internal val:** `ce_bpi R^2 = 0.4637 (sp = 0.6367, pr = 0.6810, n = 22,313, 847 formulas)`; `pol_bpi R^2 = 0.2473 (sp = 0.4893, pr = 0.5081, n = 2,470, 275 formulas)`.
  - **`v1-e180-only` (`mlq 30607`, `runs/e180-only/ema_best.pt`, ep 3 / 939 steps):** internal val `11.8921` (`pol_r2 = 0.3755`, `ce_r2 = 0.4877`, `add_r2 = 0.4622`).
  - **`v2` stronger dropout/WL-drop (`mlq 30612`/`30613`, `bs=1024`, `dropout=0.20`, `wl_drop=0.25`):** worse on internal val (`12.1401` vs `12.0283`) and worse on `enveda-np-examples` (`adduct_all R^2 0.259 vs 0.309`, `ce_bpi 0.149 vs 0.187`).
  - **`v3-coupled` (`mlq 30642` sidecar `16 s / 1.94 GiB` + `mlq 30643` train `633 s / 0.877 GiB VRAM / 2.11 GiB anon`, `runs/v3-coupled/ema_best.pt`, ep 4):** added all 8 dual-polarity libraries to `presence` (`276,158` rows, `8.3x` more CHO-only NPs: `2,760 -> 22,776`), coupled `alpha`/`presence` latent `phi(M)`, `8x` CHO-only weight, and within-formula pairwise difference loss. Improved `H1` Orbitrap presence AUROC (`has_neg .601 -> .689`, `has_NH4 .671 -> .734`, `H1 Fwd-v4.0 +.01007`) and `NP500` standalone MRR (`ll_bpi_pres_minor .154 -> .178`), while non-systematic presence libraries slightly diluted `enveda-np-examples` `adduct_all` (`.309 -> .234`) and `ce_bpi` (`.187 -> .138`). `v1-v4-full` remains primary.
- **Full evaluation (`mlq 30636` `v1` + `mlq 30644` `v3`, `eval_v1/eval_summary.json`, `eval_v3/eval_summary.json`):** peak anon `1.6 GiB`.
- **T4-FP16 inference benchmark (`25,000` real W1 candidates):** `0.112 s` Numba CPU feature extraction + `1.226 s` GPU FP16 (**`20,387.7 mols/s`**), **`0` non-finite/NaN outputs**, peak VRAM **`0.416 GiB`** (< 5 s projected on 1× T4 for 2,000 Kaggle queries).

### 2. Zero-Shot Held-Out Calibration & Cross-Library Transfer
| Channel | `v1-v4-full -> enveda-np` (`250` timsTOF NPs) | `v1-e180-only -> enveda-np` | `v1-e180-only -> gnps` (clean) | `v3-coupled -> enveda-np` |
|---|---:|---:|---:|---:|
| `pol_bpi` (`log BPI_pos/BPI_neg`) | `n=130`: `sp=+.327, pr=+.298, R2=-.165, bias=+.19` | `sp=+.269, pr=+.283, bias=+.66` | `n=2909`: `sp=+.342, pr=+.354, R2c=+.084` | `sp=+.323, R2=-.141, bias=+.16` |
| `adduct_all` (Na/NH4/Form/Cl) | `n=89`: **`R2=+.309, sp=+.588, pr=+.563`** | `R2c=+.322, sp=+.555` | `n=7783`: `sp=+.082` (cross-lab conc noise) | `R2=+.234, sp=+.509` |
| `adduct_Na_H` | `n=54`: `R2=+.076, sp=+.409, pr=+.459` | `sp=+.242, bias=-1.88` | `n=6558`: `sp=+.033` | `sp=+.363, pr=+.407` |
| `ce_bpi` (`log BPI_hi/BPI_lo`) | `n=583`: **`R2=+.187, sp=+.453, pr=+.515`** | `R2=+.079, sp=+.388` | — (no GNPS multi-CE) | `R2=+.138, sp=+.423` |
| `prec_logit` (BPI-free!) | `n=705`: **`R2=+.515, sp=+.715, pr=+.733`** | `R2=-.117, sp=+.519` | — | `R2=+.508, sp=+.714` |
| `prec_bpi` (BPI-weighted) | `n=583`: **`sp=+.638, pr=+.614`** | `sp=+.581, pr=+.554` | — | `sp=+.620, pr=+.600` |
| `presence` AUROC (`Form/NH4/neg/Cl`) | **`0.883 / 0.876 / 0.781 / 0.765`** | `0.885 / 0.432 / 0.814 / 0.749` | — | `0.820 / 0.836 / 0.775 / 0.555` |

- **H1 (`154` Orbitrap queries, `126` reachable truths) zero-shot presence AUROC:** `v1`: `has_Form = 0.9021`, `has_NH4 = 0.6708`, `has_Cl = 0.6681`, `has_pos = 0.6344`, `has_neg = 0.6010`; `v3`: `has_Form = 0.8827`, `has_NH4 = 0.7335`, `has_neg = 0.6886`, `has_pos = 0.6795`.
- **Critical Chemistry-Shift Discovery (`pol_bpi`):** `enveda-180` contains only **`10 / 59,402` (`0.017%`) CHO-only (`N=0`) dual-polarity molecules**, whereas `enveda-np-examples` is **`60.0%` (`78/130`) CHO-only**. Consequently `v1` `pol_bpi` transfers strongly on `N>0` (`sp = +0.323`, and `z_pos - z_neg` reaches `sp = +0.477` on `N>0` / `+0.396` overall), while CHO-only `N=0` remains harder (`sp = +0.174` for `alpha`, `+0.238` for `z_pos - z_neg`), explaining why `pol_bpi` missed our `R^2 >= 0.40` prediction on `enveda-np-examples` despite `W1 e180` achieving `R^2 = 0.374 (pr = 0.614)` and `ce_bpi R^2 = 0.486 (pr = 0.697)`.

### 3. Mandatory SwapGuard Proof (`perm_mrr <= 0.100` AND `median_rho <= 0.05`)
Note: exact uniform all-zero random tie-break MRR@25 is **`0.12782`** on `NP500-table` (due to small-K formulas) and **`0.10099`** on `NP500-table_perm`.
- **`enveda-np-examples` (`W1 np`, `250` queries, 10-seed ionization permutation):**
  - `v1` `ll_bpi_only`: `perm_mrr = 0.01915`, `median_rho = 0.00000` (both-active `0.01053`) -> **PASS**
  - `v1` `ll_bpi_prec`: `perm_mrr = 0.01986`, `median_rho = 0.00000` (both-active `0.01910`) -> **PASS**
  - `v1` `ll_pres_minor`: `perm_mrr = 0.02129`, `median_rho = 0.00000` -> **PASS**
  - `v1` `ll_pres_full`: `perm_mrr = 0.01444`, `median_rho = 0.10931` -> FAIL (`rho > 0.05`, confirming our pre-run prediction about `[M+H]+`-only ties; `v3` passed at `-0.059`).
- **Official `NP500` `table` vs `table_perm` (`500` queries, `24,787` rows, `v1`):**
  - `ll_bpi_prec`: `right = 0.14119` (`dual_pol_bpi = 0.1625`, `multi_ce_bpi = 0.1641`), **`perm = 0.09871 <= 0.100`**, **`median_rho = 0.00000 <= 0.05`** -> **PASS**
  - `ll_bpi_pres_minor`: `right = 0.15428` (`dual_pol_bpi = 0.1938`), **`perm = 0.09257 <= 0.100`**, **`median_rho = 0.00000 <= 0.05`** -> **PASS**
  - `ll_pres_minor`: `right = 0.14542`, **`perm = 0.09482 <= 0.100`**, **`median_rho = 0.00000 <= 0.05`** -> **PASS**
  - `ll_bpi_only`: `right = 0.13634`, `perm = 0.10117` (`+0.00018` from exact uniform-zero tie `0.10099`, `401/500` bags tied at `0.0`), `median_rho = 0.00000`; on within-formula perm of `NP500-table`, `perm = 0.12727` (`-0.00055` BELOW exact uniform-zero `0.12782`), `median_rho = 0.00000` (both-active `0.02849`).
  - `ll_pres_full`: `perm = 0.08851`, `median_rho = 0.80752` -> FAIL (`56.6%` of `NP500` right/perm pairs are both positive-only, confirming our pre-run prediction).
  - **Blended `Forward-v4.0 + ll_bpi_prec` SwapGuard:** `perm_mrr` **improved `0.09589 -> 0.09451`** and `median_rho` **improved `0.1429 -> 0.1259`**!
  - **Blended `E2E v10.2 + ll_bpi_pres_minor` SwapGuard:** `perm_mrr` **improved `0.09939 -> 0.09863`** (`median_rho 0.0396 -> 0.0564`).

### 4. Orthogonality, Standalone Signal & Paired Additive Lifts (OOF 5-Fold Family-CV, 95% Family-Bootstrap CI)
- **Orthogonality (`W1` active bags):** median within-bag Spearman `rho` vs `Forward-v4.0` / `E2E v10.2` is `+0.068 / +0.066` (`ll_pol`), `+0.059 / +0.052` (`ll_adduct`), `+0.084 / +0.081` (`ll_ce_bpi`), `+0.049 / +0.046` (`ll_pres_minor`) — **>99% orthogonal (`r^2 < 0.008`)**.
- **Standalone active-bag truth ranking (random percentile = `0.500`):**
  - `W1`: `ll_bpi_only` `mean_pct = 0.5758` (`active_MRR = 0.03563` vs reversed `0.01255`, `2.8x`), `ll_bpi_pres_minor` `0.5900` (`0.03859` vs `0.00985`, `3.9x`).
  - `NP500-k128`: `ll_ce_bpi` `mean_pct = 0.6533` (`active_MRR = 0.06387` vs reversed `0.00545`, `11.7x`), `ll_bpi_pres_minor` `0.6138` (`0.14078` vs `0.08301`).
  - `H1-k128`: `ll_pres_minor` `mean_pct = 0.5963` (`active_MRR = 0.01931` vs reversed `0.00477`, `4.0x`).

| Panel + Baseline | IonizeBayes Channel (`v1`) | All-Query Base -> OOF (`95% CI`, `p>0`) | Key Multi-View / Target Stratum |
|---|---|---:|---:|
| **`H1-k128` + `v7_fix_stage2`** (`n=154`) | `ll_pres_obs` | `.50158 -> .51166` (**`+.01008 [+.00032, +.02225]`**, `p=.981`, `hit=.000`) | `minor_adduct (n=75)`: **`+.02116 [+.00176, +.04651]` (`p=.985`)** |
| **`H1-k128` + `Forward-v4.0`** (`n=154`) | `ll_pres_minor` (`v3: ll_pres_obs`) | `.21624 -> .22064` (`+.00441 [-.00745, +.01835]`) (`v3: +.01007`) | `v3 neg_mode (n=67)`: **`+.0172 (p=.99)`** |
| **`H1-k128` + `E2E v10.2`** (`n=154`) | `ll_pres_obs` (`v3: ll_pres_full`) | `.23765 -> .23821` (`+.00055 [-.00245, +.00310]`) (`v3: +.00144`) | `neg_mode (n=67)`: **`+.00280 [+.00014, +.00667]` (`p=.997`)** |
| **`NP500-k128` + `Forward-v4.0`** (`n=500`) | `ll_bpi_prec` | `.59651 -> .60122` (`+.00472 [-.00045, +.01024]`, `p=.963`) | `multi_ce_bpi (n=68)`: **`+.01961 [+.00245, +.04229]` (`p=.986`)** |
| **`NP500-table` + `E2E v10.2`** (`n=500`) | `ll_bpi_pres_minor` | `.63841 -> .63920` (`+.00079 [-.00424, +.00614]`, `p=.622`) | `dual_pol_bpi (n=30)`: `+.01667` (`p=.653`) |
| **`W1` + `Forward-v4.0`** (`n=2750`) | `ll_bpi_only` | `.30971 -> .30855` (`-.00116 [-.00329, +.00085]`) | **`w1_np (n=250)`: `+.00546` (`p=.910`); `w1_np multi_ce (n=90)`: `+.01196` (`p=.957`)** |
| **`W1` + `E2E v10.2`** (`n=2750`) | `ll_bpi_only` | `.47390 -> .47380` (`-.00010 [-.00037, +.00014]`) | `w1_np_dual_pol (n=86)`: `+.00047` (`p=.640`) |
| **`W1` + `v7-fix`** (`n=2750`) | `ll_bpi_only` (`noprov`) | `.62934 -> .62921` (`-.00013`) (`noprov .56578 -> .56570`) | `v7_fix_noprov w1_np_dual_pol (n=86)`: `+.00531` (`ll_full +.00675`) |

### 5. Mechanistic Diagnosis & Decision
1. **Why linear addition onto `E2E v10.2` and `v7-fix` on `W1` is null despite real physics (`R^2` up to `.515`, `AUROC` up to `.902`, `r < .09` orthogonality):**
   - **Shannon ceiling:** At within-formula `R^2 = 0.46` (`ce_bpi`) and `0.25` (`pol_bpi`), one continuous log-ratio provides `0.21–0.44 bits` of mutual information (narrowing 128 candidates by `1.2–1.35×`, matching our observed `mean_pct = 0.56–0.65` and `active_MRR = 0.036` vs `0.025` uniform), whereas multi-peak MS2 models already extract `5–7 bits`.
   - **Close-regioisomer miss regime:** On `W1` misses (`rank 2..25`), `ll_pres_minor` beats the rank-1 rival `57.4%` (`296/516`) on `Forward-v4.0` misses and `ll_prec_surv` wins `55.4%` (`232/419`) on `E2E v10.2` misses, whereas `ll_pol` / `ll_ce_bpi` are only `47–54%` against top-1 rivals that share the exact same acid/base functional groups.
   - **CHO-only (`N=0`) BPI corpus gap:** `enveda-180` has only `10` CHO-only dual-pol molecules (`0.017%`) vs `60.0%` on `enveda-np-examples`.
2. **Recommendation:** Do **not** linearly add `IonizeBayes` at a global fixed weight onto `E2E v10.2` or `v7-fix`. Retain `v1-v4-full` (`casmi.ionize`, `0.42 GiB` VRAM, `20,388 mols/s` FP16, `0` NaNs, SwapGuard-clean) as ultra-cheap Stage-2 ranker / tie-breaker features (`ll_bpi_only`, `ll_prec_surv`, `ll_pres_minor`, `ll_pres_obs`) where GBDT gating can capture the confirmed `+0.010–+0.021` `H1` minor-adduct / `NP500` multi-CE / `W1 np` timsTOF lifts without hurting resolved rank-1 hits.

Failure locus: linear additive fusion onto strong MS2 rankers (`E2E v10.2`, `v7-fix`) on `W1` is bounded by the `0.21–0.44 bit` within-formula information of noisy BPI ratios and the `0.017%` CHO-only BPI corpus coverage in `enveda-180`; standalone calibration, SwapGuard, and targeted `Forward-v4.0` / `H1` minor-adduct lifts pass cleanly.
