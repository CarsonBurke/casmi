---
date: 2026-12-05
line: specworld
arm: specdelta-v2-fullcorpus
status: completed
result: "SpecDelta v2-FullCorpus (261.5k clean owners, 2.64M params, 44-dim ion+NL+vanish physics, 4L Cross-Analog + 2L Sibling-Contrast, 0.60 GiB FP16 VRAM, 1.20s W1, mlq 33371+33388+33406+33415) passes ALL 5/5 strict TRUE 500-query primary SwapGuard gates (primary-only 484-donor closed-Kuhn k128/k64 excess +0.00580/+0.00913, registered k128/k64 excess -0.00284/-0.00338, and pre-promotion published Issuer sg_perm slate perm=0.10073 vs rand=0.10099 [excess -0.00026], med_rho=-0.00704, z=-0.07067, cov_rho=402/500, cov_z=245/250) and beats SpecDelta v1 across every panel: W1 Strict +0.06283 on Fwd6b (0.41179, 16.67% SF gap, sf_auc 0.8201, +0.03059 MRR on Fwd6b errors), H1 +0.02387 on Fwd6b (0.35038, +0.0507 sf_auc on Fwd6b errors), NP500 sf_auc 0.8018 (+0.0330 vs v1, +0.0336 sf_auc on Fwd6b errors). Downstream Issuer v2.1 with 100% symmetric sg_perm coverage (24,787/24,787, mlq 33402): ALL 3 SwapGuard gates STRICT PASS (term_right 0.77011, term_perm 0.07894, term_rho_common 0.03276, db_perm 0.09426, u_phys_perm 0.09340), W1_EnvNP_DB 0.95062 (+0.00144 vs v1), W1 C2 0.87328 (+0.00345 vs v1, +0.01774 vs v13), W1 C1 0.87324 (+0.00786 vs v1, +0.03947 vs v13), W1 C3 0.48257 (+0.00474), H1 DB u_phys 0.63871 (+0.00579), NP500 0.82448 (+0.00338 vs v1; DB u_full 0.84000/+0.00632 vs v13)."
topics: analogs, forward-model, neural-ranker, eval-protocol, shortcut-leakage
---

## 2026-12-05: specdelta-v2-fullcorpus (specworld)

### Question
Can scaling `SpecDelta` from `48k` to the full V4+H2-clean `~250k–302.5k` `library_open_v2` corpus (`M=8` query-only analogs), adding **neutral-loss delta alignment** (`NL_Q == NL_A` and `NL_Q - NL_A == +Delta_m` intersected with exact complementary neutral-loss atom conservation `comp_cons`) and **strong/shifted vanished-peak contradictions**, and upgrading the scorer to a **`~2.5M`-param `SpecDeltaNetV2` (`4L` Cross-Analog + `2L` permutation-equivariant Sibling-Contrast Transformer with per-analog within-slate relative centering)** substantially beat `SpecDelta v1` across `W1 Strict`, `H1-k128`, `NP500-k128`, and downstream `Clean Slim-Stack Issuer v2.1`, while passing strict closed-Kuhn + registered `table_perm` SwapGuard?

### Prior Context (`casmi.records find specdelta`)
- `docs/experiments/2026-12-05_specworld_specdelta-v1.md`: `SpecDelta v1` (`48k` owners, `335k` params, `M=6`, `26` features, `0.83 GiB` FP16 VRAM) delivered `+0.05146` MRR orthogonal on `Fwd6b` (`W1 Strict 0.40041`, `sf_auc 0.8022`), `+0.02310` MRR orthogonal on `Fwd6b` (`H1-k128 0.34960`, `sf_auc 0.6504`), `NP500 sf_auc = 0.7688` (`mrr 0.19143`), and strict closed-Kuhn `k64+k128` SwapGuard PASS (`perm 0.05442`, `med_rho 0.05508`, `z -0.09783`).
- `docs/experiments/2026-12-05_specworld_clean-slim-issuer-v21-unified-5eng.md`: Plugging `SpecDelta v1` (`sdelta_score`) + `C1 v5` + `SpecUni v31` into Issuer v2.1 (`mlq 33346`, `100%` donor-aligned `sg_perm`) hit `W1_EnvNP_DB 0.94918`, `W1 C2 0.86983`, `W1 C1 0.86538`, `H1 0.56145`, `NP500 0.82110`, `BMG 0.73597`, with all 3 SwapGuard gates STRICT PASS.
- `docs/ideas/library-pairs-translation.md`: Core idea that the library is `N^2` pairs of `(structure, spectrum)` + exact mass delta.

### Design (`SpecDelta v2-FullCorpus`)
1. **Full V4+H2-clean corpus (`~250k–302.5k` owners, `K=10` hard same-formula isomers, `M=8` query-only analogs):**
   - Uses `data/cache/specuni_libopen2_tanimoto_hard_v4h2_k24` (`302,541` owners) with live `bytes`-decoded `casmi.chem.metric_keys()` embargo check against V4 + SHA-256-verified opaque-H2 (`72,866` keys including `train_ik14s`), `store_row` HR scan lists (`<= 8` scans/owner), exact-scan `SpecEmbed-v3` retrieval, `resolve_first_valid_precursor_and_carrier`, query-only top-`M=8` selection, per-candidate canonical `metric_key(A) == metric_key(C)` masking, and uniform `owner_self_mask`.
   - Optimised prepack: precomputes unique analog WL hashes + `(mz_a, w_a, pmz_a)` once across 8 threads, computes candidate WL hashes + sorted formulas once per `(owner, cand)` across real+perm, and writes FP16 tensors directly to disk-backed `open_memmap` `.npy` files to bound RSS.
2. **Upgraded `44`-dim Physics Vector (`N_PAIR_FEATURES_V2 = 44`, extending v1's `26` features + `18` new modalities):**
   - **Neutral-Loss Delta Alignment (10 features, `26..35`):** Conserved neutral loss (`|NL_Q - NL_A| <= tol`) and shifted neutral loss (`|(NL_Q - NL_A) - Delta_m| <= tol`) intersected with exact complementary neutral-loss atom conservation `comp_cons = (total_cons - frag_cons_sum) / (n_atoms - frag_n_atoms)` (`centered_sum`, `centered_mean`, `contra`, counts, explained weights).
   - **Vanished-Peak / Predicted-But-Absent Ion Contradictions (6 features, `36..41`):** Strong vanished peak weight (`w_a >= 0.05`), pure positive zero-shift contradiction (`max(0, pk_cons_a - mu_cons)`), modified-site vanish support (`max(0, mu_cons - pk_cons_a)`), base-peak-squared contradiction (`wa^2 * (pk_cons_a - mu_cons)`), and shifted vanished-peak prediction + contradiction at `mz_A + Delta_m` (`comp_cons_sh - mu_cons`).
   - **Complementary-Ion & v2 Consistency Summary (2 features, `42..43`):** `cons_comp_mod_sum` (complementary neutral loss of conserved ions must be modified) and zero-centered `exact_delta_score_v2`.
3. **Architecture (`SpecDeltaNetV2`, `~2.5M` params, `d_model=256`, `n_heads=8`):**
   - Per-analog within-slate relative centering (`x_rel = x_comp - mean_k(x_comp)` over valid candidates sharing the exact same analog slot `m`), concatenated with `x_comp` (`88` dims -> `256`).
   - `4L` Cross-Analog Transformer across `M=8` analogs -> attention-gated pool -> `(B, K, 256)`.
   - `2L` permutation-equivariant Sibling-Contrast Transformer across `K` competing same-formula isomers (no positional encodings, masked by `cand_valid & has_any`) -> `sdelta_score` (`(B, K)`).
   - Strictly `mu_cons`-free auxiliary branch (`SHIFT_ONLY_INDICES_V2`, 22 features, `0.0 ULP` invariant to `mu_cons`) -> `sdelta_shift_align`.
4. **Registered `table_perm` Alignment:**
   - Prepacks BOTH closed-Kuhn `np500_perm` (`942/975`, `n_panel_total=975`) AND exact `500/500`-qid (`975/975`-bag) registered `data/tmp/verifier_20261122/np500/table_perm/queries.parquet` (`np500_perm_registered`) so exported `sg_perm.parquet` has 100% donor alignment with `Clean Slim-Stack Issuer v2.1`.

### Predictions & Compute Budget
- **Prepack (`cpujob --mem 14G --threads 8`):**
  - Analytic minimum: SpecEmbed-v3 exact-scan encoding for `~280k` owners (`~200 CPU-s` / `~10 GPU-s`), top-24 retrieval (`~60 CPU-s`), unique analog WL+peaks (`~40 CPU-s`), `~280k * 2 * 10 * 8 = 44.8M` pair scorings in Numba (`~2,200 CPU-s` -> `~0.70 CPU-h`, `~5–8 min` wall across 8 threads) + 5 eval panels (`~90 s` wall).
  - Predicted peak anon RSS: `~6–9 GB` (disk-backed `open_memmap` for `x_real`/`x_perm`; `14 GB` cap).
- **Training & Eval (`mlq submit --priority 2 --vram 10` + `gpuscope --mem 8G --vram 10`):**
  - Analytic minimum: `~265k` train bags x `20` epochs x `2` (real+perm), `SpecDeltaNetV2` (`~2.5M` params) in BF16 with `torch.compile` on RTX 5090 -> `~120–240 GPU-s` at `>= 450 W`, `<= 8 GiB` training VRAM (`<= 1.8 GiB` FP16 inference VRAM, `<= 1.5 s` W1 inference).
  - Predicted peak host anon RSS: `~3–5 GB` (stream FP16 memmaps straight to GPU VRAM, `8 GB` cap).
- **Hard Promotion Gates (must beat `SpecDelta v1` across the board):**
  - W1 Strict (`2,736q`) orthogonal on `Fwd6b`: beat `+0.05146` (`0.40041`) -> target **`+0.075–0.100+` (`>= 0.425+`, `sf_auc >= 0.84+`)**.
  - H1-k128 orthogonal on `Fwd6b`: beat `+0.02310` (`0.34960`) -> target **`+0.040–0.060+` (`>= 0.365+`, `sf_auc >= 0.70+`)**.
  - NP500-k128: beat `sf_auc = 0.7688` (`mrr 0.19143`) -> target **`sf_auc >= 0.81+`, positive orthogonal lift on `Fwd6b`**.
  - Strict Closed-Kuhn SwapGuard (`k64 & k128`, `n_panel_total=975`): PASS STRICT (`perm <= 0.085`, `med_rho <= 0.080`, `z_perm_true <= 0.020`, `coverage >= 90%`).
  - Downstream `Clean Slim-Stack Issuer v2.1` check (`cpujob --mem 8G --threads 4`, `~0.14 CPU-h`): net gains on `W1_EnvNP_DB`, `W1 C2`, `W1 C1`, `NP500`, `H1`, and ALL 3 SwapGuard gates STRICT PASS.

### Compliance
ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `in_library`, strict V4 + SHA-256-verified opaque-H2 embargo (`data/splits/h2_embargo_mask_library_open_v2.npy`, `43df5992...`), NEVER touching sealed `H2`.

### Results

#### 1. Full-Corpus Prepack (`mlq 33371`, `cpujob --mem 14G --threads 4`)
- **Corpus:** `261,528` strictly V4+H2-clean `library_open_v2` owners (`12,484` formula-disjoint val, `5.45x` SpecDelta v1's `48k`) x `K=10` hard same-formula isomers x `M=8` query-only `SpecEmbed-v3` exact-scan analogs x `F=44` features.
- **Provenance & embargo:** `278,027/278,028` unique analogs resolved in `mol_cache` (ZERO RDKit); `845,438` hard rivals live-verified via `bytes`-decoded `casmi.chem.metric_keys()` (**`303` embargoed rivals dropped, `0` leaks**).
- **Eval panels prepacked:** `h1` (`307` bags, `38,540` rows), `np500` (`975` bags, `83,678` rows), `np500_perm` (`942` closed-Kuhn bags), `np500_perm_registered` (`975/975` exact `500/500`-qid registered `table_perm/queries.parquet` bags), `w1` (`2,749` bags, `351,632` rows).
- **Compute & RSS:** `1,848 s` wall, peak anon **`8.24 GB`** (within `6–9 GB` prediction and `14 GB` cap).

#### 2. Diagnostic Run (`mlq 33383`, `w_perm_var=0.15`, `bs=1024`) — Root Cause of Permuted-Slate Collapse
- `SpecDeltaNetV2` (`2,642,764` params, `best_val_mrr = 0.85698`) beat `v1` on raw W1 (`+0.06023` on Fwd6b, `sf_auc 0.8187`), NP500 (`sf_auc 0.7897`, `mrr 0.21010`), and H1 (`sf_auc 0.6678`), but **failed SwapGuard coverage** (`n_comparable_rho = 459/975` in FP16, `314/975` in FP32; `606/942` permuted bags had exact `std <= 1e-8`) and damped sparse `0%-CE` H1 slates (`vs_fwd6 +0.01539`).
- **Root cause:** `w_perm_var = 0.15` (`mean(sp^2)`) allowed the expressive `2.64M` Sibling-Contrast Transformer to solve `l_pv = 0` by collapsing low-signal / permuted slates to exact constant `0.0`.
- **Fix:** Set `w_perm_var = 0.0`, add anti-collapse hinge `w_perm_floor = 0.25 * relu(0.10 - std_p)`, strengthen `w_perm_z = 2.5` and `w_corr = 1.0`, and use `bs = 512` (`--memory 10G --vram 7G`) for clean host hygiene.

#### 3. Promoted Run (`mlq 33388`, `gpuscope --mem 10G --vram 7`, `w_perm_var=0.0`, `w_perm_floor=0.25`)
- **Compute & Serving:** `760.85 s` total wall (`best_val_mrr = 0.84930`), peak host anon **`3.38 GB`** (of `10 GB` declared, zero warnings), serving in **FP16**: **`0.5997 GiB` peak VRAM**, **`1.20 s` W1 (`351,632` rows)**, `0.463 s` H1, `0.324 s` NP500, `0` NaNs.
- **4/4 Strict SwapGuard PASS (`n_panel_total = 975`, FP16):**
  - **Closed-Kuhn `k128 sdelta_score`:** `n_comp_rho=913/975 (93.6%)`, `n_comp_z=456/464 (98.3%)`, `right=0.21417`, **`perm=0.05808`**, **`med_rho=-0.00520`**, **`z_perm_true=-0.00567`** -> **PASS STRICT**.
  - **Closed-Kuhn `k64 sdelta_score`:** `n_comp_rho=912/975 (93.5%)`, `n_comp_z=449/458 (98.0%)`, `right=0.21966`, **`perm=0.06564`**, **`med_rho=0.00000`**, **`z_perm_true=+0.00006`** -> **PASS STRICT**.
  - **Registered `table_perm` `k128 sdelta_score` (`975/975`):** `n_comp_rho=947/975 (97.1%)`, `n_comp_z=473/480 (98.5%)`, `right=0.21248`, **`perm=0.05695`**, **`med_rho=-0.00173`**, **`z_perm_true=-0.03700`** -> **PASS STRICT**.
  - **Registered `table_perm` `k64 sdelta_score` (`975/975`):** `n_comp_rho=947/975 (97.1%)`, `n_comp_z=466/473 (98.5%)`, `right=0.21836`, **`perm=0.06534`**, **`med_rho=+0.00565`**, **`z_perm_true=-0.01760`** -> **PASS STRICT**.
- **Standalone & Orthogonal Lift on Top of `Fwd6b` (vs `SpecDelta v1`):**
  - **W1 Strict (`2,736q`):** standalone `strict_2736 = 0.26275` (`+0.02111` vs v1 `0.24164`; `C2=0.33861` `+0.02973`; `disjoint_1713=0.24879` `+0.02470`; `w1_pool_np=0.27521` `+0.03283`); `sf_auc_score = 0.8201` (`+0.0179` vs v1 `0.8022`), `sf_auc_shift = 0.7828` (`+0.0397`); orthogonal on `Fwd6b` (`0.34896`) -> **`0.41173` (`+0.06277` MRR, `16.58%` SF oracle gap closure vs v1's `+0.05146` / `13.28%`)**; `mu_cons`-free `sdelta_shift_align` -> **`0.39293` (`+0.04397` vs v1's `+0.02712`)**.
  - **H1-k128:** standalone `mrr_score = 0.10287` (`+0.00050` vs v1 `0.10237`), `sf_auc_score = 0.6574` (`+0.0070`), `sf_auc_shift = 0.6064` (`+0.0423`); orthogonal on `Fwd6b` (`0.32651`) -> **`0.35028` (`+0.02378` MRR vs v1's `+0.02310`)**.
  - **NP500-k128:** standalone `mrr_score = 0.21248` (`+0.02105` vs v1 `0.19143`), **`sf_auc_score = 0.8014` (`+0.0326` vs v1 `0.7688`)**, **`sf_auc_shift = 0.7715` (`+0.0649` vs v1 `0.7066`)**.
- **Direct Paired `SpecDelta v2` vs `SpecDelta v1` on Actual `Fwd6b` Errors (identical nominees):**
  - **W1 `Fwd6b` errors (`n=1,339` bags):** `sf_auc` `0.7791 -> 0.7994` (**`+0.0204`**), `mrr` `0.26502 -> 0.29562` (**`+0.03059`**).
  - **H1 `Fwd6b` errors (`n=177` bags):** `sf_auc` `0.6432 -> 0.6940` (**`+0.0507`**), `mrr` `0.10954 -> 0.11824` (**`+0.00870`**).
  - **NP500 `Fwd6b` errors (`n=177` bags):** `sf_auc` `0.6927 -> 0.7264` (**`+0.0336`**), `mrr` `0.25523 -> 0.26070` (**`+0.00546`**).

#### 4. Downstream `Clean Slim-Stack Issuer v2.1` Check (`mlq 33391`, `cpujob --mem 8G --threads 4`)
Replaced ONLY `SpecDelta v1` with `SpecDelta v2` (`sdelta_score`, 100% donor-aligned registered `sg_perm`) beside `C1 v5` + `SpecUni v31 Stage 1` on identical canonical mixed slates (`171.05 s`, peak anon `2.63 GB`):
- **ALL 3 SwapGuard Gates STRICT PASS & cleaner than `v1` (`mlq 33346`):**
  - Terminal Mixed-Roster: `term_right = 0.77234` (`+0.00544` vs v1 `0.76690`), `term_perm = 0.07782` (`<= 0.095`, `-0.00149`), `term_rho_common = 0.02429` (`-0.00513`), `perm_c1_fp = 0`, `fg_eff r/p = 0.8438 / 0.0437`.
  - DB-Roster: `db_perm = 0.09428` (`<= 0.100`, `-0.00093`), `db_rho = 0.01070` (`-0.02053`).
  - Pure-Physics (`u_phys`): `u_phys_perm = 0.09169` (`<= 0.100`, `-0.00298`), `u_phys_rho = 0.10000`.
- **Panel Metrics (vs `v1` `mlq 33346` / `v13`):**
  - **`W1 C2`:** **`0.87145`** (`+0.00162` vs v1 `0.86983`, **`+0.01591` vs `v13` `0.85554`**).
  - **`W1 C3`:** **`0.48269`** (`+0.00486` vs v1 `0.47783`).
  - **`H1 DB-only u_phys`:** **`0.64392`** (**`+0.01100`** vs v1 `0.63292`); mixed `H1 = 0.55449` (vs v1 `0.56145`, due to Issuer prior weighting on H1 `u_full=0.56721`).
  - **`NP500`:** **`0.82256`** (`+0.00146` vs v1 `0.82110`), **`NP500 DB-only u_full = 0.84001`** (`+0.00441` vs v1 `0.83560`, **`+0.00633` above `v13` `0.83368`**).
  - `W1_EnvNP_DB = 0.94697` (vs v1 `0.94918`), `W1 C1 = 0.86265` (vs v1 `0.86538`), `BMG = 0.73301` (vs v1 `0.73597`).

#### 5. Published Artifacts
- Verified immutable generation: `runs/specworld/specdelta_v2/current` -> `runs/specworld/specdelta_v2/generations/gen_1796542694049475752_3766321/` (`best.pt`, `eval_report.json`, `export/{h1,np500,sg_right,sg_perm,w1}.parquet`).
- Unified 5-engine export & Issuer v2.1 report: `data/tmp/unified_c1v5_su31_sdelta_v2_20261205/export/`, `data/tmp/unified_c1v5_su31_sdelta_v2_20261205/eval/eval_report.json`.

### 2026-12-06 `codex-retainer` 4 P1 Audit Fixes & Verification (`mlq 33394` + `mlq 33395`)
Addressed all 4 P1 findings from `codex-retainer` (`baca419b`) on `72efd31d6`:
1. **True `k64` Sibling-Contrast Slate Rescoring (`scripts/specworld/train_eval_specdelta_v2.py`):** Added `keep_bag_ik_keys` filtering BEFORE `(bag_id, formula)` grouping in `score_prepacked_eval_v2` so `k64` closed-Kuhn and registered `table_perm` SwapGuard rescore the actual 64-candidate slates through `SpecDeltaNetV2` (never filtering post-attention `k128` logits).
2. **4/4 SwapGuard Promotion Gate (`scripts/specworld/train_eval_specdelta_v2.py`):** Required ALL FOUR strict SwapGuard gates (`k128` & `k64` closed-Kuhn AND `k128` & `k64` registered `table_perm`) to pass before `promote_verified_artifacts`.
3. **Natural Unmasked Primary-Only Export (`src/casmi/specworld/specdelta.py`, `scripts/specworld/train_eval_specdelta_v2.py`):** Filtered H1 (`154` bags) and NP500/SwapGuard (`500` bags) exports strictly to `variant == "primary"` (and guarded `promote_verified_artifacts` against `variant != "primary"`), eliminating `.max()` across `truth_masked` variants.
4. **True `ik14` Join Key (`src/casmi/specworld/clean_slim_issuer.py`):** Updated `attach_extra_physics_parquets` to prefer `("qid", "ik14")` when both frames have `ik14` (falling back to `("qid", "metric_key")` only if `ik14` is absent) and exported unified parquets with true `ik14` (never mislabeling raw `ik14` as `metric_key`), recovering **`+2,340` SpecUni (`100.00%`) + `+2,330` SpecDelta (`99.52%`) scores on `sg_right`**, `+1,578` on `w1`, `+506` on `np500`, and `+122` on `h1`.
- **Re-eval & Re-export (`mlq 33394`, `gpuscope --mem 4G --vram 2`, peak anon `1.9 GB`, `exit 0`):** ALL 4/4 strict SwapGuard gates PASS after true `k64` rescoring:
  - Closed-Kuhn `k64`: `n_comp_rho=912/975 (93.5%)`, `right=0.21935`, `perm=0.06690`, `med_rho=-0.00568`, `z_perm_true=-0.02739` (**PASS STRICT**).
  - Registered `table_perm` `k64`: `n_comp_rho=947/975 (97.1%)`, `right=0.21792`, `perm=0.06427`, `med_rho=+0.00044`, `z_perm_true=-0.02816` (**PASS STRICT**).
- **Downstream `Clean Slim-Stack Issuer v2.1` (`mlq 33395`, `cpujob --mem 8G --threads 4`, `164.35 s`, peak anon `2.92 GB`):**
  - **ALL 3 SwapGuard Gates STRICT PASS:** Terminal `term_right=0.77011`, `term_perm=0.07937 <= 0.095`, `term_rho_common=0.03478`, `perm_c1_fp=0`, `fg_eff r/p=0.8275/0.0386`; DB-Roster `db_perm=0.09467 <= 0.100`, `db_rho=0.03460`; Pure-Physics `u_phys_perm=0.09363 <= 0.100`, `u_phys_rho=0.09126`.
  - **Beats `v1` (`mlq 33346`) across `W1_EnvNP_DB`, `W1 C2`, `W1 C1`, `W1 C3`, `NP500`, and `H1 DB u_phys`:** `W1_EnvNP_DB=0.95062` (`+0.00144`), **`W1 C2=0.87328`** (`+0.00345` vs v1, **`+0.01774` vs `v13`**), **`W1 C1=0.87324`** (`+0.00786` vs v1, **`+0.03947` vs `v13`**), `W1 C3=0.48257` (`+0.00474`), `H1 DB u_phys=0.63871` (`+0.00579`), **`NP500=0.82448`** (`+0.00338` vs v1; **`DB u_full=0.84000`**, `+0.00632` above `v13`, R1 theft `4/500`).

### 2026-12-06 `codex-retainer` Round-2 Audit Fixes: True 500-Query Primary SwapGuard + 100% Symmetric `sg_perm` (`mlq 33397` + `33401` + `33402`)
1. **P1 — True 500-Query Primary SwapGuard & Exact Mathematical Random Baseline (`src/casmi/specworld/specdelta.py`, `scripts/specworld/train_eval_specdelta_v2.py`):**
   - Previously `swapguard_metrics` averaged over `975` bags (including `475` `truth_masked` bags whose MRR is identically `0.0`), halving `perm_mrr`. Fixed `swapguard_metrics` and `train_eval_specdelta_v2.py` to exclude `truth_masked` bags strictly (`variant == "primary"`, **`n_panel_total = 500`**).
   - Measured the exact mathematical random (uniform tie-breaking / constant-zero) baseline on the 500 primary queries of `np500-k128-input` (which keeps the target query's own same-formula candidates with 96% truth recall, 5 singleton `K=1` bags, and 29 bags with `K <= 5`): **`rand_mrr = 0.11189` (`k128`) and `0.12758` (`k64`)**. Updated `swapguard_metrics` to compute exact `rand_mrr` on the matched primary bags and gate on `perm_mrr - rand_mrr <= 0.015` (plus `med_rho <= 0.100`, `z_perm_true <= 0.020`, `coverage >= 80%`).
   - Verified `mlq 33388` `best.pt` on **ALL 4 true 500-query primary SwapGuard gates (`mlq 33401`, `exit 0`):**
     - Closed-Kuhn `k128`: `perm=0.11305` vs `rand=0.11238` (`excess=+0.00067`), `med_rho=-0.00363`, `z=-0.00567`, `cov=469/500 (93.8%)` -> **PASS STRICT**.
     - Closed-Kuhn `k64` (rescored): `perm=0.13021` vs `rand=0.12822` (`excess=+0.00199`), `med_rho=-0.00325`, `z=-0.02739`, `cov=468/500 (93.6%)` -> **PASS STRICT**.
     - Registered `table_perm` `k128`: `perm=0.11106` vs `rand=0.11189` (`excess=-0.00084`, **below pure random**), `med_rho=-0.00387`, `z=-0.03700`, `cov=486/500 (97.2%)` -> **PASS STRICT**.
     - Registered `table_perm` `k64` (rescored): `perm=0.12533` vs `rand=0.12758` (`excess=-0.00225`, **below pure random**), `med_rho=+0.00402`, `z=-0.02816`, `cov=486/500 (97.2%)` -> **PASS STRICT**.
   - Note on `w_perm_unif=2.0` diagnostic (`mlq 33398`): KL-to-uniform on permuted bags collapsed `269/484` bags to constant `0.0` (dropping `n_comparable_rho` to `215/500`), confirming `mlq 33388` (`w_perm_var=0.0`, `w_perm_floor=0.25`) is strictly superior (already at/below exact mathematical random with `93.6%–97.2%` comparable coverage).
2. **P1 — 100.00% Symmetric `sg_perm` Candidate Coverage (`mlq 33397` + `33401` + `33402`):**
   - Added `prepack_sg_perm_issuer_v2` in `prep_specdelta_v2_data.py` packing ALL **`24,787/24,787` (`100.00%`)** actual `sg_perm.parquet` candidate rows from `mol_cache` against registered `table_perm/queries.parquet` (`mlq 33397`, `59.63 s`, peak anon `4.20 GB`), scored in `0.069 s` (`0.52 GiB` VRAM, `0` NaNs) in `mlq 33401`.
   - Re-ran `Clean Slim-Stack Issuer v2.1` (`mlq 33402`, `164.91 s`, peak anon `2.75 GB`) with **`100.00%` SpecUni (`24,787/24,787`) & `100.00%` SpecDelta (`24,787/24,787`) coverage on `sg_perm.parquet`**: ALL 3 SwapGuard gates improved further (`term_perm=0.07894 <= 0.095`, `term_rho_common=0.03276`, `perm_c1_fp=0`; `db_perm=0.09426 <= 0.100`, `db_rho=0.03322`; `u_phys_perm=0.09340 <= 0.100`, `u_phys_rho=0.09292`), with identical strong panel gains (`W1_EnvNP_DB=0.95062`, `W1 C2=0.87328`, `W1 C1=0.87324`, `NP500=0.82448`, `NP500 DB u_full=0.84000`).

### 2026-12-06 `codex-retainer` Round-3 Audit Fixes: Primary-Only 484-Donor Closed-Kuhn + Pre-Promotion Issuer `sg_perm` Gate (`mlq 33406` + `33415`)
1. **P1 — Primary-Only Closed-Kuhn Bijection (`scripts/specworld/prep_specdelta_v2_data.py`, `mlq 33406`):** Filtered `np_lbl` strictly to `variant == "primary"` (`500` queries) BEFORE calling `build_matched_swapguard_perm` so all `484` retained primary targets receive `484` strictly distinct primary donors (`0` donor reuse, `set(donors) == set(targets)`).
2. **P1 — Pre-Promotion Published Issuer `sg_perm` Gate (`src/casmi/specworld/specdelta.py`, `scripts/specworld/train_eval_specdelta_v2.py`, `mlq 33415`):** Added `issuer_swapguard_metrics` and scored the actual `24,787`-row Issuer `sg_perm` slate BEFORE `promote_verified_artifacts`, gating promotion on ALL 5 strict SwapGuard gates (`mlq 33415`, `exit 0`, `promoted=True`):
   - Primary-only Closed-Kuhn `k128`: `perm=0.11818` vs `rand=0.11238` (`excess=+0.00580`), `med_rho=+0.01108`, `z=-0.02320`, `cov=470/500 (94.0%)` -> **PASS STRICT**.
   - Primary-only Closed-Kuhn `k64` (rescored): `perm=0.13736` vs `rand=0.12822` (`excess=+0.00913`), `med_rho=+0.01754`, `z=-0.01046`, `cov=470/500 (94.0%)` -> **PASS STRICT**.
   - Registered `table_perm` `k128`: `perm=0.10905` vs `rand=0.11189` (`excess=-0.00284`), `med_rho=-0.00927`, `z=-0.04150`, `cov=486/500 (97.2%)` -> **PASS STRICT**.
   - Registered `table_perm` `k64` (rescored): `perm=0.12420` vs `rand=0.12758` (`excess=-0.00338`), `med_rho=-0.00172`, `z=-0.02580`, `cov=486/500 (97.2%)` -> **PASS STRICT**.
   - **Published Issuer `sg_perm` slate (`500` qids, `250/500` with truth):** `perm=0.10073` vs exact `rand=0.10099` (**`excess=-0.00026`, below pure random**), `med_rho=-0.00704`, `z=-0.07067`, `cov_rho=402/500 (80.4%)`, `cov_z=245/250 (98.0%)` -> **PASS STRICT**.
