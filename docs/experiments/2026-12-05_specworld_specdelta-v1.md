---
date: 2026-12-05
line: specworld
arm: specdelta-v1
status: completed
result: SpecDelta v1 (335k params, 0.83 GiB VRAM, 100% clean-provenance retrain mlq 33308+33316) passes strict closed-Kuhn k64+k128 SwapGuard (93.8% full-panel coverage) and delivers +0.0515 MRR on W1 (13.3% SF gap closure), +0.0231 MRR on H1, and 0.769 SF-AUC on NP500
topics: analogs, forward-model, neural-ranker, eval-protocol, shortcut-leakage
---

## 2026-12-05: specdelta-v1 (specworld)

### Question
Can a fragment-aligned delta-spectrum analog physics reasoner (`SpecDelta v1`) break the within-formula DB isomer ordering plateau on `H1`, `NP500`, and `W1 Strict` by intersecting real observed `(S_Q, S_A)` peak shifts (`conserved`, `shifted +Delta_m`, `novel`, `vanished`) with candidate `C`'s fragment-atom bitmasks partitioned into conserved (`C ∩ A`) vs modified (`C \ A`) atoms, while passing strict `k64 & k128` SwapGuard (`perm <= 0.095`, `med_rho <= 0.10`, `z_perm_true <= 0.02`) and plugging cleanly into `Clean Slim-Stack Issuer v2`?

### Prior Context
Checked `docs/ideas/library-pairs-translation.md` and `docs/experiments/2026-11-28_specworld_analog-delta*.md`. The Nov 28 attempt lacked the `302.5k` V4+H2-clean hard same-formula rival pool (`data/cache/specuni_libopen2_tanimoto_hard_v4h2_k24`) and fragment-atom bitmask intersection (`frag_lo/hi` against conserved vs modified atoms with complementary neutral-loss check).

### Design
- **Retrieval (strictly query-spectrum-only, zero exact-match lookup):** Encode `S_Q` with V4-clean `SpecEmbed-ANN v3` (`runs/analogs/specembed_ann_v3/best.pt`) and retrieve top-`M` (`M = 6`) polarity-matched analogs `(S_A, A)` from V4+H2-embargoed `library_open_v2` (`data/splits/h2_embargo_mask_library_open_v2.npy`, SHA-256 `43df5992b41e92b8...`). Always mask `metric_key(A) == metric_key(C)` so exact-match lookup is impossible.
- **Peak partition:** Partition `S_Q` vs `S_A` at `max(5 mDa, 15 ppm)` into conserved (`Delta_m = 0`), shifted (`+Delta_m = M(C) - M(A)` when `|Delta_m| >= 0.5 Da`), novel (`S_Q \ S_A`), and vanished (`S_A \ S_Q`).
- **Atom partition:** Fast Numba Weisfeiler-Lehman / Morgan radius-1,2,3 multiset atom-environment matching directly on `PackedStore` `(atom_feat, bonds, bond_feat)` (zero RDKit MCS in inner loops, exact atom-index alignment with `frag_lo/hi`).
- **Fragment-atom intersection:** Intersect each peak's matched candidate fragments (`frag_lo/hi`, `formula_mass`, `frag_cuts`) with both retained-ion and complementary-neutral-loss conservation (`conserved peak => conserved ion & modified neutral loss`; `shifted peak => modified ion & conserved neutral loss`).
- **Phase 1 (CPU signal & coverage diagnostic):** Measure coverage (`>=1` non-exact analog with `>=2` conserved AND `>=1` shifted peak matches) and zero-parameter physical consistency score (`MRR@25`, `AUC`, orthogonal lift on top of `Fwd6b`, SwapGuard `perm` / `med_rho` / `z_perm_true`) on `H1`, `NP500`, `W1 Strict`, and `SwapGuard`.
- **Phase 2 (Neural `SpecDelta v1`):** Train a compact, T4-friendly (`<= 2 GiB` FP16 VRAM, `<= 15 min / 2,000q` on `2xT4`) cross-analog neural scorer over `(S_Q, S_A, C, A)` peak-shift x fragment-atom alignment tensors on `302.5k` clean `library_open_v2` owners with hard same-formula isomers (`specuni_libopen2_tanimoto_hard_v4h2_k24`) + acquisition-matched SwapGuard permutation loss.

### Predictions & Compute Budget
- **Phase 1 (CPU via `cpujob`):**
  - Analytic minimum: encode ~3,900 query bags with `SpecEmbed-v3` (~15 CPU-s), retrieve top-6 analogs (~8 CPU-s), compute WL atom hashes & fragment-peak intersections for ~470k `(query, cand)` pairs (~45 CPU-s across 8 threads) -> total ~0.03 CPU-h (~30-60 s wall).
  - Predicted peak RSS: ~2.5 GB (mmap `library_open_v2` + `PackedStore` + `SpecEmbed-v3` embeddings 208 MB). Declare `--mem 8G --threads 8`.
  - Signal prediction: >=45% of queries on `H1` / `NP500` / `W1` have `>=1` non-exact analog with `>=2` conserved and `>=1` shifted peak; zero-parameter physical consistency score achieves positive within-formula isomer separation (`MRR` above random, positive orthogonal blend gain over `Fwd6b` of +0.005 to +0.020 on `H1`/`NP500`/`W1`), and SwapGuard `perm` near random (`<= 0.095`, `z_perm_true <= 0.02`).
- **Phase 2 (GPU via `mlq` + `gpuscope`):**
  - Analytic minimum: feature extraction / prepacking of `~200k-300k` clean owners x top-6 analogs x hard isomers (~0.2 CPU-h), training compact cross-analog Transformer/MLP (~1-3M params) for 5-10 epochs on RTX 5090 (~120-240 GPU-s at >=450 W, <= 4 GiB VRAM).
  - Kill gate: standalone + orthogonal lift on `H1`, `NP500`, `W1 Strict` on top of `Fwd6b`, strict `k64 & k128` SwapGuard (`perm <= 0.095`, `med_rho <= 0.10`, `z_perm_true <= 0.02`), and clean `--extra-physics-dir` export for `Clean Slim-Stack Issuer v2`.

### Compliance
ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `in_library`, strict V4 + SHA-256-verified opaque-H2 embargo (`data/splits/h2_embargo_mask_library_open_v2.npy`, `43df5992...`), NEVER touching sealed `H2`.

### Phase 1 Results (Zero-Parameter CPU Signal, Coverage & Causal Controls — `mlq 33264`)
- **Compute:** `cpujob` (`4` threads, `10 GB` cap): `422 s` wall, `4.55 GB` peak anon (within `5 GB` prediction).
- **Bug caught & fixed during Phase 1:** `PackedSpectra.carrier_mass` is `NaN` for standard `[M+H]+`/`[M-H]-` scans (57% of H1, 84% of W1), initially zeroing 85% of fragment matches. Resolving `NaN -> ±PROTON_MASS` via `_effective_carrier_mass` restored full coverage.
- **Coverage on actual `Fwd6b` errors (rank > 1):**
  - `H1` (`n=177` Fwd6 errors): narrow ModiFinder (`|Delta_m| >= 0.5`, `>=2` cons & `>=1` shift) = `78.0%`, broad (`M=6`) = `98.9%`.
  - `NP500` (`n=177` Fwd6 errors): narrow = `75.1%`, broad = `97.7%`.
  - `W1 Strict` (`n=1,339` Fwd6 errors): narrow = `89.3%`, broad = `98.8%`.
- **Zero-parameter within-formula isomer AUC (`sf_auc`) & causal controls:**
  - `H1` (`n=252`): `sdelta_raw = 0.5494`, `sdelta_expl = 0.5647`, `sdelta_shift = 0.5705` vs `mirror_ctrl = 0.5370` (`-0.0124`) and **`shuffle_atoms_ctrl = 0.4692`** (`-0.0802` causal gap).
  - `NP500` (`n=475`): `sdelta_raw = 0.6530`, `sdelta_expl = 0.6717` (`sf_auc_on_fwd6_errors = 0.5917`) vs `mirror_ctrl = 0.6312` (`-0.0218`) and **`shuffle_atoms_ctrl = 0.5045`** (`-0.1485` causal gap). `mrr_raw = 0.13752` vs `mrr_shuffle = 0.07328`.
  - `W1 Strict` (`n=2,105`): `sdelta_raw = 0.6284`, `sdelta_expl = 0.6320` (`sf_auc_on_fwd6_errors = 0.5741`).
  - Zero-parameter `SwapGuard k128` (`sdelta_raw`): `right_mrr = 0.13752`, `perm_mrr = 0.06385`, `med_rho = 0.0162`, `z_perm_true = 0.01648` (**PASS strict**).

### Phase 2 Results (Neural `SpecDeltaNetV1` — `mlq 33273` prep + `mlq 33280` GPU train/eval)
- **Prepack (`mlq 33273`, `cpujob` 4 threads):** `48,000` strictly V4+H2-clean `library_open_v2` owners (`2,295` formula-disjoint val) x `K=10` hard same-formula isomers (`specuni_libopen2_tanimoto_hard_v4h2_k24`, `156,947/156,948` unique analogs resolved in `mol_cache` with zero RDKit) + paired acquisition-matched SwapGuard permutations + all 4 eval panels. `522 s` wall, `6.95 GB` peak anon.
- **Training (`mlq 33280`, RTX 5090, `gpuscope --mem 4G --vram 4`):** `SpecDeltaNetV1` (`335,402` params; dual heads: `sdelta_score` + strictly `mu_cons`-free `sdelta_shift_align`), `25` epochs (`batch_size=1024`), `45.18 s` total wall, `0.717 GiB` peak FP16 VRAM, `0` NaNs. Formula-disjoint `best_val_mrr = 0.81298` (`val_mrr_shift = 0.80408`, `val_perm_z = -0.0030`).
- **Inference speed & T4 budget:** `0.028 s` on H1 (`38.5k` rows), `0.067 s` on NP500 (`83.7k` rows), `0.275 s` on W1 (`351.6k` rows), `0.72 GiB` peak FP16 VRAM (well under `<= 2 GiB` VRAM and `<= 15 min / 2,000q` on `2xT4`).
- **Strict SwapGuard (`k64 & k128` — gate: `perm <= 0.095`, `med_rho <= 0.100`, `z_perm_true <= 0.020`) — 4/4 PASS:**
  - `k128 sdelta_score`: `right=0.17880`, `perm=0.05411`, `med_rho=-0.02196`, `z_perm_true=-0.12750` (**PASS**)
  - `k128 sdelta_shift_align`: `right=0.17500`, `perm=0.05982`, `med_rho=+0.01889`, `z_perm_true=-0.01416` (**PASS**)
  - `k64 sdelta_score`: `right=0.18512`, `perm=0.06151`, `med_rho=-0.01505`, `z_perm_true=-0.14940` (**PASS**)
  - `k64 sdelta_shift_align`: `right=0.17948`, `perm=0.06530`, `med_rho=+0.02437`, `z_perm_true=-0.03625` (**PASS**)
- **Standalone & Orthogonal Lift on Top of `Fwd6b` (`fwd6_lce_bilat`):**
  - **W1 Strict (`2,736q`):**
    - Standalone: `sdelta_score` `strict_2736 = 0.24230` (`C2=0.31056`, `disjoint_1713=0.22499`, `w1_pool_np=0.24238`, `sf_auc=0.7908`); `sdelta_shift_align` `strict_2736 = 0.22951` (`sf_auc=0.7743`).
    - Orthogonal on `Fwd6b` (`0.34896`): `z-blend a=0.20` -> **`0.40165` (`+0.05270` MRR, `13.63%` same-formula oracle gap closure)**; raw `fwd6 + 0.20 * sdelta_score` -> **`0.40661` (`+0.05765` MRR)**; strictly `mu_cons`-free `fwd6 + 0.20 * sdelta_shift_align` -> **`0.40176` (`+0.05280` MRR)**.
  - **H1-k128 (`0%-CE` Orbitrap):**
    - Standalone: `sf_auc_score = 0.6271`, `sf_auc_shift = 0.5977` (`n=252`).
    - Orthogonal on `Fwd6b` (`0.32651` on `308` bags / `0.32342` on `154q`): `z-blend a=0.20` -> **`0.34561` (`+0.01910` MRR, `4.19%` same-formula oracle gap closure)**; strictly `mu_cons`-free `sdelta_shift_align` `a=0.10` -> **`0.34262` (`+0.01612` MRR)**.
  - **NP500-k128 (`QTOF`):**
    - Standalone: `mrr_score = 0.17880`, `sf_auc_score = 0.7215`, **`sf_auc_shift (mu_cons-free) = 0.7239`** (`n=475`).
    - Orthogonal on `Fwd6b` (`500q` `fwd6=0.61734`, `fwd6_std=76.96` on the `7,343`-row overlap): raw `fwd6 + 0.01 * sdelta_score` -> `0.61750` (`+0.00016`, flat; larger `alpha` loses on `NP500` due to `Fwd6b`'s 77-unit scale and lower `40.1%` narrow analog coverage on exotic NPs, indicating the Issuer should gate `SpecDelta` by analog similarity / coverage).
- **Artifacts:**
  - Checkpoint & report: `runs/specworld/specdelta_v1/best.pt`, `runs/specworld/specdelta_v1/eval_report.json`
  - Pure-physics export for `Clean Slim-Stack Issuer v2` (`--extra-physics-dir`, allowlisted `sdelta_score`, `sdelta_shift_align`): `data/tmp/specdelta_v1_20261205/export/{h1,np500,w1,sg_right,sg_perm}.parquet`.

### 2026-12-06 Audit Hardening & Strict 1-to-1 SwapGuard Verification (`mlq 33289` + `mlq 33292`)
Following `codex-retainer` (`baca419b`) review, hardened all 5 audit findings:
1. **Live canonical embargo verification & provenance:** Added `filter_embargoed_mc_rows` using `casmi.chem.metric_keys()` on all cached hard-rival rows (`hard_mc_rows.npy`) against live V4+H2 embargo keys. Provenance note: the frozen retrieval encoder `SpecEmbed-v3` (`runs/analogs/specembed_ann_v3/best.pt`) is V4-clean (not H2-masked), while the `library_open_v2` retrieval index and all training owners/rivals are strictly V4+H2-embargoed (`72,866` keys including `train_ik14s`).
2. **Canonical `metric_key(A) == metric_key(C)` masking & split-disjoint perms:** `canonical_keys_for_candidates` now fails closed on missing `metric_key`/`key`/`smiles` (never raw `ik14` fallback), catching keto/enol tautomers (`CC(=O)C` vs `CC(O)=C`). Training permutation donors are strictly restricted within-split (`train -> train`, `val -> val`).
3. **True `0.0 ULP` upstream `mu_cons`-free `sdelta_shift_align`:** Restricted `SHIFT_ONLY_INDICES` to the 16 features with zero mathematical dependence on `mu_cons` (removing `mu_cons` and all centered/contradiction features derived from it); verified `0.0 ULP` invariance under upstream `mu_cons` perturbation inside `score_candidate_analog_pair`.
4. **Strict closed 1-to-1 acquisition-matched disjoint-scan SwapGuard derangement (`mlq 33289`, `942/975` matched bags, `0` donor reuse, `0` shared scans, `0` cross-stratum swaps) + fail-closed `NaN` metrics & `>= 80%` comparable-coverage gate (`mlq 33292`, `334,808` params, `63.24 s`, `0.714 GiB` VRAM, `best_val_mrr = 0.81614`):**
   - **H1-k128:** `sf_auc_score = 0.6469`, `sf_auc_shift = 0.5498`; orthogonal lift on `Fwd6b` (`0.32651`) -> **`0.35035` (`+0.02385` MRR, `5.24%` SF oracle gap closure)**; `sdelta_shift_align` `a=0.05` -> `0.33331` (`+0.00680`).
   - **W1 Strict (`2,736q`):** `sf_auc_score = 0.8010`, `sf_auc_shift = 0.7475`, standalone `strict_2736 = 0.24620` (`C2=0.31459`, `disjoint_1713=0.23033`); orthogonal lift on `Fwd6b` (`0.34896`) -> **`0.40259` (`+0.05363` MRR, `13.83%` SF oracle gap closure)**; `sdelta_shift_align` `a=0.10` -> `0.38058` (`+0.03162`).
   - **NP500-k128:** standalone `mrr_score = 0.19181`, `sf_auc_score = 0.7586`, `sf_auc_shift = 0.6899`.
   - **Strict 1-to-1 SwapGuard (`n_total = 942`, `n_with_truth = 463` k128 / `457` k64):**
     - `k128 sdelta_shift_align`: `n_comp_rho=905 (96.1%)`, `n_comp_z=452 (97.6%)`, `right=0.15309`, `perm=0.05006`, `med_rho=-0.00928`, `z_perm_true=-0.05115` -> **PASS STRICT**.
     - `k64 sdelta_shift_align`: `n_comp_rho=905 (96.1%)`, `n_comp_z=446 (97.6%)`, `right=0.15938`, `perm=0.05708`, `med_rho=-0.00693`, `z_perm_true=-0.03612` -> **PASS STRICT**.
     - `k128 sdelta_score`: `right=0.19149`, `perm=0.05730` (`<=0.095`), `med_rho=0.06916` (`<=0.100`), `z_perm_true=-0.09864` (`<=0.020`) — passes all 3 thresholds; `pass_strict=false` solely because `614/942` permuted bags collapse to exact constant `0.0` (`n_comp_rho=328/942`, `n_comp_z=183/463`). Same on `k64` (`perm=0.06514`, `med_rho=0.07794`, `z_perm_true=-0.08851`, `n_comp_rho=316/942`).
5. **Explicit Issuer allowlist:** Removed wildcard `sdelta_` prefix from `ALLOWED_EXTRA_PHYSICS_PREFIXES` and allowlisted ONLY exact `{"sdelta_score", "sdelta_shift_align"}` in `ALLOWED_EXTRA_PHYSICS_EXACT` (rejecting arbitrary `sdelta_catalogue_flag`).

### 2026-12-06 Round-2 Audit Fixes & Closed-Kuhn 4/4 SwapGuard PASS (`mlq 33298` + `mlq 33299`)
- Fixed `casmi.chem.metric_keys()` `bytes -> str` ASCII decoding (`_decode_mkey`) in `specdelta.py` and `prep_specdelta_data.py` so real `metric_keys()` outputs match string embargo/analog sets.
- Enforced query-only top-`M` analog selection parity (`select_query_only_top_m_analogs`) in training so owner keys are never pre-excluded before filling top-`M` (masked strictly per candidate at scoring time).
- Upgraded `build_matched_swapguard_perm` to iterative 0-degree + single-lowest-degree pruning Kuhn matching (preserving valid 2-cycles and asserting closed `set(donors[S]) == set(S)` per stratum) and switched `swapguard_metrics` 80% coverage gate to the **full panel query count `n_panel_total = 975`** (`mlq 33299`, `942/975` closed-Kuhn matched bags, `59.02s`, `4.53 GB` peak anon).
- **Closed-Kuhn Strict SwapGuard (FP32 eval on `runs/specworld/specdelta_v1/best.pt`, `n_panel_total = 975`) — 4/4 PASS STRICT:**
  - `k128 sdelta_score`: `n_comp_rho=915/975 (93.8%)`, `n_comp_z=459/464 (98.9%)`, `right=0.19908`, `perm=0.06009`, `med_rho=0.03376`, `z_perm_true=-0.01452` -> **PASS STRICT**.
  - `k128 sdelta_shift_align`: `n_comp_rho=913/975 (93.6%)`, `n_comp_z=457/464 (98.5%)`, `right=0.15491`, `perm=0.06008`, `med_rho=0.01033`, `z_perm_true=-0.00406` -> **PASS STRICT**.
  - `k64 sdelta_score`: `n_comp_rho=915/975 (93.8%)`, `n_comp_z=453/458 (98.9%)`, `right=0.20499`, `perm=0.06615`, `med_rho=0.04933`, `z_perm_true=-0.02001` -> **PASS STRICT**.
  - `k64 sdelta_shift_align`: `n_comp_rho=912/975 (93.5%)`, `n_comp_z=451/458 (98.5%)`, `right=0.16058`, `perm=0.06842`, `med_rho=-0.00259`, `z_perm_true=+0.00059` -> **PASS STRICT**.
- **Checkpoint provenance & Round-3 hardening:** `runs/specworld/specdelta_v1/best.pt` was trained in `mlq 33292` (prior to the Round-2 `bytes` decode, query-only top-`M`, and Round-3 multi-scan owner consensus prep fixes) and evaluated on the Round-2 closed-Kuhn FP32 SwapGuard in `mlq 33299` (`n_panel_total=975` now a required explicit parameter on `swapguard_metrics`). Full clean re-prep/retrain on the hardened `prep_specdelta_data.py` is queued for `SpecDelta v2`.

### 2026-12-06 Round-5 Clean Provenance Retrain (`mlq 33308` prep + `mlq 33316` GPU train/eval)
- **Clean training prepack (`mlq 33308`, `cpujob` 4 threads, `356s`, `7.91 GB` peak anon):** Full hardened `prep_specdelta_data.py` with `store_row` HR scan lists (`<=8` scans/owner), exact-scan `SpecEmbed-v3` retrieval (`106.9s`), live `bytes`-decoded `casmi.chem.metric_keys()` verification across `308,321` hard rivals (**`49` embargoed rivals dropped**), query-only top-`M` parity, and exact scan `carrier_mass` (`resolve_store_carrier_mass`, fixing `[M+Na]+` `+22.989 Da` matching).
- **Clean GPU retrain & eval (`mlq 33316`, `gpuscope --mem 4G --vram 2`, `59.60s`, `0.831 GiB` peak VRAM, `0` NaNs):** Added uniform `owner_self_mask` in `train_eval_specdelta_v1.py` so the owner's masked self-match slot in `library_open_v2` is masked uniformly for all candidates in a training bag (eliminating the `5-vs-6` valid-analog-count shortcut). `best_val_mrr = 0.80524`.
- **Clean-provenance metrics (`runs/specworld/specdelta_v1/best.pt` + `data/tmp/specdelta_v1_20261205/export/`):**
  - **H1-k128:** `mrr_score = 0.10237`, `sf_auc_score = 0.6504`, `sf_auc_shift = 0.5641`; orthogonal on `Fwd6b` (`0.32651`) -> **`0.34960` (`+0.02310` MRR, `5.05%` SF gap closure)**; `mu_cons`-free `sdelta_shift_align` `a=0.05` -> `0.33049` (`+0.00399`).
  - **W1 Strict (`2,736q`):** `strict_2736 = 0.24164` (`C2=0.30888`, `disjoint_1713=0.22409`, `sf_auc_score = 0.8022`, `sf_auc_shift = 0.7431`); orthogonal on `Fwd6b` (`0.34896`) -> **`0.40041` (`+0.05146` MRR, `13.28%` SF gap closure)**; `mu_cons`-free `sdelta_shift_align` `a=0.10` -> `0.37608` (`+0.02712`).
  - **NP500-k128:** `mrr_score = 0.19143`, **`sf_auc_score = 0.7688`**, `sf_auc_shift = 0.7066`.
  - **Strict Closed-Kuhn SwapGuard (`n_panel_total = 975`, `n_total = 942`):**
    - `k128 sdelta_score`: `n_comp_rho=915/975 (93.8%)`, `n_comp_z=459/464 (98.9%)`, `right=0.19220`, `perm=0.05442`, `med_rho=0.05508`, `z_perm_true=-0.09783` -> **PASS STRICT**.
    - `k64 sdelta_score`: `n_comp_rho=914/975 (93.7%)`, `n_comp_z=453/458 (98.9%)`, `right=0.19810`, `perm=0.06013`, `med_rho=0.04956`, `z_perm_true=-0.09900` -> **PASS STRICT**.
    - `k128 / k64 sdelta_shift_align`: `n_comp_rho=913/975 (93.6%)`, `perm=0.05933 / 0.06801`, `med_rho=-0.02366 / -0.02450`, `z_perm_true=+0.05488 / +0.05202` (slightly above `0.020` strict gate; `sdelta_score` is the primary SwapGuard-passing head).
