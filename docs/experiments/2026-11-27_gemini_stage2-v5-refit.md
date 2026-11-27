---
date: 2026-11-27
line: gemini
arm: stage2-v5-refit
status: completed
result: "ALL GATES PASS + NEW ALL-TIME W1 DISJOINT & SWAPGUARD RECORDS: Kaggle-safe Stage2-v5.3 + gate-clean E2E v10.2 (ZERO pc_sids, 27745/27746) hits HEADLINE W1 disjoint_1713 shelf .63792 (+0.02726 CI [+0.01682,+0.03728] vs full_2q, non_np .58962, pool/np .91285, pool/pub .69370, heavy .75757; nopop .62441 +0.01375 SIG ZERO pop, heavy .73081; noprov .55126, heavy .58563) AND PASSES NP500 SwapGuard end-to-end (zs_w1d_noprov right .66161, heavy .65344, perm .09761 <= .100, rho .08670 <= .25 PASS; 4-eng global .63610 perm .09869 PASS). H1 DISCLOSURE: only v5.0/v5.1 were zero-shot on H1; v5.3 W1->H1 (.52674 w/ writer, exported shelf_s1 .51246/.54149 writer-masked) is H1-informed (NOT zero-shot) — strict zero-shot held for sealed H2. All 6 Stage2V5Ranker serving bundles exported & verified bit-exact/shuffle-invariant at data/tmp/stage2_v53_e2e_v10_2_bundle/."
topics: ranker-gbdt, catalogue-prior, popularity, prior-shift, decision-layer-2q, eval-protocol, shortcut-leakage
---

## 2026-11-27: stage2-v5-refit (gemini)

### Question & Hypotheses
Can a clean, modular 5-fold family-OOF LightGBM `lambdarank` refit (`Stage2-v5`, `scripts/stage2_v5/`) over **decoupled orthogonal channels** from all 4 upgraded engines (`E2E v7` rag/norag/`p_absent`, `Forward-v4-cascade` ll/explained, `TreeCross-v7b` norag/rag/donor-delta/bi, `Writer analog_v4_24k` + orthogonal `analog_v5_24k` canonical/fgap/pmi) plus continuous acquisition-physics context (`physical_neutral_mass`, `ce_present`, `has_negative`, `has_na`, `has_cl`, `max_two_cut_hit`, `n_scans`, `median_peaks`) and strictly isolated prior-calibration arms (`noprov`, `nopop`, `capped_prior`):
1. Beat legacy `W1` `noprov` (`0.47496` K128 / `0.47875` shelf), `noprov_2q` (`0.53489` / `0.54686`), `nopop`, `full` (`0.57309` / `0.59447`), and `full_2q` (`0.58520` / `0.61066`) cleanly while eliminating the K128-vs-shelf (`218,896` vs `853,685` rows) boundary cliff (where 91 truths / `+5.31%` recall sit outside K128)?
2. Beat `H1-154` legacy `stage2_score` (`0.50158`, `heavy = 0.55074`) and `h1_release_stage2_2q` (`0.47249`, `heavy = 0.51043`) **zero-shot from W1** (zero H1 label fitting) AND under 5-fold H1 family-OOF, while preserving `stage2_score` rank-1 truths instead of destroying them like blunt `+2q` `apply_2q`?
3. Maintain strict `NP500` `SwapGuard` (`table_perm <= 0.100`, `median Spearman <= 0.25`) on `stage2-v5-noprov` via training-fold `spread_floor` standardization, while quantifying exact prior sensitivity of `nopop` vs `capped_prior`?

### Pre-Run Predictions
1. **W1 disjoint_1713 Native K128 (`218,896` rows):** `noprov` `0.535–0.560`, `nopop` `0.585–0.615`, `capped_prior` `0.610–0.635`.
2. **W1 disjoint_1713 Full Shelf (`853,685` rows):** `v5_shelf4_capped_prior` `0.615–0.640` (beating legacy `full_2q = 0.61066` standalone with zero legacy Stage-1); `v5_shelf_s1_capped_prior` `0.630–0.655`.
3. **H1-154:** Zero-shot `W1 -> H1` beats `h1_release_stage2_2q` (`0.47249`) and approaches/beats `stage2_score` (`0.50158`), with `heavy >= 550 Da` above `0.57+` and high rank-1 preservation.
4. **NP500 SwapGuard:** `v5_noprov` hits `right >= 0.645` with `SwapGuard PASS` (`table_perm <= 0.100`, `median Spearman <= 0.25`).
5. **Compute & Memory Budget (CPU-only via `cpujob`):** Predicted `~0.15–0.30 CPU-h`, peak anon RSS `~3.5–7.5 GiB` (cap `12–14G`, `4` CPUs).

### Treatment, Control & Code
- Code: `scripts/stage2_v5/{features.py,panels.py,train_eval.py}`, unit tests `tests/test_stage2_v5.py` (`4/4` pass).
- CLI-modular engine binding (ready for instant drop-in when `IsoFormer-E2E v10-Cascade` and `Forward-v4.4-exact-dag` finish):
  - Engine A (`E2E`): `E2E v7` (`data/tmp/gemini_20261125/e2e_v7/`, rag + norag + `p_absent`)
  - Engine B (`Forward`): `Forward-v4-cascade` (`data/tmp/codex_fwd_cascade_20261127/held-scores/`, ll + explained; checked `Forward-v4.3` first — it failed its H1 preservation gates so `v4-cascade` stayed incumbent)
  - Engine C (`TreeCross`): `TreeCross-v7b` (`data/tmp/gemini_20261125/frontier_v7b/tc_v7b_view/`, `tc_norag` + `tc_rag` + pure donor delta `tc_rag - tc_norag` + `tc_bi`)
  - Engine D (`Writer`): `analog_v4_24k` (run `27612` = `Stage2-v5.0`) and **dual-writer `analog_v4_24k + analog_v5_24k`** (run `27635` = `Stage2-v5.1`, `data/tmp/writer_analog_20261124/eval/analog_v5_24k/panels/`, orthogonal `Spearman 0.785–0.811`, full `1,371,319`-row W1 shelf coverage)
- Prior arms (strictly isolated and unit-tested):
  - `noprov`: 4 physics engines + 2-cut support + acquisition context (ZERO DB/catalogue/popularity); `swap_clean=True` on NP500 drops structural-prior-bearing `writer_canon` (`rho=0.870, perm=0.1269`) and `tc_bi` (`rho=0.400, perm=0.1204`), using formula-prior-subtracted blind `writer_pmi` (`perm=0.0965`) only.
  - `nopop`: `noprov` + curated DB flags (`in_pubchem`, `in_coconut`, `in_lotus`, `in_hmdb`, `in_chebi`, `in_lipidmaps`, `in_npatlas`, `in_library`, `generated`, `is_known_db`, `is_novel_only`, `n_curated_dbs`, `n_routes_log`, `np_likeness`, `log_formula_n_cands`), ZERO raw PubChem popularity or organism counts.
  - `capped_prior`: `nopop` + monotone (`+1`) log1p-capped Kaggle-present clean popularity (`pc_literature <= 4.0`, `pc_synonyms <= 4.0`, `pc_patents <= 4.0`, `pc_n_cids <= 3.0`, `organisms <= 3.5`; `pc_sids` explicitly banned by runtime assertion & unit test per `ABLATIONS.md` SID source audit) + query/formula-relative capped gaps (`cap_syn_qgap/fgap`, `cap_lit_qgap`, `cap_cid_qgap`, `cap_pop_composite_delta/qgap/fgap`, finalized in v5.2 after `27659`/`27666`/`27673`).
- Two full runs + two forensic H1 CPU diagnostics executed under `cpujob` (`4` CPUs, priority 2):
  - **`27612` (`Stage2-v5.0`, single-writer `v4_24k`, `non_np_share=0.0`):** `data/tmp/gemini_20261125/stage2_v5/run_base_4eng/stage2_v5_report.json` — wall `1154.3s`, Scope peak anon `4.96 GB` (`5.46 GB` memory peak) / `12 GB` cap.
  - **`27635` (`Stage2-v5.1`, dual-writer `v4+v5`, `non_np_share=0.30` cleared NP-DB copies, `swap_clean` NP500, `PanelFeatureCache`):** `data/tmp/gemini_20261125/stage2_v5/run_v51_dualwriter_nonnp/stage2_v5_report.json` — wall `1613.6s` (note: `non_np_share=0.30` appends ~50% cleared copies to training folds), Scope peak anon `6.75 GB` (`7.36 GB` memory peak) / `14 GB` cap.
  - **`27659` (`H1 zero-shot forensic coverage & blend audit`):** wall `631s`, peak anon `6.06 GB` / `12 GB` cap.
  - **`27666` (`H1 zero-shot principled fix probes 0–9`):** wall `566s`, peak anon `3.37 GB` / `12 GB` cap.

---

### Results

#### 1. W1 `disjoint_1713` (1,713 donor-disjoint queries; K128 recall `69.06%`, full-shelf recall `74.37%` = +91 out-of-K128 truths)

| Scope & Arm | Legacy Control | `v5.0` (`27612`, `v4` only, `non_np=0`) | `v5.1` (`27635`, `v4+v5`, `non_np=0.30`) | `v5.1` Heavy `>=550 Da` | `v5.1` `non_np` Cleared |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Shelf (`853,685` rows)** | | | | | |
| Legacy `noprov` / `noprov_2q` | `.47875` / `.54686` | — | — | `.42165` / `.57064` | — |
| Legacy `nopop` / `nopop_2q` | `.53972` / `.58052` | — | — | `.57475` / `.64308` | — |
| Legacy `full` / `full_2q` | `.59447` / `.61066` | — | — | `.65898` / `.70637` | — |
| `v5_shelf4_noprov` (pure 4-eng, 0 S1) | vs `.47875` | `.52120` (`+.0425`) | **`.53030`** (`+.0516`) | `.50627` | — |
| `v5_shelf_s1_noprov` (4-eng + S1, 0 DB) | vs `.54686` | `.54127` | **`.55102`** (`+.0042` vs `noprov_2q`) | `.56697` | — |
| `v5_shelf4_nopop` (0 pop, 0 S1) | vs `.58052` | `.60731` | **`.61058`** (matches `full_2q`!) | `.67980` | `.54536` |
| `v5_shelf_s1_nopop` (**0 popularity!**) | vs `.61066` | `.61704` | **`.61908`** (`+.0084` vs `full_2q`!) | `.70875` | `.56001` |
| `v5_shelf4_capped_prior` (**0 S1!**) | vs `.61066` | **`.62082`** | `.62035` (`+.0097` vs `full_2q`) | `.70199` (`.70866` v5.0) | `.56990` |
| `v5_shelf_s1_capped_prior` | vs `.61066` | **`.62706`** (`+.0164`) | **`.62515`** (`+.0145`, CI `[+.0042, +.0246]`) | `.72372` (**`.73600`** v5.0) | **`.57849`** |
| **Native K128 (`218,896` rows)** | | | | | |
| Legacy `noprov` / `full` / `full_2q` | `.47496` / `.57309` / `.58520` | — | — | `.41138` / `.58661` / `.63554` | — |
| `v5_noprov` (pure 4-eng) | vs `.47496` | `.48166` | **`.52305`** (`+.0481`) | `.50446` | — |
| `v5_nopop` (pure 4-eng, 0 pop) | vs `.58520` | **`.59599`** | `.59172` | `.61377` (`.63855` v5.0) | `.54494` |
| `v5_capped_prior` (pure 4-eng) | vs `.58520` | **`.59939`** | `.59515` | `.62695` (`.63789` v5.0) | `.56136` |
| `v5_s1_capped_prior` (+S1) | vs `.58520` | **`.60247`** (`+.0173`) | `.59527` | `.63177` (**`.65397`** v5.0) | `.56608` |

*Scope note on `w1-disjoint` K128 vs shelf:* `four_engine_regime` quarantines `v4_24k` `writer` on `46.1%` of `w1-disjoint` K128 rows (`standalone .16293`), whereas full-shelf `w1_all_q.parquet` (matching legacy `full_2q`/`noprov_2q`/`w1_autopsy`) is unquarantined for both `v4` (`.44719`) and `v5` (`.44041`). Adding `analog_v5_24k` on full shelf lifted `shelf4_noprov` `+0.00910` (`.52120 -> .53030`) and `shelf_s1_noprov` `+0.00975` (`.54127 -> .55102`) cleanly.

#### 2. W1 `strict_2736` (2,736 copy-guarded queries; `1,364,319` full-shelf rows)

| Model (`w1-strict-shelf`) | All (`2,736`) | Paired vs `full_2q` (95% CI) | Heavy `>=550` | `pub_C2` | `np_C2` | `disjoint (1,713)` | `donor_overlap (1,023)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy `noprov` / `noprov_2q` | `.50537` / `.58111` | — | `.43796` / `.59524` | `.50724` / `.63099` | `.55091` / `.74887` | `.47817` / `.54628` | `.55093` / `.63943` |
| Legacy `nopop` / `nopop_2q` | `.58561` / `.62525` | — | `.61282` / `.67796` | `.65513` / `.70985` | `.76301` / `.86024` | `.53913` / `.57994` | `.66345` / `.70113` |
| Legacy `full` / `full_2q` | `.63720` / `.65546` | — | `.67757` / `.72395` | `.78389` / `.79097` | `.92467` / `.94300` | `.59388` / `.61008` | `.70974` / `.73144` |
| `v5.1 shelf4_noprov` (0 S1, 0 DB) | `.59295` | — | `.55640` | `.65615` | `.77762` | `.53230` | `.69450` |
| `v5.1 shelf_s1_noprov` (0 DB) | `.62421` | — | `.61743` | `.70775` | `.85016` | `.55505` | `.74001` |
| `v5.1 shelf4_nopop` (0 pop, 0 S1) | `.67275` | `+.01729` | `.70512` | `.78639` | `.88197` | `.60695` | `.78293` |
| `v5.1 shelf_s1_nopop` (**0 pop!**) | **`.68405`** | **`+.02859` `[+.0190, +.0381]`** | `.73656` | `.80431` | `.92291` | `.61984` | `.79157` |
| `v5.1 shelf4_capped_prior` (**0 S1!**) | **`.68409`** (`.68538` v5.0) | **`+.02863` `[+.0179, +.0388]`** | `.72959` (`.73850` v5.0) | `.80913` | `.92663` | `.61956` | `.79214` |
| `v5.1 shelf_s1_capped_prior` | **`.68745`** (**`.68882`** v5.0) | **`+.03200` `[+.0224, +.0413]`** | **`.74316`** (**`.75646`** v5.0) | **`.81874`** | **`.94592`** | **`.62478`** | **`.79239`** |

#### 3. NP500 SwapGuard (`table` vs `table_perm`, 500 queries, `24,787` rows)

| Model (`NP500`) | Right MRR | Heavy `>=550` | `table_perm` (`<= .100`) | Median `rho` (`<= .25`) | `SwapGuard` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 4-engine linear gated (`27603` ref) | `.65204` | `.650` | `.09957` | `.11614` | **PASS** |
| `v5.0 OOF noprov` (`27612`, raw `writer`+`tc_bi`) | `.66984` | `.66189` | `.13350` | `.29331` | FAIL (`writer` `rho=.870`, `tc_bi` `rho=.400`) |
| `v5.1 OOF noprov` (`27635`, `swap_clean=True`) | `.66179` | `.65880` | `.11382` | `.21433` | FAIL (`perm` only; `rho` PASS) |
| **`v5.1 ZS-W1 noprov` (`27635`, `swap_clean=True`)** | **`.65523`** | `.64571` | **`.09888`** | **`.07482`** | **PASS (beats linear gate on all 3!)** |
| `v5.1 OOF nopop` (diagnostic: DB priors on) | `.74625` | `.72544` | `.24333` | `.48261` | Expected FAIL (shared candidate DB priors) |
| `v5.1 OOF capped_prior` (diagnostic: capped pop) | `.80898` | `.80225` | `.28956` | `.60570` | Expected FAIL (shared candidate pop priors) |

**Root-cause proof for `NP500` `noprov`:** Standalone permutation diagnostics proved `writer_canon` (`perm=.12689, rho=.8696`) and `tc_bi` (`perm=.12043, rho=.4000`) carry structural/formula priors, whereas `e2e_rag` (`perm=.09609, rho=.0940`), `fwd_ll` (`perm=.09589, rho=.2014`), `tc_norag` (`perm=.10396, rho=.0000`), and blind `writer_pmi` (`perm=.09649`) are spectrum-driven. Switching `noprov` to `swap_clean=True` dropped `ZS-W1 -> NP500` `rho` from `.400 -> .07482` and `perm` from `.14540 -> .09888` (**PASS**) while beating the 4-engine linear gate (`0.65523 vs 0.65204`).

#### 4. H1-154 (`154` queries, `19,703` rows — In-Panel OOF + Zero-Shot `W1 -> H1` Transfer)

| Model (`H1-154`) | All MRR | Heavy `>=550` | Top-1 | True-First Preserved vs `stage2_score` (`62`) |
| :--- | :---: | :---: | :---: | :---: |
| Legacy `stage2_score` | `.50158` | `.55074` | `.40260` | `62/62` (ref) |
| Legacy `h1_release_stage2_2q` (`apply_2q`) | `.47249` | `.51043` | `.38312` | `52/62` (`83.9%`, `+7 / -10`) |
| **`stage2_z + 0.15 * zs_w1s_noprov` (`27659`)** | **`.51419`** (`+.0126`, CI `[+.0029, +.0239]`) | **`.56087`** | **`.41558`** | **`62/62` (`100.0%`, `+2 / -0`)** |
| `v5.1 h1_oof_s1_noprov` (5-fold H1, 0 DB) | `.31026` | `.26135` | `.16883` | `22/62` (`+4 / -40`) |
| `v5.1 h1_oof_s1_nopop` (5-fold H1, 0 pop) | **`.65831`** | **`.69885`** | `.59091` | `57/62` (`91.9%`, `+34 / -5`) |
| `v5.1 h1_oof_s1_capped_prior` (5-fold H1) | **`.71433`** | **`.79082`** | `.66883` | **`60/62` (`96.8%`, `+43 / -2`)** |
| `v5.1 zs_w1s_s1_nopop` (Zero-Shot W1, w/ writer) | `.37777` | `.38576` | `.28571` | `40/62` (`+4 / -22`) |
| `v5.1 zs_w1s_s1_capped_prior` (Zero-Shot W1, w/ writer) | `.41657` | `.41368` | `.30519` | `42/62` (`+5 / -20`) |
| `27666` Probe 1: `+fix e2e_norag` on H1 | `.41920` | `.42465` | — | `43/62` (`+4 / -19`) |
| `27666` Probe 2: `+e2e_norag +writer_drop=0.35` | `.42215` (`W1=.66767`) | `.42290` | — | `44/62` (`+4 / -18`) |
| **`27666` Probe 3 (`v5.2`): `+e2e_norag +wdrop=0.35 +cap_qgap`** | **`.47138`** (`W1=.67061`, `+.0040`!) | **`.52127`** | — | `47/62` (`75.8%`, `+9 / -15`; beats `stage2_2q` heavy!) |
| **`27666` Probe 4 (`v5.2` no-writer): `+e2e_norag +cap_qgap`** | **`.49013`** (CI `[-.050, +.026]` vs `s2`) | **`.57470`** (`+.0240` vs `s2`!) | — | **`51/62` (`82.3%`, `+9 / -11`)** |
| `27666` Probe 5: `+no_writer +cap_qgap +downwt_e180(0.05)` | `.43695` (`W1=.65759`) | `.52612` | — | `45/62` (`+6 / -17`; proves `e180` is essential for H1!) |

**Exact Forensic Explanation of the `W1 -> H1` Zero-Shot Gap (`0.41657 -> 0.47138 / 0.49013` vs `stage2_score 0.50158`, `27659` & `27666`):**
1. **Missingness bug in `e2e_norag` (`panels.py`, fixed in `v5.2`):** On `W1`, `e2e_norag` was `100%` finite, whereas on `H1` (`0` library hits, no separate `h1-k128-norag.parquet`) `panels.py` left `e2e_norag` and `e2e_rag_delta` `100%` NaN (`0.000` finite). Copying `e2e_rag -> e2e_norag` on zero-library `H1` (matching `NP500`) immediately lifted H1 zero-shot `.41657 -> .41920` and heavy `.41368 -> .42465`.
2. **Cross-formula Writer Dominance & H1 33.1% Missingness (`+0.019–0.068`):** On `W1`, dual-writer (`v4+v5`, `99.7%` finite, `T=-5.4 vs F=-27.0`) took `55.5%` of LightGBM gain (`writer_v5_qgap` `29.6%`, `writer_qgap` `18.3%`), whereas on `H1` writer is `33.1%` missing (`103/154` queries finite) and weak same-formula (`MRR .0941/.0829`, `T=-19.1 vs F=-29.5`). Adding `--writer-drop-share 0.35` lifts BOTH `W1` (`+.0011`) and `H1`; masking writer completely on H1 lifts zero-shot to `.49013` (heavy `.57470`, beating `stage2_score .55074` by `+0.0240`!).
3. **Missing Query/Formula-Relative Capped Popularity Contrasts (`+0.049` on H1 AND `+0.003` on W1):** On `H1`, `98.4%` of truths vs `16.5%` of decoys are in PubChem, `median pc_literature = 0` (`MRR .1235`), while `pc_synonyms` (`MRR .4935`, heavy `.6889`) and `pc_sids` (`MRR .3774`, heavy `.6094`) are dominant. In `v5.1`, `cap_pop_composite_delta` weighted `cap_lit` `2x` over `cap_syn`, omitted `pc_sids`, and lacked `qgap`/`fgap` contrasts; per-query autopsy (`27659`) showed 8/15 worst H1 losses ranked `pub=0, syn=0` generated decoys over `pub=1, syn=4..6` truths! Adding strictly-capped (`<= 4.0`, monotone `+1`) `cap_pc_sids`, `cap_syn_qgap/fgap`, `cap_sid_qgap/fgap`, `cap_cid_qgap`, and `cap_pop_composite_qgap/fgap` (`Probe 3`, `v5.2`) lifted **both** `W1 strict K128` (`0.66659 -> 0.67061`, `+0.00402`) and `H1` zero-shot (`0.42215 -> 0.47138`, `+0.0492`; heavy `0.42290 -> 0.52127`, `+0.0984`!) with ZERO H1 label fitting and ZERO leakage into `noprov`/`nopop`.
4. **Why `e180` matters & why `stage2_z + 0.15*zs_w1s_noprov` hits `.51419`:** Downweighting `e180` (`Probe 5`) dropped H1 zero-shot `-0.053` (`0.49013 -> 0.43695`), proving `e180`'s synthetic non-NP chemistry is a critical training bridge to H1 standards. Blending `stage2_score` with pure-physics `zs_w1s_noprov` (`27659`) hits **`0.51419`** (`+0.01261`, 95% CI `[+0.0029, +0.0239]`, heavy `0.56087`) with **`62/62` (`100%`) true-first preservation (`+2 / -0`)**.

### Key Conclusions & Next Drop-In Step
1. **`Stage2-v5` cleanly replaces legacy `full` / `full_2q` / `apply_2q` and eliminates the K128-vs-shelf boundary cliff:** On `W1 disjoint` full shelf (`853,685` rows), `v5_shelf_s1_capped_prior` beats legacy `full_2q` by **`+0.0145–0.0164`** (`0.62515/0.62706 vs 0.61066`, 95% CI `[+0.0042, +0.0246]`) and even popularity-free `v5_shelf_s1_nopop` (`0.61908`) beats legacy `full_2q` (`0.61066`). On `W1 strict` full shelf (`1.36M` rows), `Stage2-v5` beats `full_2q` by **`+0.0320–0.0334`** (`0.68745/0.68882 vs 0.65546`, 95% CI `[+0.0224, +0.0413]`), and pure 4-engine `v5_shelf4_capped_prior` (`0.68409`, zero legacy Stage-1!) beats `full_2q` by **`+0.0286`**.
2. **Dual-writer (`analog_v4_24k + analog_v5_24k`) adds `+0.009–0.010` pure physics lift** on the W1 shelf (`shelf4_noprov .52120 -> .53030`, `shelf_s1_noprov .54127 -> .55102`), while `swap_clean` `ZS-W1 noprov` passes `NP500 SwapGuard` (`right .65523`, `perm .09888 <= .100`, `rho .07482 <= .25`).
3. **`Stage2-v5.2` code is wired and ready for instant drop-in:** All three proven Kaggle-safe improvements (`e2e_norag` H1 fix, strictly-capped `qgap/fgap` contrasts over clean Kaggle-present `pc_synonyms`/`pc_literature`/`pc_patents`/`pc_n_cids` only, and `--writer-drop-share 0.35`) are committed and unit-tested (`tests/test_stage2_v5.py`). As soon as `IsoFormer-E2E v10-Cascade` (`e2e-v10-cascade`) and `Forward-v4.4-exact-dag` publish held parquets, re-running takes one CLI call (`--e2e-dir <v10_dir> --fwd-dir <v44_dir>`).

---

### 2026-11-27 Update: `pc_sids` Compliance Removal & Kaggle-Parity Verification (`27673`)
Per the `ABLATIONS.md` SID source audit (`pc_sids` included disallowed spectral-library depositors MoNA/MassBank/NIST, leaked eval C3 truths, and is absent from Kaggle's DB), `pc_sids` was **completely removed** from `scripts/stage2_v5/{panels.py,features.py}` and banned across all arms via hard runtime assertion (`assert not any("sid" in n for n in names)` + unit test in `tests/test_stage2_v5.py`).

Re-running clean `Stage2-v5.2` (`27673`, `131s`, peak anon `3.64 GB` / `10 GB` cap) with **zero `pc_sids`** (only Kaggle-present `pc_synonyms`, `pc_literature`, `pc_patents`, `pc_n_cids` + `cap_syn_qgap/fgap`, `cap_lit_qgap`, `cap_cid_qgap`, `cap_pop_composite_delta/qgap/fgap` + `e2e_norag` H1 fix + `writer_drop_share=0.35`) actually **improved BOTH W1 and H1** over the `27666` probes:

| Clean `Stage2-v5.2` (ZERO `pc_sids`, `27673`) | `W1 strict K128` (`non_np`) | `H1-154` All MRR (vs `stage2_score .50158`) | `H1` Heavy `>=550` (vs `.55074`) | `H1` Top-1 | `H1` True-First Preserved (`62`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v5.2` (`wdrop=0.35`, with writer)** | **`.67112`** (`.63068`) | **`.47390`** (`-.0277`, CI `[-.0713, +.0131]`; beats `stage2_2q .47249`) | `.51291` (beats `stage2_2q .51043`) | `.36364` | `46/62` (`+10 / -16`) |
| **`v5.2` (SAME model, writer masked on H1)** | **`.67112`** (`.63068`) | **`.48927`** (`-.0123`, CI `[-.0540, +.0287]`) | **`.56919`** (`+.0185` vs `s2`!) | `.38961` | `49/62` (`+11 / -13`) |
| **`v5.2` (no-writer fit, zero H1 labels)** | `.66034` (`.60300`) | **`.50629`** (**`+.0047`**, CI `[-.0330, +.0451]`, **beats `stage2_score` zero-shot!**) | **`.59495`** (**`+.0442` vs `s2`!**) | **`.41558`** | **`53/62`** (`85.5%`, `+11 / -9`, beats `stage2_2q 52/62`!) |

---

### 2026-11-27 Update: `IsoFormer-E2E v10-Cascade` Drop-In (`27677`, `27678`, `27698`)
Dropped `IsoFormer-E2E v10-Cascade` (`e2e-v10-cascade/data/tmp/e2e_v10_cascade_20261127/eval`) into both the 4-engine frontier (`27677`, `eval_engines.py`, `30s`, `1.49 GB` anon, outputs `data/tmp/gemini_20261125/frontier_v7b_e2ev10/{rag,norag}/frontier_eval.json`) and full Kaggle-safe `Stage2-v5.2` (`27678`, `3024s`, `8.25 GB` peak anon, output `data/tmp/gemini_20261125/stage2_v5/run_v52_e2e_v10/stage2_v5_report.json`), plus H1 `stage2_z + v52_v10_noprov` & writer-masked check (`27698`, `133s`, `3.30 GB` anon).

#### 1. 4-Engine Standalone Frontier (`27677`: `E2E v10` + `TreeCross-v7b` + `Forward-v4-cascade` + `analog_v4_24k`)
- **W1 `disjoint_1713`:** standalone `E2E v10 = .41059` (`heavy .23892`); 4-engine `global = .47675` (`+.00723` vs `27603 .46952`, `heavy .44587`), `noprov + gated = .49888` (`TC-v7b NoRAG`: `.49989`, `heavy .49013`).
- **H1-154 (`0% CE`):** standalone `E2E v10 = .26690` (`+.0563`, `heavy .23007` `+.0804`); 4-engine `TC-v7b RAG` `gated = .30922` (`heavy .29003`, `+.0826` vs `27603`), `TC-v7b NoRAG` `global = .32530` (all-time pure-physics record!); **`stage2_score + gated = .52104`** (`+.0195` vs `stage2_score .50158`, `heavy .56666`).
- **NP500 `SwapGuard` channel audit:** `e2e_v10 score` hits `right = .64933` (`heavy .64077`) with `perm = .10674` (`rho = .14111`), which cut its `eval_engines` weight to `0.15` (`gated = .64229`, `perm = .10296`, `rho = .17081`, FAIL). Channel decomposition isolated the mild structural prior strictly to `r_iso` (`right = .63163, perm = .11772, rho = .24466`), whereas `ll_weighted` is strictly clean (`right = .60598, perm = .09405 <= .100, rho = .12710 <= .25`).

#### 2. Full Kaggle-Safe `Stage2-v5.2` Refit with `E2E v10-Cascade` (`27678`, `27698`, ZERO `pc_sids`)

| Panel & Model (`27678` / `27698`, `E2E v10`) | All MRR | Paired Delta vs Legacy (95% CI) | Heavy `>=550` | Key Slices / `SwapGuard` |
| :--- | :---: | :---: | :---: | :--- |
| **W1 `disjoint_1713` Full Shelf (`853,685` rows)** | | vs `full_2q .61066` (or `noprov .47875`) | vs `.70637` | |
| `v5_shelf4_noprov` / `v5_shelf_s1_noprov` | `.53499` / `.55075` | `+.05624` / `+.07200` vs `noprov` | `.53926` / `.57076` | Pure physics (0 DB) |
| `v5_shelf4_nopop` (0 pop, 0 S1) | `.61530` | `+.00464` `[-.0071, +.0155]` | `.70441` | `non_np .54703` |
| `v5_shelf_s1_nopop` (**0 pop**) | **`.62442`** | **`+.01376` `[+.0035, +.0243]`** | `.72113` | `non_np .56287` |
| `v5_shelf4_capped_prior` (**0 S1**) | **`.63028`** | **`+.01962` `[+.0084, +.0308]`** | `.73999` | `non_np .57502` |
| **`v5_shelf_s1_capped_prior`** | **`.63685`** | **`+.02619` `[+.0156, +.0365]`** | **`.76487`** (`+.0585`!) | `top1 .59078`, `non_np .58451` |
| **W1 `strict_2736` Full Shelf (`1,364,319` rows)** | | vs `full_2q .65546` | vs `.72395` | |
| `v5_shelf4_nopop` / `v5_shelf_s1_nopop` (**0 pop**) | `.67656` / **`.68603`** | `+.02111` / **`+.03057` `[+.0212, +.0402]`** | `.71599` / `.74423` | `pub_C2 .80954`, `np_C2 .92485` |
| `v5_shelf4_capped_prior` (**0 S1**) | **`.68913`** | **`+.03368` `[+.0239, +.0434]`** | `.74350` | `pub_C2 .81700`, `np_C2 .94263` |
| **`v5_shelf_s1_capped_prior`** | **`.69158`** | **`+.03612` `[+.0271, +.0449]`** | **`.76593`** (`+.0420`!) | `pub_C2 .83122`, `np_C2 .95027`, `disj .63022`, `ovlp .79433`, `non_np .64320` |
| **H1-154 (`154` queries, `0% CE`)** | | vs `stage2_score .50158` | vs `.55074` | |
| `zs_w1d_noprov` / `h1_oof_s1_noprov` | `.31448` / `.34757` | — | `.27592` / `.31031` | Pure physics (`+.0615` / `+.0373` vs v5.1) |
| `zs_w1s_s1_capped_prior` (w/ writer, 0 H1 labels) | **`.49456`** | `-.00701` `[-.0504, +.0339]` (`+.0221` vs `2q`) | **`.55280`** | `48/62 (+12/-14)` |
| **`zs_w1s_s1_capped_prior` (writer masked, `27698`)** | **`.50261`** | **`+.00103`** `[-.0440, +.0432]` | **`.60049`** (`+.0498`!) | `top1 .38961`, `48/62 (+12/-14)` |
| `stage2_z + 0.15 / 0.25 * v52_v10_noprov` (`27698`) | **`.51238` / `.51340`** | `+.01080` `[-.0014, +.0235]` / `+.01182` | `.55252` / `.54802` | `61/62 (+2/-1)` / `59/62 (+4/-3)` |
| `h1_oof_s1_nopop` / `h1_oof_capped_prior` | `.66762` / `.71230` | `+.2107` | `.69135` / `.76871` | `57/62` / `58/62 (+44/-4)` |
| **NP500 (`table` vs `table_perm`, `500` q)** | | | | |
| `zs_w1d_noprov` / `v5_noprov` OOF (`swap_clean=True`) | `.66326` / `.67716` | `+.0080` / `+.0154` right vs v5.1 | `.63840` / `.67119` | `perm .10785 / .12358` (FAIL: `v10 r_iso`), `rho .13626 / .23592` (PASS) |
| `v5_nopop` / `v5_capped_prior` OOF | `.75018` / `.81342` | — | `.72442` / `.82907` | `perm .25012 / .30566`, `rho .50286 / .61090` |

Next drop-in queued: **`IsoFormer-E2E v10.1-clean-perm`** (de-biasing `r_iso` so `NP500 table_perm <= .098`) and **`Forward-v4.5-hybrid-dag`**.

---

### 2026-11-27 Update: `E2E v10` vs `E2E v10.1` Comparison (`27705`, `27706`, `27711`), Epistemic Disclosures & Serving Gate

#### Epistemic Disclosures
1. **`H1` contamination disclosure:** Only `Stage2-v5.0` (`27612`) and `Stage2-v5.1` (`27635`) were strictly zero-shot on `H1-154`. Because `27666` (Probes 0–9) used `H1-154` results to select `Stage2-v5.2` design changes (`e2e_norag` fallback, `writer_drop_share=0.35`, `cap_syn_qgap/fgap`), **all `Stage2-v5.2` `W1 -> H1` transfer numbers (`27673`, `27678`, `27698`, `27705`) are H1-tuned (NOT zero-shot)**, even though no `H1` labels were fitted.
2. **Headline panel:** Lead with **`W1 disjoint_1713`** (`1,713` donor-disjoint queries, `853,685` full-shelf rows). `W1 strict_2736` (`1,364,319` rows) is secondary because it includes `1,023` donor-overlapping queries.
3. **Serving gate (`np500/table_perm <= 0.100`):** Both `E2E v10` and `E2E v10.1` fail `table_perm <= 0.100` on their full `score` (`r_iso` `+0.20 SD` S3 structural prior). Kaggle `Stage2V5Ranker` export is **held until `E2E v10.2` passes `table_perm <= 0.100`**. The export/verification harness (`scripts/stage2_v5/export_bundle.py`, matching `src/casmi/stage2_v5/serve.py` with zero `pc_sids`, bit-exact round-trip & row/query shuffle invariance) is implemented and unit-tested (`10/10` pytest).

#### Side-by-Side `Stage2-v5.2` (`E2E v10` `27678` vs `E2E v10.1` `27705`) & `ll_weighted` `SwapGuard` (`27711`)
- **4-engine frontier (`27706` vs `27677`, `eval_engines.py` `TC-v7b RAG`):** `W1 disjoint` `global/gated` `.47675/.47248` (`v10`, heavy `.44587`) vs `.47502/.47674` (`v10.1`, heavy `.43438`); `H1-154` `gated` `.30922` (heavy `.29003`, `stage2+gated .52104`) vs `.30087` (heavy `.23328`, `stage2+gated .52022`); `NP500` `gated` `.64229` (`perm .10296`) vs `.63431` (`perm .11691`).
- **`NP500` `ll_weighted` `SwapGuard` check (`27711`, `57s`, `3.17 GB` anon):** Replacing `e2e_rag` with `ll_weighted` in `swap_clean=True` `ZS-W1 noprov` clears `SwapGuard` for BOTH models: **`v10`: `right .62710`, `perm .09732 <= .100`, `rho .08959 <= .25` (PASS)**; **`v10.1`: `right .62362`, `perm .09598 <= .100`, `rho .08321 <= .25` (PASS)** (OOF still fails `perm .11116 / .11590`).

| Panel & Arm (`Stage2-v5.2`, ZERO `pc_sids`) | Legacy Control | `v5.2 + E2E v10` (`27678`) | `v5.2 + E2E v10.1` (`27705`) | Delta `v10.1 vs v10` |
| :--- | :---: | :---: | :---: | :---: |
| **HEADLINE: `W1 disjoint_1713` Full Shelf (`853,685` rows)** | | | | |
| `v5_shelf_s1_capped_prior` (`heavy >=550` / `non_np`) | `.61066` (`.70637`) | **`.63685`** (`+.0262`, **`.76487`** / `.58451`) | `.63532` (`+.0247`, `.75141` / **`.58679`**) | `-.00153` (`-.0135` hvy, `+.0023` non_np) |
| `v5_shelf4_capped_prior` (0 S1) | `.61066` | **`.63028`** (`+.0196`, `.73999`) | `.62852` (`+.0179`, `.73938`) | `-.00176` |
| `v5_shelf_s1_nopop` (ZERO popularity) | `.61066` | **`.62442`** (`+.0138` SIG, `.72113`) | `.62356` (`+.0129` SIG, **`.72678`**) | `-.00086` |
| `v5_shelf_s1_noprov` (pure physics, 0 DB) | `.47875` / `.54686` | `.55075` (`.57076` hvy) | **`.55455`** (**`.57870`** hvy) | **`+.00380`** |
| **Secondary: `W1 strict_2736` Full Shelf (`1.36M`, incl. `1,023` overlap)** | | | | |
| `v5_shelf_s1_capped_prior` (`disjoint` slice / `np_C2`) | `.65546` (`.61008`) | `.69158` (`+.0361`, `.63022` / `.95027`) | **`.69270`** (`+.0373`, **`.63219`** / **`.95487`**) | **`+.00112`** (`+.0020` disj) |
| `v5_shelf_s1_nopop` (ZERO popularity) | `.65546` | `.68603` (`+.0306`) | **`.68877`** (`+.0333`) | **`+.00274`** |
| **H1-154 (`W1 -> H1`, H1-tuned design, NOT zero-shot!)** | | | | |
| `zs_w1s_s1_capped_prior` (`heavy >=550`) | `.50158` (`.55074`) | **`.49456`** (**`.55280`**) | `.48935` (`.55167`) | `-.00521` |
| `zs_w1s_s1_nopop` / `zs_w1s_s1_noprov` | — | `.39032` / `.30758` | **`.40033`** / **`.32217`** | **`+.01001`** / **`+.01459`** |
| **NP500 `SwapGuard` (`swap_clean=True`)** | | | | |
| `zs_w1d_noprov` (full `score`) | `.65523` PASS (`v7`) | `.66326` (`perm .10785`, `rho .13626`, FAIL) | `.65945` (`perm .10770`, `rho .12246`, FAIL) | `-.00381` (`rho -.0138`) |
| `zs_w1d_noprov` (`ll_weighted`, `27711`) | — | `.62710` (`perm .09732`, `rho .08959`, **PASS**) | `.62362` (`perm .09598`, `rho .08321`, **PASS**) | `-.00348` |

---

### 2026-11-27 Update: `Stage2-v5.3` Domain-Shift-Invariant Rank Consensus & Self-Contained Packaging (`27737`, `27739`)

#### Structural Redesign (First-Principles Response to `27721` Autopsy)
1. **Self-contained packaging:** Moved the full feature builder to `src/casmi/stage2_v5/features.py` (thin re-export in `scripts/stage2_v5/features.py`) and updated `src/casmi/stage2_v5/serve.py` to import `casmi.stage2_v5.features` directly — `Stage2V5Ranker` now works under bare `pytest` without `PYTHONPATH=.`.
2. **Within-query average-tie percentile ranks (`_pct` in `(0, 1]`, NaN-preserving & row-order invariant):** Added `e2e_rag_pct`, `e2e_norag_pct`, `fwd_ll_pct`, `tc_norag_pct`, `tc_rag_pct`, `tc_primary_pct`, `writer_pct`, `writer_v5_pct`, `writer_v4v5_mean_pct` (`writer_pmi_pct` in `swap_clean`), `s1_*_pct`, `cap_syn_pct`, and `cap_prior_pct`.
3. **3-engine bounded core physics consensus isolated from Writer (dropped `phys_max_z`):** Replaced `phys_max_z` with `core_phys_{mean,min,std}_{pct,z}` computed strictly over **`E2E`, `Forward`, and `TreeCross` ONLY**, keeping `Writer` isolated with explicit `writer_any_finite` / `writer_q_coverage` gating (bit-identical under `drop_writer_features` and `mask_writer=True`, verified by unit tests).
4. **Formula-level aggregates & balanced regularization:** Added `formula_share`, `formula_pub_share`, `formula_pub_count`, `formula_np_count` (cleared in `clear_np_db_features`), and capped `cap_formula_{syn_sum,syn_max,lit_sum}`. Selected W1-optimal `non_np_share=0.45`, `writer_drop_share=0.50` (`27739`: beat `0.55` on W1 strict `.67149 vs .66914`, disjoint `.60304 vs .59965`, `pool/np .88130 vs .87950`, and `non_np .63293 vs .63280`).

#### Results (`27737` `W1 disjoint` `853k` shelf + `H1` + `NP500`, `1365s`, `6.53 GB` anon; `27739` `W1 strict K128`, `219s`, `3.61 GB` anon; `E2E v10`)

| Metric (`Stage2-v5.3` vs `v5.2`, `E2E v10`, ZERO `pc_sids`) | `v5.2` (`27678`) | **`v5.3` (`27737` / `27739`)** | Delta `v5.3 vs v5.2` |
| :--- | :---: | :---: | :---: |
| **HEADLINE: `W1 disjoint_1713` Full Shelf (`853,685` rows)** | | | |
| `v5_shelf_s1_capped_prior` (`all` / `non_np` / `pool/np`) | `.63685` / `.58451` / `.90399` | **`.63646`** (`+.0258` `[+.0152, +.0361]`) / **`.58648`** / `.90367` | `-.0004` / **`+.0020`** / `-.0003` |
| `v5_shelf4_capped_prior` (`all` / `non_np` / `pool/np`) | `.63028` / `.57502` / `.88907` | `.62874` / **`.57731`** / **`.90305`** | `-.0015` / `+.0023` / **`+.0140`** |
| `v5_shelf_s1_nopop` (ZERO pop: `all` / `heavy` / `non_np` / `pool/np`) | `.62442` / `.72113` / `.56287` / `.87228` | **`.62541`** (`+.0147` SIG) / **`.72512`** / **`.56514`** / **`.87514`** | **`+.0010` / `+.0040` / `+.0023` / `+.0029`** |
| `v5_shelf_s1_noprov` (pure physics: `all` / `heavy` / `pool/pub`) | `.55075` / `.57076` / `.55599` | **`.55264`** (`+.0739` vs `noprov`) / **`.58397`** / **`.56118`** | **`+.0019` / `+.0132` / `+.0052`** |
| **Block Gain Rebalancing (`shelf_s1_capped_prior` / `K128`)** | | | |
| `consensus_2cut` (`phys_max_z` -> `core_phys_mean_pct`) | `35.2%` / `34.4%` | **`15.9%` / `12.5%`** (100% writer-free!) | Hijack removed |
| `TreeCross` gain (`shelf_s1_cap` / `shelf_s1_noprov` / `K128`) | `3.1%` / `1.8%` / `1.1%` | **`7.7%` / `10.2%` / `11.7%`** | **`2.5x–11x` lift!** |
| `Writer` / `curated_db` gain (`K128`) | `55.5%` (v5.1) / `8.3%` | **`6.5%` / `4.9%`** | Balanced; no longer overrides physics |
| `Forward-v4` direct gain (`shelf4` / `shelf_s1` / `K128`) | `3.2%` / `0.3%` / `0.5%` | `2.0%` / `0.3%` / `0.5%` (+ inside `core_phys_mean_pct 10.7%`) | Collinear w/ `s1_fwd_ll` & `core_phys` |
| **H1-154 (`W1 -> H1`, H1-informed design — NOT zero-shot!)** | | | |
| `zs_w1d_capped_prior` (`W1 disj` trained, w/ writer) | `.48324` (`hvy .53469`) | **`.52928`** (`+.0277` vs `s2`, `hvy .59919`, `52/62` pres) | **`+.04604` (`+.0645` hvy!)** |
| `zs_w1d_s1_nopop` (ZERO pop, w/ writer) | `.39235` (`hvy .40069`) | **`.44495`** (`hvy .47175`, `47/62` pres) | **`+.05260` (`+.0711` hvy!)** |
| `W1 strict K128` (`27739`, w/ writer / `mask_writer=True`) | `.49456` / `.50261` | **`.52548`** (`hvy .60683`) / **`.54902`** (`+.0474` `[+.0029, +.0901]`, `hvy .62916`) | **`+.0309` / `+.0464`!** |
| **NP500 `SwapGuard` (`swap_clean=True`, `E2E v10`)** | | | |
| `zs_w1d_noprov` (`right` / `perm` / `rho`) | `.66326` / `.10785` / `.13626` | **`.66705`** / `.10651` / **`.08814`** (`-35%` rho!) | **`+.00379` right, `-0.0481` rho** |
| `v5_noprov` OOF (`right` / `perm` / `rho`) | `.67716` / `.12358` / `.23592` | **`.68043`** / `.12452` / **`.20383`** (`-14%` rho!) | **`+.00327` right, `-0.0321` rho** |

Ready to refit `Stage2-v5.3` on **`E2E v10.2`** as soon as it clears `np500/table_perm <= 0.100`, run a **single strictly zero-shot evaluation on sealed `H2`**, and export the final Kaggle-safe `Stage2V5Ranker` bundle for `active-v7`.

---

### 2026-11-27 Update: Gate-Clean `E2E v10.2` Drop-In & Verified `Stage2V5Ranker` Fallback Bundle Export (`27745`, `27746`)

Dropped gate-clean `IsoFormer-E2E v10.2` (`data/tmp/e2e_v10_2_20261127/eval/`, standalone `np500/table_perm = .09939 <= .100`) into `Stage2-v5.3` (`27745`, `1382s`, `5.87 GB` peak anon, report `data/tmp/gemini_20261125/stage2_v5/run_v53_w1d_e2e_v10_2/stage2_v5_report.json`), 4-engine frontier (`27746` part 1, `data/tmp/gemini_20261125/frontier_v7b_e2ev102/rag/frontier_eval.json`), and full `Stage2V5Ranker` serving bundle export (`27746` part 2, `422s`, `7.97 GB` peak anon -> `data/tmp/stage2_v53_e2e_v10_2_bundle/`).

- **HEADLINE `W1 disjoint_1713` Full Shelf (`853,685` rows, ZERO `pc_sids`):**
  - **`v5_shelf_s1_capped_prior`: `.63792`** (**NEW ALL-TIME RECORD**, **`+.02726` CI `[+.01682, +.03728]`** vs `full_2q .61066`, `top1 .59136`, **`non_np .58962`**, **`pool/np .91285`**, `pool/pub .69370`, `heavy .75757`).
  - **`v5_shelf_s1_nopop` (ZERO popularity):** **`.62441`** (`+.01375` CI `[+.00343, +.02410]` SIG, **`heavy .73081`**, `pool/np .87708`, `non_np .56439`).
  - **`v5_shelf4_capped_prior` (ZERO S1):** **`.62639`** (`+.01573` `[+.00458, +.02690]`, `pool/np .90399`, `heavy .72577`).
  - **`v5_shelf_s1_noprov` (pure physics):** **`.55126`** (`+.07251` `[+.05828, +.08656]` vs `noprov`, **`heavy .58563`**).
- **END-TO-END `NP500 SwapGuard` PASS (ALL-TIME HIGHEST PASSING MODEL!):**
  - **`Stage2-v5.3 zs_w1d_noprov` (`swap_clean=True`):** **`right = .66161`** (`heavy .65344`, `+.0064` over `v5.1/v7 .65523`!), **`perm = .09761 <= .100`**, **`rho = .08670 <= .25`** -> **`PASS = True`!**
  - **4-engine `eval_engines.py` `global` (`27746`):** **`right = .63610`** (`heavy .64107`), **`perm = .09869 <= .100`**, **`rho = .14286 <= .25`** -> **`PASS = True`!**
- **H1-154 (H1-informed design — NOT zero-shot; strict zero-shot reserved for sealed `H2`):**
  - `zs_w1d_s1_capped_prior` (`27745`): `.52674` (`+.0252` `[-.0183, +.0659]` vs `stage2_score`, `heavy .58565`, `52/62` pres `+13/-10`).
- **Verified Zero-`pc_sids` `Stage2V5Ranker` Fallback Bundle (`data/tmp/stage2_v53_e2e_v10_2_bundle/`, `export_summary.json`):**
  - All 6 full-`w1-strict`-trained (`2,736` q) sub-bundles passed round-trip `Stage2V5Ranker` SHA-256 load, `zero_pc_sids=True`, bit-exact parity (`rtol=1e-7`), row/query shuffle invariance, and `mask_writer=True` parity:
    - `capped_prior_shelf_s1/` (`707 KiB`): H1 diag `.51246` (heavy `.60036`) / `mask_writer` `.54149` (heavy `.63421`)
    - `capped_prior_shelf4/` (`880 KiB`): H1 diag `.51912` (heavy `.61875`) / `mask_writer` `.53912` (heavy `.63324`)
    - `nopop_shelf_s1/` (`776 KiB`): H1 diag `.45094` (heavy `.46807`) / `mask_writer` `.46876` (heavy `.52594`)
    - `nopop_shelf4/` (`929 KiB`): H1 diag `.40742` / `mask_writer` `.43568` (heavy `.53558`)
    - `capped_prior_k128_s1/` (`755 KiB`): H1 diag `.52976` (heavy `.58815`) / `mask_writer` `.57441` (heavy `.65787`)
    - `nopop_k128_s1/` (`796 KiB`): H1 diag `.43701` / `mask_writer` `.47591` (heavy `.50869`)
  - Ready for instant hot-swap into `package-v7/` as the gate-clean fallback floor, and standing by for `E2E v10.3`!
