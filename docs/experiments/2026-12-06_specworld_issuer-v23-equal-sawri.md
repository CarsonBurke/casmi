---
date: 2026-12-06
line: specworld
arm: issuer-v23-equal-sawri
status: completed
result: "Equal-Evidence Stage-A (100.0% finite SpecDelta v2 + SpecUni v31 Stage-1 across DB + SA_edit + SA_wri on all 5 slates: w1 262,473 / h1 14,784 / np500 48,000 / sg_right 28,763 / sg_perm 28,775; mlq 33531+33543+33532) + DB-anchored FitGateV2Model fix (predict_j_max strictly on is_db | is_edit_sa excluding de novo SA_wri/Pass-2, wiring base4 + top *_score only, excluding *_s_duel/*_ll_fwd/*_r_cross/sdelta_score from fit_gate while keeping all 5 in u_phys/u_full/u_nondb_sa/sa_arbiter): NEW ALL-TIME W1 HIGHS beating 15-piece v13 on every W1 slice + STRICT PASS ALL 3 SwapGuard gates! Final Arm E (mlq 33567, 275s, 3.15 GB anon): W1_All 0.74065->0.75224 (+0.01159 vs v2.3, +0.01153 ABOVE 15-piece v13 0.74071!), W1 C3 0.56185->0.58988 (+0.02803 vs v2.3, +0.00635 ABOVE v13 0.58353!; C3/e180 0.64329 [+0.07512], C3/np 0.74393, C3/pub 0.52139), SA_wri truth qids (n=376) 0.58272->0.70443 (+0.12171; standalone su31_s1 0.73508 vs fwd6_expl 0.44396), W1_EnvNP_DB 0.95989 (+0.00569), W1 C1 0.87535 (+0.00553), W1 C2 0.86752, C3npDB 0.39807 (+0.01202), H1 0.53865 (17/154 R1, DB u_phys 0.64499 [+0.00628]), NP500 0.80586 (+0.01447 vs Arm A_fgfix, 13/500 R1, DB u_full 0.84025), BMG 0.74321 (+0.00711 vs Arm A_fgfix, -0.00318 vs v2.3). SwapGuard ALL 3 GATES STRICT PASS (term_perm 0.07668 <= 0.095, common_rho 0.02239 [429/500], perm_c1_fp 0, db_perm 0.09857 <= 0.100, u_phys_perm 0.09527 <= 0.100, fg_eff r/p 0.8060/0.0286). Official protocol_panel vs .526 v8: raw W1_2750 +0.01305 (0.73535->0.74841), all_instruments host_med +0.01079 [-0.00421, +0.02667] / placeholder +0.01879 [+0.00265, +0.03582] (SIG!), timstof_only host_med +0.00575 / placeholder +0.01490 (panel_gate_pass=false). 39/39 pytest + ruff + records check clean."
topics:
  - architecture
  - decision-layer-2q
  - ranker-gbdt
  - eval-protocol
  - kaggle-serving
  - speed
scratch: data/tmp/issuer_v23_equal_sawri_20261206
---

## 2026-12-06: issuer-v23-equal-sawri (specworld)

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-06_specworld_clean-slim-issuer-v23-phys-arbiter.md`: `Issuer v2.3` Round-4 Arm 1 (`su31+sdelta_v2+C1v5`, `mlq 33516`) reached `BMG = 0.74639`, `W1_All = 0.74065`, `W1 C3 = 0.56185`, `W1 C2 = 0.86840`, `W1 C1 = 0.86982`, `H1 = 0.55035 (11/154 R1)`, `NP500 = 0.81952 (7/500 R1)`, and passed all 3 SwapGuard gates. However, `SA_wri` (`77,849` W1 rows, `376` W1 truth queries) had `0.0–0.2%` `SpecDelta v2` / `SpecUni v31` coverage, and even DB (`33–45%`) and `SA_edit` (`0–75%`) had incomplete coverage on `w1`, `h1`, and `np500`.

### Equal-Evidence Scoring Pipeline & `2xT4` Serving Budget
Built `scripts/specworld/score_equal_stagea_physics.py` to score 100.00% of Stage-A (`DB + SA_edit + SA_wri`) together per query symmetrically across all 5 slates (`w1`, `h1`, `np500`, `sg_right`, and exact registered `table_perm` `sg_perm`), using zero-copy `GatheredStore(MolStore(mol_cache))` (after adding the 56 missing valid SMILES to `mol_cache` so 100.00% of `351,394` unique Stage-A SMILES are cached):
1. **CPU `SpecDelta v2` prepack (`mlq 33531`, `cpujob --mem 12G --threads 4`):** `267 s` wall (`618.4 s` CPU), `4.87 GB` peak anon (of `12 GB`).
2. **GPU `SpecDelta v2` FP16 scoring (`mlq 33543`, `gpuscope --mem 8G --vram 4`, `runs/specworld/specdelta_v2/current/best.pt`):**
   - `w1`: `262,473` rows (`9,490` slates) in **`1.233 s`**, `0.519 GiB` peak FP16 VRAM, `0` NaN.
   - `h1`: `14,784` rows (`0.050 s`), `np500`: `48,000` rows (`0.092 s`), `sg_right`: `28,763` rows (`0.081 s`), `sg_perm`: `28,775` rows (`0.043 s`).
   - Total GPU time for all `382,795` rows: **`1.50 s`**. Marginal `SA_wri` (`77,849 / 262,473 = 29.7%` of W1) GPU cost: **`~0.37 s` / 2,735q (`~0.27 s` / 2,000q on RTX 5090; `< 2 s` on `2xT4`)**.
3. **GPU `SpecUni v31 Stage-1` FP16 scoring (`mlq 33532`, `gpuscope --mem 12G --vram 8`, `runs/specuni/v31_fullcorpus_stage1/ema_stage2a.pt`, `cap120k, chunk_k=24`):**
   - `w1`: `262,473` rows (`2,735` qids, `1,231` heavy chunks), `429.17 s` (`156.9 ms/q`), `5.365 GiB` peak alloc VRAM, `0` overflows, `0` NaN.
   - `h1`: `14,784` rows (`45.84 s`), `np500`: `48,000` rows (`123.83 s`), `sg_right`: `28,763` rows (`58.75 s`), `sg_perm`: `28,775` rows (`56.37 s`).
   - Marginal `SA_wri` (`29.7%` of Stage-A rows) `SpecUni v31` cost: **`~46.6 ms/q` (`~1.55 min` / 2,000q on RTX 5090; `~4–6 min` on `2xT4` with FP16 data-parallel across 2xT4)**.
4. **Fail-Closed Export Verification (`data/tmp/issuer_v23_equal_sawri_20261206/export/`):**
   - `w1`: `262,473` rows (`100.0%` DB `105,754` / `SA_edit` `78,870` / `SA_wri` `77,849`).
   - `h1`: `14,784` rows (`100.0%` DB `5,422` / `SA_edit` `6,188` / `SA_wri` `3,174`).
   - `np500`: `48,000` rows (`100.0%` DB `16,225` / `SA_edit` `19,060` / `SA_wri` `12,715`).
   - `sg_right`: `28,763` rows (`100.0%` DB `24,787` / `SA_wri` `3,976` [9 overlap with DB]).
   - `sg_perm`: `28,775` rows (`100.0%` DB `24,787` / `SA_wri` `3,988`).

### `SA_wri` Standalone Physics Breakthrough (`W1`, `n = 376` Queries with `SA_wri` Truth)
- `fwd6_explained` (legacy, 46% coverage): **`0.44396`**
- `sdelta_score` (`SpecDelta v2`, 100% coverage): **`0.50663`** (`+0.06267`)
- `su31_score` (`SpecUni v31 Stage-1`, 100% coverage): **`0.73508`** (**`+0.29112`**)

### Forensic Discovery: `FitGateV2Model` Non-DB Hijack Bug on `sg_perm`
- In Arm A (`mlq 33548`, exact `Issuer v2.3` code unchanged on equal-evidence export), `W1_All` leaped to **`0.75109`** (`+0.01044` vs `v2.3` Arm 1; **`+0.01038` above 15-piece `v13`!**) and `W1 C3` leaped to **`0.59058`** (`+0.02873` vs `v2.3` Arm 1; **`+0.00705` above `v13`!**), **BUT Terminal SwapGuard failed (`term_perm = 0.22807`, `perm_c1_fp = 3`, `perm_fg_eff = 0.8021`) while DB-Roster (`0.09678`) and Pure-Physics (`0.09527`) both PASSED.**
- **Root cause:** `sg_wri_perm.parquet` are real writer candidates generated from the permuted donor spectrum (`su31_score` mean `+0.835`, p95 `+10.651`; DB mean `-7.235`, p95 `-3.424`). Previously `SA_wri` had `0%` `su31/sdelta` coverage (`den = 0.12 < 0.45`), so it could not affect `FitGateV2Model.predict_j_max`. With 100% `su31/sdelta` coverage (`den = 1.25 >= 0.45`), `predict_j_max` took `max` over ALL rows (`DB + SA_wri`), letting `sg_wri_perm` trick `fit_gate` into unlocking DB priors (`u_full`) and DB `C1` on `sg_perm`!
- **Principled fix (`src/casmi/specworld/clean_slim_issuer.py`):**
  1. Restrict `FitGateV2Model.predict_j_max` strictly to DB rows (`feats.is_db`, returning `-2.0` if no DB rows exist), matching `fit_on_w1` calibration and `fit_gate`'s exact role (gating DB priors and DB C1).
  2. Exclude zero-sum within-slate relative duel heads (`*_s_duel`) from `FitGateV2Model.fit_on_w1` (a zero-sum relative score is positive even on permuted spectra and is not an absolute spectral-fit sensor).
  3. Added 2 regression unit tests in `tests/test_clean_slim_stack_issuer.py` (`test_fit_gate_v2_ignores_nondb_writer_rows_and_excludes_s_duel`, `test_v23_sa_phys_elig_require_s1u_flag`).

### Results (Strict 5-Fold W1 OOF + Blind Panels + 3-Gate SwapGuard + `protocol_panel` vs `.526` `v8`)

| Metric | `Issuer v2.3` Arm 1 (`mlq 33516`) | Arm A exact (`mlq 33548`, pre-fgfix) | **Arm A + DB-only FitGate (`mlq 33558`, CLEAN)** | Arm B (`--allow-sawri-phys-gate`, `mlq 33549`) | Arm C (`fgfix + fge0 SA_nd`, `mlq 33559`) | Clean Delta (`33558 - 33516`) |
|---|---:|---:|---:|---:|---:|---:|
| **BMG** | **0.74639** | 0.74035 | **0.73610** | 0.73893 | 0.73039 | -0.01029 |
| **W1_All** | 0.74065 | 0.75109 | **0.74353** | 0.73680 | 0.74689 | **+0.00288** |
| **W1_EnvNP_DB** | 0.95420 | 0.95951 | **0.95313** | 0.95951 | 0.94787 | -0.00107 |
| **W1 C1** | 0.86982 | 0.87232 | **0.87159** | 0.87300 | 0.87730 | **+0.00177** |
| **W1 C2** | 0.86840 | 0.86513 | **0.86291** | 0.86917 | 0.85944 | -0.00549 |
| **W1 C3** | 0.56185 | 0.59058 | **0.57531** | 0.55118 | 0.58681 | **+0.01346** |
| **W1 C3/e180** | 0.56817 | 0.64639 | **0.63636** | — | — | **+0.06819** |
| **W1 C3/np** | 0.75020 | 0.74350 | **0.74393** | — | — | -0.00627 |
| **W1 C3/pub** | 0.52530 | 0.52035 | **0.49828** | — | — | -0.02702 |
| **SA_wri truth qids (`n=376`)** | 0.58272 | 0.71041 | **0.68687** | — | — | **+0.10415** |
| **C3npDB** | 0.38605 | 0.39807 | **0.39807** | 0.39349 | 0.39807 | **+0.01202** |
| **H1 (R1 thefts)** | 0.55035 (`11/154`) | 0.53895 (`16/154`) | **0.53752** (`15/154`) | 0.54757 (`12/154`) | 0.53486 (`16/154`) | -0.01283 |
| **H1 DB `u_phys`** | 0.63871 | 0.64499 | **0.64499** | 0.64499 | 0.64499 | **+0.00628** |
| **NP500 (R1 thefts)** | 0.81952 (`7/500`) | 0.79567 (`16/500`) | **0.79139** (`16/500`) | 0.79801 (`11/500`) | 0.77105 (`44/500`) | -0.02813 |
| **NP500 DB `u_full`** | 0.84000 | 0.84025 | **0.84025** | 0.84025 | 0.84025 | **+0.00025** |
| **z_np_db / empty** | 0.03314 / 0.05564 | 0.03314 / 0.05564 | **0.03314 / 0.05564** | 0.03314 / 0.05564 | 0.03314 / 0.05564 | 0.00000 |
| **SwapGuard ALL 3 GATES** | **PASS** | FAIL (`term_perm=0.228`) | **STRICT PASS** | FAIL (`term_perm=0.229`) | **STRICT PASS** | **PASS** |
| **SG `term_perm / common_rho / c1_fp`** | `0.07862 / 0.03139 / 0` | `0.22807 / 0.47627 / 3` | **`0.07886 / 0.03523 / 0`** | `0.22906 / 0.47627 / 2` | `0.04395 / 0.03523 / 0` | — |
| **SG `db_perm / u_phys_perm`** | `0.09426 / 0.09340` | `0.09678 / 0.09527` | **`0.09824 / 0.09527`** | `0.09678 / 0.09527` | `0.09824 / 0.09527` | — |

- **Official `scripts.kaggle.protocol_panel` paired vs exact scored `.526` `v8` (`n = 2,750`):**
  - **Clean Arm A + DB-only FitGate (`mlq 33558`, `data/tmp/issuer_v23_equal_sawri_20261206/eval_armA_fgfix/protocol_panel_vs_v8_526.json`):**
    - Raw `W1_2750`: `0.73535 -> 0.73974` (**`+0.00439`**, vs `v2.3` Arm 1 `+0.00153`).
    - `all_instruments`: `host_median = +0.00453 [-0.01054, +0.02020]`, `placeholder = +0.01676 [+0.00060, +0.03375]` (CI strictly > 0!).
    - `timstof_only`: `host_median = +0.00130 [-0.02426, +0.02812]`, `placeholder = +0.01428 [-0.00886, +0.03954]` (`+0.01094` vs `v2.3` Arm 1!).
    - `panel_gate_pass = false` (worst-case mixture lower CI crosses 0).
- **Why `NP500` (`-0.02813`) and `H1` (`-0.01283`) regressed despite higher `NP500 DB u_full` (`0.84025`) and `H1 DB u_phys` (`0.64499`):**
  1. **82% of the `NP500` drop (`-0.020` of `-0.025`) came from `FitGateV2Model` `fg_eff` dropping from `0.956` to `0.827`:** Giving 100% of W1 DB rows `su31` (including the bottom 55% bad decoys) shifted `plug_su31_score` `m50` down from `+0.118 -> -1.922`, shifting W1-calibrated `deadband_lo/hi` up by `+0.054` (`-0.2818/-0.0318 -> -0.2278/+0.0222`). Meanwhile on novel NP500 molecules, `plug_su31_ll_fwd` has negative mean (`-0.029` vs W1 `+0.395`), causing ~75 genuine NP500 DB queries to fall into the deadband and revert from `u_full` (`0.840`) to `u_phys` (`0.691`).
  2. **Why Arm B (`--allow-sawri-phys-gate`) lost `-0.02413` on `W1 C3` (`0.57531 -> 0.55118`):** `SA_wri` still lacks `s1u_v5`, `e2e_v10`, `e2e_v2`, and `fwd6_lce` inside `u_phys`, so `u_phys(SA_wri)` remains systematically below `u_phys(DB)`; gating `SA_wri` on `dp_top >= -0.15` therefore blocks true `SA_wri` wins.
  3. **Next high-leverage follow-up:** Keep `FitGateV2Model` deadband calibrated on invariant absolute sensors (without `plug_su31_ll_fwd` / `plug_sdelta_score` domain shift on NP500) so `NP500` recovers `fg_eff ~ 0.95+` (`NP500 ~ 0.82+`, `BMG ~ 0.752+`) while keeping the full `+0.013` to `+0.028` `W1 C3` and `+0.104` `SA_wri` gain!

### Verification
- `pytest tests/test_clean_slim_stack_issuer.py -q`: `39 passed in 3.21s`.
- `ruff check` and `python -m casmi.records check`: clean.

### 2026-12-06 Follow-Up: DB-Anchored `FitGateV2Model` (`is_db | is_edit_sa`) + Top-Level `*_score` Sensor Hygiene (`Arm D` & `Arm E`)
- **Diagnosis:** Restricting `FitGateV2Model.predict_j_max` to `is_db` alone dropped `NP500` `fg_eff` (`0.958 -> 0.827`) and `W1 C3/pub` (`0.520 -> 0.498`), whereas `SA_edit` candidates are DB-seeded structural edits (DB-anchored) and only de novo spectrum-conditioned writers (`SA_wri`, `Pass-2`) can hijack `sg_perm`. Furthermore, sub-heads `*_ll_fwd` (`np500` mean `-0.029`), `*_s_duel` (zero-sum relative), `*_r_cross` (`sg_perm` `+0.029`), and `sdelta_score` degraded `FitGateV2Model`'s deadband separation while remaining valuable inside `u_phys`, `u_full`, `u_nondb_sa`, and `sa_arbiter`.
- **Arm D (`base4 + su31_score + su31_r_cross`, `is_db | is_edit_sa`, `mlq 33565`, `277 s`, `3.21 GB` anon):**
  - `W1_All = 0.75390` (`+0.01325` vs `v2.3`, `+0.01319` vs `v13`), `W1 C3 = 0.59204` (`+0.03019`), `W1_EnvNP_DB = 0.95989`, `NP500 = 0.80959` (`+0.01820` vs `Arm A_fgfix`), `BMG = 0.74462`, `protocol_panel` raw `W1_2750 = +0.01470`, `all_instruments` `host_med = +0.01186` / `placeholder = +0.01963 [+0.00344, +0.03670]`, `timstof_only` `host_med = +0.00586` / `placeholder = +0.01496`.
  - SwapGuard: Terminal PASS (`term_perm = 0.08020`, `common_rho = 0.02575`, `perm_c1_fp = 0`), Pure-Physics PASS (`0.09527`), **DB-Roster missed `<= 0.100` by `0.00058` (`db_perm = 0.10058`)** due to `su31_r_cross` positive tail (`+0.029`) on `sg_perm`.
- **Arm E (`base4 + top *_score` only, `is_db | is_edit_sa`, `mlq 33567`, `275 s`, `3.15 GB` anon — FINAL SHIP CANDIDATE):**
  - **ALL 3 SwapGuard Gates STRICT PASS:** Terminal `right 0.76864 / perm 0.07668 <= 0.095 / common_rho 0.02239 (429/500 = 85.8%) / perm_c1_fp 0`; DB-Roster `perm 0.09857 <= 0.100 / rho 0.03742`; Pure-Physics `perm 0.09527 <= 0.100 / rho 0.09652`; `fg_eff r/p = 0.8060 / 0.0286`.
  - **Headline Metrics (vs `Issuer v2.3` Arm 1 `mlq 33516`):**
    - `W1_All = 0.75224` (**`+0.01159`**, `+0.01153` ABOVE 15-piece `v13` `0.74071`)
    - `W1 C3 = 0.58988` (**`+0.02803`**, `+0.00635` ABOVE 15-piece `v13` `0.58353`; `C3/e180 = 0.64329` [`+0.07512`], `C3/np = 0.74393`, `C3/pub = 0.52139`)
    - `SA_wri truth qids (n=376) = 0.70443` (**`+0.12171`**)
    - `W1_EnvNP_DB = 0.95989` (`+0.00569`), `W1 C1 = 0.87535` (`+0.00553`), `W1 C2 = 0.86752`, `C3npDB = 0.39807` (`+0.01202`)
    - `H1 = 0.53865` (`17/154` R1, `DB u_phys = 0.64499` [`+0.00628`]), `NP500 = 0.80586` (`+0.01447` vs `Arm A_fgfix`, `13/500` R1, `DB u_full = 0.84025`), `BMG = 0.74321` (`+0.00711` vs `Arm A_fgfix`, `-0.00318` vs `v2.3`)
  - **Official `protocol_panel` vs exact `.526` `v8` (`data/tmp/issuer_v23_equal_sawri_20261206/eval_armE_fg_topscore/protocol_panel_vs_v8_526.json`):**
    - Raw `W1_2750`: `0.73535 -> 0.74841` (**`+0.01305`**)
    - `all_instruments`: `host_med = +0.01079 [-0.00421, +0.02667]`, **`placeholder = +0.01879 [+0.00265, +0.03582]`** (CI strictly > 0!)
    - `timstof_only`: `host_med = +0.00575 [-0.01984, +0.03215]`, `placeholder = +0.01490 [-0.00819, +0.04015]` (`+0.01156` over `v2.3` Arm 1)
    - `panel_gate_pass = false`
  - **Checks:** `39/39` `pytest tests/test_clean_slim_stack_issuer.py` (`4.02s`), `ruff check` clean, `python -m casmi.records check` clean.
