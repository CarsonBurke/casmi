---
date: 2026-12-06
line: specworld
arm: specfit-deciding-test
status: completed
topics: decision-layer-2q, instrument-shift, architecture, dev-panels
result: "NO-GO on cached-scalar SpecFit / GO to train dedicated neural candidate-local SpecFit head on GPU (5-fold W1-OOF, zero-shot H1/NP500/SG, mlq 33645, 198s, 2.77 GB peak anon): Gate 1 FAIL vs <1.0% (<=5/500) target — best 100%-finite strictly candidate-local SpecFit (`db_100pct_strict__logistic_lin`: s1u_v5 + fwd6v2 + su33_ll_fwd + acq_meta) reaches SG_AUROC=0.96198, SGr_FN@p90=55/500 (11.0%), NP500_FN@p90=46/500 (9.2%), H1_FN@p90=3/154 (1.9%) vs base4_only FitGateV2 (SG_AUROC=0.96083, SGr_FN@p90=49/500 [9.8%], NP500_FN@p90=15/500 [3.0%, inflated by e2e_v2 43% vs 17% coverage shift]); adding rival-coupled su33_r_cross+sdelta_score (`db_100pct_all__renorm_with_acq`) lifts SG_AUROC to 0.97496 (+0.01413) & SGr_FN@p90 to 37/500 (7.4%), NP500_FN=38/500 (7.6%), still far above <=5/500. Gate 2 FAIL — best equal-evidence delta_specfit (`equal_triple__gbdt_mono_d3`) reaches W1_C3_SA vs H1_DB AUROC=0.73541 / vs NP500_DB 0.7207 vs sa_logit 0.87001 / 0.91485 (W1-OOF blend 0.8724 / 0.9099). Gate 3 skipped per pre-specified gate. Forensic: (1) acq_meta conditioning consistently lifts SG_AUROC (+0.008 to +0.030) on unbiased renorm models; (2) su33_r_cross & sdelta_score are rival-coupled (-0.464 / -0.685 DB shift on np500 vs sg_right); (3) e2e_score/e2e_v2_score coverage shift (np500 28%/43% vs sg_perm 100%/17%) creates a fake 1/500 NP_FN artifact under median imputation (true SGr_FN=71/500)."
---

## 2026-12-06: specfit-deciding-test (specworld)

### Question & Pre-Specified Deciding Gates
Can a strictly candidate-local (`0.0 ULP` slate-independent), acquisition-conditioned `SpecFit(spectrum, candidate)` sensor trained strictly 5-fold W1-OOF on currently cached physics scalars (`data/tmp/equal_stagea_clean_triple_20261206/export/` + `*_enriched.parquet`) against both wrong-spectrum (Class 0a) and hard same-formula impostor (Class 0b) negatives break the two upstream Issuer v3.2 bottlenecks?

1. **Gate 1 (Absolute Fit Separation):** At the exact threshold where `SG_perm` FPR = `10.0%` (`p90`, matching `fg_ctrl_q_lo = 0.900`), reduce real-query `NP500` FN rate to `< 1.0%` (`<= 5/500`) without NaN-coverage artifacts (verified on both `SG_right` and `NP500`), while maintaining low `H1` FN rate and beating `base4_only` FitGateV2 `SG_AUROC`.
2. **Gate 2 (Writer-vs-DB Exact-Identity Separation):** Using `delta_specfit = max_sa(SpecFit) - max_db(SpecFit)` on equal-evidence sensors, beat `sa_logit` (or add strong orthogonal lift) separating genuine `W1 C3` SA-truth queries (`n=987`) from `H1` DB-truth (`n=142`) and `NP500` DB-truth (`n=478`) queries.
3. **Gate 3 (Downstream Issued Impact):** Run only if Gate 1 or Gate 2 passes cleanly.

### Setup & Anti-Leakage Protocol
- **Worktree / Code:** `.worktrees/specfit-deciding-test` (from `main` `1c757753a`), `src/casmi/specworld/specfit.py`, `scripts/specworld/run_specfit_deciding_test.py`, `tests/specworld/test_specfit.py`.
- **Folds:** Exact 5-fold family-grouped W1 OOF (`make_family_folds(seed=20261129)`). Zero fitting on `H1`, `NP500`, `SG_right`, or `SG_perm`.
- **Feature sets (8) x Model families (5):**
  - Feature sets: `equal_pure_fwd` (`fwd6v2_lce_bilat`, `fwd6v2_explained`, `fwd6v2_lce_stock`, `su33_ll_fwd`), `equal_plus_rcross`, `equal_plus_sdelta`, `equal_triple` (all 100% finite on `DB + SA_edit + SA_wri`), `db_100pct_strict` (`equal_pure_fwd + s1u_v5`), `db_100pct_all` (`equal_triple + s1u_v5`), `db_local_strict` (`+ e2e_score, e2e_v2_score`), `db_local_all`.
  - Acquisition metadata: `has_ce`, `is_orbitrap`, `is_timstof`, `is_qtof`, `log_n_peaks`, `precursor_mz` extracted directly from panel `SpectrumStore`s.
  - Models: `logistic_lin`, `logistic_inter` (physics x acq interactions), `gbdt_mono_d3` (depth-3 LightGBM, `+1` monotone on all physics sensors), `renorm_no_acq`, `renorm_with_acq` (non-negative finite-sensor-renormalized fusion trained on unbiased truth vs random non-truth).
- **Compute:** `cpujob` `mlq 33645` (`4 CPUs`, `6 GB` cap) -> `198 s` wall, `2.77 GB` peak anon RSS.
- **Artifact:** `data/tmp/specfit_deciding_test_20261206/deciding_test_report.json`.

### Key Measured Results (Zero-Shot on H1, NP500, SG_right, SG_perm)

| Arm | SG_AUROC | SGr_FN@p90 | NP500_FN@p90 | H1_FN@p90 | G2 vs H1_DB | G2 Blend H1 | G2 vs NP_DB | G2 Blend NP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline `base4_only` FitGateV2** | 0.96083 | 49/500 (9.8%) | 15/500 (3.0%)* | 3/154 (1.95%) | — | — | — | — |
| **Baseline `sa_logit` (CleanSlim v2.3)** | — | — | — | — | **0.87001** | — | **0.91485** | — |
| `equal_pure_fwd__gbdt_mono_d3` | 0.87794 | 156/500 (31.2%) | 160/500 (32.0%) | 89/154 (57.8%) | 0.5669 | 0.8590 | 0.6224 | 0.9104 |
| `equal_triple__gbdt_mono_d3` | 0.94685 | 57/500 (11.4%) | 92/500 (18.4%) | 23/154 (14.9%) | **0.7354** | 0.8724 | 0.7207 | 0.9099 |
| `db_100pct_strict__logistic_lin` | 0.96198 | 55/500 (11.0%) | 46/500 (9.2%) | 3/154 (1.9%) | 0.5427 | 0.8642 | 0.4804 | 0.9063 |
| `db_100pct_strict__renorm_no_acq` | 0.94996 | 73/500 (14.6%) | 66/500 (13.2%) | 3/154 (1.9%) | 0.5837 | 0.8652 | 0.5901 | 0.9102 |
| `db_100pct_strict__renorm_with_acq` | 0.95837 | 56/500 (11.2%) | 50/500 (10.0%) | 5/154 (3.2%) | 0.6363 | 0.8709 | 0.5904 | 0.9102 |
| `db_100pct_all__renorm_no_acq` | 0.97220 | 51/500 (10.2%) | 51/500 (10.2%) | 4/154 (2.6%) | 0.7154 | 0.8657 | 0.6952 | 0.9043 |
| `db_100pct_all__renorm_with_acq` | **0.97496** | **37/500 (7.4%)** | 38/500 (7.6%) | 4/154 (2.6%) | 0.7289 | 0.8659 | 0.7025 | 0.9034 |
| `db_local_all__logistic_lin` (NaN-shift artifact!) | 0.93412 | 71/500 (14.2%) | 1/500 (0.2%)* | 6/154 (3.9%) | 0.7729 | 0.8630 | 0.7793 | 0.9014 |

*\*Coverage-shift note:* On `np500` DB, `e2e_score` is 28% finite and `e2e_v2_score` is 43% finite, whereas on `sg_right`/`sg_perm` DB, `e2e_score` is 100% finite and `e2e_v2_score` is 17% finite. Median imputation gives `np500` a spurious upward shift vs `sg_perm` (`1/500` `NP_FN` despite `71/500` `SGr_FN`), and even finite-renormalized `base4_only` gets `15/500` `NP_FN` vs `49/500` `SGr_FN` on the exact same 500 queries.

### Forensic Findings
1. **Rival coupling of `su33_r_cross` and `sdelta_score`:** On the 4,960 common `(qid, ik14)` DB rows shared by `np500` and `sg_right`, `s1u_v5` (`mean_diff=-0.00009`), `fwd6v2_explained` (`+0.000001`), and `su33_ll_fwd` (`+0.000002`) are candidate-local, whereas `su33_r_cross` (`mean_diff=-0.4636`, `max=8.28`) and `sdelta_score` (`mean_diff=-0.6846`, `max=9.10`) shift downward when `SA_edit + SA_wri` rivals are present.
2. **Acquisition conditioning genuinely helps when trained without hard-negative selection bias:** Across every clean finite-renormalized feature set, adding `acq_meta` (`has_ce`, instrument, `log_n_peaks`, `precursor_mz`) lifts `SG_AUROC` (`+0.0084` on `db_100pct_strict`, `+0.0307` on `equal_plus_rcross`, `+0.0238` on `equal_triple`, `+0.0028` on `db_100pct_all`).
3. **Hard-negative selection bias:** Selecting Class 0b hard impostors using `fwd6v2 + su33_ll_fwd` caused unconstrained logistic regression to assign negative weights to `fwd6v2_explained` (`-0.26`) and `su33_ll_fwd` (`-0.06`); enforcing non-negative physics weights + unbiased negative sampling (`SpecFitRenormModel`) resolved this and lifted `SG_AUROC` to `0.97496`.

### Deciding Verdict
- **NO-GO on shipping cached-scalar `SpecFit`** (Gate 1 fails at `37/500 = 7.4%` best 100%-finite `SGr_FN@p90` vs `<= 5/500` target; Gate 2 fails at `0.735` vs `sa_logit` `0.870` H1 / `0.915` NP500; Gate 3 skipped).
- **GO to train a dedicated neural candidate-local `SpecFit(spectrum, molecule)` head on GPU** (strictly candidate-local, zero rival attention, 100% equal coverage on `DB + SA_edit + SA_wri`, acquisition-conditioned, trained end-to-end against both wrong-spectrum and hard same-formula isomer negatives). The jump from `equal_pure_fwd` (`0.878`) -> `+ s1u_v5` (`0.962`) -> `+ su33_r_cross/sdelta_score` (`0.975`) proves that rich spectrum-molecule cross-interaction representations carry massive untapped absolute-fit signal that cached forward likelihoods alone do not capture.
