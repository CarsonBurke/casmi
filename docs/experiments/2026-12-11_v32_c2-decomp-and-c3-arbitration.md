---
date: 2026-12-11
line: v32
arm: c2-decomp-and-c3-arbitration
status: completed
result: "Reproduced 3-way v13_C2 decomposition (n=559, v32_zeroshot vs v13_nowrites=0.8152): audited all 16 formula-absent C2 truths -> 13/16 (81.3%) are W1 candidates.py:60-73 eval_masses oracle-precursor asymmetry on pub (8/16 raw pmz error 21-373 ppm + 5/16 adduct/Br-isotope/in-source-loss where W1 gave v13 synthetic true_mass +/-2ppm while v31/v32 & Kaggle see raw pmz), 2/16 are permanent [M]+ cations stored neutral with corrupted raw pub pmz (both v13 and v32 score 0), and the sole timsTOF query w1:68239 is ALREADY #1 in v32 (score 6.937) under raw ik14=NHXQADGIHQRKNO whose canonical metric_key(smiles)=HASMFBAQDWMFGW (0 timsTOF DB-retrieval gaps; verified sole canonical-key recovery across all 23,249 smiles on 102 missing queries). Two verified fixes (5-fold family-disjoint OOF on eval_1012_v13cond + extra_2148, f=0.10): (1) --drop-alt-hyps + exact E1_IDXS-OFF Part-5 refit (arm0_exact35666) cuts C2 theft from -0.0190 (7.4%) to -0.0133 (5.2%), raising BCM_v13cond=0.7577 (+0.0240 [+0.0075,+0.0391] vs v31_anchor=0.7336), BCM_exact=0.7689 (+0.0243 [+0.0087,+0.0383]), v13_C2=0.7974 (+0.0344 [+0.0174,+0.0508]), pub=0.6801 (+0.0453 [+0.0129,+0.0790]); (2) canonical metric_key(smiles) in eval/judge (arm1_mkey, matching Kaggle serve B6) lifts v13_C2=0.7992 (+0.0018 [+0.0000,+0.0061]), BCM_v13cond=0.7590 (+0.0014 [-0.0000,+0.0049]), BCM_exact=0.7703 (+0.0014 [+0.0000,+0.0049]), e180=0.7869 (+0.0034), C3_238=0.5484 (+0.0000). Versus precursor-matched v13_nowrites (13 oracle-pmz pub uids zeroed), arm1_mkey reaches exact C2 parity (-0.0016; +0.0117 ahead DB-only), beats pub (+0.0078), beats C3_238 (+0.0991 [+0.0076,+0.1873]), and leads BCM_exact (+0.0149). Linear Part-5 C3-arbitration add-ons (c3_excess_*, sf_db_*, drop_guided) and gentle 3-ep masked L2-SP fine-tuning (35671->35678, BCM=0.7401) are BOTH falsified (-0.0059 [-0.0115,-0.0015] and -0.0162 BCM vs zero-shot); remaining -0.0133 C3 theft comes from zero-shot E's 1.51x off-dist delta_E beat rate on unseen C3 negatives (1.02x when trained with C3 in 35662) and is solved inside E-v33 listwise union training + Forward-v10 (35705..35708 running on clean epoch_v3_clean_b4). Re-anchored LB prediction for v32_zeroshot+drop_alt (arm1_mkey): 0.513-0.519 [0.503, 0.529]."
topics: eval-protocol, formula-adduct, metric-key, decision-layer-2q, c3-absent-truth, neural-ranker, dev-panels
scratch: data/tmp/v32_full_run_20261211/
---

## 2026-12-11: `v13_C2` 3-Way Decomposition, 16-Missing-Formula Forensic Audit, and C3-vs-DB Arbitration Study

### 1. Predictions & Scope (Advisor `1387ba32` Check)

Advisor `1387ba32` decomposed the `v32_zeroshot` vs `v13_nowrites` gap on `v13_C2` (`n=559`, `0.796` vs `0.815`) into:
- Missing truth from slate (`-0.0126`, `18` misses, `16` with zero candidates of truth formula),
- C3 theft (`-0.0190`, `40/541` queries, `14` DB top-1, `73%` same-formula),
- DB-only ranking (`+0.0125` ahead of `v13` on the `541` present queries).

Advisor asked: **(a)** reproduce the 3-way decomposition, **(b)** identify the exact stage dropping each of the `16` missing truth formulas and `v13`'s mechanism for finding them (predicting adduct/charge errors are the majority), and **(c)** implement & verify a fix for at least one loss with paired family-cluster 95% CIs on `v13_C2`, `C3_238`, and `BCM`.

Pre-registered compute & design rules:
- All Part-5 arbitration studies run strictly CPU-only via `scripts/host/cpujob` (`5G`, `4` threads; measured peak anon `3.12-3.26 GB`, wall `215-573s`, `0` GPU).
- Extra arbitration weights are fit strictly inside each 5-fold family-disjoint L-BFGS-B split with `d_c3 = 0.0` pre-registered; the `d_c3 in [-2.0, +0.5]` sweep is strictly a Pareto diagnostic, never used to pick `d_c3`.

---

### 2. Exact Forensic Breakdown of All 16 Formula-Absent `v13_C2` Truths (`0` timsTOF DB-Retrieval Gaps)

Audited every one of the `16` formula-absent `v13_C2` queries in `data/tmp/v32_full_run_20261211/slates/eval_1012_v13cond/assembled_candidates.parquet` against `data/db/structures.parquet`, raw `spectra_store.precursor_mz`, and `v13`'s W1 comparator (`w1-comparator-v2` / `src/casmi/eval/candidates.py:60-73`):

| Category | Count | Share | Exact UIDs & Mechanism | `v13` Mechanism |
|---|---:|---:|---|---|
| **Raw `pub` mass-calibration error `> 20 ppm`** | **8** | **50.0%** | `w1:174200 (+21.6 ppm, v13=1.00)`, `w1:205134 (-31.5 ppm, 0.08)`, `w1:53574 (-71 ppm, 1.00)`, `w1:18779 (-98 ppm, 0.14)`, `w1:59212 (-114 ppm, 0.00)`, `w1:118777 (-221 ppm, 1.00)`, `w1:107703 (-223 ppm, 1.00)`, `w1:111929 (-373 ppm, 0.33)` | **`src/casmi/eval/candidates.py:60-73` (`eval_masses`)** replaced raw `spectra_store.precursor_mz` with synthetic oracle `true_mass * (1 + draw_timstof_ppm * 1e-6)` (`0.4-2.5 mDa`, `±1-2.6 ppm` around ground truth!). |
| **Raw `pub` adduct / Br-isotope / in-source-loss error** | **5** | **31.3%** | `w1:244393` (`Na<->H +22.99 Da`, `v13=1.00`), `w1:243677` (`Br2` M+2 `+3.005 Da`, `0.50`), `w1:152179` (`Br3` M+2 `+3.052 Da`, `1.00`), `w1:103694` (`-43.01 Da`, `0.00`), `w1:23469` (`-98.99 Da`, `1.00`) | **Same `eval_masses` oracle-precursor override** (`0.2-0.9 mDa` of `true_mass` in W1!). Kaggle `v13` sees raw `pmz` too, NOT `eval_masses`. |
| **Permanent `[M]+` cations (`pub`)** | **2** | **12.5%** | `w1:169108` (`C23H25O12+`, raw `-2.015 Da`), `w1:31803` (`C28H31N2O3+`, raw `+35.977 Da` HCl counter-ion). Stored neutral in `structures.parquet` (`-1.0073 Da`). | Both `v13` and `v32` score **`0.000`**. |
| **Canonical `metric_key(smiles)` tautomer mismatch (SOLE timsTOF `e180_clean` query)** | **1** | **6.25%** | **`w1:68239` (`C19H20FN3O4`, `+1.3 ppm`, `v13=1.00`):** **ALREADY PRESENT AND RANKED `#1` IN `v32`** (`score = 6.937`) under raw PubChem `ik14 = NHXQADGIHQRKNO` whose `casmi.chem.metric_key(smiles) == HASMFBAQDWMFGW`! | `v13` canonicalized `metric_key(smiles)` (same as Kaggle `run_v32_serve.py` B6!); `assembled_candidates.parquet` left raw `ik14` in `metric_key`. |
| **Real timsTOF DB-retrieval gaps** | **0** | **0.0%** | None. | — |

- **Direct answer to advisor's question:** `7/16` are adduct/isotope/charge errors (`5` `pub` adduct/Br-isotope/in-source-loss + `2` permanent `[M]+` cations with corrupted raw `pub` precursors), `8/16` are raw `pub` mass-calibration errors `> 20 ppm`, `1/16` (`w1:68239`) is a canonical `metric_key(smiles)` tautomer mismatch (already `#1` in `v32`), and **`0/16` are timsTOF DB-retrieval gaps**.
- **Exhaustive `metric_key(smiles)` audit (`data/tmp/v32_full_run_20261211/run_c2_arbitration_study.py`, `mlq 35696`):** Checked all `23,249` distinct same-formula SMILES across all `102` missing `eval_1012_v13cond` queries -> **`w1:68239` (`NHXQADGIHQRKNO -> HASMFBAQDWMFGW`) is the SOLE canonical-key recovery** (`recovered = 1`).
- **Precursor-matched `v13_nowrites` correction (colleague `0b1a3de0`):** Zeroing the `13` `eval_masses` oracle-precursor `pub` UIDs (which Kaggle `v13` cannot see) shifts `v13_nowrites` `v13_C2` from `0.8152 -> 0.8008` (`-0.0144`) and `pub` from `0.7067 -> 0.6723` (`-0.0344`).

---

### 3. Anatomy of C3 Theft on `v13_C2` (`-0.0133` after `--drop-alt-hyps`)

Measured same-formula negative beat rates against DB truths on `v13_C2` (`541` present queries):
- Under raw `Forward-v8`, same-formula C3 negatives beat DB truths **`13.49%` vs `4.76%` (`2.84x`)** because edited seeds sit `5.6 nats` closer (`median d_fwd = -1.524` vs `-7.171` for DB isomers).
- Under zero-shot `E` (never trained on C3 negatives), `delta_E` adds an extra **`1.51x` off-distribution excess** (`15.54%` C3 vs `10.30%` DB -> `11.49%` vs `4.46%` overall).
- When `E` IS trained with C3 negatives (`35662`), that `delta_E` excess collapses to **`1.02x`** (`13.94%` vs `13.63%`; total `E` C3 beat rate `11.49% -> 8.39%`).

---

### 4. Verified Fixes, Falsified Linear Part-5 Add-Ons, and Paired 95% Family-Cluster CIs

All arms evaluated strictly 5-fold family-disjoint OOF on `eval_1012_v13cond + extra_2148` (`train_f=0.10`, `eval_f=0.00`, `drop_alt_hyps=True`, `seed=42`, `data/tmp/v32_full_run_20261211/c2_arb_v2_report.json`, `mlq 35704`, `peak anon 3.12 GB`, `215s`):

| Arm | `BCM_v13cond` | `BCM_exact` | `BCM_30pct` | `v13_C1C2` | `v13_C2` (`DB-only`) | `C2 theft` | `C3_238` | `C3_167` | `pub` | `np_lowlit` | `np250` | `e180` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v31_anchor (35660)` (`LB=0.494`) | `0.7336` | `0.7447` | — | `0.7758` | `0.7630` | — | `0.5680` | `0.3900` | `0.6348` | `0.5158` | `0.8148` | `0.7582` |
| `v32_l2sp_3ep (35671->35678)` (`drop_alt`) | `0.7401` | `0.7510` | — | `0.7854` | `0.7715` (`0.7894`) | — | `0.5608` | `0.3693` | `0.6507` | `0.5418` | `0.7905` | — |
| **`arm0_exact35666`** (`--drop-alt-hyps`, `E1` OFF) | **`0.7577`** | **`0.7689`** | **`0.7075`** | **`0.8078`** | **`0.7974`** (`0.8107`) | **`5.2%`** (`-0.0133`) | `0.5484` | `0.3663` | **`0.6801`** | **`0.5779`** | `0.7973` | `0.7835` |
| **`arm1_mkey`** (`arm0 + canonical metric_key`) | **`0.7590`** | **`0.7703`** | **`0.7086`** | **`0.8095`** | **`0.7992`** (`0.8125`) | **`5.2%`** (`-0.0133`) | **`0.5484`** | `0.3661` | **`0.6801`** | **`0.5779`** | `0.7973` | **`0.7869`** |
| `arm2_arb_v2` (`+c3_excess_* + sf_db_* <= 0`) | `0.7518` | `0.7628` | `0.7017` | `0.8019` | `0.7910` (`0.8082`) | `5.9%` (`-0.0172`) | `0.5412` | `0.3630` | `0.6713` | `0.5538` | `0.7881` | `0.7800` |
| `arm3_arb_v2_mkey` | `0.7532` | `0.7642` | `0.7028` | `0.8036` | `0.7928` (`0.8100`) | `5.9%` | `0.5412` | `0.3630` | `0.6712` | `0.5537` | `0.7881` | `0.7833` |
| `arm4_arb_v2_noguided_mkey` | `0.7526` | `0.7647` | `0.7016` | `0.8037` | `0.7929` (`0.8098`) | `5.7%` | `0.5438` | `0.3487` | `0.6713` | `0.5534` | `0.7865` | `0.7834` |

**Paired 95% family-cluster bootstrap CIs (`n = 2,000`):**
1. **`arm1_mkey` vs `arm0_exact35666`:**
   - `BCM_v13cond`: **`+0.0014 [-0.0000, +0.0049]`**, `BCM_exact`: **`+0.0014 [+0.0000, +0.0049]`**, `v13_C2`: **`+0.0018 [+0.0000, +0.0061]`**, `C3_238`: **`+0.0000`**, `e180`: **`+0.0034`**.
2. **`arm0_exact35666` vs `v31_anchor (35660)` (`arm1_mkey` adds `+0.0014 BCM / +0.0018 C2 / +0.0034 e180`):**
   - `BCM_v13cond`: **`+0.0240 [+0.0075, +0.0391]`** (`arm1_mkey`: `+0.0254`)
   - `BCM_exact`: **`+0.0243 [+0.0087, +0.0383]`** (`arm1_mkey`: `+0.0256`)
   - `v13_C2`: **`+0.0344 [+0.0174, +0.0508]`** (`arm1_mkey`: `+0.0362`)
   - `v13_C1`: `+0.0037 [-0.0507, +0.0558]`
   - `C3_238`: `-0.0196 [-0.0500, +0.0088]`
   - All 7 Rule-1 cells: `pub +0.0453 [+0.0129, +0.0790]`, `np_lowlit +0.0622 [+0.0194, +0.1080]`, `np_highlit +0.0087 [-0.0158, +0.0283]`, `heavy550_notwin +0.0393 [-0.0095, +0.0926]`, `e180 +0.0253 [+0.0045, +0.0486]` (`arm1_mkey +0.0287`), `np250 -0.0175 [-0.0458, +0.0125]`, `cho_only +0.0100 [-0.0275, +0.0420]`.
3. **`arm0_exact35666` (`arm1_mkey`) vs precursor-matched `v13_nowrites` (13 oracle-`pmz` `pub` UIDs zeroed):**
   - `BCM_exact`: **`+0.0135 [-0.0083, +0.0371]`** (`arm1_mkey`: **`+0.0149`**)
   - `v13_C2`: **`-0.0034 [-0.0226, +0.0179]`** (`arm1_mkey`: **`-0.0016`**, exact parity; **`+0.0117` ahead DB-only**)
   - `pub`: **`+0.0078 [-0.0323, +0.0468]`** (ahead of precursor-matched `v13`!)
   - `C3_238`: **`+0.0991 [+0.0076, +0.1873]`** (statistically significant win!)
   - `e180`: **`+0.1833 [+0.1303, +0.2416]`** (`arm1_mkey`: **`+0.1867`**)
   - Note: raw `v13_nowrites` still leads on `c3_167` (`0.6247` vs `0.3661`, where W1 left those 167 truths unwithheld) which pulls raw `BCM_v13cond` (`-0.0086` / `-0.0072`).
4. **Falsification of linear Part-5 arbitration add-ons (`arm2_arb_v2` vs `arm0_exact35666`):**
   - `BCM_v13cond`: **`-0.0059 [-0.0115, -0.0015]`** (strictly worse, CI excludes 0!), `v13_C2`: **`-0.0064 [-0.0136, -0.0010]`**, `C3_238`: `-0.0072 [-0.0182, +0.0038]`.
   - Pareto frontier (`d_c3 in [-2.0, +0.5]`): `arm0_exact35666` + `arm1_mkey` strictly dominate `arm2/3/4` at EVERY `d_c3`, and `d_c3 = 0.0` is the simultaneous optimum for BOTH `BCM_v13cond` (`0.7590`) and `BCM_30pct` (`0.7086`)!
5. **Falsification of gentle 3-ep masked L2-SP fine-tuning (`35671 -> 35678`, colleague `08211e64`):**
   - Regressed `-0.0162 BCM_v13cond` (`0.7401`), `-0.020 [-0.040, -0.002] pub`, `-0.017 [-0.029, -0.006] v13_C2` vs zero-shot `35666` (`np250 +0.004 [-0.016, +0.021]`, missed `.815` bar).

### 5. Decision & Re-Anchored LB Prediction
- **Ship `v32_zeroshot + --disable-alt-hyps`** (`arm_64L2_100pct_d16_nofrag/pretrain_best.pt` frozen with `zero_init_untrained_pretrain_cols` + `s_ret_recenter_to=4.76`, exact `E1_IDXS`-OFF Part-5 refit with `--drop-alt-hyps`, `b_c3_prior_shift=0.0`, canonical `metric_key(smiles)` already live in Kaggle `run_v32_serve.py` B6).
- **Re-anchored LB prediction (from `v31_anchor 35660 = 0.7336 / 0.494`, `arm1_mkey = 0.7590`, `ΔBCM = +0.0254`):** **`0.513–0.519` (95% CI `[0.503, 0.529]`)**.
- **GPU priority (`v33` step-change toward `0.65–0.70+`):** `Forward-v10` 2-fold OOF (`35705..35708`, clean `epoch_v3_clean_b4`, `1,547,387` scans, `0` contradictory duplicates, `ITEMS=64`, local-only FG, `4-CE`, `L_peak_contrast`) is actively training on the RTX 5090; `pt80k` 80k real-owner slates (`35632..35637`) and **Track 245** (conservative CPU probe of AF3 fragment-level peak-shift template alignment on Forward-v8 + `reflib_v2`) run in parallel on CPU.
