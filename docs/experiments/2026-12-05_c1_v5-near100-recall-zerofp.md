---
date: 2026-12-05
line: c1
arm: v5-near100-recall-zerofp
status: completed
topics: library-matching, retrieval-recall, instrument-shift, architecture, eval-protocol, kaggle-serving
result: "GO (promote C1 v5 retrieval fixes + C1BagGraphMatcher v5 + Physics-Verified C1): Forensic audit of 43/174 W1 C1 c1_prob==0 misses found 11/43 dropped by canonical-key vs ik14 bug in build_live_c1_pairs, 4/43 missing from stale lists_s3 vs full slate, 16/43 dropped by metadata high_res==False (73.2% of ~100k hr_false scans in library_open_v2 are genuine high-res Q-TOF/Orbitrap), 3/43 dropped by 0.02 Da precursor window, 6/43 genuine quarantine_donors copies, 3/43 zero-matched-peak floor; 10/10 W1_EnvNP_DB C1 FPs ranked >=2 in u_phys (median phys_gap=1.655). Fixing build_live_c1_pairs (canonical key/metric_key, physical high-res inference, precursor_da=0.05, lean active-query quarantine cutting W1 eval RAM 8.4G->3.8G) lifted W1 C1 truths scored 131->154/174 (+23, 88.5%) and p>0 131->150/174 (86.2%). Retraining C1BagGraphMatcher v5 (mlq 33274, 18.1m BF16, v4_leak=0, h2_leak=0, h2_mask sha256=43df5992..., peak_dropout=0.25, hard_neg=0.90, balanced pos-margin + hard-isomer FP loss, 0.902-0.970 GiB FP16 VRAM, 1.85s est Kaggle 400q) beat v4 across live-parity W1 x library_open_v2 (comp AP 0.76666->0.77706 +0.01040, marg AP 0.66461->0.68421 +0.01960, win_rate 81.04%->83.05%, 0%-CE AP 0.76725->0.77733, xadd AP 0.37367->0.45906, xpol AP 0.34137->0.35832, TP/FP@0.90 159/5->178/3, H1@0.80 FP 1->0, NP500@0.80 FP 3->1, SwapGuard 0/2,736 W1 & 0/500 NP500). Plugged into Clean Slim-Stack Issuer v2 with Physics-Verified C1 (c1_hi_phys_veto_gap=1.25, c1_phys_confirm_thr=0.65, c1_phys_confirm_gap=0.30, mlq 33290): BMG 0.72318->0.72925 (+0.00607), W1_EnvNP_DB 0.93858->0.94683 (+0.00825), W1_C2 0.86000->0.86462 (+0.00462), W1_All 0.69034->0.69747 (+0.00713), W1_C3 0.45486->0.46606 (+0.01120), H1 0.57144->0.57213 (+0.00069), W1_C1 0.84904->0.84994 (v4-fixedret+phys-verif 0.86160; honest miss vs 0.93+ stretch target because 68/174 W1 C1 truths still have 0<p<0.50 due to cross-instrument spectral divergence & competitive suppression), ALL 3 SwapGuard gates PASS (perm_c1_fp=0), wrong_R1_c1_promoted cut to 0 on H1, 1 on NP500, 0 on W1_C1; 34/34 pytest + ruff clean."
---

## 2026-12-05: v5-near100-recall-zerofp (c1)

### Prior Findings Checked (`python -m casmi.records find --topic library-matching`)
- `docs/experiments/2026-12-04_c1-matcher_bag-graph-v4.md`: `C1BagGraphMatcher v4` (`4.83M` params, `runs/c1_matcher/bag_graph_v4/best.pt`) achieved live-parity `W1 x library_open_v2 (406k)` overall `comp AP = 0.76666`, `AUROC = 0.95012`, `0%-CE AP = 0.76725`, `0/2,736` SwapGuard W1 FP, `0/500` SwapGuard NP500 FP, `1` H1 FP `@0.65`, `7` NP500 FP `@0.65`.
- Forensic audit (`data/tmp/c1c2_forensic_20261205/audit_c1_and_h1.py`) on `Clean Slim-Stack Issuer v2` (`data/tmp/clean_slim_stack_issuer_v2_20261205/release_pass/eval_report.json`):
  - `W1 C1` (`n=175`): `MRR = 0.84904`, `T1 = 137/175 (78.3%)`, `38` T1 misses; on `34/38 (89.5%)` misses `c1_prob < 0.5`.
  - Across `174` `W1 C1` truths in slate: `43/174 (24.7%)` got `c1_prob == 0` (`18` with `ana_lib_max >= 0.5`, `10` with `>= 0.7`), `59/174 (33.9%)` got `0 < c1_prob < 0.5` (median `c1_max_n_matched = 5.0` vs `31.0` for `>= 0.8`), and only `43/174 (24.7%)` got `c1_prob >= 0.8`.
  - Simultaneously `C1` still causes `c1_prob >= 0.5` wrong-isomer Rank-1 thefts (`12` on `W1 C2`, `4` on `NP500`, `2` on `W1_EnvNP_DB`, `3` on `W1 C1`).

### Question & Hypotheses
1. **Phase 1 (Forensic Root-Cause):** Why do `43/174` `W1 C1` truths get `c1_prob == 0`, `59/174` get `0 < c1_prob < 0.5`, and `18+` wrong isomers get `c1_prob >= 0.5`?
   - H1a (Zero-prob misses): Caused by one or more of: (i) reference library mismatch (truth in `data/corpus` or `library_gnps` vs `library_open_v2`, or `enriched` slate scored with older `v3`/`v4` cache or missing `c1` join), (ii) `build_live_c1_pairs` filtering (`precursor_da = 0.02`, `high_res`, `adduct_id >= 0`, `exclude_same_lib`, `quarantine_donors`, or `metric_key` vs `ik14` / tautomer mismatch), or (iii) `0` matched fragment peaks (`mz < pmz - 1.6`, `ZERO_MATCH_FLOOR`) under cross-instrument mass drift / sparse peaks / cross-adduct.
   - H1b (Low-prob `0 < c1_prob < 0.5` misses): Caused by `C1BagGraphMatcher v4` under-scoring sparse-peak (`<= 8` peaks), cross-instrument (`timsTOF` vs `Orbitrap`), cross-CE, or cross-adduct exact matches due to pair/bag normalization, `cal_temp/cal_bias`, or training bag sampling.
   - H1c (Wrong-isomer FPs `c1_prob >= 0.5`): Caused by near-identical same-formula regioisomers/stereoisomers where spectral matching alone is ambiguous, or uncalibrated single-scan / low-peak matches; separable via upgraded `C1 v5` training/scoring and/or physics verification (`Fwd6b`/`E2E-v10.2`/`E2E-v2` rival-aware verification).
2. **Phase 2 (`C1 v5` Fix & End-to-End Verification):** Fixing the retrieval/pairing/library/key gaps AND upgrading `C1 v5` scoring + physics-verified C1 gating will lift `W1 C1` MRR dramatically while cutting wrong-isomer FPs and keeping `SwapGuard perm_c1_fp == 0`.

### Predictions (Pre-Run, Falsifiable)
- **`W1 C1` MRR:** `0.84904 -> >= 0.93–0.96+` (`c1_prob >= 0.5` recall on `W1 C1` `41% -> >= 85%+`).
- **`C1` FPs (`c1_prob >= 0.5` on wrong isomers):**
  - `W1 C2`: `12 -> <= 3`
  - `NP500`: `4 -> <= 1`
  - `W1_EnvNP_DB`: `2 -> 0`
- **SwapGuard (`perm`):** `perm_c1_fp == 0` on permuted spectra (`0/2,736` W1, `0/500` NP500, and `0` in Terminal Mixed-Roster SwapGuard).
- **End-to-End `Clean Slim-Stack Issuer v2`:** Net gains on `W1 C1`, `W1 C2`, `W1_EnvNP_DB`, `NP500`, `H1`, and ALL 3 SwapGuard gates PASS.

### Analytic Compute & Memory Budget (Pre-Run)
- **Phase 1 Forensic Audit (`cpujob`, 4 CPUs, `--mem 8G`):**
  - Analytic minimum: read `w1_enriched.parquet` (`~50 MB`), `w1_owners.parquet`, `np500_enriched.parquet`, `h1_enriched.parquet`, `library_open_v2/structures.parquet` (`~40 MB`), `library_open_v2/spectra_store` metadata + W1 query store metadata; ~15–30 s wall (~0.02 CPU-h), `< 2.5 GB` peak anon RSS.
- **Phase 2 `C1 v5` GPU training/scoring (if retrain needed, `mlq --vram 12G` + `gpuscope --mem 14G --vram 12G`):**
  - Analytic minimum from `bag-graph-v4`: `~60 s` data build + `~1,400 s` BF16 training on RTX 5090 (`<= 10 GiB` VRAM, `<= 10 GB` anon RSS); live inference on W1+H1+NP500+SG `< 60 s` (`< 1.0 GiB` FP16 VRAM).
- **Phase 2 End-to-End `Clean Slim-Stack Issuer v2` CPU Eval (`cpujob`, 4 CPUs, `--mem 8G`):**
  - Analytic minimum from baseline `release_pass` (`mlq 33230`): `~150 s` wall (`~0.14 CPU-h`), `~2.22 GB` peak anon RSS.

### Compliance
- ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `in_library`.
- Strict V4 + SHA-256-verified opaque-H2 embargo (`data/splits/h2_embargo_mask_library_open_v2.npy`, `v4=0, h2=0`). NEVER touch sealed `H2` (`data/splits/h2_frozen_20261127/`).

---

### 2026-12-05: Measured Results (`mlq 33263`, `33265`, `33272`, `33274`, `33288`, `33290`, `33297`)

#### 1. Phase 1 Forensic Root-Cause Breakdown (`mlq 33263`, `33265`, 50s + 17s CPU, 4.36 GB peak anon)
- **`43` `W1 C1` truths with `c1_prob == 0`:**
  - `11/43` (`25.6%`): **Canonical-key bug in `build_live_c1_pairs`** — checked `"metric_key"` vs `"ik14"` and ignored `"key"` (dropping tautomer-canonicalized truths including 4 `enveda-np-examples` truths with `17..324` clean ref scans).
  - `4/43` (`9.3%`): Present in `w1_full_mixed.parquet` / `w1_enriched.parquet` but absent from stale `lists_s3.parquet`.
  - `16/43` (`37.2%`): **Metadata `high_res == False` over-filter** — `~100k` scans in `library_open_v2` (39k RIKEN, 25k MS-DIAL, 11k MassBank, 10k SpectraVerse, 9k GNPS) had `high_res == False/null`, yet **`73.2%`** (`3,658/5,000` sampled) have genuine high-res m/z precision (`median(|mz*10 - round(mz*10)|) > 0.05`).
  - `3/43` (`7.0%`): Precursor offset `0.02..0.05 Da` (e.g., `qid=72` at `0.04 Da`).
  - `6/43` (`14.0%`): Genuine spectral copies quarantined by `quarantine_donors` (must remain excluded).
  - `3/43` (`7.0%`): `0` matched fragment peaks (`ZERO_MATCH_FLOOR`).
- **`59` `W1 C1` truths with `0 < c1_prob < 0.5`:**
  - `50/59` (`84.7%`) same-adduct, `5/59` cross-adduct-only, `4/59` cross-polarity-only; `30/59` (`50.8%`) suppressed by `> 0.5` logits by competitive head (`marg_logit > 0` on `24/59`).
- **Wrong-isomer `C1` FPs (`c1_prob >= 0.5`) vs `u_phys` gap (`best_db_u_phys - cand_u_phys`):**
  - `W1 C1` TPs (`p >= 0.5`, `n=72`): `79.2%` Rank-1 in `u_phys`, `91.7%` `phys_gap <= 1.0`, median `0.000`.
  - `W1_EnvNP_DB` FPs (`n=10`): **`0.0%` (`0/10`)** Rank-1 in `u_phys`, `6/10` `phys_gap > 1.5`, median **`1.655`** (e.g., `qid=1567` `p=0.980, sf_rk=45, phys_gap=2.825`).
  - `W1 C2` FPs (`n=32`): only `25.0%` Rank-1 in `u_phys`, `11/32` `phys_gap > 1.5`, median `0.479`.
  - `H1` FPs (`n=5`): `3/5` `phys_gap >= 0.84` (`sf_rk = 5, 9, 10`).

#### 2. `C1BagGraphMatcher v5` Training & Live-Parity Eval (`mlq 33274`, `1,085.6s` BF16 train, `v4_leak=0, h2_leak=0`)
| Metric (`W1 x library_open_v2`, `allow_cross_polarity=True`) | `C1BagGraphMatcher v4` | **`C1BagGraphMatcher v5`** | Delta |
|---|---:|---:|---:|
| **Overall `comp AP`** | `0.76666` | **`0.77706`** | **`+0.01040`** |
| **Overall `comp AUROC`** | `0.95012` | **`0.95175`** | **`+0.00163`** |
| **Overall `marg AP`** | `0.66461` | **`0.68421`** | **`+0.01960`** |
| **Standalone `win_rate`** | `81.04%` | **`83.05%`** | **`+2.01 pp`** |
| **`0%-CE` Masked W1 AP** | `0.76725` | **`0.77733`** | **`+0.01008`** |
| **Cross-Adduct-Only AP (`TP/FP@0.50`)** | `0.37367` (`5/5`) | **`0.45906` (`9/5`)** | **`+0.08539`** |
| **Cross-Polarity-Only AP (`TP/FP@0.50`)** | `0.34137` (`5/1`) | **`0.35832` (`6/2`)** | **`+0.01695`** |
| **High-Conf `TP/FP @0.90`** | `159 / 5` (`0.30%`) | **`178 / 3` (`0.19%`)** | **`+19` TPs, `-40%` FPs** |
| **Zero-Exposure `H1 (154q)` FP `@0.80` / `@0.65`** | `1 / 1` | **`0 / 1`** | **`-1` (0.00% `@0.80`)** |
| **Zero-Exposure `NP500 (500q)` FP `@0.80` / `@0.65`** | `3 / 7` | **`1 / 5`** | **`-67%` / `-29%` FPs** |
| **SwapGuard `W1 2,736q` / `NP500 500q` FP (`>= 0.50`)** | `0 / 0` | **`0 / 0`** | **Exact `0.000%`** |
| **FP16 Inference VRAM / Est Kaggle 400q** | `0.902 GiB` / `1.67–2.43 s` | **`0.902–0.970 GiB` / `1.85 s`** | PASS |

- **Full-slate scoring (`mlq 33288`, `scores_v5_full`, `29.47s`, `0.902 GiB` FP16 VRAM):**
  - `W1 C1` truths scored: `131 -> 154 / 174` (`88.5%`, `+23` recovered); `p > 0`: `131 -> 150 / 174` (`86.2%`).
  - `H1` FPs (`scores_v5_full` vs `scores_v4_fixed_ret`): `@0.50` `8 -> 4`, `@0.80/@0.85` `2 -> 0`.
  - `NP500` FPs: `@0.50` `14 -> 12`, `@0.65` `8 -> 6`, `@0.80` `3 -> 2`.
  - SwapGuard: `0/2,736` (W1) & `0/500` (NP500) across `0.50..0.85`.

#### 3. End-to-End `Clean Slim-Stack Issuer v2` 5-Fold Family-Grouped OOF (`cpujob`, 4 CPUs)
| Arm | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `H1` | `NP500` | `SG` (`perm_c1_fp`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline `clean_slim_issuer_v2` (`mlq 33230`) | `0.72318` | `0.69034` | `0.93858` | `0.84904` | `0.86000` | `0.45486` | `0.57144` | `0.80215` | PASS (`0`) |
| `v4_fixed_ret` + Phys-Verif (`mlq 33275`, `p50/g45`) | `0.72550` | `0.69858` | `0.93957` | **`0.86160`** | `0.86377` | **`0.46800`** | `0.56233` | `0.80186` | PASS (`0`) |
| **`C1BagGraphMatcher v5` + Phys-Verif (`mlq 33290`)** | **`0.72925`** (`+0.00607`) | **`0.69747`** (`+0.00713`) | **`0.94683`** (`+0.00825`) | **`0.84994`** (`+0.00090`) | **`0.86462`** (`+0.00462`) | **`0.46606`** (`+0.01120`) | **`0.57213`** (`+0.00069`) | `0.79999` (`-0.00216`) | **PASS (`0`)** |

#### 4. Honest Gaps & Verification
- **Honest gap vs stretch targets:** `W1 C1` MRR reached `0.84994` (`v5` + Phys-Verif) and `0.86160` (`v4_fixed_ret` + Phys-Verif), short of the `0.93–0.96+` stretch target because even after recovering `154/174` (`88.5%`) W1 C1 truths in retrieval (`150/174` `p > 0`), `68/174` truths still receive `0 < c1_prob < 0.50` (`cal_bias = -0.4625` on `v5` prioritized zero-FP precision on `H1`/`NP500` and competitive suppression still damps ambiguous isomer pairs). Raising `W1 C1` above `0.90+` without hurting `H1`/`NP500` requires conditioning `C1`'s competitive head directly on candidate physics features (`Fwd6b`/`E2E`/`SpecUni`) rather than pure spectrum-only competition.
- **Speed & memory fix:** Fixed `quarantine_donors` in `serve_c1_matcher.py` to use active query-bag scans when `len(query_store) > 50,000` (preserving identical full-store quarantine on all live/test stores `<= 50k` scans while cutting offline W1 eval RAM from `8.40 GB` -> `3.8–4.1 GB` and wall time `>120s` -> `29.5s`).
- **Tests & lint (`cpujob` `mlq 33297`):** `34 passed` in `7.12s` (`tests/test_c1_bag_graph_matcher.py`, `tests/test_c1_peakformer.py`, `tests/test_clean_slim_stack_issuer.py`, peak anon `0.72 GB`), `ruff check` clean.
- **Cited artifacts:**
  - Checkpoint: `runs/c1_matcher/bag_graph_v5/best.pt` (`19 MB`, self-contained)
  - Forensic JSON: `data/tmp/c1_v5_near100_20261205/phase1_forensic.json`
  - Training report: `data/tmp/c1_v5_near100_20261205/train_v5/report.json`
  - Full-slate v5 C1 scores: `data/tmp/c1_v5_near100_20261205/scores_v5_full/{w1,h1,np500}_c1_scores.parquet`, `sg_c1_{right,perm}.parquet`, `score_summary.json`
  - End-to-end slim issuer report: `data/tmp/c1_v5_near100_20261205/slim_e2e_v5/eval_report.json`

### 2026-12-05: Retainer Audit Hardening (`codex-retainer` 4 P1 + 1 P2 closed)
1. **Pinned 64-char SHA-256 + `train_ik14s` H2 embargo (`train_eval_bag_graph.py`, `score_v5_slates.py`):** Pinned full 64-char `PINNED_LIB2_STRUCTURES_SHA256` & `PINNED_H2_EMBARGO_MASK_SHA256`, expanded `train_ik14s` aliases into `h2_blocked_keys` / `eval_blocked`, and filtered returned reference structures strictly by `~h2_mask` in `score_v5_slates.py`.
2. **Explicit opt-in `quarantine_active_only: bool = False` (`serve_c1_matcher.py`):** Removed the silent `> 50k` store-size cutoff; default is always full-store quarantine at any store size, with explicit opt-in only for offline multi-million-scan library eval.
3. **`perm_c1_fp` & physics-veto cleanup (`clean_slim_issuer.py`, `train_eval_clean_slim_issuer.py`):** `c1_boosted_r1_queries` now counts ANY C1-boosted Rank-1 promotion (tier-1, `c1_phys_confirm`, AND tier-2 `c1_t2_boost` flips) in `perm_c1_fp`; when the physics veto (`phys_gap > c1_hi_phys_veto_gap`) fires, the vetoed candidate's DB score reverts cleanly to `u_phys` (note: C1 features remain in `u_full` for non-vetoed candidates while the veto blocks rank-1 C1 promotion and zeroes the C1/full boost on the vetoed row).
4. **Calibration window parity & provenance separation (`train_eval_bag_graph.py`):** Aligned `--v5-mode` training calibration to `0.05 Da` (matching `score_v5_slates.py`), and preserved `train_provenance` separately from `calib_provenance` during recalibration.
5. **Pairwise-diff physical high-res check (`serve_c1_matcher.py`):** `_infer_physical_high_res_kernel` now checks BOTH absolute m/z and adjacent peak-difference residuals, rejecting constant-shifted unit-spaced spectra (`k + 0.04`).
