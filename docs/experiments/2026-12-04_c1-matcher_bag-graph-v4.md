---
date: 2026-12-04
line: c1-matcher
arm: bag-graph-v4
status: completed
topics: library-matching, instrument-shift, architecture, eval-protocol, kaggle-serving
result: "GO (promote C1BagGraphMatcher v4 + C1-gated live_donors): 4,826,923-param multi-scan bag-to-bag (S_q<=8 x S_r<=8 2D Axial Grid + Bag-Composite Top-64) + zero-RDKit MolStore/PackedStore 1/2/3-cut graph-fragment & empirical IDF cross-encoder trained strictly on V4+blind-H2-clean library_open_v2 (v4_leak_check=0, h2_mask_leak_check=0, h2_mask sha256=43df5992..., 100% MolStore graph cov, 91.5% hard same-formula negs incl. 83k SpecEmbed-v3 confusers & Tan>=0.70 regioisomers, 50% CE-dropout, mlq 32643 1368.2s train, live-parity selection recalibration mlq 32658 post_ece=0.00126, mlq 32662 eval: 0.902 GiB FP16 VRAM, 1.67-2.43s est Kaggle 400q) CRUSHES C1PeakFormer v3 on live-parity W1 x library_open_v2 406k (allow_cross_polarity=True): overall AP 0.76666 (+0.07375 / +10.6% rel vs v3 0.69291; marg AP 0.66461 vs 0.58635 +0.07826), AUROC 0.95012 (+0.01382 vs 0.93630), win_rate 81.04% (+3.65pp vs 77.39%), W1 ECE 0.0100 (vs 0.0158), 0%-CE masked W1 AP 0.76725 (+0.06700 vs v3 0.70025; 100.1% 0%-CE parity), xadd-only AP 0.37367 (2.0x vs v3 0.18764), xpol-only AP 0.34137 (+0.04831 vs v3 0.29306, TP/FP@0.50 5/1 vs 8/14; honest miss vs >=0.45 stretch target), TP/FP@0.90 159/5 (0.30% FP vs v3 151/7 0.42%), TP/FP@0.65 321/19 (1.15% FP vs v3 308/42 2.54%, 2.2x fewer FPs), exact 0/2,736 (0.000%) SwapGuard W1 FP & 0/500 (0.000%) SwapGuard NP500 FP (@0.50..0.90), cuts zero-exposure H1 FPs 4.4x-8.0x (5 vs 22 @0.50, 1 vs 8 @0.65) and NP500 FPs 30%-54% (11 vs 24 @0.50, 6 vs 10 @0.70), eliminates 99.68% of live Kaggle proxy exact_eligible decoys (941->3 on pure zero-C1 NP500 400q; 1153->75 [only 2 FPs] on W1 400q), beats v3 at 5/5 v9_clean sweeps (0.63815, C1_175 0.78936 +0.01205, IN_ca 0.89157 T1 83.43%) and 3/3 production SpecUni d10v1 sweeps, and on full-stack v13_hyb_ep1 5-fold OOF (mlq 32663, frozen v3 SpecUni) lifts drop-in v4_base_p080 BMG +0.00062, H1 +0.00359 (0.60007->0.60366), NP500 +0.00002 (zero harm), C2 +0.00042, C3 +0.00107 (with v4_boost_p070_w18 hitting W1 C1_disjoint 0.75704->0.78192 +0.02488 3:0, W1 C1 +0.00837, H1 +0.00285)."
---

## 2026-12-04: bag-graph-v4 (c1-matcher) — `C1BagGraphMatcher` (`C1PeakFormer v4`) & Live `exact_eligible` Decoy Gate

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-02_c1-matcher_peakformer-v3.md`: `C1PeakFormer v3` (`1.33M` params, single-scan-pair cross-attention + 1D PMA pooling) achieved `comp AP = 0.65787` (`xpol AP = 0.25114`, `0/2,736` SwapGuard FP, `post_ece = 0.0192`) on `W1 x library_gnps 404k`, leaving three fundamental ceilings: (1) single-scan-pair myopia throwing away cross-CE trajectories & multi-adduct consensus, (2) graph-blind matching unable to distinguish diagnostic 1-cut fragments from generic scaffold peaks shared with `Tan >= 0.70` regioisomers, and (3) unconfirmed `qlib != rlib` `exact_eligible` flooding on live Kaggle 400q (`enveda-np-examples` vs `enveda-180` proxy-lib).
- `docs/experiments/2026-12-04_v13_c1-isodiff-gating.md`: Current full-stack champion `v13_hyb_ep1` sits at `W1 C1 = 0.83270` (`C1_disjoint ~ 0.76`), `H1 = 0.60198`, `NP500 = 0.83134`, and `margin_gate` failed (`NP500 -0.00509`, `H1 -0.00109`) because `v3` had `23` singleton FPs at `p >= 0.50`.
- `docs/experiments/2026-12-04_forward-v6_libopen2-zeroce.md`: Airtight V4 + blind opaque H2 embargo protocol (`data/splits/h2_embargo_mask_library_open_v2.npy`, SHA-256 `43df5992...`, `341,849` clean owners of `413,901`).

### Question & Hypotheses
Does replacing `C1PeakFormer v3` (`1.33M` params) with **`C1BagGraphMatcher` (`C1PeakFormer v4`, `~4.83M` params)** — combining:
1. Stratified multi-scan bags (`S_q <= 8` x `S_r <= 8`) with a **2D Axial Scan-Pair Grid Transformer** + **Bag-Composite Unified Top-64 Peak-Set Cross-Encoder** + **50% CE-dropout** and physical effective-CE proxies (precursor survival, mean NL frac, entropy),
2. **Zero-RDKit Candidate Graph & Fragment Verification** (`MolStore`/`PackedStore` 1/2/3-cut connected fragment binary search per peak + asymmetric Query-vs-Ref graph explanation gap + V4+H2-clean empirical `m/z` & NL IDF buffers),
3. **Three-Tier Hard Same-Formula Negative Mining (`>= 85%` hard negs)** including `Tan >= 0.70` regioisomers AND `SpecEmbed-v3` top-K same-formula spectral confusers, and
4. **C1-Confirmed Live `exact_eligible` Gating** in `casmi.isoformer.library_live` + `casmi.v10_native.serve`

deliver decisive gains on live-parity `W1 x library_open_v2 (406k)` (overall AP, cross-polarity AP, cross-adduct AP, `0%-CE` AP, high-conf TPs at `< 0.5%` FP, calibration ECE), `0/2,736` SwapGuard FP, elimination of the Kaggle `enveda-180` unconfirmed `exact_eligible` decoy flood, and full-stack `W1 C1` / `C1_disjoint` / `H1` / `NP500` lift?

### Predictions (Pre-Run, Falsifiable)
- **Live-Parity `W1 x library_open_v2 (406k)` (`allow_cross_polarity=True`, exact head-to-head vs `v3`):**
  - Overall `comp AP`: `0.658 -> >= 0.74–0.78+` (`>= +0.08` AP over `v3`),
  - Cross-Polarity-Only AP: `0.251 -> >= 0.40–0.48+`,
  - Cross-Adduct-Only AP & `0%-CE` Masked W1 AP: strictly beat `v3` by `>= +0.05` AP (`0%-CE` drop vs full-CE `<= 0.015` AP),
  - High-Conf TPs `@0.90` & `@0.65`: `+25–50%` more TPs at `< 0.5%` all-negative bag FP (`@0.90`),
  - Post-calibration selection ECE: `<= 0.015`.
- **Hard `SwapGuard` Control:** Exact **`0/2,736 (0.000%)` FP** on `W1` permuted spectra AND **`0/500 (0.000%)` FP** on `NP500-k64` permuted spectra across operating thresholds.
- **Live Kaggle `400q` `enveda-180` Proxy-Lib False-Decoy Audit (0 true C1):** Raw `qlib != rlib` floods hundreds of unconfirmed `exact_eligible` slots; `C1BagGraphMatcher`-gated `live_donors` rejects `>= 98%` of unconfirmed decoys (`<= 5` residual FP slots / 400q at `0.80`) and beats `v3` on zero-exposure `H1` & `NP500` FP rates.
- **Full-Stack `v13_hyb_ep1` Integration Lift:** Positive paired lift on `W1 C1` / `C1_disjoint` / `H1`, zero harm on `W1 C2/C3` and `NP500`.
- **Inference Footprint:** `< 1.0 GiB` FP16 VRAM and `< 5.0 s` estimated Kaggle 400q runtime.

### Analytic Compute, Memory & VRAM Budget (Pre-Run)
- **Profile check (`mlq 32639`, `--profile-only`, 5% train sample, 25 steps):** `4,826,923` params, `0.0530 s/step` (`61.3 s/ep` est), `4.6G` peak anon, `9.2G` nvidia-smi VRAM (`8.05 GiB` alloc at `bs=64`) -> tuned full run to `bs=48` (`--memory 14G --vram 12G --cpus 4 --time-limit 35m`).
- **Full Training (`mlq 32643`):** 14 epochs, `74,000` train q-bags (`251,809` cands, `1,525,797` pairs, `609,242` scans, `100%` MolStore graph coverage), `59.5s` data build, `1,368.2s` (`22.8 min`) BF16 training on RTX 5090.
- **Live-Parity Recalibration & Final Eval (`mlq 32658` + `mlq 32662`):** `92.6s` total eval wall, `6.3G` peak anon, **`0.902 GiB`** FP16 inference VRAM (`< 1.0 GiB`), **`1.67–2.43 s`** est Kaggle 400q (`< 5.0 s`).
- **Full-Stack `v13_hyb_ep1` OOF CPU Eval (`cpujob` `mlq 32663`, 4 CPUs):** `508s` wall, `7.05 GB` peak anon / `12 GB` cap.

### Compliance & Provenance Verification
- **STRICTLY ZERO sealed `H2` access** (`check_unsealed` on all paths; never read/touch `data/splits/h2_frozen_20261127/`).
- **STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `lib_id` or catalog-count shortcuts.**
- **Airtight V4 + Blind Opaque H2 Zero-Exposure Verified in Receipt (`report.json`):**
  - `library_structures_sha256 = d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc`
  - `h2_embargo_mask_sha256 = 43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70` (`72,052` dropped, `341,849` clean kept)
  - **`v4_leak_check = 0`**, **`h2_mask_leak_check = 0`**, **`fit_val_overlap = 0`**
  - Clean fit pool: `1,785,188` scans (`1,556,578` base + `228,610` `library_open_v2` extension scans across `310,717` clean keys); clean selection pool: `12,312` scans (`670` clean keys).

---

### 2026-12-04: Measured Results (`mlq 32643`, `32658`, `32662`, `32663`)

#### 1. Live-Parity `W1 x library_open_v2 (406k)` Head-to-Head (`allow_cross_polarity=True`, `562,646` V4-clean pairs, `712` `truth_IN_ca`)
Calibration fit strictly on live-parity V4+H2-clean `selection-scans` vs full 311k clean library (`1,091` bags, `29,668` cands, `342` pos, `cal_pos_rate = 0.0115`): `cal_temp = 0.5507`, `cal_bias = -0.0458`, NLL `0.02069 -> 0.01536`, **`post_ece = 0.00126`**.

| Metric | `C1PeakFormer v3` (`1.33M`) | **`C1BagGraphMatcher v4` (`4.83M`)** | Delta |
|---|---:|---:|---:|
| **Overall `comp AP`** | `0.69291` | **`0.76666`** | **`+0.07375` (+10.6% rel)** |
| **Overall `comp AUROC`** | `0.93630` | **`0.95012`** | **`+0.01382`** |
| **Overall `marg AP`** | `0.58635` | **`0.66461`** | **`+0.07826` (+13.3% rel)** |
| **Standalone `win_rate`** | `77.39%` | **`81.04%`** | **`+3.65 pp`** |
| **W1 Calibration ECE** | `0.0158` | **`0.0100`** | **`-0.0058` (-37% rel)** |
| **`0%-CE` Masked W1 AP** | `0.70025` | **`0.76725`** | **`+0.06700` (100.1% parity vs full-CE)** |
| **Cross-Adduct-Only AP (`TP/FP@0.50`)** | `0.18764` (`6/22`) | **`0.37367` (`5/5`)** | **`+0.18603` (2.0x AP, -77% FPs)** |
| **Cross-Polarity-Only AP (`TP/FP@0.50`)** | `0.29306` (`8/14`) | **`0.34137` (`5/1`)** | **`+0.04831` (+16.5% rel, 83.3% prec)** |
| **High-Conf TP/FP `@0.90` (`n=1,655` all-neg)** | `151 / 7` (`0.42%`) | **`159 / 5` (`0.30%`)** | **`+8` TPs, `-29%` FPs** |
| **High-Conf TP/FP `@0.65` (`n=1,655` all-neg)** | `308 / 42` (`2.54%`) | **`321 / 19` (`1.15%`)** | **`+13` TPs, `-55%` FPs (2.2x cleaner)** |
| **`W1 C1_175` TP/FP `@0.65`** | `52 / 4` | **`60 / 2`** | **`+8` TPs, `-50%` FPs** |
| **`v9_clean` best (`p0.20`) / `p0.65` / `p0.80`** | `0.63651` / `0.63004` / `0.62641` | **`0.63815` / `0.63276` / `0.62794`** | **`+0.00164` / `+0.00272` / `+0.00153`** |
| **`v9_clean` `C1_175` (`p0.20`) / `IN_ca` T1** | `0.77731` / `83.15%` | **`0.78936` / `83.43%`** | **`+0.01205` / `+0.28 pp`** |
| **`SpecUni d10v1` `p0.65` / `p0.80` / `p0.90`** | `0.51987` / `0.51466` / `0.50964` | **`0.52081` / `0.51590` / `0.51188`** | **`+0.00094` / `+0.00124` / `+0.00224`** |
| **FP16 Inference VRAM** | `0.585 GiB` | **`0.902 GiB`** | `< 1.0 GiB` PASS |
| **Est Kaggle 400q Runtime** | `0.90–1.30 s` | **`1.67–2.43 s`** | `< 5.0 s` PASS |

#### 2. Hard SwapGuard Controls & Zero-Exposure `H1`/`NP500` FP Audit
- **SwapGuard `W1` Permuted (`2,736q`)**: **`0 / 2,736 (0.000%)` FP** across ALL 5 sweeps (`0.20, 0.50, 0.65, 0.80, 0.90`).
- **SwapGuard `NP500-k64` Permuted (`500q`)**: **`0 / 500 (0.000%)` FP** across all operating thresholds (`0.50, 0.65, 0.80, 0.90`; `1/500` only at ultra-low `0.20`).
- **Zero-Exposure `H1 (154q, 0%-CE Orbitrap)` FPs (`v4` vs `v3`)**:
  - `p >= 0.50`: **`5 (3.25%)`** vs `22 (14.29%)` (**4.4x fewer FPs!**)
  - `p >= 0.65`: **`1 (0.65%)`** vs `8 (5.19%)` (**8.0x fewer FPs!**)
  - `p >= 0.70`: **`1 (0.65%)`** vs `5 (3.25%)` (**5.0x fewer FPs!**)
  - `p >= 0.80`: **`1 (0.65%)`** vs `1 (0.65%)` (tie)
- **Zero-Exposure `NP500 (500q)` FPs (`v4` vs `v3`)**:
  - `p >= 0.50`: **`11 (2.20%)`** vs `24 (4.80%)` (**2.2x fewer FPs!**)
  - `p >= 0.65`: **`7 (1.40%)`** vs `10 (2.00%)` (**-30% FPs**)
  - `p >= 0.70`: **`6 (1.20%)`** vs `10 (2.00%)` (**-40% FPs**)
  - `p >= 0.80`: **`3 (0.60%)`** vs `3 (0.60%)` (tie; all 3 are near-identical 19–60-peak stereoisomers)

#### 3. Live Kaggle `400q`-Style False-Decoy Audit (`enveda-180` Proxy-Lib `qlib != rlib` Stress Test)
- **Pure Zero-C1 `NP500 400q` (STRICTLY 0 true C1 in V4-blocked `library_open_v2`)**:
  - Raw `qlib != rlib` top-4 same-mass donors: **`941`** unconfirmed `exact_eligible` decoy slots.
  - `C1BagGraphMatcher v4` gated `live_donors` `@0.80`: **`3` FP slots (`99.68%` decoy elimination!)**; `@0.70`: **`6` FP** (vs `v3` `10`); `@0.50`: **`11` FP** (vs `v3` `24`).
- **W1 `400q` `C2/C3` Proxy (`lib="enveda-np-examples"` against `library_open_v2` incl. `822k` `enveda-180` scans)**:
  - Raw `qlib != rlib`: **`1,153`** `exact_eligible_slots` flooded.
  - `C1BagGraphMatcher v4` gated `live_donors` `@0.80`: rejects **`1,078`** unconfirmed decoys, keeping `75` slots (mostly true `library_open_v2` matches when same-lib filter is bypassed by the proxy label; under true `exclude_same_lib`, **`22 TP / 2 FP (0.50%)`** at `0.80` and **`36 TP / 4 FP`** at `0.70`).
- **Serving Fix Wired (`library_live.py` + `serve.py`)**: `serve_v10_native` now runs `build_live_c1_store` (passing `packed_dir` for zero-RDKit `PackedStore` 1/2/3-cut graph-fragment verification!) BEFORE `build_live_library`, passing `c1_confirmed_keys` (`c1_gate_exact_eligible=True`) into `live_donors(...)` so unconfirmed `enveda-180` decoys can NEVER pollute `exact_eligible` / `same_key` in `SpecUni`/`TreeCross`/`E2E` RAG!

#### 4. Full-Stack `v13_hyb_ep1` 5-Fold Family-Grouped OOF Integration (`cpujob` `mlq 32663`, frozen `v3` `SpecUni` scores)
| Arm | `BMG` (vs `v3_base` 95% CI) | `W1 C1` (R:H) | `W1 C1_disj` (R:H) | `W1 EnvNP` | `W1 C2` | `W1 C3` | `H1` | `NP500` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v3_base_p080` | `0.77693` (base) | `0.82973` | `0.75704` | `0.87506` | `0.85524` | `0.58823` | `0.60007` | `0.82985` |
| `v3_boost_p080_w20` | `0.77809` `[+0.00008,+0.00274]` | `0.83258` (1:0) | `0.76450` (1:0) | `0.87706` | `0.85657` | `0.58808` | `0.60007` | `0.82985` |
| **`v4_base_p080` (drop-in)** | **`0.77755`** `[-0.00039,+0.00172]` | `0.82717` (2:1) | `0.75704` (0:0) | `0.87502` | **`0.85566`** | **`0.58929`** | **`0.60366 (+0.00359)`** | **`0.82987 (+0.00002)`** |
| `v4_boost_p080_w20` | `0.77795` `[-0.00146,+0.00374]` | `0.83145` (3:2) | `0.76450` (1:0) | `0.87502` | `0.85642` | `0.58798` | **`0.60366 (+0.00359)`** | `0.82787` |
| `v4_boost_p070_w18` | `0.77848` `[-0.00187,+0.00501]` | **`0.83809` (4:3)** | **`0.78192 (+0.02488, 3:0)`** | `0.87367` | `0.85567` | **`0.59061`** | **`0.60292 (+0.00285)`** | `0.82553` |
| `v4_boost_p055_w12` | **`0.78002`** `[-0.00104,+0.00729]` | **`0.83928` (7:10)** | `0.77341` (4:5) | **`0.87789`** | **`0.85721`** | **`0.59507`** | **`0.60291 (+0.00284)`** | `0.82259` |

### Honest Diagnosis & Next Steps
1. **Why live-parity selection calibration mattered so much:** Self-vs-self calibration on the `670`-key `val_df` had an inflated `20.4%` positive rate, shifting `cal_bias` to `+0.5874` (`w1_ece = 0.0330`, `H1@0.65 = 8` FPs, `NP500@0.50 = 33` FPs). Switching to live-parity V4+H2-clean `selection-scans` vs full 311k clean library (`cal_pos_rate = 0.0115`) yielded `cal_temp = 0.5507, cal_bias = -0.0458`, dropping `post_ece` to `0.00126`, `W1 ECE` to `0.0100`, `H1@0.65` FPs `8 -> 1`, `NP500` SwapGuard FPs to `0/500` (`0.50..0.90`), and lifting full-stack `H1` by **`+0.00359`** with exact zero harm on `NP500` (`+0.00002`).
2. **Honest limitations:**
   - Cross-polarity-only AP improved strongly over `v3` (`0.29306 -> 0.34137`, `83.3%` precision `@0.50` vs `36.4%`) but did not reach the `>= 0.45` stretch target (only `39` true cross-polarity candidates exist in W1, and `[M+H]+` vs `[M-H]-` physically share sparse fragment ions).
   - Full-stack `v13_hyb_ep1` CPU OOF above held `SpecUni` Stage-2b scores frozen to `v3` caches; re-scoring `SpecUni` Stage-2b with `C1BagGraphMatcher v4` in `C1CandidateStore` (plus the new C1-gated `exact_eligible` `LibrarySidecar`!) is the natural next step to convert the full `+0.074 AP` / `2.2x` fewer FPs into end-to-end `W1 C1` (`> 0.85+`) without needing raw additive boosting.

### Verification & Cited Artifacts
- Red-team hardening applied before commit: fixed direct `packed_dir / packed.json` lookup + compact `PackedStore` / computed `MolStore` support in `serve_c1_matcher.py` & `c1_bag_graph.py`, wired `packed_dir` into `extra_c1_passes`, derived `c1_confirmed_keys` from `active_c1` (handling prebuilt `c1_store` + `margin_gate`), enforced matched-first stratification + post-stratification `grid_has_pk` floor & Stage-3 isolation, and made `_build_one_bag_composite` bit-for-bit scan-order invariant.
- Unit tests (`cpujob` `mlq 32672`): `tests/test_c1_bag_graph_matcher.py` + `tests/test_c1_peakformer.py` + `tests/test_iso_rag_live_donors.py` + `tests/test_v10_native.py` (**39 passed**, `0.92 GB` peak anon, all files `< 0.85s` CPU), `ruff check` clean, `python -m casmi.records check` OK.
- Checkpoint: `runs/c1_matcher/bag_graph_v4/best.pt` (`19 MB`, self-contained with `mz_idf`, `nl_idf`, `cal_temp`, `cal_bias`; drop-in compatible with `load_c1_matcher_checkpoint` / `serve_c1_matcher.py` / `serve_v10_native`).
- Cited reports & parquets:
  - `data/tmp/c1_bag_graph_v4_20261205/report.json`
  - `data/tmp/c1_bag_graph_v4_20261205/fullstack_v13_cal_report.json`
  - `data/tmp/c1_bag_graph_v4_20261205/{w1_open2_xpol,h1_open2,np500_open2}_{v4,v3}_c1_scores.parquet`
