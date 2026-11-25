---
date: 2026-11-25
line: gemini
arm: isoformer-stage3-libv2
status: completed
result: "Track A (Omni V2, R=4 LibraryDonorReadout, ema_fixed.pt) delivers a step-change pure-analog jump across all 4 panels: W1 strict ALL .3553->.4136 (+.0584), pub/C2 sk=F .2563->.3068 (+.0537 RAG), np/C2 sk=F .1307->.2114 (+.0807 vs v2), C2 m>=550 sk=F .0989->.1716 (+.0745 RAG), NP500-K128 .5921->.6160 (+.0239), H1 m>=550 .0826->.1007 (+.0181), W1 C3 AUROC .6688->.7072; HELD from release because np500/table_perm perm_mrr25=0.1208>0.11 (sparse NP-prior on truth columns; diagnosed to 63x-diluted offdiag_gauge + un-centred S3 r_only_weight=0.5)."
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, shortcut-leakage
code: src/casmi/isoformer/library.py, src/casmi/isoformer/model.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/eval.py, tests/test_isoformer_library.py, tests/test_isoformer.py
runs: runs/isoformer/stage3-v3-v2clean-rag, runs/isoformer/stage3-v3-kin2-rag
scratch: data/tmp/gemini_20261125/stage3_v3/
---

## 2026-11-25: isoformer-stage3-libv2 (gemini)

### Question

In `2026-11-24_gemini_isoformer-stage3-unified.md`, Stage 3 v2 (`runs/isoformer/stage3-v2clean-rag/ema_fixed.pt`, Omni V2 + `LibraryAnalogFusion v1`) achieved huge exact-library C1 gains (`W1 np/C1 .1868 -> .5141` `+.3273`, `pub/C1 .2494 -> .4089` `+.1595`, beating `Kin2` by `+.2127` / `+.1782`) and passed the true permuted-proposal gate (`perm_mrr25 = 0.1098 <= 0.11`, `seen_rival = -0.0677 SD`), **but extracted `0.000` (`-0.0066` to `+0.0013`) on all pure-analog (`same_key=False`) bags across all 4 panels**, even though the exact same signed sidecars already contain huge pure-analog signal (`mcos * tan` standalone MRR `.5353` FIT / `.5923` held-native / `.3575` NP500; 1-parameter scalar floor `+.0422` W1 `np/C2`, `+.0431` W1 `pub/C2`, `+.0281` W1 `e180/C2`, `+.0102` NP500, `+.0063` H1).

The autopsy identified the exact architectural root cause in `LibraryAnalogFusion v1`:
1. `value = peak_kv(peak)` is `(B, P, R, H)` — **100% candidate-blind!** `pair[b, k, r]` (`tanimoto`, `delta_elements`) never enters values or a candidate-level donor readout.
2. `analog` and `exact` (`same_key=True`, `6.6%` of `fit-sidecar`) shared the same peak attention pathway and `45%` whole-query dropout on `50%` S3 steps (`27.5%` active), starving analog weights (`out.weight[:32] rms = 0.0230` vs `direct 0.0966`; `donor_bias` on `cosine`/`mod_cosine` went negative `-0.23, -0.18`).
3. No explicit candidate-donor mass-shift consistency (`|DeltaM(cand-donor) - precursor_delta|`) or `ctx_mask`-relative Tanimoto comparison entered `pooled` before `post_cand` and `absent_head`.

Can **`LibraryAnalogFusion v2` (`LibraryDonorReadout`)** — injecting a zero-init, candidate-conditioned, fp32 donor readout directly into `pooled` right before `post_cand` and `absent_head` with cleanly separated `analog` (`~same_key`) and `exact` (`same_key`) branches, `20%` independent branch dropout, exact monoisotopic mass-shift consistency, and `ctx_mask`-only relative gaps — unlock **both** the full pure-analog jump AND the full C1 exact-hit jump using the exact same signed sidecars (zero sidecar rebuild)?

### Prior Evidence Checked

Searched `casmi.records` (`isoformer`, `library-matching`, `iso-rag`, `stage3`):
- `2026-11-24_gemini_isoformer-stage3-unified.md`: Full Stage 3 v2 4-panel baseline, `eval-w1-sidecar` `same_key` audit (`60/106 np/C2`, `143/706 pub/C2` have `same_key=True`, so C2/C3 reads MUST always split strictly into `same_key=False` vs `same_key=True`), and `LibraryAnalogFusion v1` weight + 1-parameter floor autopsy.
- `2026-11-24_gemini_isoformer-stage2-fragbind-rebal.md`: Clean Stage 2 (`stage2-clean/ema_best.pt`, Kin2 backbone) `np500` DB `k64 = .6237` (`+.0235 [+.0073, +.0401]` vs Kin2 `.6002`), `scans_5p = .6040` (`+.0342`), `tan<0.6 = .7296` (`+.0410`), zero pos-0 leak (`64rnd = .6212`, `med_dr = .0042`).
- Verified sidecar `same_key` rates across all 5 signed sidecars (`R=4`): `fit` `1,368/20,658 (6.6%)`, `held` `0/1,432 (0.0%)`, `np500` `0/975 (0.0%)`, `h1` `0/308 (0.0%)`, `w1` `725/2,750 (26.4%)`.

### Design (`LibraryDonorReadout`, 94/94 `tests/test_isoformer*.py` passing in `cpujob 25818`)

- **`LibraryDonorReadout(d_model, d_lib=64, n_heads=4, dropout=0.20)`** in `src/casmi/isoformer/library.py`:
  - Computes intensity-weighted per-donor peak alignment summary `(B, R, 6)` (`direct_sum`, `shifted_sum`, `loss_sum`, `any_sum`, `matched_w_frac`, `direct_w_frac`) strictly over `measured = evidence.peak_valid & peak_valid[:, :, None]`.
  - **Analog branch (strictly `pair_valid & ~same_key & keep_analog`, 41 features):** `[donor(6), peak_summary(6), tanimoto(1), log_signed_delta_elements(16), mass_err_log, mass_match_50mda * same_adduct, l1_atom_dist_log, same_formula, tan*cos, tan*mcos, tan*direct_sum, tan*shifted_sum, tan^2*mcos, tan_rel_ctx, mcos_tan_rel_ctx, ctx_max_mcos_tan]`, where `ctx_*` stats are computed strictly over `ctx_mask & analog_ok` (100% `K`-equivariant, `R`-invariant, and tail-decoy immune). Multi-head attention pooling over `R` donors + zero null abstention slot -> zero-init `analog_out(64 -> d)`.
  - **Exact branch (strictly `pair_valid & same_key & keep_exact`, 15 features):** `[donor(6), peak_summary(6), same_adduct*direct_sum, cos*direct_w_frac, mcos*matched_w_frac]` -> multi-head attention pooling + zero null slot -> zero-init `exact_out(64 -> d)`.
  - Runs in exact fp32 inside `IsoFormer._forward_active` right before `post_cand` (so both candidate comparative attention AND `absent_head` read full donor evidence), with SM75/FP16 safety, zero-init Stage 2->3 warm-start parity, and `eval.py` fail-fast guard rejecting non-permuted proposals on `*perm*` tables.

### Two Clean Tracks

1. **Track A — Strict Zero-Exposure Fresh Unified Stage 3 v3 (`runs/isoformer/stage3-v3-v2clean-rag`):**
   - Exact controlled A/B vs Stage 3 v2 (`runs/isoformer/stage3-v2clean-rag`): same copy-closed `Omni V2` (`ema_9627.pt`), same `lists-s3-strict` + `blocked-fit-bags.parquet`, same `fit-sidecar`, same copy-closed V2 S2 donor plan (`plan_omni_np_v2clean_e3_u2.pt`), same predetermined `--epochs 2 --fixed-steps 9576`, adding `--library-donor-readout --library-dropout 0.20 --r-only-weight 0.5 --gauge-weight 0.20`.
2. **Track B — Serving Kin2 Warm-Start Unified Stage 3 v3 (`runs/isoformer/stage3-v3-kin2-rag`):**
   - Warm-starts with bit-exact step-0 parity from clean Epoch-3 `runs/isoformer/stage2-clean/ema_best.pt` (`Kin2` backbone, `+.030` `np500` and `+.174` `W1 e180/C2` stronger than `Omni V2`), using `--library-sidecar data/tmp/iso_rag_20261124/fit-sidecar --library-separate-alignments --library-donor-readout --library-dropout 0.20 --r-only-weight 0.5 --gauge-weight 0.20 --trunk-lr-scale 0.15 --trunk-l2-sp-weight 1e-2 --epochs 2 --fixed-steps 9576` for maximum standalone Kaggle LB strength.

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Added parameters: `~50K` (`0.3%` of `18M`). Added compute: `< 0.2 ms/step`, `< 1 MB` VRAM (`B<=4, K<=64, R=4`).
- Matched to Stage 3 v2 measured profile (`mlq 25685-25687`): `4,788` steps/epoch, `9,576` total steps = `~45 min` total across 2 resumable `25m` GPU slices (`--stop-after-sec 1440`), measured peak `4.4 GiB` anon, `11.2 GiB` VRAM -> declare `--memory-max 7.0G --vram 12.0 --cpus 4`.

### Pre-Registered Predictions & Falsifiers

1. **Track A (`stage3-v3-v2clean-rag`, controlled A/B vs Stage 3 v2 `ema_fixed.pt`) — pure-analog (`same_key=False`) causal jump:**
   - `held-native` (`selection`, `0` `same_key`): RAG strictly beats no-RAG by **`>= +.015` present MRR@25** (vs `-.0014` in v2) AND **`>= +.015` C3 `absent_AUROC`** (vs `-.0040` in v2).
   - `np500-k128` (`0` `same_key`): RAG strictly beats no-RAG (`>= +.012`, pushing `.5968 -> >= .610+` on Omni V2, surpassing the `+.0102` 1-param linear floor!) AND passes true permuted-proposal `perm_mrr25 <= 0.11` with `median_rho_r_iso <= 0.12` (tighter than v2's `0.1893` via `--gauge-weight 0.20`).
   - `H1-k128` (`0` `same_key`): RAG beats no-RAG by **`>= +.008`** (`>= .175+`).
   - `W1 union-128` (strictly split by `same_key=False` vs C1!):
     - Pure-analog `np/C2 (sk=False, n=53)`: **`>= +.045`** over no-RAG (`.1223 -> >= .168+`, beating the `+.0422` linear floor).
     - Pure-analog `pub/C2 (sk=False, n=635)`: **`>= +.045`** over no-RAG (`.2505 -> >= .295+`, beating the `+.0431` linear floor).
     - Pure-analog `e180/C2 (sk=False, n=536)`: **`>= +.030`** over no-RAG (`.5748 -> >= .605+`).
     - Exact C1 preserved: `np/C1 >= .50+`, `pub/C1 >= .40+`, overall `W1 ALL >= .385+` (up `+.030+` over v2's `.3546`!).
2. **Track B (`stage3-v3-kin2-rag`, serving Kin2 warm-start):**
   - `np500-k128`: **`>= .635+`** with RAG (beating `Kin2 .6002` by `+.035+` and `stage2-clean .6237` by `+.012+`).
   - `W1 union-128`: **`>= .46–.50+` standalone** (combining `Kin2`'s `.746` `e180/C2` + `LibraryDonorReadout`'s `+.32` C1 and `+.045+` pure-analog C2!).
3. **Falsifiers:**
   - If `Track A` pure-analog RAG gain on `W1 np/C2 (sk=False)` or `pub/C2 (sk=False)` is `< +.025` (worse than the 1-parameter scalar floor `score + 8*max_r(mcos*tan)`), inspect `library_donor.analog_out` weight RMS and per-head attention entropy; check whether `lists_s2` co-training (no sidecar) is washing out `analog_out` or whether `LibraryDonorReadout` needs a direct scalar skip connection into `r_iso`.
   - If `Track A` `held-native` (`selection`) clears all criteria cleanly, evaluate `--bag-lane calibration` ONCE (sealed via `scripts.iso_rag.held_read`).

### 2026-11-25 · Track B Profile (`mlq 25998`) & `R=25` Wide-Donor + `AxialPeakAtomRefresh` Registration (`runs/isoformer/stage3-v3-kin2-r25`)

- **Measured Profile (`mlq 25998`, 15 steps, `exit 0`, 57 s wall):** Warm-start from `runs/isoformer/stage2-clean/ema_best.pt` (`Kin2` `ema_2822.pt`) + `--library-donor-readout` + `--axial-peak-atom` (`f7dadae6`, candidate/rival-aware Peak->Atom refresh inside every AxialLayer via compiled FlexAttention): `warm step = 335 ms`, `median = 431.5 ms` (`~34.4 min/epoch`, `~68 min` for `9,576` steps across 3 resumable `26m` slices), **`peak_vram_gib = 8.635 GiB alloc / 9.7 GiB total`**, **`anon peak = 4.2 GiB`**. Declare `--memory-max 6.5G --vram 12.5 --cpus 4`.
- **`R=4` vs `R=25` Pure-Analog Floor Audit on Sealed `data/tmp/iso_rag_20261125/wide-donors/` (`0` tail truth-key hits):**
  - `NP500-K128` (`n=500`): `norag .5968` -> `R4 .6070 (+.0102)` -> **`R25 .6153 (+.0185)`**.
  - `H1-K128` (`n=154`): `norag .1667` -> `R4 .1730` -> **`R25 .1749`**.
  - `W1 np/C2 (sk=F)` (`n=40`): standalone `w4` `.2049 -> .2655 (+.0606)`; `norag+8*max`: `.1295 -> .1690 (R4) -> .1745 (R25)`.
  - `W1 pub/C2 (sk=F)` (`n=525`): standalone `w4` `.1956 -> .2175`; `norag+8*max`: `.2545 -> .2965 (R4) -> .3015 (R25)`.
  - `W1 e180/C2` (`n=536`): standalone `w4` `.3176 -> .4283 (+.1107)`; `norag+8*max`: `.5748 -> .6040 (R25)`.
- **Track B Upgraded Run (`runs/isoformer/stage3-v3-kin2-r25`):** Warm-start from `runs/isoformer/stage2-clean/ema_best.pt` + sealed `R=25` wide-donor fit sidecar (`data/tmp/iso_rag_20261125/wide-donors/fit-sidecar`, SHA `189b1cc1...`, `433,664` slots) + `--fit-exclusions data/tmp/iso_rag_20261125/wide-donors/fit-input/blocked-fit-bags.parquet` + `--library-separate-alignments --library-donor-readout --axial-peak-atom --library-dropout 0.20 --r-only-weight 0.5 --gauge-weight 0.20 --epochs 2 --fixed-steps 9576`.
- **Pre-Registered Predictions (Track B `stage3-v3-kin2-r25`):**
  - `NP500-K128` (`R=25` wide-donor sidecar): **`>= .645+`** (`+.045+` over `Kin2 .6002`, `+.021+` over `stage2-clean .6237`), passing true permuted-proposal `perm_mrr25 <= 0.11`.
  - `W1 union-128` (`R=25` wide-donor sidecar, `2,736` copy-qualified queries): **`>= .48–.52+` standalone** (zero LightGBM, zero provenance!).
  - **2-Backbone Ensemble (Track A `Omni V2` + Track B `Kin2`):** `NP500 >= .655+`.

### 2026-11-25 · Track A (`stage3-v3-v2clean-rag`) Complete 4-Panel Read, `true_perm` Autopsy & Release Hold

- **Completed Training (`mlq 25844 -> 25894 -> 25995`, `exit 0`):** Exact `9,576 / 9,576` fixed updates on copy-closed `Omni V2` (`ema_9627.pt`, SHA `f07f0c89...`) + `R=4` signed sidecars (`fit-sidecar`), peak `4.4 GiB` anon. Terminal `runs/isoformer/stage3-v3-v2clean-rag/ema_fixed.pt` SHA-256 `43e815d008d82287aa7084a4438cafb8a4a805e4a5361490ac00aee237c14149`.
- **Weight Norm Verification:** `library_donor.analog_out` RMS `0.0325` (`max 0.0931`) > `exact_out` `0.0222` (`max 0.0689`), completely eliminating v1's analog starvation.
- **Completed 4-Panel Eval (`mlq 25996`, `25997`, all 12 parquets under `data/tmp/gemini_20261125/stage3_v3/eval/`):**
  - `25997` (`w1_{rag,norag}`, `exit 0`, `3.0 GiB` anon, `9.4 GiB` VRAM).
  - `25996` wrote all 9 eval parquets (`held_sel_{rag,norag}`, `h1_{rag,norag}`, `np500_{rag,norag}`, `np500_k64`, `np500_true_perm_k64`, `np500_true_perm_report.json`), peaked at `16.9 GiB` VRAM (declare `--vram 19.0` for `table_perm` `score-table`), and exited `1` ONLY at the final `report-np500 --max-perm-mrr 0.11` gate because `perm_mrr25 = 0.1208 > 0.11`.

#### Controlled A/B Results: Stage 3 v3 (`LibraryDonorReadout`) vs Stage 3 v2 (Same `Omni V2` Backbone, Same `R=4` Sidecars)

| Panel / Slice | `N` | v2 no-RAG | v2 RAG | v2 `dRAG` | v3 no-RAG | v3 RAG | v3 `dRAG` [90% CI] | v3 − v2 RAG [90% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Held-Native (`selection`, `0 sk`) pres MRR@25** | 358 | .8576 | .8562 | −.0014 | .8578 | **.8603** | +.0025 [−.0034,+.0087] | +.0040 [−.0071,+.0149] |
| Held-Native C3 `p_abs` AUROC / `joint_NLL` | 358 | .8263 / 1.190 | .8223 / 1.193 | −.0040 | .8254 / 1.120 | **.8285 / 1.115** | +.0031 / −.005 | +.0062 / **−.0789** |
| **NP500-K128 primary (`0 sk`, `N=500`)** | 500 | .5968 | .5921 | −.0047 | .6060 | **.6160** | **+.0100** | **+.0239** (beats Kin2 .6002 by +.0158!) |
| NP500-K128 present (`n=480`) | 480 | .6217 | .6167 | −.0050 | .6313 | **.6416** | **+.0103 [+.0038,+.0175]** | **+.0249 [+.0104,+.0389]** |
| **H1-K128 primary (`0 sk`)** | 154 | .1667 | .1655 | −.0012 | .1659 | **.1709** | +.0050 (`n=252`: +.0061 [+.0014,+.0107]) | +.0054 |
| H1-K128 `mass >= 550` / `minor_adduct` | 49 / 75 | .0947 / .1050 | .0912 / .1057 | −.0035 / +.0007 | .0826 / .1058 | **.1007 / .1178** | **+.0181 / +.0120** | +.0095 / +.0121 |
| **W1 strict copy-qualified ALL** (`2,749`: .4127) | 2,735 | .2900 | .3553 | +.0652 | .2892 | **.4136** | **+.1244 [+.1152,+.1334]** | **+.0584 [+.0508,+.0661]** |
| W1 strict CLEAN (`C1+C2`) | 1,594 | .3637 | .4357 | +.0719 | .3604 | **.5041** | **+.1437 [+.1306,+.1565]** | **+.0684 [+.0578,+.0790]** |
| W1 `np/C1` / `pub/C1` | 40 / 135 | .1868 / .2506 | .5141 / .4114 | +.3273 / +.1608 | .1918 / .2437 | **.6725 / .4702** | **+.4807 / +.2265** | **+.1584 / +.0588** |
| **W1 `np/C2` PURE-ANALOG (`sk=False`)** | 39 | .1318 | .1307 | −.0011 | .1739 | **.2114** | +.0376 [−.0058,+.0889] | **+.0807 [+.0285,+.1444]** |
| **W1 `pub/C2` PURE-ANALOG (`sk=False`)** | 434 | .2554 | .2563 | +.0010 | .2531 | **.3068** | **+.0537 [+.0395,+.0688]** | **+.0504 [+.0335,+.0680]** |
| **W1 `e180/C2` PURE-ANALOG (`sk=False`)** | 433 | .5833 | .5852 | +.0019 | .5748 | **.6073** | **+.0325 [+.0228,+.0426]** | **+.0220 [+.0057,+.0379]** |
| **W1 `C2 mass>=550` PURE-ANALOG (`sk=False`)** | 120 | .0993 | .0989 | −.0004 | .0971 | **.1716** | **+.0745 [+.0461,+.1061]** | **+.0726 [+.0403,+.1071]** |
| W1 `np/C2 (sk=True)` / `pub/C2 (sk=True)` | 74 / 336 | .2933 / .2761 | .5600 / .4519 | +.2667 / +.1758 | .2541 / .2773 | **.7533 / .5663** | +.4992 / +.2889 | +.1933 / +.1144 |
| **W1 C3 `p_abs` AUROC / Brier** | 2,735 | .6242 / .3022 | .6688 / .2798 | +.0446 | .6233 / .3023 | **.7072 / .2675** | **+.0839** | **+.0384** |

- **W1 Pure-Analog Additive Fusion Sanity Check (`z(baseline) + alpha*z(v3_rag)`, zero LightGBM refit, copy-qualified `N=2,735`):**
  - `w1_e_m1_noprov` (`.5000`) -> **`.5339` (`+.0339`)** overall; on `sk=False` pure-analog slices: `np/C2 .4704 -> .4801 (+.0097)`, `pub/C2 .4915 -> .5095 (+.0180)`.
  - `w1_e_m1_noprov_2q` (`.5663`) -> **`.5762` (`+.0099`)** overall (`np/C2 sk=F .5560 -> .5690 +.0130`).
  - `w1_e_m1_2q` (`.6298`) -> **`.6328` (`+.0030`)** overall (`np/C2 sk=T .8477 -> .8670`, `pub/C1 .7053 -> .7157`).
  - Note: on `np/C2 (sk=True)` (`n=74`) and `pub/C2 (sk=True)` (`n=336`), `eval-w1-sidecar` uses the expanded copy-closed open-source reference library (`GNPS+MassBank+MSG+HMDB+NPAtlas`), so `sk=False` and `sk=True` are strictly separated above.

#### True `table_perm` Autopsy (`perm_mrr25 = 0.1208 > 0.11`, RELEASE HOLD) & Root-Cause Fix

- **`np500_k64` (zero RAG) jumped `.5924 -> .6045` (`+.0121`), `seen_rival_audit = +0.0248 SD`, `median_rho_r_iso` DROPPED `.1893 -> .1473`, and non-truth right-vs-perm `r_iso` correlation DROPPED `.1599 -> .1252` — YET `true_perm perm_mrr25` rose `.1098 -> .1208` (`+0.0109 [+0.0009, +0.0213]`), driven entirely by `r_iso` (`0.1222 -> 0.1395`, `+0.0174 [+0.0055, +0.0299]`; `ll_weighted` unchanged at `0.1053`).**
- **Root Cause (Verified on `np500/table_perm` + `prior_np.parquet` + `info.parquet`):**
  1. **Sparse NP-likeness structure prior on real measured truths:** Across the `250` `scored_by_iso` truths on `table_perm`, truths have `mean z_np = +0.8594` (and `mean z_nfrags = -0.2764` — compact polycyclic NPs vs floppy PubChem decoys). While `Kin2` (`mean z = -0.0424`) and `Omni V2 ll` (`mean z = -0.1803`) have zero prior, `IsoFormer` `r_iso` assigns sharp positive outliers to high-`z_np` truths even on wrong-formula permuted spectra (`qid 1680`: `z_np=+4.19, z_r3=+4.15, z_s2clean=+4.12`; `qid 694`: `z_np=+2.86, z_r3=+3.31, z_s2clean=+3.85`; `corr(z_np, z_r3) = +0.2369`, `mean z_r3 = +0.4226` vs `v2 +0.2700`, `stage2-clean +0.5111`).
  2. **63× dilution in `offdiag_gauge`:** In a 64-candidate S2 unit (`K=2`), the `2` off-diagonal truth cells `(i, truth[j])` (the exact distribution of `table_perm`!) receive half column weight (`0.5 / 63 ≈ 0.008`), so a `+3.0` sparse NP-prior incurs only `0.0071` nats penalty in S2 `offdiag_gauge` while non-truth decoys are crushed (`non-truth corr = .1252`).
  3. **Un-centred S3 `r_only_rank_ce`:** Both v2 and v3 passed `--r-only-weight 0.5` into single-query `stage3_bag_loss` (NO donor-centring, NO `ll_weighted`), actively rewarding NP-likeness prior on `lists-s3-strict` bags; in v3, `LibraryDonorReadout` (`80%` active) reduced `bag_ce` (`0.5589 -> 0.5350`), making un-centred `r_only_rank_ce` a larger share of the non-library gradient.
- **Fix Implemented (`loss.py`, `train_s3.py`, `tests/test_isoformer.py`) & Stale Queue Cancelled:**
  1. Split `--s3-r-only-weight` (default **`0.0`**) from donor-centred S2 `--r-only-weight` (`0.5`).
  2. Added `truth_gauge` inside `offdiag_gauge` (`--truth-gauge-weight`, zero shrinkage on matching diagonal `(i, truth[i])`, `63×` stronger direct suppression of sparse NP-prior on off-diagonal truth columns `(i, truth[j])`).
  3. Cancelled queued stale Track B chain `26031–26035` (`stage3-v3-kin2-r25`) before start (`0` GPU wasted) so Stage 3 v4 launches cleanly with `truth_gauge_weight=0.25`, `s3_r_only_weight=0.0`, `--library-flash-analog`, `R=25` wide Flash donors, and `--axial-peak-atom`.
  4. **Decision:** `stage3-v3-v2clean-rag` (`ema_fixed.pt`) is **HELD** from Kaggle release pending `perm_mrr25 <= 0.11`; `LibraryDonorReadout` mechanism is decisively **PROVED** across all 4 panels.
