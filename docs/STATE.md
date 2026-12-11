# STATE: the only working memory (advisor and lead)

Read this file on every resume, and nothing else by default. **Rewrite it in place, never append. Keep it under 80 lines.**
- When a queue item is done, delete it. Its trace is the commit.
- When a correction recurs, it becomes a Rule below. Cite the rule's number; don't re-explain it.
- Everything else (records, ideas, the long docs, transcripts, the advisor log) is a cold archive: search it with `casmi.records find`, never read it wholesale.
- Detail for queue items: docs/v13_vs_v30_detail_diff.md (§ numbers below).

## Baseline & Primary Gate (committed `be0c9536`, `19dc4cd5b`)
- **Board:** v13 .529 (top ~.578, pubnb .531), v8 .526, v7-fix .518, v15.9 .495, **v31_f010 (`59690969`) .494** (prereg `.505 [.46,.55]`, `+0.088` vs v30, `+0.063` vs v28, `-0.035` vs v13), **v31_f035 (`59690972`) .488** (`.006` in noise -> keep `f=0.10`), v28 .431, v30 .406. Quota `2026-12-11 UTC`: **3/5 left**.
- **Pre-registered ZERO-FIT primary gate (`E` grid + Part 6 LOCO):**
  - **`BoardClassMix_v13cond = 0.85 * MRR(v13_C1 ∪ v13_C2) + 0.15 * MRR(v13_C3 | v13_cond)`** (`eval_f=0.00`) + **`BoardClassMix_exact = 0.85 * C1C2 + 0.15 * C3_238`** (eliminates post-hoc C3_167 artifact): **10/10 (100%)** on `6_clean` (`rho=1.000`, `LOO RMSE=.0186`).
  - **Like-for-like Stage-1-withheld anchor (`v31_on_v13cond`, Fix-B unblinded `v13_C1=.9125`, `eval_1012_v13cond` w/o `extra_2148`):** **`BCM_v13cond = 0.7069`**, **`BCM_exact = 0.7167`** (`C1C2 .7320` / `C3_238 .6302` / `C3_167 .4714`), **`C2(zp) = 0.4686`**, `sf_no_c1(zp) = 0.5001` -> anchored to **`LB = 0.494`**. (Re-anchored `LB_hat = 0.494 + slope * (BCM - BCM_anchor)`; `BCM_v13cond` & `BCM_exact` agree within `<= 0.001`.)
  - **Mandatory pure-physics guardrail (`zp` = ALL DB priors zeroed):** **`v13_C2 (zp)`** (`9/9`, `r=.969`, `LOO RMSE=.0174`). All 7 Rule-1 cells remain secondary readouts.
- **Optimum:** `score(key) = logsumexp_{distinct s in key} [log L_E(bag|s) + log pi(s|q) + detached pi(q)]`, where `E` is ONE prior-free per-peak evidence network reading all physics channels and `pi` is a separate low-DOF monotone prior head.

## Build: v32-full (OOF Pretrained Unified E + Reflib v2 + Absence Channels + Stage-1 Union + C3 Fixes)
**Re-anchored `v32-full` LB prediction (like-for-like to `v31_on_v13cond = .7069 / .494`):**
- Zero-shot aligned `arm_64L2_100pct_d16_nofrag` already reaches **`BCM_v13cond = 0.7366 (+0.0297 [+0.0122,+0.0464])`**, **`BCM_exact = 0.7457 (+0.0290 [+0.0119,+0.0454])`**, **`C2(zp) = 0.4835 (+0.0149)`**, `sf_no_c1(zp) = 0.5268 (+0.0267)` -> zero-shot `LB_hat = 0.516–0.523` (BEFORE 5-fold fine-tune, `center_s_ret`, `ref_peak_feat/ppm/iso`, or `extra_2148` Part-5 calibration!).
- **Final 5-fold fine-tuned `v32-full` (w/ `extra_2148` + `center_s_ret` + `zero_init_untrained_pretrain_cols`):** Target **`BCM_v13cond = 0.770–0.790`** (`+0.063–0.083` over like-for-like `v31_on_v13cond .7069`, `+0.033–0.053` over zero-shot) -> **`LB = 0.540–0.560 [0.500, 0.600]`**.
1. **Done & Verified (`19dc4cd5b`, `b4a708de`..`e9c3ab5f`):**
   - **Clean 12-Arm OOF `E` Grid Committed on `main` (`19dc4cd5b`, `docs/experiments/2026-12-11_v32_e-grid-same-formula.md`):**
     - All 12/12 pass strict Rule-5 gates (`tight_0.01Da n=222: .4956–.5070`, `C1_ge070 n=199: .4988–.5128`).
     - **Winner for `v32-full`:** **`arm_64L2_100pct_d16_nofrag`** (`#1 C2(zp)=.4835`, tied `#1 BCM_v13=.7366 / BCM_exact=.7457`; `d=13 nofrag` close backup `.7375 / .4767`). **`frag_tokens` dropped** (`-0.0098` E-C2 at 64L2).
     - **207k Scaling Gate:** Pretrain-val `sf_no_c1` was flat (`+.0020`), **but OOD panel `sf_no_c1(zp)` scaled strictly positively & monotonically at BOTH capacities (`+0.0375 [+0.0190,+0.0578]` pooled 25%->100%: `64L2 +.0444`, `128L4 +.0306`)**! Defer 207k CPU slate build to post-`v32-full` background work alongside `v33`.
     - **Matched-N Instrument:** `np_e180` edges `np_nontims` on `C2(zp)` (`+.0172`), null on `sf_no_c1(zp)`/`BCM`; full 100% corpus beats all 3 restricted arms by `+.047–.058` on `sf_no_c1(zp)`.
   - **3 Critical Pre-Serve Fixes Landed (`b4a708de`, `39b6c18b`, `c76660ee`, `e9c3ab5f`):**
     - P0 multi-adduct `cand_adducts` fix (`b4a708de`; clean `eval_1012` & `eval_1012_v13cond` v3 packs built & verified `w1:81020 = +13.666`).
     - `PeakComparativeConfig.center_s_ret` per-bag valid z-score (fixes `99.26%` of eval/test `Spec2FP-v4 s_ret` clipped flat to `-5.0`!) + `zero_init_untrained_pretrain_cols()` + `K/P`-bucketed fast 5-fold fine-tune (`c76660ee`, `34/34` passed).
     - `UnifiedEvidenceEnsemble` `drop_phys_cols` Serve==Eval parity (`e9c3ab5f`) + byte-identical vendored `reflib_v2.py` (`39b6c18b`, `28/28` passed; `stage_v32_full.py` 68-file clean closure verified).
2. **In Flight:**
   - **Track 234 (`35608 -> {35609, 35610 -> 35611}`):** Clean v3 `extra_2148` pack (`p1_fwd` -> `p2_c3_cpu` -> `p2_gpu_pack`) + Diag B (`v8_heavy3cut_clean` vs `oof_2fold_A/B/mean`).
3. **Next (immediately after `35611` lands):**
   - **Train & Ship `v32-full`:** 5-fold OOF fine-tune `arm_64L2_100pct_d16_nofrag` on `eval_1012 + extra_2148` (`--center-s-ret --zero-init-untrained-pretrain-cols --compile --v13cond-pack`) -> Part 5/6 LOCO (`minus_guided`, `C2_theft <= 2.2%`, `v13_C2 >= v13` & `pub >= v13` CI, colleague judge + residual anatomy) -> `stage_v32_full.py` -> Gate 2 (`Serve == Eval >= 0.99` w/ IsoRefine + `sigma_ppm=2.0`) -> Kaggle `2×T4` submit (`3/5` slots open).
   - **Design `v33` strictly on `v32-full`'s OWN residual errors (toward `0.65–0.70+` LB):** Top levers = (1) Forward-side neutral-loss/rearrangement upgrade + same-formula listwise fine-tune (through frozen `E`, OOF by skeleton fold, motivated by Track 240's leak-free `h2o_loss_norm .579` & `nl_cons_comp_cent .566`) + clean `enveda-np-examples` / fragment isotopes / BPI censoring; (2) 207k OOF pretrain scaling (validated `+0.0375` OOD `sf_no_c1(zp)` slope).

## Settled (reopen only with new evidence)
- **Track 240 CPU Residual-AUC (`t240_v33_residual_auc_20261211/report.json`, 183 `ew_sf` losses): NO-GO on standalone `v33-(b1)` WL-SpecDelta & `v33-(a)` 6-ch hand-crafted cleavage provenance:** `(b1)` collapses to `.4536` (manifold leak `.5902`); `(a)` sign-flips & `dc_wmean` leaks `S2=.5683`. Leak-free positive signals: `h2o_loss_norm (.5792)`, `nl_cons_comp_cent (.5656)`.
- **`DecoySubtractedFragHead` (Top-7) dropped from `v32-full` (`0.0000` delta), provenance UNTESTED at adequate coverage:** molecule-only Top-7 covers only `35.0%` of matched peak weight (`74–94%` of XOR discriminating peaks missed).
- **KILL `E + Motif` (`MolGraphormer 12M SSL`, T216 Rule 5 FAIL):** Permuted `delta_ll_E` AUROC `0.8155` on `heavy550_notwin` (vs `E_no_pretrain` `0.5082`). Keep strictly prior-free `E`.
- **REVERT all 5 `v32` Part-5 changes (`A1_clear`, `A1_weights`, `A4_chan_mix`, `A5_heavy_block`, `B8_formula`, T225 0/5 FAIL):** Keep true `v31_base` + nested-OOF `pi(q)` + query-mass `w_E_heavy` bugfix.
- `Forward-v9` (whole-DB hard negs, no E in loop) flat (`cho_only .262`). Killed: `IonizeBayesNet`, `E2` attn bias, global `beta_lit`, leaving-group SMARTS, `mono_c1 [.65,.98)`, `E1` formula scalars, serve-time legacy ensembles, Stage-1 LightGBM, `QueryNet v1` (`test.parquet delta_share=.045`).

## Rules (each one was a repeated correction)
1. Every result reports paired family-cluster bootstrap CIs on **all** of np250, np_lowlit, np_highlit, heavy550, pub, e180 and c3, never a chosen subset.
2. Register the prediction before the result.
3. Channel inputs are OOF at the model's fold; the in-sample/OOS margin ratio must be ≤ 1.2.
4. Serve == eval: top-25 overlap ≥ .99 on every slice.
5. A new feature must pass an AUC check (truth vs decoy, seeds masked vs unmasked) + permuted/same-precursor swap AUROC ≤ .52 before use.
6. Judge against v13 per cell (`BoardClassMix_v13cond` + `v13_C2(zp)` primary). H1/H2 never decide.
7. No final-selection talk, no LB hacks, no fusion with public notebooks.
8. No marginal-first sequencing: build the full version, then ablate. A ~.007 gain is not news.
