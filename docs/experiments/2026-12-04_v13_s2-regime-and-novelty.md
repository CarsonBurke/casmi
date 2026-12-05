---
date: 2026-12-04
line: v13
arm: s2-regime-and-novelty
status: completed
result: NO-GO on scalar bundle replacement (all 18 W1-OOF arms < v13_hyb_ep1 BMG 0.77746; best T1_nov_blend_c16 0.77707 dBMG=-0.00038 CI [-0.00336,+0.00239], H1 +0.00282, NP500 +0.00451, W1 C2 +0.00286, W1 C3_np -0.01327, 0.0 ULP RAG-free, SG PASS); Track 2 T2_cons lifted H1 DB-only +0.00850 (0.64297->0.65147) but hurt W1 C1; codex-retainer gate: Top-16 beats 10/4/2 on W1 (-0.0022..-0.0103) while additive SF8+PP4 wins everywhere (H1 +0.0260, W1 C3_np +0.0206, W1 ALL +0.0058, NP500 0.0000) -> clear GO for FinalistSetFormer/IsoDiff-v4 on additive roster.
topics:
  - decision-layer-2q
  - c3-absent-truth
  - prior-shift
  - neural-ranker
  - release
---

## 2026-12-04: s2-regime-and-novelty (v13) — Releasing the Static `s2`/`c2` Straitjacket & Upgrading RAG-Free Cross-Channel `P(absent | S)`

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-03_v12_board-gate-commonkey.md`: Introduced `v12-CommonKey` Bayesian posterior issuer (`ConformalNoveltyModel` + `CommonKeyPosteriorModel`) and Board-Matched Evaluation Gate (`BMG`), beating `v11-Unify` and `v8-release` (0.526 LB).
- `docs/experiments/2026-12-04_v12_grand-assembly-and-wiring.md`: Verified `rag_free_novelty=True` (0.0 ULP immunity of `pi_slate`/`p_absent` to live RAG decoys), exact live `K=96` W1 fit, within-formula `_fit_arm1_wf` (`w_phys=0.30`), and `Forward-v5 Anchored Latent-CE`.
- `docs/experiments/2026-12-04_v13_c1-isodiff-gating.md` & `docs/experiments/2026-12-04_v13_tc42-and-isorefine-wire.md`: Retained `configs/v13_hyb_ep1_bundle.json` (`BMG 0.77762`, `H1 0.60198`, `NP500 0.83134`, `W1 C1 0.83270`, `W1 C2 0.85540`, `W1 C3 0.58647`, `W1 C3_np 0.78016`, `W1 EnvNP 0.87507`, `SwapGuard PASS 0.0950/0.1429`). Global linear `iso_hyp_vs_mem_delta` in `CommonKey` lost on `H1` (`-0.002..-0.004`), whereas gated cross-channel `IsoDiff-v2` (`pi >= 0.50 & gate >= 0.85`) won unanimously (`5/5` folds).

### Root-Cause Findings from Code Audit (Before Running)
1. **Hole A (`_fit_arm1_wf` hardcoded `w_phys=0.30` & static `s2`/`c2` dominance):**
   - `scripts/v12_commonkey/fit_eval_v12_commonkey.py:_fit_arm1_wf` fits `Arm1WithinFormulaModel` with `cross_formula_member=True` (splitting physics across `w_phys` and `w_phys_q`), then drops `w_phys_q` by setting `cross_formula_member=False` and hardcodes `w_phys=0.30` against `z_s2` (`1.0`) + `s2_gap_z` (`0.704`) + `w_c2(q) * (0.953*z_q + 0.047*z_pmi)` (up to `1.653`), yielding an effective `~8-11:1` dominance of legacy `s2/c2` over all 4 neural physics engines (`PurePhysics`).
   - Moreover, `Arm1WithinFormulaModel` has NO physics-consensus trust gate (when orthogonal physics engines strongly agree within a formula) and NO low-prior / flat-`c2` regime release!
2. **Hole B (`P(absent | S)` W1 OOF AUROC = 0.735, strictly RAG-free):**
   - In `common_key.py:_compute_route_tables`, `h1_vs_m1_pq` and `h1_vs_m1_tc` compare `#1-Hyp` against **`m1` (the `s2`-ordered `#1` DB member)** rather than **`max_DB`** (the physically best DB member!). Whenever `s2` misses the true DB member (e.g. obscure PubChem-tail compounds), `m1_pq` is artificially low, inflating `h1_vs_m1_pq` and causing false `hyp@1` alarms.
   - `ConformalNoveltyModel` ignores `fwd5_explained` / `fwd5_unmatched` (bounded `[0, 1]` physical unexplained-peak residual), drops `conf_best_fwd5_bilat` and `conf_best_su_fwd` to weight `0.0`, and `CommonKeyPosteriorModel` lacks per-engine orthogonal `#1-Hyp vs max_DB` margins, multi-engine physics-consensus vote count / min-margin, unexplained-peak residual advantage `fwd5_explained(h1) - max_DB(fwd5_explained)`, and FormulaHead DB-coverage absence witnesses (`h1_vs_db_fh_logp`, `n_db_same_formula_as_h1`, `best_db_fh_prob`), as well as non-linear conjunctions (`poor DB fit` AND `strong hyp physics win`).

### Questions & Hypotheses
1. **Track 1 (Strictly RAG-Free `P(absent | S)` Upgrade):**
   - Does replacing `s2`-anchored `m1` comparisons with `max_DB` comparisons + adding strictly RAG-free orthogonal per-engine cross-channel margins (`fwd5_lce_bilat`, `fwd45_tta_ll`, `specuni_norag`, `specuni_fwd`, `tc_v3_norag`), physics-consensus vote/min/median margins, `fwd5_explained` / `fwd5_unmatched` residual advantage, FormulaHead DB-coverage features, and regularized interactions (fit strictly via 5-fold W1 OOF) raise W1 OOF `P(absent | S)` AUROC from `~0.735 -> 0.80–0.85+`?
   - Does that improved `P(absent | S)` simultaneously reduce false `hyp@1` / crowding on `H1` and `NP500` AND improve `W1 C3_np` / `W1 EnvNP` / `BMG`, while keeping 0.0 ULP RAG immunity and SwapGuard PASS?
2. **Track 2 (Releasing the `s2`/`c2` Straitjacket via First-Principles Within-Formula Fit + Consensus/Regime Trust Gating):**
   - On W1's own PubChem-only / low-prior / `e180` / curated-NP strata, how much does fitting `Arm1WithinFormulaModel` properly within-formula (board-weighted, without hardcoded `w_phys=0.30`) + physics-consensus / `prior`-regime trust gating improve W1 OOF member ranking (`W1 C1/C2`, especially W1 PubChem-only / low-prior) and zero-shot `H1` & `NP500`?
3. **Track 3 (Joint Composition + Phase-2 IsoDiff Pool Headroom Audit):**
   - Do Track 1 + Track 2 compose super-additively (better DB ranking sharpens `m1`, better `P(absent | S)` eliminates the novelty tax on newly rescued DB hits)?
   - How much additional headroom sits in expanding `IsoDiff-v2` from `Top-8 v13` to `Union(Top-8, Top-4 PurePhys, Top-2 Hyp)`?

### Predictions & Analytic Compute/Memory Budget (Pre-Run)
- **Track 1 predictions (strictly 5-fold W1 OOF fit):**
  - W1 OOF `P(absent | S)` AUROC (`C3` vs `C1+C2`, board-weighted & unweighted): `0.735 -> 0.81–0.85`.
  - End-to-end `CommonKey` lift (Track 1 alone): `BMG +0.0020..+0.0060`, `H1 +0.008..+0.025` (cutting false `hyp@1` by ~40–60%), `NP500 +0.005..+0.015`, `W1 C3_np >= 0.780` / `W1 EnvNP >= 0.875`, SwapGuard unchanged PASS (`0.0950 / 0.1429`).
- **Track 2 predictions (strictly 5-fold W1 OOF fit):**
  - Releasing hardcoded `w_phys=0.30` + multi-engine physics-consensus / low-prior gating: `W1 pub C2 +0.003..+0.008`, `BMG +0.0015..+0.0050`, zero-shot `H1 +0.010..+0.030`, `NP500 >= 0.831`, SwapGuard PASS.
- **Combined Track 1 + Track 2 predictions:**
  - `BMG 0.782–0.788` (`+0.004..+0.010` over `v13_hyb_ep1` `0.77762`), `H1 0.625–0.655` (`+0.023..+0.053` zero-shot!), `NP500 0.840–0.852`, `W1 EnvNP >= 0.878`, `W1 C3_np >= 0.785`, SwapGuard PASS (`<= 0.100 / <= 0.250`).
- **Compute & memory budget (Phase 1 = 100% CPU via `scripts/host/cpujob`, ZERO GPU):**
  - Panel load + exact `v13_hyb_ep1` reproduction + W1 forensic audit + Track 1 & Track 2 5-fold OOF sweeps:
    - Analytic minimum wall: ~60 s (parquet I/O + dedupe + 5-fold L-BFGS-B + paired bootstraps).
    - Predicted wall: ~150–300 s (~0.25 CPU-h at 4 threads).
    - Analytic minimum peak anon RSS: ~3.5 GB (W1+H1+NP500+SG tables resident).
    - Predicted peak anon RSS: ~6.5–8.5 GB; declare `--mem 14G --threads 4`.
- **Compliance:** ZERO sealed H2 (`check_unsealed` on every path), ZERO NIST, ZERO `pc_sids`, strictly RAG-free novelty, ZERO tuning on `H1` or `NP500` (all model design, feature selection, and hyperparameter selection strictly on 5-fold W1 OOF).

---

## Results & Structural Diagnosis (2026-12-04)

### 1. Pre-Run Diagnostic Corrections (W1 5-Fold OOF Only, Zero H1/NP500 Access)
- **Novelty AUROC decomposition (`mlq 32557`, `32561`, `32562`):**
  - The legacy `~0.735–0.749` figure was `ConformalNoveltyModel` (`novelty_logit`) alone (`W1 OOF AUC_all = 0.7660`, `AUC_brd = 0.7491`, `nppub = 0.7029`), whereas the full 9-feature `CommonKeyPosteriorModel` `P(absent | S)` already achieved **`W1 OOF AUC_all = 0.8991 / AUC_brd = 0.9152 / NLL_brd = 0.3063`**.
  - Upgrading `ConformalNoveltyModel` to 10 RAG-free signals (`RAG_FREE_CONFORMAL_SIGNALS_V2`, adding `fwd5_explained`, `fwd45_tta_ll`, `mmax_pq_nr`, `best_db_fh_prob`, `su_basin_std`) + acquisition-context residualization jumped DB-only novelty AUROC **`0.7660 -> 0.7842 (+0.0182)`** (`AUC_brd 0.7491 -> 0.7591`).
  - Adding rich RAG-free cross-channel `#1-Hyp vs max_DB` features + depth-2 pure-NumPy tree blend lifted full `P(absent | S)` W1 OOF **`AUC_brd = 0.9152 -> 0.9209 (+0.0057)`** (`T12_wf2_reg_blend: 0.9216, +0.0064`), **`NLL_brd = 0.3063 -> 0.2963 (-0.0100)`**.
- **W1 C2 prior-strata audit (`mlq 32560`):**
  - On `W1 C2`, **1,391 / 1,391 (100%)** are `catalogue_true == True`, and even on W1's deepest PubChem tail (`pub prior_rk >= 4`), `s2` (`0.808`) still beats `PurePhys` (`0.655`) by `+0.153`. Globally raising static `w_phys` (`0.30 -> 0.50 -> 1.00`) lifts `W1 C2_np` (`0.93768 -> 0.94211`) but hurts `W1 C1` (`0.841 -> 0.836`) and `W1 pub C2` (`0.824 -> 0.822`).

### 2. Full 5-Fold W1 OOF + Zero-Shot H1 / NP500 / SwapGuard Evaluation (`mlq 32573` Round 1, `mlq 32580` Round 2)
Reports:
- `data/tmp/v13_s2_novelty_20261204/v13_s2_novelty_eval_report.json` (Round 1, 11 arms, `947s`, `8.07 GB` peak anon / `12 GB` cap)
- `data/tmp/v13_s2_novelty_20261204/v13_s2_novelty_eval_round2_report.json` (Round 2, 9 arms, `683s`, `8.22 GB` peak anon / `12 GB` cap)

All arms strictly fit via 5-fold family-grouped OOF on W1 (`K=96`), evaluated zero-shot on `H1`, `NP500`, and `SwapGuard`. All arms passed `SwapGuard` (`0.0950 / 0.1429` for fixed physics; `0.0953 / 0.1405` for regime physics), `0.0 ULP` RAG-free invariance (`max_abs_p_absent = 0.0`, `max_abs_pi_slate = 0.0`), and `0.0` JSON round-trip diff.

| Arm (Round) | BMG | dBMG vs v13 (95% CI, p) | W1 C1 | W1 C2 | W1 C3 | W1 C3_np | W1 EnvNP | H1 (DB-only, h@1) | NP500 (DB-only, h@1) | W1 AUC_brd |
|---|---:|---|---:|---:|---:|---:|---:|---|---|---:|
| **`v13_hyb_ep1` (ref)** | **`0.77746`** | `ref` (`+0.00997` vs v8) | `0.83317` | `0.85540` | `0.58411` | `0.78016` | **`0.87507`** | `0.60198` (`0.64297`, `7.8%`) | `0.83134` (`0.85393`, `7.4%`) | `0.9152` |
| `T1_nov_int` (R1) | `0.77620` | `-0.00126 [-0.00420,+0.00135]` (0.179) | `0.83049` | `0.85629` | `0.58552` | `0.77178` | `0.87159` | `0.59726` (`0.64297`, `7.8%`) | `0.83579` (`0.85393`, `5.8%`) | `0.9180` |
| `T1_nov_blend` (R1) | `0.77631` | `-0.00115 [-0.00398,+0.00138]` (0.196) | `0.83284` | `0.85652` | `0.58721` | `0.76736` | `0.87002` | `0.59944` (`0.64297`, `8.4%`) | `0.83373` (`0.85293`, `6.2%`) | `0.9209` |
| **`T1_nov_blend_c16` (R1)** | `0.77707` | `-0.00038 [-0.00336,+0.00239]` (0.383) | `0.83319` | **`0.85826`** | `0.58177` | `0.76689` | `0.87050` | `0.60480` (`0.64297`, `7.8%`) | `0.83585` (`0.85393`, **`5.6%`**) | `0.9209` |
| `T2_cons` (R1) | `0.77493` | `-0.00252 [-0.00555,+0.00010]` (0.031) | `0.82034` | `0.85546` | `0.58134` | `0.77489` | `0.87199` | `0.60603` (**`0.65147`**, `9.1%`) | `0.82961` (`0.85432`, `7.6%`) | `0.9155` |
| `T2_wf2` (R1) | `0.77479` | `-0.00266 [-0.00635,+0.00018]` (0.035) | `0.82669` | `0.85625` | `0.58310` | `0.78526` | `0.87502` | `0.59546` (`0.64018`, `8.4%`) | `0.82894` (`0.85425`, `7.6%`) | `0.9156` |
| `T2_wf2_reg` (R1) | `0.77481` | `-0.00265 [-0.00673,+0.00070]` (0.062) | `0.82578` | `0.85583` | `0.58594` | `0.78365` | `0.87339` | `0.59857` (`0.64675`, `9.1%`) | `0.82888` (`0.85402`, `7.8%`) | `0.9158` |
| `T12_cons_int` (R1) | `0.77501` | `-0.00245 [-0.00647,+0.00111]` (0.091) | `0.82233` | `0.85587` | `0.58564` | `0.76916` | `0.86789` | `0.60261` (**`0.65147`**, `8.4%`) | **`0.83656`** (`0.85432`, `5.8%`) | `0.9175` |
| `T12_cons_blend` (R1) | `0.77586` | `-0.00159 [-0.00528,+0.00164]` (0.177) | `0.82197` | `0.85696` | `0.58598` | `0.76748` | `0.86938` | **`0.60619`** (**`0.65147`**, `9.1%`) | `0.83455` (`0.85332`, `6.2%`) | `0.9206` |
| `T12_wf2_blend` (R1) | `0.77544` | `-0.00202 [-0.00624,+0.00141]` (0.134) | `0.82660` | `0.85717` | `0.58773` | `0.77933` | `0.87265` | `0.59509` (`0.64018`, `9.1%`) | `0.83432` (`0.85325`, `6.2%`) | `0.9208` |
| `T12_wf2_reg_blend` (R1) | `0.77690` | `-0.00056 [-0.00510,+0.00329]` (0.403) | `0.82589` | `0.85691` | **`0.59192`** | **`0.78549`** | `0.87404` | `0.60185` (`0.64675`, `9.1%`) | `0.83377` (`0.85302`, `6.0%`) | **`0.9216`** |
| `T1_nov2_only` (R2) | `0.77601` | `-0.00145 [-0.00366,+0.00043]` (0.075) | `0.83288` | `0.85528` | `0.58503` | `0.77349` | `0.87248` | `0.59621` (`0.64297`, `9.7%`) | `0.83275` (`0.85393`, `7.0%`) | `0.9140` |
| `T1_mono_lin` (R2) | `0.77527` | `-0.00219 [-0.00535,+0.00065]` (0.066) | `0.83325` | `0.85593` | `0.58275` | `0.77051` | `0.87124` | `0.59386` (`0.64297`, `8.4%`) | `0.83456` (`0.85393`, `5.8%`) | `0.9160` |
| `T1_mono_blend` (R2) | `0.77596` | `-0.00150 [-0.00461,+0.00138]` (0.157) | `0.83285` | `0.85595` | `0.58742` | `0.76702` | `0.86994` | `0.59764` (`0.64297`, `9.1%`) | `0.83377` (`0.85393`, `6.0%`) | `0.9178` |
| `T2_r56` (R2) | `0.77640` | `-0.00106 [-0.00249,+0.00010]` (0.040) | `0.83295` | `0.85531` | `0.58260` | `0.78011` | `0.87502` | `0.59817` (`0.64353`, `8.4%`) | `0.83010` (`0.85498`, `7.6%`) | `0.9161` |
| `T2_cons_only` (R2) | `0.77615` | `-0.00130 [-0.00349,+0.00058]` (0.090) | `0.82632` | `0.85537` | `0.58248` | `0.77500` | `0.87307` | `0.60425` (`0.64631`, `7.8%`) | `0.83071` (`0.85434`, `7.6%`) | `0.9153` |
| `T2_r56_cons` (R2) | `0.77467` | `-0.00279 [-0.00555,-0.00045]` (0.011) | `0.82327` | `0.85526` | `0.58127` | `0.77495` | `0.87202` | `0.60198` (`0.64803`, `8.4%`) | `0.82924` (`0.85437`, `7.6%`) | `0.9158` |
| `T12_r56_cons_nov2` (R2) | `0.77483` | `-0.00262 [-0.00567,+0.00003]` (0.026) | `0.82321` | `0.85499` | `0.58219` | `0.77338` | `0.87144` | `0.60129` (`0.64803`, `9.1%`) | `0.83282` (`0.85437`, `7.0%`) | `0.9147` |
| `T12_r56_cons_mono` (R2) | `0.77455` | `-0.00291 [-0.00670,+0.00059]` (0.055) | `0.82301` | `0.85530` | `0.58445` | `0.76879` | `0.86953` | `0.59940` (`0.64803`, `9.7%`) | `0.83434` (`0.85437`, `6.2%`) | `0.9186` |

### 3. `codex-retainer` Falsifier Gate Tables (Frozen W1 5-Fold OOF + Zero-Shot H1 / NP500)

#### A. Roster Admission & Oracle Table: `Top-16` (`v13_hyb_ep1`) vs Deduped `10/4/2` (10 base + 4 NoRAG-Phys + 2 Hyp/Writer, backfilled to 16) vs Additive `SF8 -> SF8+PP4`

| Panel | N | Slate Recall | Base MRR@25 | Top-16 Admit | 10/4/2 Admit | Delta (10/4/2 - Top16) | Top-16 Oracle MRR | 10/4/2 Oracle MRR | Oracle Delta | SF8 Admit | SF8+PP4 Admit | SF8->SF8+PP4 Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W1_ALL` | 2736 | `0.9441` | `0.74084` | `0.9068` | `0.9046` | `-0.0022` | `0.90741` | `0.90543` | `-0.00199` | `0.8772` | `0.8830` | **`+0.0058`** |
| `W1_C1` | 175 | `1.0000` | `0.83317` | `0.9714` | `0.9714` | `+0.0000` | `0.97235` | `0.97235` | `+0.00000` | `0.9314` | `0.9314` | `+0.0000` |
| `W1_C2` | 1420 | `0.9916` | `0.85540` | `0.9634` | `0.9613` | `-0.0021` | `0.96378` | `0.96186` | `-0.00192` | `0.9451` | `0.9479` | **`+0.0028`** |
| `W1_C3` | 1141 | `0.8764` | `0.58411` | `0.8265` | `0.8238` | `-0.0026` | `0.82730` | `0.82493` | `-0.00237` | `0.7844` | `0.7949` | **`+0.0105`** |
| `W1_EnvNP` | 250 | `0.9920` | `0.87507` | `0.9800` | `0.9760` | `-0.0040` | `0.98000` | `0.97627` | `-0.00373` | `0.9560` | `0.9640` | **`+0.0080`** |
| `W1_C3_np` | 97 | `0.9794` | `0.78016` | `0.9691` | `0.9588` | `-0.0103` | `0.96907` | `0.95945` | `-0.00962` | `0.9175` | `0.9381` | **`+0.0206`** |
| `W1_PubTail4+` | 543 | `0.9871` | `0.76807` | `0.9245` | `0.9190` | `-0.0055` | `0.92538` | `0.92032` | `-0.00506` | `0.8932` | `0.8969` | **`+0.0037`** |
| **`H1`** | 154 | `0.9416` | `0.60198` | `0.8312` | **`0.8442`** | **`+0.0130`** | `0.83287` | **`0.84567`** | **`+0.01280`** | `0.7792` | **`0.8052`** | **`+0.0260`** |
| **`NP500`** | 500 | `0.9640` | `0.83134` | `0.9520` | `0.9520` | `+0.0000` | `0.95219` | `0.95219` | `+0.00000` | `0.9260` | `0.9260` | `+0.0000` |

#### B. Pairwise Out-of-Fold Rank-1 Arbiter Taxonomy (`T1_nov_blend_c16` vs `v13_hyb_ep1`, separating DB-absence vs shortlist-omission vs writer-beats-DB)

| Panel | N | R1 W:L | Writer Promo Total | True C3 Win (DB-absent) | True Shortlist-Omit Win | Writer Displaces Correct DB R1 | Wrong Promo (Truth in DB Slate) | Wrong Promo (Shortlist-Omit) | Wrong Promo (DB-Absent) | DB Promo Total (RescDB / DispCorrW) | `hyp@1` on True-DB (`ref -> new`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W1_ALL` | 2736 | `30:22` | 35 | 22 | 1 | **3** | 4 | 2 | 6 | `63 (7 / 19)` | `75 -> 61` |
| `W1_C1` | 175 | `1:1` | 1 | 0 | 0 | **1** | 1 | 0 | 0 | `3 (1 / 0)` | `13 -> 11` |
| `W1_C2` | 1420 | `7:2` | 6 | 0 | 1 | **2** | 3 | 2 | 0 | `18 (6 / 0)` | `62 -> 50` |
| `W1_C3` | 1141 | `22:19` | 28 | 22 | 0 | **0** | 0 | 0 | 6 | `42 (0 / 19)` | `0 -> 0` |
| `W1_EnvNP` | 250 | `0:2` | 0 | 0 | 0 | **0** | 0 | 0 | 0 | `2 (0 / 2)` | `2 -> 2` |
| `W1_C3_np` | 97 | `0:2` | 0 | 0 | 0 | **0** | 0 | 0 | 0 | `2 (0 / 2)` | `0 -> 0` |
| `W1_PubTail4+` | 543 | `4:1` | 2 | 0 | 0 | **1** | 2 | 0 | 0 | `15 (4 / 0)` | `33 -> 20` |
| `H1` | 154 | `1:1` | 3 | 0 | 0 | **1** | 3 | 0 | 0 | `3 (1 / 0)` | `12 -> 12` |
| `NP500` | 500 | `4:1` | 1 | 0 | 0 | **1** | 1 | 0 | 0 | `10 (4 / 0)` | `37 -> 28` |

### 4. Key Scientific Conclusions & Next Direction
1. **Honest NO-GO on scalar replacement of `configs/v13_hyb_ep1_bundle.json`:** None of the 18 strictly W1-OOF scalar/tabular arms beat `v13_hyb_ep1` on BMG (`0.77746`). Every failure locus is cleanly explained:
   - **Hole A (within-formula `Arm1`):** `T2_cons` / `T2_r56_cons` genuinely rescued obscure `H1` DB isomers (`+0.0051..+0.0085` on `H1 DB-only`), proving the physics consensus signal is real. However, in a scalar W1-fit model, `W1 C1` fuzzy-match queries (`c1_prob < 0.80`) lose `-0.0069..-0.0128` when `s2` is attenuated, and `100%` of `W1 C2` is `catalogue_true` with `s2` beating `PurePhys` even at `prior_rk >= 4`.
   - **Hole B (scalar `P(absent | S)`):** Full scalar `P(absent | S)` is already near its scalar-summary ceiling (`W1 OOF AUC_brd = 0.9152 -> 0.9209`, lifting `NP500 +0.00451` and cutting `W1 PubTail4+` false `hyp@1` `33 -> 20`, `NP500 37 -> 28`), but trades off `W1 C3_np` (`-0.007..-0.013`).
   - **Cross-domain generalization hazard discovered (`q_ce_absent`):** Conditioning `ConformalNoveltyModel` on `q_ce_absent` (`T1_nov2_only`) hurt zero-shot `H1` (`-0.00577, CI [-0.01390, -0.00057]`, `h@1 7.8% -> 9.7%`) because `100%` of `H1` sits at the `q_ce_absent = 1` corner. Future novelty/arbiter models MUST NOT condition absence priors on `q_ce_absent`.
2. **`codex-retainer` Falsifier Verdict -> Clear GO for `FinalistSetFormer` / `IsoDiff-v4` with Additive Roster:**
   - **Do NOT displace `Top-11..16` with a fixed-16 `10/4/2` cap:** `10/4/2` loses `-0.0022` on `W1_ALL`, `-0.0040` on `W1_EnvNP`, `-0.0103` on `W1_C3_np`, and `-0.0055` on `W1_PubTail4+` (only gaining `+0.0130` on `H1`).
   - **DO use an additive finalist union (`Top-16 v13 + Top-4 NoRAG-Phys + Top-2 Writers`, or `SF8+PP4`):** `SF8 -> SF8+PP4` is strictly non-negative on EVERY panel (`H1 +0.0260`, `W1 C3_np +0.0206`, `W1 C3 +0.0105`, `W1 EnvNP +0.0080`, `W1 ALL +0.0058`, `NP500 +0.0000`), and massive in-roster ranking headroom sits inside `Top-16` (`+0.167` W1, `+0.231` H1, `+0.121` NP500).
   - **Pass-2 Affine Score Scale Note:** Per merged `v13-pass2-c3-calibration` (`a78bf5a93`), Pass-2 `SpecUni` `_center_global_scale` exhibits a `30%` SD drift (`0.671 -> 0.875`) on gated Pass-2 batches vs Pass-1. Any `FinalistSetFormer` / `IsoDiff-v4` feature extractor ingesting Pass-2 writers MUST affine-align Pass-2 `SpecUni` scores back onto Pass-1's per-query scale using shared DB anchor rows so writer-vs-DB inputs share ONE affine scale.
3. **Phase-2 GPU Eval Decision:** Deferred — running legacy same-formula `IsoDiff-v2 ep1` (`alpha=0.10`, `ce0_scale=0.50`) on `SF8+PP4` has low expected BMG payoff (`< +0.0005`) compared to allocating GPU directly to `FinalistSetFormer` / `IsoDiff-v4` on the additive roster.

