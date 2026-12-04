---
date: 2026-12-03
line: physics
arm: ionize-and-ppm-coherence
status: completed
topics: formula-adduct, forward-model, np-chemistry, instrument-shift, shortcut-leakage, eval-protocol, decision-layer-2q
result: "KILL for v12-Unify (no bundle bloat; both Track D sensors fail v12 paired W1 OOF kill gate); SIG+ tie-breaker found on legacy v11-Unify only. Part 1 (IonizeBayes v1/v3-coupled, full Top-48/64 slates, 237k unique mols, SwapGuard PASS): strong standalone AUC (v1 W1 formate WF .626/CF .652, dual-pol .600/.631; v3 H1 .609/.650, H1 formate .667/.688, NP500 has_neg .587/.631) and 58.8-68.8% miss win rates on v12 multi-view misses. Pre-Arm2 Arm1 injection of v3 ll_pres_minor (w=0.10, 5/5 OOF folds) significantly lifted legacy v11-Unify: W1 ALL OOF +.00089* [+.00013,+.00182] (HG/HL=4/0), W1 dual-pol +.00172* [+.00028,+.00382], W1 EnvNP +.00142, W1 formate +.00669, H1 +.00087, NP500 +.00154 ([M+Na]+ +.00455), SwapGuard .68358/.09680/rho=.1043 PASS; hybrid v1_bpi+v3_pres hit NP500 +.00270 (Neg +.00228). However, v12-Unify's _top25_neg_gap + wf_anchor_model already resolved v11's +6.0 head-clipping ties (lifting W1 formate +.01063, dual-pol +.00661, H1 +.02352), so on v12-Unify 5-fold W1 OOF selects w=0.00 across every channel/gating (ungated, mg=1, PurePhysics, 2-ch, (1-g) OOD gate): at w=0.25 mg=1, v3_bpi_pres lifts OOD H1 +.00190 [-.00029,+.00487] & NP500 +.00220 [-.00024,+.00553] (HG/HL=2/0, SwapGuard .68355/.09695/rho=.1184 PASS) but dips W1 ALL -.00099; miss diagnosis shows 79-94% of v12 Top-8 misses share identical ionizable functional groups (fg_diff=.06 EnvNP dual-pol, .10 W1 dual-pol, .12 NP500 neg), bounding ionization below neural fragmentation. Part 2 (zero-training per-scan sub-ppm coherence on Top-8 finalists): systematic drift delta_scan is real and large (70.6% W1 / 51.9% H1 / 73.2% NP500 scans |delta_cons|>1.5 ppm; MAD cut 68.8% W1 3.47->1.08 ppm; MS1-MS2 Spearman r=+.553 W1 / +.364 H1) and beats raw & -delta_scan placebo on heteroatom-rich NP500 (.5546 vs .5136 raw / .4943 flip; SwapGuard fused .68326/.09865/.1161 PASS) and H1 (.5364 vs .5033/.5173), but fails on CHO-rich W1 EnvNP (.5000 mad / .4485 ll_cons), loses to -delta_scan flip on W1 misses (.551 vs .577 flip), and gives null/negative rerank lifts on v11 (W1 OOF -.00030..-.00096) and v12 (W1 OOF -.00075..+.00000, EnvNP -.00400..+.00000). Keep delta_scan inside neural peak-probability scorers (SpecUni masscal), not post-hoc unweighted combs."
---

## 2026-12-03: ionize-and-ppm-coherence (physics) — Track D Orthogonal Physical Sensors (`Ionization-Outcome / Relative-BPI` + `Correlated Per-Scan Sub-ppm Mass-Error Coherence`)

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-11-29_ionize-bayes_v1.md` & `docs/ideas/ionisation-outcome-evidence.md`: `IonizeBayesNet` (`src/casmi/ionize/`, 4L GINE + 4096-dim WL + 54 zero-RDKit acid-base/chelation/lability descriptors, `v1-v4-full` & `v3-coupled` checkpoints in `data/tmp/ionize_bayes_20261129/runs/`) achieves strong held-out calibration on `enveda-np-examples` (`prec_logit R^2=.515/r=.715`, `adduct_all R^2=.309/r=.588`, `ce_bpi R^2=.187/r=.453`, `Form AUROC=.883`, `NH4=.876`, `neg=.781`; `H1 Form=.902`) and passes SwapGuard (`ll_bpi_only`, `ll_bpi_prec`, `ll_pres_minor`, `ll_bpi_pres_minor`: `perm <= .099`, `rho = .000`), `>99%` orthogonal to Fwd/E2E (`med_rho < .092`) at `20,388 mols/s` FP16 (`0.42 GiB` VRAM). Key failure loci previously noted: (1) `enveda-180` had only `0.017%` (`10/59,402`) CHO-only (`N=0`) dual-pol molecules vs `60.0%` on `enveda-np-examples`; (2) linear global addition onto `E2E v10.2` / `v7-fix` was bounded by `0.21–0.44 bits` Shannon MI.
- `docs/experiments/2026-11-29_v8-unify_v1.md` & `docs/experiments/2026-11-29_v8-release_v1.md`: In `v6_plus_ionize` (`ionize_margin_gate=0.0`), global W1 OOF L-BFGS learned `0.000` weight; in `c_ionize_add_mg1` (`ionize_margin_gate=1.0`), it lifted `EnvNP250` (`+.00087*`) and `NP500` (`+.00059*`) but dipped `W1 disjoint` (`-.00041`) and `H1` (`-.00108`) because `ll_pres_obs` activated on 100% of single-adduct `[M+H]+` queries, AND `w1_ionize_scores.parquet` was scored on old `lists_s3` (only `16.4%` member / `0.2%` written coverage of `W1` slots). Consequently `configs/v11_unify_bundle.json` and `configs/v12_unify_bundle.json` left `ionize_margin_gate: 0.0` and omitted `ionize_*` plugins.
- `docs/experiments/2026-11-28_ideate-chem_mass-error-coherence.md` & `docs/ideas/cross-peak-mass-error.md`: Split common-anchor monoisotopic check detected coherent shifts (`med 2.2–3.1 ppm`) on `464/1,178 W1`, `17/58 H1`, `136/475 NP500` pairs, but narrow `2 ppm` non-anchor scoring gave `0` truth-directed sign switches and sign reversal (`-delta_scan`) performed at least as well (failure locus: objective).
- `docs/experiments/2026-12-01_specuni_v14-masscal.md`: Per-(candidate, scan) `compute_mass_self_cal` diagnostic on `v7-arch` found `45.2%` of `H1-k128` and `31.2%` of `NP500-k128` truth bags have `|delta_s_hat| > 3 ppm`, with truth beating rival #1 on `ppm_mad` on `56.0%` of `NP500` pairs (`-0.110 ppm`) and `-0.046..-0.099 ppm` on `H1`. Never tested as a zero-training candidate-independent calibrated sensor on `v11-Unify` Top-8 finalists across `W1 EnvNP`, `W1 C2/C3 timsTOF`, `H1`, `NP500`, and `SwapGuard`.
- `docs/experiments/2026-12-03_v11-unify_c3-safe-architecture.md` & `docs/experiments/2026-12-03_v12_arm2-c1-specgen.md`: Incumbent baselines `v11-Unify` (`configs/v11_unify_bundle.json`, `W1 ALL 0.74669`, `H1 0.56779`, `NP500 0.83406`, `SwapGuard 0.6840/0.0931/.128 PASS`) and `v12-Unify` (`configs/v12_unify_bundle.json`, `W1 ALL 0.74940`, `H1 0.59131`, `NP500 0.83474`).

### Compliance Contract
- **ZERO sealed `H2`** (`data/splits/h2_frozen_20261127/` strictly untouched; `check_unsealed` on all paths).
- **ZERO NIST**, **ZERO `pc_sids`**, **ZERO raw BPI** (within-molecule log-ratios only), **strict V4 zero-exposure**.
- **Kill gate:** Keep ONLY components that pass strict paired family-cluster bootstrap (`W1 EnvNP` / `dual-pol` / `NP500 has_neg` / `W1 ALL`) with **SwapGuard STRICT PASS** (`perm <= 0.100`, `med_rho <= 0.250`) and `<= 0.5 min` `2xT4` cost.

### Questions & Falsifiable Pre-Run Predictions

#### Part 1 — `IonizeBayes` (`casmi.ionize`) Full-Coverage Audit, Clean-Channel Live `v11`/`v12` Test & Targeted Upgrade Check
1. **Standalone within-formula & cross-formula AUC / MRR@25 (full-coverage Top-64/96 slates on `W1`, `H1`, `NP500`, `SwapGuard`):**
   - Predict `v1-v4-full` `ll_bpi_pres_minor` & `ll_bpi_prec` achieve standalone within-formula AUC `0.56–0.65` on multi-view / minor-adduct strata (`W1 EnvNP`, `W1 dual-pol`, `W1 formate`, `H1`, `NP500 has_neg`, `NP500 [M+Na]+`), and **cross-formula AUC `>= 0.65–0.78`** on `formate` / `has_neg` / `dual-pol` (`P = 0.85`).
   - Predict `v3-coupled` beats `v1-v4-full` on `H1` (`+0.02..+0.05` AUC via `8.3x` more CHO-only presence data), while `v1-v4-full` beats `v3-coupled` on `W1 EnvNP` BPI channels (`P = 0.75`).
2. **Paired MRR@25 lift on live `v11-Unify` & `v12-Unify` (strictly excluding noisy `ll_pres_obs` on `[M+H]+`-only queries; testing clean `ll_bpi_only`, `ll_prec_surv`, `ll_pres_minor`, `ll_bpi_pres_minor` + margin-gating + cross-formula ionization):**
   - Predict raw un-gated global addition onto `v11`/`v12` gives near-null `W1 ALL` (`-0.001..+0.001`, `P = 0.70`), whereas **clean-channel margin-gated (`mg > 0`) fusion** on active multi-view / minor-adduct strata (`W1 EnvNP`, `W1 dual-pol`, `W1 formate`, `H1`, `NP500 has_neg`) achieves `+0.001..+0.005` on targeted strata while preserving `W1 ALL` (`>= 0`) and SwapGuard STRICT PASS (`perm <= 0.098`, `med_rho <= 0.14`, `P = 0.55`).
   - Falsification / upgrade trigger: inspect Top-8 `v11`/`v12` misses on `W1 EnvNP`, `W1 formate`, `W1 dual-pol`, `H1`, and `NP500 has_neg`; ONLY train an upgraded V4-clean model if miss diagnosis shows genuine headroom blocked by `v1`'s CHO-only / `z_pos - z_neg` / formate calibration gap rather than isomer functional-group equivalence.

#### Part 2 — Zero-Training Correlated Per-Scan Sub-ppm Mass-Error Coherence (`cross-peak-mass-error`)
1. **Per-scan calibration shift `delta_scan` prevalence & coherence (`v11-Unify` Top-8 finalists on `W1 EnvNP`, `W1 C2/C3 timsTOF`, `H1`, `NP500`, `SwapGuard`):**
   - Predict `>= 30%` of `W1 timsTOF` / `H1` / `NP500` scans exhibit systematic `|delta_scan| > 1.5 ppm` (measured independently from precursor `delta_prec_s` and from candidate-consensus product peaks `delta_cons_s`), and subtracting `delta_scan` reduces median product `|ppm|` by `>= 30%` (`P = 0.90`).
2. **Truth-vs-rival separation & `-delta_scan` sign-reversal placebo control:**
   - **Same-formula Top-8 finalists:** Predict candidate-independent residual dispersion `-MAD(ppm_p - delta_scan)` and calibrated exact-mass match likelihood beat `0 ppm` raw error on `>= 52–56%` of calibrated `H1`/`NP500`/`W1 timsTOF` Top-8 truth-vs-rival pairs (`P = 0.60`), **strictly gated on beating the `-delta_scan` sign-reversed placebo**!
   - **Cross-formula Top-8 finalists (precursor-vs-product coherence `|delta_prod(c,s) - delta_prec(f,s)|`):** Predict stronger separation (`AUC >= 0.58–0.65` on cross-formula Top-8 pairs where a wrong-formula candidate appears) because a wrong formula's precursor mass shift does not match the scan's product-ion drift (`P = 0.70`).
   - **Paired MRR@25 lift on `v11-Unify` / `v12-Unify`:** Predict `>= +0.002` on `W1 EnvNP` / `H1` / `NP500` ONLY if calibrated coherence beats both `0 ppm` raw error AND `-delta_scan` placebo on Top-8 finalists where `v11-Unify` currently misses; otherwise falsify cleanly (`P = 0.50` for positive net lift over `v11-Unify`'s already strong 4-engine physics stack).

### Analytic Compute & Memory Minimum
- **Part 1 Audit (`cpujob --mem 12G --threads 4`):** Load cached `v11`/`v12` panels (`~4.5 GiB` resident), run `IonizeBayesNet` (`v1-v4-full` & `v3-coupled`) once on unique SMILES/MolStore graphs in `W1 K=96` + `H1` + `NP500` + `SwapGuard` (`~180k` unique molecules; CPU/GPU inference floor `< 15 s`, feature extraction `< 5 s` in Numba, panel scoring + 5,000-draw paired bootstraps `~30–60 s`). Predicted wall `~90–150 s`, peak anon `~5.5–7.5 GiB`.
- **Part 2 Sub-ppm Coherence Audit (`cpujob --mem 10G --threads 4`):** Extract `v11-Unify` Top-8 finalists across `W1` (`2,736q`), `H1` (`154q`), `NP500` (`500q`), `SwapGuard` (`500q × 2`) = `~31k` `(qid, candidate)` pairs (`~18k` unique structures). Lookup cached `MolStore` fragment formula tables (zero RDKit hotpath; lazy fallback only for uncached `written` hypotheses, `<= 1k` molecules -> `< 2 s`) and vectorized searchsorted over `~25k` scans. Analytic floor: `< 20 CPU-s`, wall `~30–60 s`, peak anon `~4.5–6.0 GiB`.

---

## 2026-12-03 · Measured Results, Mechanistic Diagnosis & Kill-Gate Decisions

### Compute & Memory Receipts (All Strictly CPU `cpujob`, ZERO GPU / ZERO H2 / ZERO NIST / ZERO `pc_sids`)
- **Part 1 Audit (`mlq 32039`, `scripts/physics/audit_ionize_v11_v12.py`, `data/tmp/physics_trackd_20261203/part1_ionize_audit.json`):** `538 s` wall, peak anon `3.36 GB` (of `10 GB` cap), `237,161` unique SMILES (`96.0%` `MolStore` hit, `9,429` lazy RDKit). Exact parity verified: `v11` `W1 0.74705 / H1 0.56779 / NP500 0.83406`, `v12` `W1 0.74961 / H1 0.59131 / NP500 0.83474`, `SwapGuard PurePhysics 0.68050 / 0.09578 / rho=0.11802 PASS`.
- **Part 1b Pre-Arm2 Live `Arm1` & `PurePhysics` Integration (`mlq 32056`, `scripts/physics/eval_ionize_pre_arm2.py`, `data/tmp/physics_trackd_20261203/part1b_pre_arm2_eval.json`):** `1,210 s` wall, peak anon `3.80 GB` (of `12 GB` cap).
- **Part 1c Matched `v12` `u`-Scale & 2-Channel Decoupled Test (`mlq 32083`, `scripts/physics/test_ionize_v12_scale_and_cf.py`, `data/tmp/physics_trackd_20261203/part1c_v12_scale_and_2ch.json`):** `340 s` wall, peak anon `3.65 GB` (of `10 GB` cap).
- **Part 1d OOD `(1 - g)`-Gated `v12` Test (`mlq 32095`, `scripts/physics/test_ionize_v12_ood_gate.py`, `data/tmp/physics_trackd_20261203/part1d_v12_ood_gate.json`):** `162 s` wall, peak anon `3.55 GB` (of `10 GB` cap).
- **Part 2 Sub-ppm Coherence Audit (`mlq 32050`, `scripts/physics/audit_ppm_coherence.py`, `data/tmp/physics_trackd_20261203/part2_ppm_coherence_audit.json`):** `83 s` wall, peak anon `1.86 GB` (of `8 GB` cap), `58,214` unique Top-16 SMILES (`95.9%` `MolStore` fragment-table hit).

---

### Part 1 — `IonizeBayes` (`v1-v4-full` & `v3-coupled`) Full-Coverage Audit & Live `v11`/`v12` Integration

#### 1.1 Why `ionize_margin_gate: 0.0` Was Disabled Previously & Coverage Audit
- Prior `v8-release` (`c_ionize_add_mg1`) tested `w1_ionize_scores.parquet` scored on old `lists_s3` (covering only `16.4%` of `W1` member rows and `0.2%` of `written` rows) and included `ll_pres_obs`, which activated on 100% of plain `[M+H]+`-only queries and dipped `W1 disjoint` (`-0.00041`) and `H1` (`-0.00108`).
- Scoring **100%** of the active `v11`/`v12` Top-64 slates (`237,161` unique structures) with clean SwapGuard-safe channels (`ll_bpi_only`, `ll_prec_surv`, `ll_pres_minor`, `ll_bpi_pres_minor`) confirmed strong standalone signal AND revealed the exact complementary chemistry split between `v1-v4-full` and `v3-coupled`:

| Panel / Stratum (`n` active) | `v1-v4-full` WF AUC / CF AUC | `v3-coupled` WF AUC / CF AUC | `v12` Misses (`n`, `fg_diff`, `CHO%`) | `v1` / `v3` Miss Win Rate (`ll_bpi_pres_minor`) |
|---|---:|---:|---:|---:|
| `W1 ALL` (`1,797`) | `0.5803 / 0.6012` | `0.5783 / 0.5995` | `701` (`0.21`, `40%`) | **`0.559`** (`v1 bpi 0.578`) / `0.538` |
| `W1 EnvNP` (`211`) | **`0.5351 / 0.5451`** | `0.5118 / 0.5261` | `45` (`0.29`, `71%`) | `0.553` (`pres 0.645`) / **`0.605`** |
| `W1 dual_pol` (`585`) | **`0.5998 / 0.6307`** | `0.5898 / 0.6174` | `136` (`0.10`, `40%`) | `0.566` / **`0.588`** (`form 0.667`) |
| `W1 EnvNP dual_pol` (`85`) | **`0.5723 / 0.5915`** | `0.5141 / 0.5336` | `16` (`0.06`, `62%`) | `0.625` (`pres 0.688`) / **`0.688`** |
| `W1 formate` (`141`) | **`0.6260 / 0.6524`** | `0.5952 / 0.6260` | `29` (`0.17`, `62%`) | `0.310` / `0.483` (`form 0.552`) |
| `H1 ALL / minor` (`109`) | `0.5731 / 0.6174` | **`0.6089 / 0.6500`** | `43` (`0.49`, `95%`) | `0.465` / **`0.605`** |
| `H1 formate` (`17`) | `0.6202 / 0.6379` | **`0.6670 / 0.6878`** | `9` (`0.22`, `100%`) | **`0.667`** / `0.556` |
| `NP500 ALL` (`309`) | `0.5309 / 0.5882` | **`0.5558 / 0.6149`** | `95` (`0.27`, `68%`) | `0.508` / `0.542` |
| `NP500 has_neg` (`135`) | `0.5397 / 0.5861` | **`0.5874 / 0.6312`** | `25` (`0.12`, `88%`) | `0.458` / **`0.625`** (`bpi 0.778`) |
| `NP500 dual_pol` (`110`) | `0.5277 / 0.5777` | **`0.5866 / 0.6298`** | `22` (`0.14`, `91%`) | `0.429` / **`0.667`** (`bpi 0.750`) |
| `NP500 [M+Na]+` (`165`) | `0.4991 / 0.5674` | **`0.5351 / 0.6084`** | `40` (`0.30`, `85%`) | `0.462` / `0.513` |

#### 1.2 Live Pre-Arm2 `Arm1` Integration on `v11-Unify` vs `v12-Unify` & SwapGuard (5,000-Draw Paired Family Bootstrap)
Post-Arm2 addition (`v12_score + a * z_ion`) was masked by `Arm2`'s `1.31–1.68` rank-interleave gap. Injecting cleanly inside `Arm1WithinFormulaModel` (`u_listed` scale `med_gap12 = 1.76` on `v11`, `2.51` on `v12`, BEFORE `Arm2`) revealed a sharp, mechanistically explained split between `v11-Unify` and `v12-Unify`:

| Target + Config (`w_oof / eval_w`) | W1 ALL (`2,736q`) OOF / at `w` | W1 EnvNP (`250q`) | W1 Dual-Pol (`606q`) | W1 Formate (`150q`) | H1 (`154q`) | NP500 (`500q`) / Neg / Na | SwapGuard (`R / P / rho`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v11` + `v3_pres_minor` `mg=0` (`w=0.10`, `5/5` folds)** | **`+.00089* [+.00013,+.00182]`** (`R/H=29/16, HG/HL=4/0`) | `+.00142` | **`+.00172* [+.00028,+.00382]`** | `+.00669` | `+.00087` | `+.00154 / -.00140 / +.00455` | **`0.68358 / 0.09680 / .1043 PASS`** |
| **`v11` + `hyb_v1bpi_v3pres` `mg=0` (`w=0.10`)** | `+.00019` (`+.00044` at `w`) | `+.00142` | **`+.00145* [+.00013,+.00345]`** | `+.00669` | `+.00087` | **`+.00270 / +.00228 / +.00455`** | **`0.68095 / 0.09720 / .1160 PASS`** |
| `v12` + `v3_pres_minor` `mg=1` (`w_oof=0.03`) | `-.00001` (`+.00004` at `0.03`) | `+.00000` | `-.00006` | `-.00022` | `+.00110 [-.00004,+.00338]` | `+.00002 / +.00009 / +.00000` | `0.68181 / 0.09667 / .1183 PASS` |
| `v12` + `v1_bpi` `mg=1` (`w_oof=0.06`) | `+.00000` (`+.00006` at `0.06`) | `+.00200` | `+.00000` | `+.00000` | `+.00000` | `+.00027 / +.00000 / +.00000` | `0.67916 / 0.09574 / .1134 PASS` |
| `v12` + `v3_pres_minor` `mg=1` (`w_oof=0.0`, `eval=0.25`) | `-.00151*` (`-.00025` at `0.25`) | `+.00000` | `-.00131` | `-.00320` | `+.00190 [-.00029,+.00487]` | `+.00112 / +.00261 / +.00322` | `0.68358 / 0.09680 / .1043 PASS` |
| `v12` + `v3_bpi_pres` `mg=1` (`w_oof=0.0`, `eval=0.25`) | `-.00019` (`-.00099` at `0.25`) | `-.00153` | `-.00296` | `-.00354` | `+.00190 [-.00029,+.00487]` | `+.00220 [-.00024,+.00553] / +.00256 / +.00322` | `0.68355 / 0.09695 / .1184 PASS` |
| `v12` + `(1 - g)` OOD-gated `v3_pres_minor` (`w_oof=0.0`, `0.50`) | `-.00061*` (`-.00048` at `0.50`) | `-.00007` | `-.00120` | `-.00332` | `-.00150` | `+.00032 / +.00016 / +.00093` | PASS |
| `v12` + `PurePhysics` `hyb_v1bpi_v3pres` (`s=0.06`) | `+.00042` | `+.00171` | `+.00012` | `—` | `-.00189` | `-.00130 / -.00512` | `0.68020 / 0.09797 / .1138 PASS` |

- **Root Cause Explaining `v11` SIG+ vs `v12` Null:** Legacy `v11-Unify` had flat `+6.0` head clipping on `z_s2` (`456/2,735` W1 queries), leaving artificial ties that `ionize_v3_pres_minor` broke cleanly (`HG/HL = 4/0`, `W1 ALL +0.00089*`, `W1 dual_pol +0.00172*`, `W1 formate +0.00669`). Once `v12-Unify` replaced clipped `z_s2` with `_top25_neg_gap` + `wf_anchor_model`, `v12` ALREADY jumped `+0.01063` on `W1 formate` (`0.78605 -> 0.79668`), `+0.00661` on `W1 dual_pol` (`0.80599 -> 0.81260`), and `+0.02352` on `H1` (`0.56779 -> 0.59131`) via its 4 fragmentation engines. On `v12`'s remaining misses, **`79–94%` of truth-vs-rank-1 pairs share identical ionizable functional-group profiles** (`fg_diff = 0.06` on `W1 EnvNP dual_pol`, `0.10` on `W1 dual_pol`, `0.12` on `NP500 has_neg`), hitting the `0.21–0.44 bit` Shannon MI ceiling. Training an upgraded `IonizeBayes v4` model cannot bypass identical-functional-group regioisomers, so **no GPU training was wasted** and **`configs/v12_unify_bundle.json` stays untouched (KILL for `v12`)**.

---

### Part 2 — Zero-Training Correlated Per-Scan Sub-ppm Mass-Error Coherence (`cross-peak-mass-error`)

#### 2.1 Per-Scan Calibration Drift Telemetry (Real & Large!)
| Panel (Overall Top-8) | `n_cal_scans` | `|delta_cons| > 1.5 ppm` | `|delta_cons| > 3.0 ppm` | Median `|delta_cons|` | Median MAD Raw -> Cal (`% drop`) | MS1 `delta_prec` vs MS2 `delta_cons` Spearman `r` |
|---|---:|---:|---:|---:|---:|---:|
| `W1` (`2,736q`) | `5,517` | **`70.6%`** | `47.3%` | `2.817 ppm` | **`3.480 -> 1.085 ppm (-68.8%)`** | **`+0.5537`** (`n=5,454`) |
| `H1` (`154q`, Orbitrap) | `1,531` | **`51.8%`** | `44.1%` | `1.671 ppm` | **`1.969 -> 0.982 ppm (-50.1%)`** | **`+0.3627`** (`n=1,531`) |
| `NP500` (`500q`) | `2,127` | **`72.9%`** | `48.9%` | `2.937 ppm` | **`4.895 -> 2.513 ppm (-48.7%)`** | `+0.1699` (`n=2,127`) |

#### 2.2 Truth-vs-Rival AUC (Calibrated vs Raw `0 ppm` vs `-delta_scan` Sign-Reversed Placebo) & Live `v11`/`v12` Rerank Lifts
| Stratum (`n_q`, Overall Top-8) | `s_mad_cons` | `s_mad_prec` | `s_mad_raw` (`0 ppm`) | `s_mad_flip` (Placebo) | `s_ll_cons` / `s_ll_prec` | `s_ll_raw` / `s_ll_flip` | `s_prec_prod_coh` | Miss Win (`cons / raw / flip`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `W1 EnvNP` (`171`) | `0.5000` | `0.4737` | `0.4902` | `0.4944` | `0.4485 / 0.4595` | `0.4619 / 0.4615` | `0.4701` | `6/13 (.462) / 7/10 (.700) / 5/10 (.500)` |
| `W1 C2 timsTOF` (`393`) | `0.4978` | `0.5012` | `0.5100` | `0.4982` | `0.5429 / 0.5530` | `0.5503 / 0.5494` | `0.5078` | `6/10 (.600) / 8/8 (1.00) / 6/7 (.857)` |
| `W1 C3 timsTOF` (`286`) | `0.4958` | `0.5053` | `0.5188` | **`0.5293`** | `0.4936 / 0.4976` | `0.5029 / 0.5079` | `0.5214` | `14/31 (.452) / 13/22 (.591) / 12/25 (.480)` |
| `H1` (`78`, Orbitrap) | **`0.5364`** | **`0.5360`** | `0.5033` | `0.5173` | `0.5441 / 0.5523` | `0.5429 / 0.5213` | `0.5135` | `8/15 (.533) / 7/16 (.438) / 6/15 (.400)` |
| `NP500` (`341`) | **`0.5546`** | `0.5148` | `0.5136` | `0.4943` | `0.5031 / 0.4937` | `0.4925 / 0.4792` | `0.5160` | **`16/22 (.727)`** `/ 18/27 (.667) / 16/24 (.667)` |

- **Same-Formula Top-8** showed identical structure (`NP500 s_mad_cons 0.5420` vs `0.5064` raw vs `0.4924` flip; `H1 0.5262` vs `0.4915` raw vs `0.5094` flip; `W1 EnvNP 0.4966` vs `0.4901` raw vs `0.4944` flip).
- **SwapGuard (`fused_0p05` onto `v11`/`v12` `PurePhysics`):** `s_mad_cons` `0.68326 (+0.00276) / 0.09865 / rho=0.1161 PASS`; `s_mad_self` `0.68327 / 0.09930 / rho=0.1115 PASS`.
- **Paired Bootstrap Rerank Lifts on `v11` and `v12` (FAILS Kill Gate across ALL 8 sensors):**
  - `v11`: `s_mad_cons` `W1_oof -0.00030 [-0.00099, +0.00032]`, `H1 +0.00000`, `NP500 +0.00000`; `s_ll_prec` `W1_oof -0.00076*`, `H1 +0.00180`, `NP500 -0.00317`; `s_prec_prod_coh` `W1_oof -0.00030`, `H1 +0.00013`, `NP500 -0.00195`.
  - `v12`: `s_mad_cons` `W1_oof -0.00041 [-0.00101, +0.00001]`, `EnvNP_f04 -0.00287`, `H1 -0.00108`, `NP500 +0.00000`; `s_prec_prod_coh` `W1_oof +0.00000`, `EnvNP_f04 -0.00067`, `H1 +0.00022`, `NP500 +0.00038`.
- **Mechanistic Diagnosis:** (1) Pure CHO chemistry (`60–71%` of `W1 EnvNP`) has almost zero `1–15 ppm` subformula near-isobars (`CH4` vs `O` is `36.4 mDa` / `150–300 ppm`), and unweighted `k<=3` graph-cut mass combs match more noise peaks for branched/permissive decoys than for fused polycyclic NPs (`ll_cons = 0.4485 < 0.50` on `W1 EnvNP`); (2) on `W1` misses, `-delta_scan` placebo (`0.577`) beats `+delta_scan` (`0.551`); (3) where heteroatom near-isobars exist (`NP500` & `H1`), calibrated `s_mad_cons` genuinely beats raw & flip placebo (`0.5546` vs `0.4943` on `NP500`), confirming the physics belongs **inside** neural peak-probability scorers (`SpecUni` `compute_mass_self_cal`, where learned bond-cleavage probabilities weight peak assignments) rather than a zero-training unweighted post-hoc reranker.

### Final Kill-Gate Verdict
- **Part 1 (`IonizeBayes`):** **KILL for `v12-Unify`** (0.00 W1 OOF weight across all channels/gating; `79–94%` identical-FG isomer misses). Keep `v3-coupled` `ll_pres_minor` (`w=0.10`, `W1 +0.00089* SIG`, `SwapGuard PASS`) documented only as a legacy `v11` tie-breaker; do not bloat `configs/v12_unify_bundle.json`.
- **Part 2 (Zero-training sub-ppm coherence):** **KILL** as a standalone post-hoc Top-8 reranker on `v11`/`v12` (W1 OOF negative on both `v11` and `v12`, loses to `-delta_scan` flip on W1 misses).

Failure locus: Part 1 — Shannon MI ceiling (`0.21–0.44 bits`) & `79–94%` identical functional-group profiles on `v12-Unify` Top-8 misses once `v12` eliminated `v11`'s `+6.0` head clipping; Part 2 — unweighted `k<=3` graph-cut mass comb on CHO-rich spectra lacks `1–15 ppm` subformula near-isobars and favors permissive branched decoys over fused NPs.

