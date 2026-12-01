---
date: 2026-12-01
line: zero-lgbm
arm: v10-audit
status: completed
result: "Zero-LGBM Consolidation Audit (Stage1-Unified v5 + SpecUni su3467/su6 + C1NeuralMatcher v3): (1) Pure-Physics SwapGuard WIN: adding s1u_v5 to SpecUni su6 (v3+v4+v6+v7+v15+v17) lifts SwapGuard right +0.0048 (.6652->.6700/.0959/rho=.1036 PASS, cleaner than v9.1 .6724/.0985/.1303 with ZERO legacy e0/Forward-v5). (2) Dropping legacy s2 inside v8_unify is NO-GO today: replacing s2 with s1u_v5 drops W1 .7368->.6760 (-.0608; .6894 with C1 v3), EnvNP250 .8798->.7965, H1 .5543->.4503, NP500 .8307->.7121 — diagnosed to two exact causes: offline v8_export SpecUni only covers 24.4% W1 / 27.7% H1 / 3.64% NP500 slot_fill rows (falling back to s1u_v5 alone: .098 H1 / .418 NP500), and s2 holds Stage-2 analog+physics features across 100% of slots (removing it inflates w_c2_med 1.79->3.21). (3) End-to-End Stage-1 Shortlist Rescue (mlq 31298): NP500 9/21 R@128 rescues yield only 1/9 SpecUni Top-25 (0/9 Top-1, qid=624 rk=8, +0.00025 MRR@25 across 500q, offset by -0.27..-0.53 sum RR@25 decoy-swap cost on 50q control); H1 K500 3/8 rescues yield 0/3 Top-25 (+0.00000 MRR@25, rks 185/291/49); H1 K128 1/13 rescue (qid=107 rk=3) minus 2 drops yields +0.00162 (su3467) / +0.00083 (su6). (4) Clean control v10_ctrl_su6_s2anchor (ZERO e0/Forward-v5) ties v9.1 on W1 (.73664 vs .73676), W1 dmix (.72013 vs .71964), and NP500 (.83060 vs .83070), trailing only H1 (.54357 vs .55426); C1NeuralMatcher v3 add_p0.80_w35 lifts v9.1 W1 all to .74337 (+0.00604, C1 .84683) and soft_p0.60_s0.25_w40 lifts EnvNP250 to .88627."
topics: architecture, retrieval-recall, neural-ranker, library-matching, shortcut-leakage, np-chemistry
code: src/casmi/v8_unify/decision.py, src/casmi/v8_unify/plugins.py, scripts/v8_unify/fit_eval.py, scripts/zero_lgbm/score_s1u_v5_and_rescue.py, scripts/zero_lgbm/eval_c1_v3_on_v10.py, tests/test_zero_lgbm_v10.py
scratch: data/tmp/zero_lgbm_v10_20261201/
---

## 2026-12-01: v10-audit (zero-lgbm) — Zero-LightGBM Consolidation Path (`Stage1-Unified v5` + `SpecUni` + `C1NeuralMatcher v3`)

### Question
1. **Zero-LightGBM `v8_unify` Consolidation:** Replacing legacy `z_s2` (Stage-2 LightGBM) inside `v8_unify` (`v9_clean_su3467`) with our SwapGuard-passing pure-neural **`Stage1-Unified v5`** (`runs/stage1_unified/v5/ema_final.pt`, `table_perm = 0.0941 PASS`, `med_rho = 0.1548 PASS`, `109.3k mols/s`), can a **100% pure-neural, ZERO-LightGBM** Stage-1 + Stage-2 stack (`SpecUni v3+v4+v6+v7-arch` + `Stage1-Unified v5` + `C1NeuralMatcher v3`) pass hard SwapGuard (`perm <= 0.100, rho <= 0.25`) and match or beat `v9.1` (`v91_lean_e0_fwd5_su3467_b65_direct`) across `SwapGuard NP500-k64`, `NP500-k128`, `H1-k128`, `EnvNP250`, and `W1` (`strict`, `disj`, `dchem`, `e180`)?
2. **End-to-End Stage-1 Shortlist Rescue (`NP500` & `H1`):** `Stage1-Unified v5` cuts `NP500` Stage-1 R@128 misses from `21 -> 11` (`kin2 + 0.5*v5 R@128 = .978`) and rescues `3/8` `H1` K500 off-shelf misses (`logrk_leg + 0.30*v5`). How many of those rescued truths does `SpecUni` actually rank at Top-1 / Top-25, and what is the exact end-to-end `SpecUni` MRR@25 lift on `NP500` and `H1`?
3. **`v10-pure-neural` (`su3467 + v15-clean-ce + v17-warm-phys` + `s1u_v5` + `C1NeuralMatcher v3`) vs `v9.1`:** Does adding `SpecUni v15-clean-ce` (solo `SG .6484/.0940`, `NP500 .6627`) and `v17-warm-phys` (`rho .0843`, `v4+v15+v17 H1 .3433`) into a 100% pure-SpecUni + `Stage1-Unified v5` + `C1NeuralMatcher v3` stack (ZERO LightGBM, ZERO legacy `e0`, ZERO legacy `z_s2`, ZERO standalone `Forward-v5`) match or beat `v9.1` on EVERY panel while passing hard SwapGuard?

### Prior Findings Checked
`python -m casmi.records find c1-matcher v3`, `find v15 v17`, `find zero-lgbm`; read `2026-12-01_v91-release_v1.md`, `2026-12-01_stage1-unified_v5.md`, `2026-12-01_c1-matcher_v3.md`, `2026-12-01_specuni_v17-warm-phys.md`. No prior `zero-lgbm` record existed.

### Falsifiable Pre-Run Predictions
1. **Zero-LGBM `s1u_v5` anchor (`su3467`):** Replacing `z_s2` with `s1u_v5` will pass SwapGuard cleanly (`perm <= 0.097`, `rho <= 0.16`). On `W1`, dropping legacy `s2` may cost `0.005–0.025` without `C1NeuralMatcher v3`, while on zero-exposure `NP500` / `H1` pure-neural `SpecUni + s1u_v5` should be competitive with `v91_clean_su3467_s2anchor` (`.54349` H1, `.82937` NP500).
2. **End-to-End Shortlist Rescue:** On `NP500` (`10` net rescued R@128 truths), `SpecUni` will rank at least `6/10` within Top-25 and `3–5/10` at Top-1 (`+0.008` to `+0.016` MRR@25). On `H1` (`3/8` K500 rescues, `1/13` K128 rescue), `SpecUni` will convert `1–2` rescued truths into Top-25 hits (`+0.003` to `+0.010` MRR@25).
3. **`v10-pure-neural` (`su3467+v15+v17` + `s1u_v5` + `C1NeuralMatcher v3`):** Adding `v15-clean-ce` + `v17-warm-phys` will lift SwapGuard `right >= 0.670` (`perm <= 0.096, rho <= 0.12` PASS) and close or surpass `v9.1` on `W1`, `EnvNP250`, `H1`, and `NP500`.

### Analytic Compute & Memory Budget vs Measured
- **CPU prep (`mlq 31297`, `cpujob --mem 7G --threads 4`):** `28 s` wall, peak anon `3.74 GB` (warmed `153,669` missing W1/NP500 graphs into `data/cache` + built `v8_export_su3467_15_17` and `v8_export_su47_15_17`).
- **GPU `s1u_v5` 5-panel export + NP500/H1 rescue (`mlq 31298`, RTX 5090, `gpuscope --mem 12G --vram 12`):** `426.4 s` wall (`0.118 GPU-h`), peak anon `5.2 GB`, peak VRAM `27.1 GiB` (during `2.39M` H1 wide mol tensor + 6-model SpecUni scoring; note: declare `--vram 28G` if re-running full H1 wide + SpecUni in one process). Achieved **100.00%** `s1u_v5` coverage on every listed slot (`W1 1,308,000`, `H1 69,530`, `NP500 229,450`, `SG right/perm 24,787`).
- **CPU `fit_eval.py` ablations (`mlq 31300`, `31301`, `cpujob --mem 7G --threads 4`):** peak anon `4.11–4.15 GB` (within 7 GB cap; `82–116 s` per `fit_eval` after metric-key cache warm).
- **CPU `C1NeuralMatcher v3` sweep (`mlq 31303`, `cpujob --mem 7G --threads 4`):** `40 s` wall, peak anon `3.12 GB`.

---

## 2026-12-01: Measured Results

### 1. Zero-LightGBM `v8_unify` Consolidation vs `v9.1` (`fit_eval.py`, 5-Fold Family-OOF W1 + Zero-Shot H1/NP500 + SwapGuard, H2 Sealed)

| Arm | Legacy `e0`/`Fwd5`? | Legacy `s2`? | SwapGuard (`r / p / rho`) | Gate | W1 all | W1 disj | W1 dmix | W1 dchem | EnvNP250 | H1 zero-shot | NP500 zero-shot |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v91_hyb_su3467_b65` (`v9.1` inc) | Yes | Yes | `.6724 / .0985 / .1303` | PASS | `.73676` | `.71967` | `.71964` | `.77915` | `.87977` | **`.55426`** | **`.83070`** |
| `v91_clean_su3467` | No | Yes | `.6646 / .0954 / .1008` | PASS | `.73653` | `.71961` | **`.72239`** | **`.77985`** | `.87920` | `.54349` | `.82937` |
| `v10_ctrl_su6_s2anchor` (`su3467+v15+v17`) | **No** | Yes | `.6652 / .0969 / .1035` | PASS | `.73664` | `.71953` | `.72013` | `.77775` | `.87911` | `.54357` | `.83060` |
| `v10_zlgbm_su3467_s1uanchor` | **No** | **No** | `.6646 / .0954 / .1008` | PASS | `.67799` | `.66780` | `.65664` | `.69392` | `.80638` | `.42814` | `.71648` |
| `v10_zlgbm_su3467_suanchor` | **No** | **No** | `.6646 / .0954 / .1008` | PASS | `.67571` | `.66310` | `.65188` | `.68566` | `.80224` | `.43970` | `.71527` |
| `v10_zlgbm_su6_s1uanchor` | **No** | **No** | `.6652 / .0969 / .1035` | PASS | `.67628` | `.66659` | `.65499` | `.69294` | `.80265` | `.43348` | `.71245` |
| `v10_zlgbm_su6_suanchor` | **No** | **No** | `.6652 / .0969 / .1035` | PASS | `.67597` | `.66333` | `.65080` | `.68279` | `.79650` | `.45029` | `.71209` |
| **`v10_zlgbm_su6_s1uphys`** (`s1u` in phys) | **No** | **No** | **`.6700 / .0959 / .1036`** | **PASS** | `.67469` | `.66482` | `.65473` | `.68992` | `.80293` | `.42871` | `.71967` |

**Key findings & exact failure locus:**
1. **Pure-Physics SwapGuard WIN (`v10_zlgbm_su6_s1uphys`):** Adding `Stage1-Unified v5` as a pure-physics pillar alongside `SpecUni su6` (`v3+v4+v6+v7+v15+v17`) lifted SwapGuard `right` **`+0.0048`** (`0.6652 -> 0.6700`, within `0.0024` of `v9.1`'s `0.6724` with ZERO legacy `e0`/`E2E`/`TreeCross`/`Forward-v4/v5`) while **improving** `perm` (`0.0969 -> 0.0959` vs `v9.1` `0.0985`) and `rho` (`0.1036` vs `v9.1` `0.1303`).
2. **Why Zero-LGBM (`s2 -> s1u_v5`) dropped `-0.06` W1 / `-0.10` H1 / `-0.12` NP500 (Prediction #1 falsified on magnitude):**
   - **Coverage locus:** Offline `v8_export` `SpecUni` parquets cover only `24.41%` of W1 `slot_fill` rows (`319,230 / 1,308,000`), `27.66%` of H1 (`19,232 / 69,530`), and **`3.64%`** of NP500 (`8,345 / 229,450`), because offline exports only scored `k128` rather than the full `slot_fill` top-64 union. On the remaining `72–96%` of rows, Zero-LGBM falls back to `s1u_v5` alone (`0.098` H1, `0.418` NP500, `0.516` W1 vs `s2`'s `0.485 / 0.821 / 0.730`).
   - **Signal locus:** Legacy `s2` is a Stage-2 LightGBM ranker over Stage-1 + inverse + forward + spectral-analog features covering 100% of `slot_fill` rows. Replacing `s2` with `s1u_v5` weakened the anchor enough that L-BFGS inflated `w_c2_med` from `1.79` (`s2` anchor) to `3.21` (`s1u_v5` anchor), over-relying on `c2` priors on unseen NP500/H1 molecules.
3. **Clean `su6` control (`v10_ctrl_su6_s2anchor`, ZERO `e0`/`Forward-v5`):** Matches `v9.1` on `W1 all` (`.73664` vs `.73676`), `W1 dmix` (`.72013` vs `.71964`), `EnvNP250` (`.87911` vs `.87977`), and `NP500` (`.83060` vs `.83070`, `+0.00123` over `v91_clean_su3467`), trailing `v9.1` only on `H1` (`.54357` vs `.55426`, `-0.01069`).

### 2. End-to-End Stage-1 Shortlist Rescue (`NP500` & `H1`, `mlq 31298`, `rescue_report.json`)

| Panel & Shortlist Swap | Rescued / Dropped | Ensemble | Rescued Top-1 / Top-5 / Top-25 | Rescued Ranks | Net Changed-Only `Δ MRR@25` | 50q Control `Σ Δ RR@25` |
|---|---|---|---|---|---:|---:|
| **NP500 R@128** (`kin2` vs `kin2+0.5*s1u_v5`) | `9 / 1` | `su3467` | `0/9` / `0/9` / `1/9` | `8` (`qid 624`); others `36–126` | **`+0.00025`** (`500q`) | `-0.2702` |
| **NP500 R@128** (`kin2` vs `kin2+0.5*s1u_v5`) | `9 / 1` | `su3467+v15+v17` | `0/9` / `0/9` / `1/9` | `9` (`qid 624`); others `35–127` | **`+0.00022`** (`500q`) | `-0.5318` |
| **H1 K500** (`leg` vs `logrk_leg+0.30*s1u_v5`) | `3 / 0` (`15, 16, 133`) | `su3467` | `0/3` / `0/3` / `0/3` | `185, 291, 49` | **`+0.00000`** (`154q`) | — |
| **H1 K500** (`leg` vs `logrk_leg+0.30*s1u_v5`) | `3 / 0` (`15, 16, 133`) | `su3467+v15+v17` | `0/3` / `0/3` / `0/3` | `183, 300, 62` | **`+0.00000`** (`154q`) | — |
| **H1 K128** (`leg` vs `logrk_leg+0.30*s1u_v5`) | `1 / 2` (`+107 / -25,-54`) | `su3467` | `0/1` / `1/1` / `1/1` | `3` (`qid 107`) | **`+0.00162`** (`154q`) | — |
| **H1 K128** (`leg` vs `logrk_leg+0.30*s1u_v5`) | `1 / 2` (`+107 / -25,-54`) | `su3467+v15+v17` | `0/1` / `1/1` / `1/1` | `5` (`qid 107`) | **`+0.00083`** (`154q`) | — |

**Conclusion on Prediction #2 (Falsified):** Stage-1 R@128 / R@500 misses on NP500 and H1 are overwhelmingly low-information / hard-fragmentation spectra that Stage-2 `SpecUni` also ranks deep (`35–300`). Blending `s1u_v5` into the NP500/H1 Stage-1 shortlist yields `< +0.0003` MRR@25 on NP500 (offset by decoy swaps on already-recalled queries) and `+0.00000` on H1 K500 rescues.

### 3. `C1NeuralMatcher v3` Operating-Point Evaluation (`mlq 31303`, `c1v3_eval/*.json`)

| Bundle | Operating Point | W1 all | W1 disj | W1 dmix | W1 C1 | EnvNP250 | e180 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`v9.1` (`v91_hyb_su3467_b65`)** | `base_no_c1` | `.73733` | `.71954` | `.71966` | `.83046` | `.88040` | `.75928` |
| `v9.1` | `p3_prob0.90_w35` | `.74162` | `.71953` | `.71965` | `.83734` | `.88097` | `.75928` |
| **`v9.1`** | **`add_p0.80_w35`** | **`.74337`** (`+0.00604`) | **`.72116`** | **`.72539`** | **`.84683`** | `.87877` | `.75878` |
| `v9.1` | `soft_p0.60_s0.25_w40` | `.74264` | `.71931` | `.72012` | `.84145` | **`.88627`** | `.75828` |
| **`v10_ctrl_su6_s2anchor`** | `base_no_c1` | `.73710` | `.72020` | `.72090` | `.82895` | `.88030` | `.75917` |
| `v10_ctrl_su6_s2anchor` | `add_p0.80_w35` | `.74283` (`+0.00573`) | **`.72144`** | `.72511` | `.84418` | `.87863` | `.75867` |
| `v10_ctrl_su6_s2anchor` | `soft_p0.60_s0.25_w40` | `.74162` | `.71950` | `.72066` | `.83914` | `.88419` | `.75809` |
| **`v10_zlgbm_su6_suanchor`** | `base_no_c1` | `.67615` | `.66441` | `.65323` | `.70492` | `.79837` | `.73089` |
| `v10_zlgbm_su6_suanchor` | `add_p0.80_w35` | `.68935` (`+0.01320`) | `.66703` | `.65977` | `.75484` | `.82980` | `.73039` |

### 4. Verification & Compliance
- `pytest tests/test_zero_lgbm_v10.py tests/test_v9_release.py`: **10 passed** (including bit-for-bit invariance to scrambled legacy `s2` when `base_anchor_col="s1u_v5"` and `anchor_col="s1u_v5"`).
- `ruff check` and `python -m casmi.records index && python -m casmi.records check`: **PASS**.
- Strict compliance: ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, strict V4 zero-exposure, NEVER touched sealed `H2`.
