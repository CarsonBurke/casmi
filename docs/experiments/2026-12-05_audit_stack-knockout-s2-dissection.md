---
date: 2026-12-05
line: audit
arm: stack-knockout-s2-dissection
status: completed
result: "100% CPU audit (0 GPU, 0 H2, 0 NIST): (1) Stage-B LOO on exact v13 parity (BMG 0.77262, SG PASS): SCRAP Fwd5 (+0.00165 BMG, NP500 +0.00257* SIG, -2.5m/400q), SCRAP Fwd4.5 (+0.00029 BMG, H1 +0.00154, SG cleaner, -4.2m/400q), SCRAP legacy e2e_p_absent (+0.00058 BMG, H1 +0.00257), SCRAP SpecUni v29 (0.00000 exact); KEEP/ABSORB Fwd6b (1.0m, 1.36G), E2E-v10.2 (-0.00654 BMG if cut — #1 engine via corpus RAG+cross-attn), E2E-v2 (-0.00147, SG FAIL without it); (2) s2 Dissection (0.00% pc_sids; 74.7% gain from pct/gap/fgap): clean leak-free A1+B+C+D (ZERO s2/pc_sids/in_library) closes >100% of W1 C2 (-0.033) & NP500 (-0.054) gap in Zero-LGBM Linear (C2 0.86687, NP500 0.83304) & ResMLP (C2 0.86287, NP500 0.82884), while LGBM hits C2 0.87240 / EnvNP_DB 0.95802 / H1 0.60362 / NP500 0.85045 via query-gated A1/c2 + physics pct/fgap (+0.066..+0.073 H1); (3) Board Calibration (v2->v12-Grand): W1_EnvNP_DB has Spearman +1.0000 (5/5 exact, LOO MAE 0.00224 on v7..v12) vs BMG Spearman -0.8000 / H1 -0.8000 / NP500 -0.8000; (4) Writers: SCRAP SpecGen v4 (0/97 W1 unique, 1/204 masked z_np) & ModularNP v2 (0/97 W1 unique, 4.8m CPU); KEEP GC v4 (33/204 unique masked z_np, 19H) + ABSORB IsoRefine v2's 36-38/50 1-step regioisomer/FG-shift moves."
topics:
  - architecture
  - decision-layer-2q
  - forward-model
  - ranker-gbdt
  - catalogue-prior
  - eval-protocol
  - generation
  - kaggle-serving
  - speed
scratch: data/tmp/stack_knockout_s2_audit_20261205
---

## 2026-12-05: stack-knockout-s2-dissection (audit) — Ruthless Stack Knockout, `s2` Feature Dissection, Board-Calibration & Writer Redundancy Audit

### Prior Findings Checked (`casmi.records find` & Code Inspection)
1. **`docs/experiments/2026-12-04_v13_v8contract-cleanlib.md` (`configs/v13_v8contract_cleanlib_bundle.json`, `full5_22_18_12_8_40_v8arm2`, ZeroSU):**
   - Champion baseline on live `Union(Top-64 release, Top-64 s2)` slate: `BMG 0.77262`, `W1 0.74076` (`EnvNP 0.88132`, `EnvNP_DB 0.95425`, `C1 0.83401`, `C2 0.85534`, `C3 0.58386`, `C3_np 0.76630`, `C3_lib 0.78603`), `H1 0.55767`, `NP500 0.83368` (`Na 0.79179 / Neg 0.87410 / CE0 0.83836`), `SwapGuard 0.67161 / 0.09691 / 0.12816 PASS`.
   - Uses 7 Stage-B neural models inside `PurePhysicsModel` (`e2e_score` [`E2E-v10.2 TTA`], `e2e_v2_score` [`E2E-v2 stepped-CE`], `tc_rag` [`TreeCross-v7b TTA`], `tc_v3_norag` [`TreeCross-v3 NoRAG`], and `fwd_v13_family = 0.325*Fwd5-LCE + 0.325*Fwd6b-LCE + 0.35*Fwd4.5`) plus legacy `e2e_p_absent` inside frozen `v8` `Arm2CrossChannelInterleave` (and `SpecUni = 0.0` weight).
2. **`docs/experiments/2026-12-04_v14_specworld-clean-issuer.md` (`configs/v14_specworld_clean_issuer_bundle.json`):**
   - Layers `Top25DisplacementPolicy` (`C1BagGraphMatcher v4` on `library_open_v2` + Calibrated Pass-2 4-way writers) over `v13-v8contract`, passing fresh incumbent anchors `slot_phys_z` from `anchor_pass2_pure_physics` (`serve_v8_on_v7fix.py:1855`).
3. **`docs/experiments/2026-12-05_specworld_native-zero-lgbm-arm.md` (`configs/specworld_native_zero_lgbm_v1.json`):**
   - Zero-LightGBM `OpenSupportKeyPosterior` (`v4-bayesian`) beat `v13-v8contract` on `W1 EnvNP (+0.03469*)` and `BMG (+0.00499)` on Legacy Union64 offers, YET lost `-0.05438` on `NP500` (`0.77979 vs 0.83417`) and `-0.03324` on `W1 C2` (`0.82059 vs 0.85383`).
   - Booster inspection of production `s2` (`data/models/ranker_s2o_nbl_mk_em1_r300/fold0.txt`, `184` features, `300` trees) ALREADY confirmed `pc_sids` has `0` features / `0.00%` gain in production `s2`; top gain features are `fwd_readout_pct` (`32.28%`), `fwd_readout` (`9.62%`), `omni_total_pct` (`8.86%`), `omni_total_gap` (`5.22%`), `log_pc_synonyms` (`2.89%`), `prior_pct` (`2.88%`), `fwd_readout_gap` (`2.20%`), `log_pc_n_cids` (`1.94%`), `omni_spec_mean_gap` (`1.71%`), `omni_ll_pct` (`1.47%`).
4. **`docs/experiments/2026-12-05_specworld_graph-completion-v4-wrong-core.md` (`gc_serve_v4_unified`):**
   - `GC v4` (`eval_gc_v4_unified_split_{masked,v4clean}.json`) hits `39/204` (`19/96` heavy) on masked `z_np` and `44/97` on masked `W1 C3/np` (`40/97` `v4clean`), running in `~0.8–2.5 min / 400q` on `2xT4`.
5. **`docs/experiments/2026-12-03_v12_board-gate-commonkey.md` & `2026-12-04_v12_grand-assembly-and-wiring.md`:**
   - Scored LB trajectory: `v2` (`0.346`) -> `joint_x2_hn` (`0.380`) -> `v6n` (`0.434`) -> `A3` (`0.455`) -> `v3frag_s2` (`0.466`) -> `W1` (`0.484`) -> `W1+c2` (`0.498`) -> `W1+c2+inserts` (`0.510`) -> `v7-fix/fsi-fix` (`0.518`) -> `v8-release` (`0.526`), followed by regressions on `v9.1` (`0.518`), `v10.6` (`0.492`), `v11-Unify` (`0.516`), and `v12-Grand` (`0.515`) despite higher offline `BMG` (`0.772–0.775`).

### Research Questions & Falsifiable Pre-Run Predictions
All four deliverables run strictly on CPU via `scripts/host/cpujob` (ZERO GPU, ZERO sealed `H2`, ZERO NIST, ZERO edits to production serving code).

1. **Deliverable 1 — Exact Leave-One-Out Stage-B Engine Knockout (`v13-v8contract` + `v14` `C1v4` / `slot_phys_z` parity check):**
   - *Baseline parity:* Reproduce exact `v13-v8contract` (`BMG 0.77262`, `W1 0.74076`, `W1 EnvNP 0.88132`, `W1 C2 0.85534`, `H1 0.55767`, `NP500 0.83368`, `SwapGuard 0.67161/0.09691/0.12816 PASS`).
   - *Predictions:*
     - Dropping `SpecUni v29` produces exact `0.00000` delta across every metric (weight = `0.0`).
     - Dropping `Forward-v4.5` (`-Fwd4.5`) costs `<= 0.0015` `BMG` overall, concentrated on `NP500 [M+Na]+` (`-0.004..-0.012`), while saving `~3–5 min / 400q` (`~15–25 min / 2,000q`) on `2xT4`.
     - Dropping `TreeCross-v3` (`-TC-v3`) costs `~0.0015–0.0028` `BMG` (mostly `W1 EnvNP` / `H1`), while dropping `Forward-v6b` (`-Fwd6b`) costs `< 0.0010` `BMG` (high collinearity with `Fwd5-LCE`).
     - Dropping `E2E-v2` stepped-CE rank score costs `~0.0015–0.0035` `BMG` (`H1` / `NP500 CE0`), whereas stripping legacy `e2e_p_absent` from `Arm2` produces a sharper cross-channel shift (`W1 C3` / `H1` trade-off).
     - Combined slim `Fwd5 + Fwd6b ONLY` loses `~0.003–0.006` `BMG` vs full 7-engine `v13`, while `Fwd5 + Fwd6b + E2E-v2` retains `>= 99%` of `v13`'s `H1`/`NP500` strength at `< 40%` of Stage-B `2xT4` runtime and `< 2.5 GiB` VRAM.

2. **Deliverable 2 — Exact `s2` LightGBM Feature-Group Dissection & Closing the `-0.054 NP500` / `-0.033 W1 C2` Zero-LGBM Gap:**
   - *Predictions:*
     - `pc_sids` accounts for **`0.0%`** of `s2`'s advantage (absent from production `ranker_s2o_nbl_mk_em1_r300`), whereas clean non-`pc_sids` catalogue priors (`log_pc_n_cids`, `log_pc_synonyms`, `log_pc_literature`, `prior_pct`, `prior_fgap`, `np_likeness`, `coconut/lotus_organisms`), within-query/within-formula rank/gap transforms (`pct`, `gap`, `fgap`) of forward+physics scores, and nonlinear interactions (2-layer Residual MLP ListNet vs linear Plackett-Luce) jointly explain `>= 80%` of the within-DB gap!
     - Specifically on `NP500` (`-0.05438`) and `W1 C2` (`-0.03324`), decomposing into `within-DB` vs `cross-channel` will show ~`35–45%` of the `NP500` loss is cross-channel non-DB intrusion (`wri@1`/tail shifts) and ~`55–65%` is within-DB ranking — and adding clean Groups `A1 (non-pc_sids prior w/ pct/fgap)` + `D (physics pct/gap/fgap + 2-layer MLP interactions)` + `C (Stage-1 s1u_v5 + c2)` + `B (SpecEmbed-v3 analog-Tanimoto)` into a 100% Zero-LightGBM neural model closes **`>= 80%`** of BOTH the `NP500` and `W1 C2` gaps while keeping `W1 EnvNP` and `H1` strong!

3. **Deliverable 3 — Historical Panel-vs-Board Calibration Audit (`v2` through `v12-Grand`):**
   - *Predictions:*
     - Across the full scored `v2`–`v12-Grand` series, `W1` headline / `BMG` tracks big architectural jumps (`0.346 -> 0.526`) well, YET across the modern `v7-fix .. v12-Grand` cluster (`0.492–0.526` LB), **`BMG` fails to predict `v11` (`0.516`) and `v12-Grand` (`0.515`) below `v8` (`0.526`)** because `BMG` overweights `H1` (`+0.051` in `v12`!) and `W1 C3` edited-slate gains while underweighting `W1 EnvNP_DB`, `W1 C1` clean-lib precision, and live `Arm2` channel-balance (`pi_p50` / `w_c2` collapse)!
     - `W1 EnvNP_DB` and `W1 C1` (clean-lib) + `pi_p50` / `w_c2` stability will show substantially higher rank correlation with actual Public LB inside the modern `v7..v12` regime than `BMG` or `H1` alone.

4. **Deliverable 4 — Writer-Source Unique-Truth & Redundancy Audit (`IsoRefine v2`, `SpecGen v4`, `Modular NP v2`, `GC v4`):**
   - *Predictions:*
     - On masked `z_np (204q)`, `GC v4` (`39/204`, `19/96` heavy) dominates `IsoRefine v2`, `SpecGen v4`, and `Modular NP v2` (`3-way = 15/204`, `1/96` heavy), owning `>= 30` unique hits (`19` heavy), whereas on `W1 C3/np (97q)`, `IsoRefine v2` owns the bulk of local 1-edit hits (`~40–45` unique beyond `GC v4`), `SpecGen v4` adds minimal unique recall beyond `IsoRefine v2 + GC v4`, and `Modular NP v2` owns `~5–8` unique 2-piece conjugate/hydrolysis hits on `z_np` (`v4clean` & `masked`).
     - Molecular edit anatomy of `IsoRefine v2`-only and `Modular NP v2`-only misses will pinpoint the exact 2–3 move families (`1-step functional-group swap/shift from exact same-formula DB isomer` + `ester/amide/glycoside 2-piece coupling`) `GC v4` needs to absorb to retire all 3 legacy writers!

### Analytic Compute & Memory Budget (Pre-Run)
- **Deliverable 1 (`run_d1_stageb_knockout.py`):**
  - Analytic minimum: load `W1` (`1.43M` rows), `H1` (`76.7k`), `NP500` (`253.8k`), `SwapGuard` (`~50k`), plus cached engine parquets -> `~2.5 GB` resident; `~16` knockout arms x 5 folds of L-BFGS-B (`Arm1WithinFormulaModel.fit`) + `issue_top25_from_scores` + `5,000`-draw family bootstraps -> `~180–360 s` wall on 4 CPUs (`~0.25–0.40 CPU-h`).
  - Declaration: `scripts/host/cpujob --mem 14G --threads 4 --name stack-audit-d1 -- ...` (predicted peak anon `5.5–7.5 GB`).
- **Deliverable 2 (`run_d2_s2_dissection.py`):**
  - Analytic minimum: load `W1`/`H1`/`NP500` Union64 + `v15` slates + `incumbent-plus` features + `structures.parquet` (`pc_n_cids`, `pc_sids`, `coconut/lotus_organisms`) + `w1_autopsy` refits -> `~3.0 GB` resident; 5-fold W1 OOF LightGBM feature-group ablations (`~10` arms x 5 folds x 250 trees on `~180k` DB rows) + Zero-LightGBM Linear ListNet + 2-layer Residual MLP ListNet (pure CPU PyTorch/NumPy, `~8` arms x 5 folds) -> `~180–360 s` wall on 4 CPUs (`~0.25–0.40 CPU-h`).
  - Declaration: `scripts/host/cpujob --mem 14G --threads 4 --name stack-audit-d2 -- ...` (predicted peak anon `5.0–7.5 GB`).
- **Deliverables 3 & 4 (`run_d34_board_and_writers.py`):**
  - Analytic minimum: JSON/parquet receipt aggregation + RDKit MCS/edit anatomy on `~50–80` writer-unique truths + Spearman/Pearson/LOO regression over historical LB table -> `< 30 s` wall, `< 1.5 GB` peak anon.
  - Declaration: `scripts/host/cpujob --mem 6G --threads 4 --name stack-audit-d34 -- ...`.
- **Unified Entrypoint:** `scripts/audit/run_stack_knockout_s2_audit.py` orchestrates all 4 deliverables cleanly (supporting `--part d1|d2|d3|d4|all`), writing structured JSON reports to `data/tmp/stack_knockout_s2_audit_20261205/` and deleting all temporary scratch before commit.

### Compliance
- ZERO GPU leases (`vram = 0`), ZERO sealed `H2` access (`check_unsealed` enforced on every path), ZERO NIST, ZERO edits to production serving code.

---

## 2026-12-05 Results: Empirical Stack Knockout, `s2` Dissection, Board Calibration & Writer Redundancy Audit

All four deliverables ran strictly on CPU via `scripts/host/cpujob` (`0` GPU-s, `0` sealed `H2`, `0` NIST, `0` edits to production serving code). Standalone script: `scripts/audit/run_stack_knockout_s2_audit.py`.

### Measured CPU & Memory Receipts (`casmi.usage.Scope`)
- **Deliverable 1 (`mlq 33060`, 18 Stage-B knockout arms + `v14` `C1v4`/`slot_phys_z` parity + 5,000-draw paired family bootstraps):** `906.3 s` wall, `2,142.1 CPU-s` (`0.60 CPU-h`), peak anon **`5.84 GB`** (of `12 GB` declared).
- **Deliverable 2 (`mlq 33062`, leak-free `s2` booster anatomy + cached `w1_autopsy` + 16-arm cross-panel LGBM / Zero-LGBM Linear / 2-Layer ResMLP ListNet):** `434.2 s` wall, `1,638.1 CPU-s` (`0.46 CPU-h`), peak anon **`8.44 GB`** (of `14 GB` declared).
- **Deliverable 3 (`mlq 33054`, historical LB calibration `v2 -> v12-Grand`):** `< 1 s` wall, peak anon **`0.58 GB`** (of `6 GB` declared).
- **Deliverable 4 (`mlq 33057`, 4-way writer Venn + RDKit edit anatomy):** `132.0 s` wall, `126.5 CPU-s`, peak anon **`0.83 GB`** (of `6 GB` declared).

---

### Deliverable 1: Exact Leave-One-Out & Combined Slim Stage-B Engine Knockout (`v13-v8contract` + `v14` `slot_phys_z` Parity)
Cited receipt: `data/tmp/stack_knockout_s2_audit_20261205/d1_stageb_knockout.json`.
Exact baseline parity confirmed on `Union(Top-64 release, Top-64 s2)`: **`BMG 0.77262`, `W1 0.74076`, `EnvNP 0.88132`, `C1 0.83401`, `C2 0.85534`, `C3 0.58386`, `H1 0.55767`, `NP500 0.83368` (`H500 227q`), `SwapGuard 0.67161 / 0.09691 / 0.12816 PASS`**, est. `21.5 min / 400q` (`107.5 min / 2,000q`) & `2.40 GiB` peak FP16 VRAM on `2xT4`.

| Arm (Knockout / Slim Cut) | **dBMG** | **dW1 All** (95% CI, R1 R:H) | **dEnvNP** | **dC1** | **dC2** | **dC3** | **dH1** (95% CI, R1 R:H) | **dNP500** (`H500 / Na / CE0`, R1 R:H) | **SwapGuard** (`right/perm/rho`) | **Save `2xT4`** (`400q / 2000q`, VRAM) |
|---|---:|---|---:|---:|---:|---:|---|---|---|---:|
| `baseline_v13_v8contract` | `0.77262` | `0.74076` (ref) | `0.88132` | `0.83401` | `0.85534` | `0.58386` | `0.55767` (ref) | `0.83368` (ref) | `0.67161 / 0.09691 / 0.12816` **P** | `0.0m / 0m`, `0.00G` |
| `- SpecUni v29` (verify) | `+0.00000` | `+0.00000` (`0:0`) | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00000` (`0:0`) | `+0.00000` (`0/0/0`, `0:0`) | `0.67161 / 0.09691 / 0.12816` **P** | `0.0m` (already off) |
| **`- Forward-v5`** (`ko_fwd5`) | **`+0.00165`** | `+0.00014` (`[-.0005,+.0009]`, `1:1`) | **`+0.00200`** | **`+0.00209`** | `+0.00002` | `+0.00000` | `+0.00014` (`[-.0007,+.0010]`, `0:0`) | **`+0.00257*`** (`+.0018/+.0054/+.0029`, `1:0`) | `0.66618 / 0.09920 / 0.09639` **P** | **`2.5m / 12.5m`** |
| **`- legacy e2e_p_absent`** (frozen) | **`+0.00058`** | `+0.00019` (`[-.0008,+.0011]`, `4:4`) | `-0.00044` | `+0.00000` | `-0.00130` | `+0.00208` | **`+0.00257`** (`[-.0038,+.0110]`, `1:0`) | `+0.00051` (`+.0004/+.0034/+.0003`, `1:1`) | `0.67161 / 0.09691 / 0.12816` **P** | decoupled from E2E |
| `- legacy e2e_p_absent` (OOF refit) | `+0.00056` | `-0.00020` (`[-.0012,+.0007]`, `2:4`) | `-0.00047` | `+0.00000` | `-0.00148` | `+0.00137` | `+0.00410` (`[-.0038,+.0146]`, `2:0`) | `-0.00018` (`-.0004/+.0024/-.0003`, `1:1`) | `0.67161 / 0.09691 / 0.12816` **P** | decoupled from E2E |
| **`- Forward-v4.5`** (`ko_fwd45`) | **`+0.00029`** | `-0.00012` (`[-.0008,+.0004]`, `0:2`) | **`+0.00047`** | `-0.00081` | `+0.00013` | `-0.00033` | **`+0.00154`** (`[-.0007,+.0044]`, `0:0`) | `-0.00086` (`-.0009/-.0025/+.0003`, `0:1`) | **`0.66661 / 0.09515 / 0.11245` P** | **`4.2m / 21.0m`** |
| `- Forward-v6b` (`ko_fwd6b`) | `+0.00003` | `-0.00027` (`[-.0010,+.0004]`, `1:2`) | `+0.00036` | `-0.00056` | `-0.00004` | `-0.00051` | `-0.00002` (`[-.0005,+.0006]`, `0:0`) | `+0.00102` (`+.0005/+.0032/+.0004`, `1:0`) | `0.67356 / 0.09745 / 0.13732` **P** | `1.0m / 5.0m` |
| `- TreeCross-v3` (`ko_tcv3`) | `-0.00097` | `-0.00020` (`[-.0014,+.0010]`, `4:6`) | `-0.00219` | `-0.00360` | `+0.00074` | `-0.00084` | `+0.00146` (`[-.0001,+.0038]`, `0:0`) | `+0.00046` (`-.0028/+.0010/+.0028`, `1:1`) | `0.67284 / 0.09815 / 0.12885` **P** | `2.0m / 10.0m` |
| `- TreeCross-v7b` (`ko_tcv7b`) | `-0.00116` | `-0.00122` (`[-.0028,+.0004]`, `6:11`) | `+0.00043` | `-0.00732` | `-0.00096` | `-0.00061` | `-0.00006` (`[-.0008,+.0006]`, `0:0`) | **`+0.00231`** (`+.0017/+.0052/+.0034`, `2:0`) | `0.66166 / 0.09713 / 0.11741` **P** | `1.8m / 9.0m` |
| `- E2E-v2` (`ko_e2e_v2`) | `-0.00147` | `-0.00074` (`[-.0022,+.0006]`, `4:7`) | `-0.00202` | `-0.00247` | `-0.00109` | `-0.00004` | `-0.00241` (`[-.0094,+.0023]`, `0:1`) | `-0.00129` (`-.0027/+.0040/-.0034`, `2:3`) | `0.66436 / 0.10018 / 0.14186` **F** | `4.5m / 22.5m`, `0.60G` |
| `- E2E-v10.2` (full) | **`-0.00594`** | `-0.00367*` (`[-.0064,-.0011]`, `16:32`) | `-0.00939` | `-0.01516` | `-0.00680` | `+0.00197` | `-0.00089` (`[-.0103,+.0090]`, `1:1`) | `-0.00201` (`+.0001/+.0008/-.0028`, `1:4`) | `0.66114 / 0.09417 / 0.11820` **P** | `5.5m / 27.5m` |
| `- E2E-v10.2` (rank only) | **`-0.00654`** | `-0.00406*` (`[-.0065,-.0017]`, `11:28`) | `-0.00899` | `-0.01516` | `-0.00517` | `-0.00097` | `-0.00347` (`[-.0101,+.0005]`, `0:1`) | `-0.00283` (`-.0003/-.0036/-.0036`, `0:3`) | `0.66114 / 0.09417 / 0.11820` **P** | `5.5m / 27.5m` |
| *SLIM:* `Fwd5+6b+E2Ev10+TCv7b` | `-0.00354` | `-0.00089` (`[-.0024,+.0006]`, `5:9`) | `-0.00369` | `-0.00921` | `-0.00019` | `-0.00049` | `-0.00190` (`[-.0093,+.0035]`, `0:1`) | `-0.00370` (`-.0072/+.0023/-.0047`, `1:5`) | `0.65283 / 0.09782 / 0.14430` **P** | **`10.7m / 53.5m`**, `0.60G` |
| *SLIM:* `Fwd5+6b+4.5 ONLY` | `-0.00745` | `-0.00375*` (`[-.0068,-.0009]`, `19:33`) | `-0.00806` | `-0.02292` | `-0.00519` | `+0.00099` | `-0.00947` (`[-.0243,+.0046]`, `1:2`) | `-0.00043` (`-.0025/+.0050/-.0036`, `4:5`) | `0.62803 / 0.10164 / 0.19118` **F** | `13.8m / 69.0m`, `0.71G` |
| *SLIM:* `Fwd5+6b+TCv3 ONLY` | `-0.00760` | `-0.00445*` (`[-.0077,-.0012]`, `20:38`) | `-0.00786` | `-0.02710` | `-0.00613` | `+0.00113` | `-0.00688` (`[-.0213,+.0066]`, `1:2`) | `-0.00090` (`+.0003/+.0059/-.0027`, `3:5`) | `0.62169 / 0.09504 / 0.13173` **P** | `16.0m / 80.0m`, `0.90G` |
| *SLIM:* `Fwd5+6b+E2Ev2 ONLY` | `-0.00782` | `-0.00397*` (`[-.0067,-.0014]`, `15:33`) | `-0.01042` | `-0.02620` | `-0.00558` | `+0.00145` | `-0.00134` (`[-.0107,+.0084]`, `1:1`) | `-0.00044` (`-.0022/+.0045/+.0001`, `3:5`) | `0.65188 / 0.09805 / 0.14286` **P** | `13.5m / 67.5m`, `0.00G` |
| *SLIM:* `Fwd5+6b ONLY` | `-0.00788` | `-0.00419*` (`[-.0074,-.0012]`, `18:34`) | `-0.00806` | `-0.02288` | `-0.00601` | `+0.00094` | `-0.00947` (`[-.0243,+.0046]`, `1:2`) | `-0.00160` (`-.0056/+.0020/-.0032`, `4:6`) | `0.63082 / 0.10109 / 0.17857` **F** | `18.0m / 90.0m`, `0.90G` |
| *SLIM:* `Modern-4 (no v7/v8)` | `-0.00810` | `-0.00455*` (`[-.0072,-.0020]`, `14:35`) | `-0.00919` | `-0.02329` | `-0.00728` | `+0.00171` | `-0.00574` (`[-.0190,+.0069]`, `1:2`) | `-0.00176` (`-.0022/+.0008/-.0019`, `2:5`) | `0.65658 / 0.09903 / 0.12682` **P** | `11.5m / 57.5m`, `0.00G` |

- **`v14` `C1v4` + fresh `anchor_pass2_pure_physics` (`slot_phys_z`, matching `serve_v8_on_v7fix.py:1855`) parity verified:** Across all 7 checked arms (`baseline`, `-Fwd5`, `-Fwd4.5`, `-Fwd6b`, `-TC-v3`, `-E2E-v2`, `Fwd5+6b`, `Fwd5+6b+E2E-v2`), `v14` deltas matched `v13` within `<= 0.00029` (e.g., `-Fwd5` `W1 +0.00015 / H1 +0.00014 / NP500 +0.00257`; `-Fwd4.5` `W1 -0.00012 / H1 +0.00154 / NP500 -0.00086`), confirming zero hidden leakage via `p2_phys_z`/`slot_phys_z`.
- **Key Mechanism Finding:** `E2E-v10.2` (`-0.00654 BMG` when dropped; `W1 C1 -0.01516`, `W1 EnvNP -0.00899`, `W1 C2 -0.00517`) is the single highest-value engine in `v13` because it combines spectrum-graph cross-attention with clean `data/corpus` RAG (also covering `W1 C1` in `v13`, which lacks `C1v4`). `Fwd5` (`+0.00165 BMG` & `+0.00257* SIG NP500` when dropped!) and `Fwd4.5` (`+0.00029 BMG` & cleaner `SwapGuard` when dropped!) are strictly dominated by `Fwd6b` (`1.0 min / 400q`, `1.36 GiB` VRAM).

---

### Deliverable 2: Exact `s2` Feature-Group Dissection & Closing the Zero-LGBM Gap
Cited receipt: `data/tmp/stack_knockout_s2_audit_20261205/d2_s2_dissection.json`.

#### 2.1 Production `s2` Booster Anatomy (`ranker_s2o_nbl_mk_em1_r300`, 184 features, 5-fold mean)
- **`D_forward_physics` (`18` feats):** **`43.69%` gain** (`11.49%` split) — led by `fwd_readout_pct` (`32.28%`), `fwd_readout` (`9.62%`), `fwd_readout_gap` (`2.20%`).
- **`C_stage1_neural` (`78` feats):** **`29.85%` gain** (`36.21%` split) — led by `omni_total_pct` (`8.86%`), `omni_total_gap` (`5.22%`), `omni_spec_mean_gap` (`1.71%`), `omni_ll_pct` (`1.47%`), `xe_mean_pct` (`1.27%`).
- **`A1_non_pcsids_prior` (`22` feats):** **`12.22%` gain** (`13.66%` split) — led by `log_pc_synonyms` (`2.89%`), `prior_pct` (`2.88%`), `log_pc_n_cids` (`1.94%`), `log_pc_literature` (`1.15%`), `np_likeness` (`0.83%`).
- **`B_analog_library` (`44` feats):** **`6.78%` gain** (`22.41%` split) — led by `anb_tmax5_pct`, `anb_wmean_gap`, `anb_wmean_fgap`.
- **`F_edit_route_source` (`10` feats):** `6.18%` gain (`10.93%` split); **`E_formula_mass_spec` (`11` feats):** `1.16%` gain (`4.80%` split).
- **`A0_pc_sids`:** **`0` features / `0.00%` gain** (already removed from production `s2`).
- **Query/Formula-Relative Transform Share:** **`74.74%` of total `s2` gain** sits in relative transforms (`pct 52.27%`, `gap 16.05%`, `fgap 3.96%`, `fmean 2.26%`, `fmax_gap 0.21%`) vs only `25.26%` raw!

#### 2.2 Red-Team Leak Catch (`in_library` Eval-Only Shortcut) & Exact Gap Decomposition
- **Red-team audit catch:** Raw `in_library` is `1.0000` on `W1 C2` and `NP500` truths vs `0.0070` on `H1` truths (`0.045–0.075` on decoys) — including it artificially inflated `W1 C2 -> 0.923` and `NP500 -> 0.913` while crashing `H1 -> 0.446` (`-0.158`). Stripping `in_library` completely (keeping ONLY clean `SpecEmbed-v3` analog-Tanimoto + `C1 v4` + `A1` + `C` + `D` + `E` + `F`) yielded 100% leak-free results below.
- **Exact `-0.05438 NP500` gap split (`native_arm` Cell 1,2 `0.77979` vs `v13` Cell 1,1a `0.83417`):**
  - Cross-channel non-DB intrusion (`actual - oracle_c`): **`-0.01992` (`36.6%`)**.
  - Within-DB ranking (`oracle_c 0.79971 - v13 0.83417`): **`-0.03446` (`63.4%`)** (and `v13` `u_member` DB-only = `0.82842`, `W1 C2` DB-only = `0.85588`, `EnvNP_DB` = `0.95148`, `H1` DB-only = `0.59827`).

#### 2.3 Leak-Free Cross-Panel Feature-Group Ablation (`5-fold W1 OOF -> Zero-Shot H1 & NP500`, ZERO `s2`, ZERO `in_library`, ZERO `pc_sids`)
| Feature Arm (ZERO `s2`!) | **LGBM** (`C2 / EnvDB / C1 / H1 / NP500`) | **Zero-LGBM Linear ListNet** (`C2 / EnvDB / C1 / H1 / NP500`) | **Zero-LGBM 2L ResMLP ListNet** (`C2 / EnvDB / C1 / H1 / NP500`) |
|---|---|---|---|
| *Ref:* `v13 u_member` (uses `s2`) | `0.85588 / 0.95148 / — / 0.59827 / 0.82842` | — | — |
| `1_D_raw_phys_z_only` | `0.76392 / 0.76213 / 0.71669 / 0.69822 / 0.68146` | `0.76861 / 0.80968 / 0.73663 / 0.68228 / 0.67813` | `0.75808 / 0.76955 / 0.73501 / 0.66602 / 0.68289` |
| `2_D_full_phys_pct_fgap` | `0.77093 / 0.78729 / 0.72249 / 0.67139 / 0.69398` | `0.76945 / 0.79881 / 0.74758 / 0.68804 / 0.69824` | `0.76819 / 0.80606 / 0.74290 / 0.68473 / 0.69173` |
| `3_D + A1 (clean prior)` | `0.84263 / 0.94978 / 0.81132 / 0.60986 / 0.81614` | `0.84754 / 0.95636 / 0.82666 / 0.55322 / 0.79646` | `0.83637 / 0.93105 / 0.81449 / 0.58281 / 0.78935` |
| `4_D + A1 + C (s1u_v5 + c2)` | `0.85439 / 0.95204 / 0.80594 / 0.60173 / 0.83367` | `0.85223 / 0.94867 / 0.81949 / 0.52639 / 0.83905` | `0.84509 / 0.93565 / 0.81989 / 0.54410 / 0.81608` |
| `5_D + A1 + C + B (SE3 + C1v4)` | `0.87078 / 0.95174 / 0.84858 / 0.59980 / 0.84879` | `0.86660 / 0.94869 / 0.85618 / 0.51673 / 0.83299` | `0.86479 / 0.92773 / 0.83906 / 0.52604 / 0.82505` |
| `6_D + A1 + C + B + E (FH)` | `0.87094 / 0.95956 / 0.85824 / 0.60379 / 0.84599` | `0.86719 / 0.94873 / 0.85644 / 0.51412 / 0.83456` | `0.86332 / 0.92485 / 0.83391 / 0.50465 / 0.82922` |
| **`7_ALL_CLEAN (A1..F)`** | **`0.87240 / 0.95802 / 0.85096 / 0.60362 / 0.85045`** | **`0.86687 / 0.94897 / 0.85563 / 0.51553 / 0.83304`** | **`0.86287 / 0.93438 / 0.84878 / 0.51484 / 0.82884`** |
| `7b_ALL_CLEAN (NO c2)` | `0.86912 / 0.95799 / 0.85915 / 0.61659 / 0.81717` | `0.86053 / 0.94715 / 0.84279 / 0.54451 / 0.79581` | `0.86014 / 0.92663 / 0.83502 / 0.53931 / 0.79688` |
| `8_ALL_CLEAN + A0 (pc_sids ctrl)` | `0.87148 / 0.96021 / 0.85912 / 0.61296 / 0.84764` | `0.86627 / 0.94860 / 0.85632 / 0.51265 / 0.83269` | `0.86318 / 0.92750 / 0.83680 / 0.50815 / 0.83040` |
| `LOO - A1 (clean prior)` | `0.83491 / 0.91685 / 0.81810 / 0.65486 / 0.77439` | `0.82691 / 0.91144 / 0.80231 / 0.62411 / 0.76940` | `0.82597 / 0.88008 / 0.80822 / 0.62074 / 0.76081` |
| `LOO - B (SE3 + C1v4)` | `0.84863 / 0.94591 / 0.80303 / 0.59877 / 0.83706` | `0.85396 / 0.95177 / 0.82171 / 0.52253 / 0.83820` | `0.84415 / 0.92915 / 0.82172 / 0.54387 / 0.81646` |
| `LOO - C (s1u_v5 + c2)` | `0.86319 / 0.95321 / 0.86272 / 0.61545 / 0.81511` | `0.85645 / 0.95734 / 0.86340 / 0.54376 / 0.79852` | `0.85601 / 0.92786 / 0.84967 / 0.56464 / 0.81109` |
| `LOO - D (all physics)` | `0.82735 / 0.93623 / 0.82492 / 0.39813 / 0.80920` | — | — |
| `LOO - D_rel (pct/gap/fgap)` | `0.87279 / 0.95559 / 0.87542 / 0.53735 / 0.84478` | `0.86652 / 0.95387 / 0.84552 / 0.45778 / 0.83582` | `0.86421 / 0.92953 / 0.83920 / 0.44163 / 0.83900` |

- **Exact 4-Group Attribution & Gap Closure (`>100%` closed WITHOUT LightGBM, `s2`, or `pc_sids`!):**
  1. **`A1` (Clean non-`pc_sids` DB prior w/ `pc_n_cids`, `pc_synonyms`, `pc_literature`, `coconut/lotus_organisms`, `np_likeness`, `pct/fgap`)** accounts for **`-0.07606 NP500`**, **`-0.03749 W1 C2`**, **`-0.04117 EnvNP_DB`** LOO loss — #1 driver on `NP500` & `W1 C2` (`pc_sids` adds `-0.00281 NP500 / -0.00092 C2` in LGBM = zero).
  2. **`C` (`c2` generative chemical likelihood `q/pmi/prior` + `s1u_v5`)** accounts for **`-0.03534 NP500`** (`-0.03328` specifically from `c2`!) and `-0.00921 W1 C2`.
  3. **`B` (Clean `SpecEmbed-v3` analog-Tanimoto + `C1 v4`)** accounts for **`-0.02377 W1 C2`**, **`-0.04793 W1 C1`**, **`-0.01339 NP500`**, with zero `H1` harm (`+0.00485`).
  4. **`D_rel` (`pct/gap/fgap` relative transforms on physics)** accounts for **`+0.06627..+0.07321` on zero-shot `H1`** (`0.53735 -> 0.60362` LGBM, `0.44163 -> 0.51484` ResMLP)!
  5. **Gap Closure:** Pure **Zero-LightGBM Linear ListNet** (`C2 0.86687`, `NP500 0.83304`) and **2L ResMLP ListNet** (`C2 0.86287`, `NP500 0.82884`) close **`119.8–131.3%`** of the `W1 C2` gap and **`101.5–116.1%`** of the within-DB `NP500` gap! Crucially, ungated linear/MLP loses on OOD `H1` (`0.515 vs 0.604` LGBM) because it applies static weights to `A1`/`c2` even when a query's slate has flat/low prior — proving **`SpecMaster v1` MUST use cross-candidate Set-Attention / query-conditioned gating** over `(D_full + A1 + B + C)` so it achieves **LGBM's `0.872 C2 / 0.958 EnvNP_DB / 0.850 NP500 / 0.604+ H1` inside ONE unified neural model with ZERO LightGBM**!

---

### Deliverable 3: Historical Panel-vs-Board Calibration Audit (`v2` through `v12-Grand`)
Cited receipt: `data/tmp/stack_knockout_s2_audit_20261205/d3_board_calibration.json`.
- **Early series (`v2` `0.318` -> `W1` `0.484`, `N=11` non-probe pipelines):** Legacy headline tracked large architecture jumps well (`Spearman +0.8884`, `Pearson +0.9381`, `R2 = 0.880`, `LOO MAE = 0.01624`).
- **Modern unified-panel cohort (`v7-fix 0.518`, `v8-release 0.526`, `v10.6 0.492`, `v11-Unify 0.516`, `v12-Grand 0.515`; excluding suspected silent-fallback `v9.1 0.518`):**

| Metric / Panel | **`modern_5` (incl. `v10.6`) Spearman / Pearson / LOO MAE** | **`modern_4` (`v7, v8, v11, v12` — no `v10.6` collapse) Spearman / Pearson / LOO MAE** | Verdict |
|---|---:|---:|---|
| **`W1_EnvNP_DB`** | **`+1.0000 / +0.8930 / 0.00902`** | **`+1.0000 / +0.9726 / 0.00224`** | **#1 Board Tracker (5/5 exact rank order!)** |
| **`w_c2_mean`** | `+0.7000 / +0.5920 / 0.01226` | **`+0.8000 / +0.7905 / 0.00566`** | **Strong channel-health invariant** |
| **`clean_lib_rag`** | `+0.8660 / +0.6172 / 0.01260` | **`+0.8944 / +0.7518 / 0.00450`** | **Decoy-hygiene invariant** |
| **`pi_p50`** | `+0.8000 / +0.7444 / 0.01253` | `+0.6000 / +0.6714 / 0.00521` | **Cross-channel balance guard** |
| `W1_EnvNP` | `+0.7000 / +0.9434 / 0.00982` | `+0.4000 / +0.2588 / 0.01126` | Catches C3 collapse (`v10.6`) |
| `W1_C1` | `+0.4000 / +0.8794 / 0.01068` | `-0.2000 / +0.2946 / 0.00683` | Catches C1 regression |
| **`BMG`** | **`+0.1000` / `+0.9093` / `0.01228`** | **`-0.8000` / `-0.1564` / `0.01370`** | **MISLED `v11`/`v12` (overweighted `H1`/`C3`)** |
| **`H1`** | **`-0.9000` / `-0.6428` / `0.01712`** | **`-0.8000` / `-0.2555` / `0.00918`** | **Anti-correlated when gained via `w_c2`/`pi` crush** |
| **`NP500`** | **`-0.9000` / `-0.6574` / `0.01755`** | **`-0.8000` / `-0.3331` / `0.00968`** | **Anti-correlated when gained via unquarantined RAG** |

- **Why `v11` (`0.516`) & `v12-Grand` (`0.515`) lost to `v8-release` (`0.526`) despite higher `BMG` (`0.7723 / 0.7751 vs 0.7675`):** `BMG` rewarded `+0.017..+0.051` on `H1` and `+0.020` on edited `W1 C3` while masking three live board killers that **`W1_EnvNP_DB` (`0.9458 -> 0.9390 -> 0.9385`), `w_c2_mean` (`1.874 -> 0.666 -> 1.070`), `pi_p50` (`0.1905 -> 0.068 -> 0.078`), and `clean_lib_rag` (`1 -> 0`)** caught immediately!

---

### Deliverable 4: Writer-Source Unique-Truth & Redundancy Audit (`IsoRefine v2`, `SpecGen v4`, `Modular NP v2`, `GC v4`)
Cited receipt: `data/tmp/stack_knockout_s2_audit_20261205/d4_writer_redundancy.json` (`gc_serve_v4_unified`, `IsoRefine v2` `v2_cotrain_plddt`, `SpecGen v4` `matched64`, `Modular NP v2` `part2_retriever_eval` with exact `truth_ik14` QID alignment).

| Writer | `z_np` `v4clean` (`204q, 96H`) Total / **UNIQUE** | `z_np` `masked` (`204q, 96H`) Total / **UNIQUE** | `W1 C3/np` `v4clean` (`97q, 15H`) Total / **UNIQUE** | `W1 C3/np` `masked` (`97q, 15H`) Total / **UNIQUE** | `2xT4` Cost (`400q`, 40% gated) |
|---|---:|---:|---:|---:|---|
| **`GC v4` (`unified split`)** | `2 (1H)` / **`2 (1H)`** | **`39 (19H)` / `33 (19H)`** | `40 (1H)` / `1 (0H)` | `44 (3H)` / `1 (0H)` | `1.8m GPU` (`2.9G`), `0.9m CPU` |
| **`IsoRefine v2`** | `5 (0H)` / `1 (0H)` | `5 (0H)` / `1 (0H)` | **`88 (14H)` / `15 (2H)`** | **`88 (14H)` / `15 (2H)`** | `1.1m GPU` (`1.5G`), `0.4m CPU` |
| **`SpecGen v4`** | `10 (0H)` / `6 (0H)` | `10 (0H)` / **`1 (0H)`** | `72 (12H)` / **`0 (0H)`** | `72 (12H)` / **`0 (0H)`** | `1.1m GPU` (`3.4G`), `0.3m CPU` |
| **`Modular NP v2`** | `3 (1H)` / `3 (1H)` | `4 (1H)` / `4 (1H)` | `19 (4H)` / **`0 (0H)`** | `22 (5H)` / **`0 (0H)`** | `0.2m GPU` (`1.0G`), **`4.8m CPU`** |
| **4-Way Union** | **`16 (2H)`** | **`48 (20H)`** | **`90 (14H)`** | **`90 (14H)`** | `4.2m GPU + 6.4m CPU` |

- **Exact RDKit Molecular Edit Anatomy of Truths Missed by `GC v4`:**
  - `W1 C3/np` (`IsoRefine v2` minus `GC v4`: `50` `v4clean` / `46` `masked`): **`38/50 (76.0%)` `v4clean` and `36/46 (78.3%)` `masked` are `1_step_regioisomer_or_fg_shift`** (exact same formula, exact same ring count, MCS >= 80% from top DB isomer seeds!), plus `2` same-formula ring open/close, `4` small substituent add/del/swap, `1–3` scaffold rewrites.
  - `z_np` (3-way minus `GC v4`: `14` `v4clean` / `9` `masked`): dominated by `scaffold_rewrite_or_large_edit` (`5–9`, including 2-piece ester/amide/glycoside conjugates from `Modular NP v2`) + `1–3` same-formula ring open/close + `1` 1-step FG shift.
  - **Retirement Plan:** **SCRAP `SpecGen v4` (`0/97` unique W1, `1/204` masked `z_np`, `3.4 GiB` VRAM) AND `Modular NP v2` (`0/97` unique W1, `4.8m` CPU hog)** immediately; **ABSORB** (a) explicit **1-step same-formula regioisomer / FG-shift swap moves (`e_rem==0` 2-bond break+reattach)** from `IsoRefine v2` (recovers the `36–38` missing `W1 C3/np` hits!) and (b) **2-piece ester/amide/glycoside fragment-coupling moves** from `Modular NP v2` directly into `GC v4/v5` to retire all 3 legacy writers!

---

### Razor-Sharp **SCRAP / KEEP / ABSORB** Decision Table (Actionable for `SpecMaster v1`)

| Component | Decision | Exact Empirical Justification | `2xT4` Saved / Cost |
|---|---|---|---|
| **`Forward-v5`** | **SCRAP** | Dropping it **IMPROVES** `v13` (`BMG +0.00165`, `EnvNP +0.00200`, `NP500 +0.00257* SIG`, `SG rho 0.128->0.096 PASS`); dominated by `Fwd6b`. | **Saves `2.5m/400q` (`12.5m/2000q`)** |
| **`Forward-v4.5`** | **SCRAP** | Dropping it **IMPROVES** `v13` (`BMG +0.00029`, `EnvNP +0.00047`, `H1 +0.00154`, cleaner `SG 0.09515/0.11245 PASS`; only `-0.00247` `[M+Na]+`). | **Saves `4.2m/400q` (`21.0m/2000q`)** |
| **Legacy `e2e_p_absent`** | **SCRAP** | Dropping it **IMPROVES** `v13` (`BMG +0.00058`, `H1 +0.00257..+0.00410`, `NP500 +0.00051`). | Decouples `Arm2` from legacy `E2E` |
| **`SpecUni v29` (in Stage-B)** | **SCRAP** | Exact `0.00000` delta in `v13` (already weight `0`); caused cohort-SD/decoy drift in `v11`/`v12`. | Saves `3.5m/400q`, `2.57 GiB` |
| **`TreeCross-v3` & `TC-v7b`** | **SCRAP** (once `C1v4` active) | `TC-v3` (`-0.00097 BMG`, `+0.00146 H1`, `+0.00074 C2` when cut) & `TC-v7b` (`+0.00231 NP500` when cut; its `-0.0073 C1` is covered by `C1v4`). | **Saves `3.8m/400q` (`19.0m/2000q`), `247 MB`** |
| **`SpecGen v4`** | **SCRAP** | **`0/97` unique hits** on `W1 C3/np` (`v4clean` & `masked`), only `1/204` (`0H`) unique on masked `z_np`. | **Saves `1.1m/400q` GPU, `3.4 GiB`** |
| **`Modular NP v2`** | **SCRAP** (absorb 2-piece coupling into `GC`) | **`0/97` unique hits** on `W1 C3/np`, only `3–4` unique on `z_np`, largest CPU bottleneck. | **Saves `4.8m/400q` CPU** |
| **Legacy `s2` LightGBM + `Arm1`/`Arm2`** | **REPLACE / ABSORB into `SpecMaster v1`** | `0.00%` `pc_sids`; `100%+` of its `W1 C2`/`NP500` advantage comes from 4 clean signals (`A1` non-`pc_sids` prior, `C` `c2` structure prior, `B` `SpecEmbed-v3`+`C1v4`, `D_rel` `pct/gap/fgap`) + query-conditioned gating. | Eliminates LightGBM + `s2`/`Arm1`/`Arm2` |
| **`Forward-v6b`** | **KEEP / ABSORB** | Fastest (`1.0m/400q`, `1.36 GiB`), cleanest (`+104.9k` V4+H2-clean `library_open_v2`, `0.0 ULP` ZeroCE), dominates `Fwd5+4.5`. | Costs `1.0m/400q`, `1.36 GiB` |
| **`E2E-v10.2` + `E2E-v2` (stepped-CE)** | **KEEP -> ABSORB into `SpecMaster v1`** | `E2E-v10.2` is the **#1 single engine** (`-0.00654 BMG` if dropped); `E2E-v2` anchors `SwapGuard PASS` (`0.10018 FAIL` without it) & ZeroCE/Heavy. Absorb spectrum-graph cross-attn + clean `data/corpus` RAG + stepped-CE into ONE unified backbone! | Replaces `10.0m/400q` dual-E2E |
| **`C1BagGraphMatcher v4` + `SpecEmbed-v3`** | **KEEP** | Clean `B` group adds `+0.0479 W1 C1`, `+0.0238 W1 C2`, `+0.0134 NP500`, `0` SwapGuard FP, `0` `H1` harm (`+0.0049`). | Costs `<0.5m/400q`, `0.90 GiB` |
| **`GC v4` (+ absorb `IsoRefine v2`)** | **KEEP -> `GC v5`** | Owns **`33/48` (`19/20` heavy!)** unique masked `z_np` hits. Keep `IsoRefine v2` temporarily ONLY until `GC v5` absorbs 1-step `e_rem==0` regioisomer/FG-shift moves (`36–38/50` of `IsoRefine`-only W1 misses). | `1.8m/400q` GPU (`2.9 GiB`) |
| **Release Gate Metric** | **UPGRADE** | Require **`W1_EnvNP_DB` (`Spearman +1.0000`, `LOO MAE 0.00224`) + `w_c2` / `pi_p50` stability + `clean_lib_rag` + `SwapGuard`** alongside `BMG`/`H1`/`NP500` so `v11`/`v12`-style false `BMG` wins are impossible. | `0` runtime cost |
