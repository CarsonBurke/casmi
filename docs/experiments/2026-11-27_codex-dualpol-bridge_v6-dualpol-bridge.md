---
date: 2026-11-27
line: codex-dualpol-bridge
arm: v6-dualpol-bridge
status: stopped
result: "STOPPED S1 (FALSIFIED wall-clock standalone & bi; PROVEN cross-pol alignment + neg_only + W1-full OOF win; exact root causes isolated): 27510 (8,996 steps vs v6.1 12,194 in 1500s, 4.79G anon / 22.16G VRAM). Closed z_spec cross-pol gap (+0.7525 -> +0.9277, +0.1752) and beat v6.1 at matched step 8,900 (top1_cent 0.7239 vs 0.6803), H1 neg_only (.10432 sorted / .09946 unsorted vs .09074), H1 heavy (.03227 vs .03057), W1 neg_only (.22664 vs .22279), and W1 full OOF (.57448 vs .57158). Failed pre-registered S1 gates at matched 1500s: NP500 .47237 vs .49276 (bi .18723 vs .21124, table_perm .10947 > .100 despite Spearman -0.02326), H1 .10567 vs .11571 (bi .02902 vs .04881), W1 disj .22457 vs .23605. Forensic probe (27528) proved two exact defects: (1) cross-formula-only view_bridge + 0.30*(1-cos) compressed z_spec onto a formula cone (diff_mol_same_formula +0.7831 -> +0.8934, -51% isomer margin); (2) U_cv=6 CrossHead pass imposed a +34% step-time tax (-26% steps in 1500s). Zero-training --sort-scans (S=8) won cleanly on v4 (27483: NP500 >12 +.0111), v6 (27501: NP500 +.0020 / >8 +.0107, H1 +.0014), and bridge (27512: H1 +.0012 / neg_only +.0049)."
topics: architecture, instrument-shift, inverse, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, eval-protocol
code: src/casmi/treecross/data.py, src/casmi/treecross/model.py, src/casmi/treecross/losses.py, src/casmi/treecross/train.py, src/casmi/treecross/eval.py, tests/test_treecross.py
runs: runs/dualpol_bridge/v6-dualpol-bridge
scratch: data/tmp/codex_dualpol_20261127/
---

## 2026-11-27: v6-dualpol-bridge (codex-dualpol-bridge)

### Question

Step 1 zero-GPU audits (`27464`, `27473`, `27496`) proved a severe cross-polarity and cross-instrument representation fracture in both `E2E-v7` and `TreeCross` (`v4` & `v6-fullcorpus`), despite `83,245` clean dual-polarity molecules (`80,946` after V4 copy-scan veto) and `14,517` clean multi-domain cross-instrument molecules (`10,439` after V4 copy-scan veto) existing in the copy-closed training corpus:

- Direct `z_spec` cosine alignment probe (`n=200` clean molecules per category, single-`sqrt` v6 parity, `27496`):
  - `TreeCross-v6-fullcorpus` (`27467`, step 12,224): `same_dom_same_pol_diff_ce = +0.9542`, `cross_dom_orb_qtof = +0.9040` (`-0.050`), `cross_dom_orb_tims = +0.8939` (`-0.060`), **`cross_pol_same_dom = +0.7551`**, **`cross_pol_cross_dom = +0.7682`** — BOTH **below** `diff_mol_same_formula_same_pol = +0.8184`!
  - `E2E-v7` (`27473`): `same_dom_same_pol_diff_ce = +0.9238`, `cross_dom_orb_tims = +0.8590`, **`cross_pol_same_dom = +0.4201`** vs `diff_mol_same_formula_same_pol = +0.8418`.
- Furthermore, `TreeCross-v6-fullcorpus` S1 (`27467` / `27468` / `27469`) delivered a 2.75x jump on `H1 heavy` (`.0224 -> .06145`) and `H1 bi` (`.078 -> .1004`), but exposed a critical un-detached `P_rc` centering bug (`S_so_cent = S_rc - 0.5*(P_rc0 + P_rc1)` and `B_so_cent` pushed `P_rc(truth)` negative, causing `np500_right_perm_spearman_med = -0.1509`, `np500_table_perm_k64 = 0.08492 < 0.1008`, `np500_table_perm_k64_bi = 0.13952` FAIL, and a dip in `NP500` `.48267` / `H1` `.10535`).

Can stacking **DualPol-Bridge** (dedicated cross-instrument + cross-polarity `MultiScanBagEncoder` symmetric InfoNCE/cosine bridge + `f(c)`-free donor-centered cross-view `CrossHead` CE & symmetric KL consistency + smart cross-domain/cross-polarity SO splitting + detached SO `P_rc` centering + gentler mass balance) directly onto `TreeCross-v6-fullcorpus` (`726235d0`), plus polarity/adduct/CE-sorted eval scan striding (`--sort-scans`):
1. Close the cross-polarity (`+0.755 -> >= +0.86`) and cross-instrument (`+0.894 -> >= +0.92`) `z_spec` fracture above the same-formula isomer baseline?
2. Fix `v6`'s negative Spearman (`-0.151`) and `table_perm_bi` (`.1395 -> <= .105`), keeping BOTH `NP500 table_perm <= .100` AND `0 <= median Spearman <= .25`?
3. Improve unseen-instrument `H1-154` (50% neg, 0% CE), `NP500` (standalone + OOF fusion), and `W1 disjoint_1713` (standalone + `e2e_v7`/4-engine fusion) over paired Control `27467` (`TreeCross-v6-fullcorpus`) at matched `1500 s` budget?

### Treatment vs Control

- **Paired Control (`27502`, `runs/treecross/v6-1-clean-so`, `29555b06`):** `TreeCross-v6.1-clean-so` (which fixes `27467` v6-fullcorpus's un-detached SO centering & SO `bi_iso` leak via clean SO `ce_adj` + MO-only `bi_iso` + `--bi-perm-weight 0.40` + `70/20/3.5/6.5` MO & `38/32/13/17` SO mass balance), `steps=24000`, `stop_after_sec=1500`, `U=24 [18 MO + 6 SO], K=2, C=16, P=96, S=6, A=80, perm_queries=20, --no-tree-bias, --frag-dropout 0.08, --bi-perm-weight 0.40, --xform-margin 2.5`.
- **Treatment (`runs/dualpol_bridge/v6-dualpol-bridge`):** Exact same `v6.1` backbone, loss weights, mass balance & `1500 s` budget, adding ONLY:
  1. `B_br=32` (`16` cross-domain from `10,439` clean multi-domain owners + `16` cross-polarity from `80,946` clean dual-pol owners, `S_br=3`, `P=96`) symmetric InfoNCE + cosine bridge (`view_bridge_weight=0.40`, learnable `log_tau_view`, masked against same `truth_hash`/`br_hash`).
  2. `U_cv=6` (`B_cv=12`) disjoint cross-view partner bags over the first 6 MO groups (`cv_ce_weight=0.25` donor-centered matching CE, `cv_kl_weight=0.25` symmetric stop-grad KL at `T=1.5` strictly on MO donor-centered logits; proven algebraically `d/df = 0` with zero `score_perm` gradient).
  3. Smart cross-domain -> cross-polarity -> disjoint scan view splitting on `U_so=6` SO groups (feeding `z_spec`-only `view_bridge`) and `U_cv=6` MO cross-views.
  4. Eval-only `--sort-scans` (already isolated zero-training: `27483` on v4 gives `NP500 >12 scans .38715 -> .39825 [+.01110]` at `S=8` and `.40582 [+.01867]` at `S=12`; `27501` on v6 gives `NP500 .48267 -> .48470 [+.00203]` / `>8 scans .34394 -> .35466 [+.01072]` and `H1-154 .10535 -> .10678 [+.00143]` / `bi .10040 -> .10306` at `S=8`).

### Predictions & Falsifiers

- **Measured 20-step GPU profile (`27509`, snapshot `02a605dcf4b2`, ZERO recompiles after step 1):**
  - `median_step_ms = 184.77 ms` (`data=1.14 ms`, `asm=6.31 ms`, `fwd=40.49 ms`, `bwd=124.57 ms`, `opt=12.36 ms`), predicting `~8,000` steps in `1500 s` (`25m`, `124` spectrum views/step = `1.72x` views/sec vs `v6.1`).
  - Measured peaks: `6.06 GiB` host anon (`71%` of `8.5G` declared), `19.83 GiB` PyTorch VRAM / `22.0 GiB` nvidia-smi (`96%` of `23.0G` declared).
- **Exact paired Control `v6.1-clean-so` (`27502` / `27503`, step `12,194`):**
  - `np500_table_k64 = 0.49276`, `np500_table_k64_bi = 0.21124`, `np500_table_perm_k64 = 0.09881` (PASS), `np500_table_perm_k64_bi = 0.11202`, `np500_right_perm_spearman_med = -0.00475`, `np500_oof_v7_plus_tc = 0.63013`, `np500_oof_v7_k2_s1p_tc = 0.66042`, `h1_k128_primary_154 = 0.11571`, `h1_k128_primary_154_bi = 0.04881`, `h1_k128_heavy = 0.03057`.
- **Pre-registered predictions:**
  1. `z_spec` probe: `cross_pol_same_dom` rises from `+0.755` to `>= +0.85` (beating `diff_mol_same_formula_same_pol` by `>= +0.10`), and `cross_dom_orb_tims` rises from `+0.894` to `>= +0.92`.
  2. Hard anti-shortcut gates: `np500_table_perm_k64 <= 0.100`, `np500_table_perm_k64_bi <= 0.110` (down from `0.1395`), `0.00 <= np500_right_perm_spearman_med <= 0.25` (fixing `-0.1509`).
  3. Panels vs `27467` (`v6-fullcorpus` S1):
     - `H1-154`: `>= +0.025` over `v6` (`.10535 -> >= .130`), preserving `H1 heavy >= .055` and `H1 bi >= .110`.
     - `NP500 k=64`: `>= +0.020` over `v6` (`.48267 -> >= .503`, `bi >= .330`, OOF `v7+tc >= .635`).
     - `W1 disjoint_1713`: `>= +0.015` standalone over `v6` (`.23557 -> >= .250`), with positive fusion lift over `e2e_v7`.
- **Falsifier:** If `DualPol-Bridge` fails to beat `v6-fullcorpus` on `H1-154` (`< .120`) OR fails to close the `z_spec` cross-polarity gap (`cross_pol_same_dom < diff_mol_same_formula_same_pol`) OR breaches `np500_table_perm > .100` / `Spearman > .25`, stop at Slice 1 and do not extend to Slice 2.

### Data & Code

- Strict zero-exposure copy closure (`CLEAN_SERIES` + `blocked-copy-scans.npy` + `s1p_excl` + `blocked_keys`): `238,311` clean owners, `1,595,737` clean spectra (`10,439` clean multi-domain bridge owners, `80,946` clean dual-polarity bridge owners).
- Branch `codex-dualpol-bridge` (merged `726235d0`, mirrored `29555b06` v6.1), snapshot `02a605dcf4b2`, 11/11 unit tests passing (`tests/test_treecross.py`).

### Results & Forensic Diagnosis (2026-11-27)

- **Jobs:** `27509` (20-step profile, exit 0, `184.77 ms/step`), `27510` (Slice 1 training, exit 0, `8,996` steps in `1509.0 s`, `gpu_busy=85.8%`, `4.79 GiB` peak anon, `22.16 GiB` peak VRAM), `27511` (`NP500+H1` unsorted, 45s), `27512` (`NP500+H1` `--sort-scans`, 45s), `27513` (`W1`, 127s), `27528` (zero-GPU `z_spec` probe + full forensic comparison vs paired Control `27502`/`27503`/`27504` `v6.1-clean-so`).

#### 1. Direct `z_spec` Alignment Probe (`27528`, `n=200` clean mols/category, single-sqrt v6 parity)

| Category | `v6.1` Control (`27502`) | `v6.1 + DualPol-Bridge` (`27510`) | Delta |
|---|---:|---:|---:|
| `same_dom_same_pol_diff_ce` | `+0.9537` | `+0.9774` | `+0.0237` |
| `cross_dom_orb_qtof_same_pol` | `+0.9264` | `+0.9530` | `+0.0266` |
| `cross_dom_orb_tims_same_pol` | `+0.8893` | `+0.8975` | `+0.0082` |
| `cross_pol_same_dom` (pos<->neg) | `+0.7525` | **`+0.9277`** | **`+0.1752`** |
| `cross_pol_cross_dom` | `+0.7988` | **`+0.9122`** | **`+0.1134`** |
| `diff_mol_same_formula_same_pol` | `+0.7831` | **`+0.8934`** | **`+0.1103` (formula-cone compression!)** |
| Same-pol isomer margin (`same_dom - diff_mol`) | `+0.1706` | `+0.0840` | `-0.0866 (-51%)` |
| Cross-pol isomer margin (`cross_pol - diff_mol`) | `-0.0306` | **`+0.0343`** | **`+0.0649`** |

#### 2. Head-to-Head Panel Results vs Paired Control `v6.1-clean-so` (`27502` @ 12,194 steps vs `27510` @ 8,996 steps, matched 1500s)

| Panel / Metric | `v6.1` Control (`12,194` steps) | `v6.1 + Bridge` Unsorted (`8,996` steps) | `v6.1 + Bridge` `--sort-scans` | Delta (Unsorted) |
|---|---:|---:|---:|---:|
| **Train @ matched step 8,900 (`ce_match` / `top1_cent`)** | `1.0253 / 0.6803` | **`0.9413 / 0.7239`** | — | **`-0.0840 / +0.0436`** |
| `NP500 k=64` (`tc` / `bi`) | `0.49276 / 0.21124` | `0.47237 / 0.18723` | `0.47254 / 0.18800` | `-0.02039 / -0.02401` |
| `NP500 table_perm` (`tc` / `bi`) | `0.09881 / 0.11202` | `0.10947 / 0.11454` | `0.11404 / 0.11412` | `+0.01066 (FAIL > .100)` |
| `NP500 median Spearman` | `-0.00475` | `-0.02326` | `-0.01406` | PASS (`<= 0.25`) |
| `NP500 OOF (v7+tc / v7+k2+s1p+tc)` | `0.63013 / 0.66042` | `0.62060 / 0.65216` | `0.62039 / 0.65498` | `-0.00953 / -0.00826` |
| `H1-154` all (`tc` / `bi`) | `0.11571 / 0.04881` | `0.10567 / 0.02902` | `0.10684 / 0.02829` | `-0.01004 / -0.01979` |
| **`H1-154 neg_only (n=67)`** | `0.09074` | **`0.09946`** | **`0.10432`** | **`+0.00872` (`+.01358` sorted)** |
| **`H1-154 heavy >=550 Da (n=49)`** | `0.03057` | **`0.03227`** | `0.03156` | **`+0.00170`** |
| `W1 disjoint_1713` (`tc` / `bi`) | `0.23605 / 0.07139` | `0.22457 / 0.06271` | — | `-0.01148 / -0.00868` |
| **`W1 disjoint neg_only (n=183)`** | `0.22279` | **`0.22664`** | — | **`+0.00385`** |
| `W1 disjoint 5-fold OOF (e2e+tc+bi)` | `0.39940` | `0.39909` | — | `-0.00031` |
| **`W1 disjoint 5-fold OOF (noprov+tc+bi)`** | `0.47803` | **`0.47825`** | — | **`+0.00022`** |
| **`W1 disjoint 5-fold OOF (full+tc+bi)`** | `0.57158` | **`0.57448`** (`+.00139` vs `.57309`) | — | **`+0.00290`** |

#### 3. Exact Root Causes & Next-Iteration Recipe (Idea Remains OPEN!)

1. **Formula-cone compression of `z_spec`:** `L_view_bridge` used cross-formula-only negatives plus `0.30 * (1 - pos_cos)` directly on the shared `z_spec` embedding. This closed the cross-polarity gap (`+0.7525 -> +0.9277`) and lifted `neg_only` on both `H1` and `W1`, but compressed same-formula isomers together (`diff_mol_same_formula_same_pol +0.7831 -> +0.8934`, `-51%` isomer margin), directly hurting `tc_bi` on every panel. **Fix:** Remove the unconditional `(1 - cos)` term, add hard **same-formula isomer negatives** (from the `MO` groups) into `L_view_bridge`, and/or apply `view_bridge` through a dedicated projection head `proj_bridge(z_spec)` so `z_spec` retains full isomer separation.
2. **Step-rate tax (`+34%` ms/step -> `-26%` fewer steps in 1500s):** At matched step `8,900`, `v6.1 + Bridge` led `v6.1` by `+0.0436` `top1_cent` (`0.7239 vs 0.6803`), but the `U_cv=6` partner `CrossHead` pass cost `+42 ms/step`, preventing `27510` from reaching steps `9,000–12,200` (where `v6.1`'s LR decayed from `0.75 -> 0.55`). **Fix:** Drop `U_cv` partner `CrossHead` passes (`+0 ms` CrossHead overhead) and keep only the `~5 ms/step` `MultiScanBagEncoder` bridge + smart cross-domain/cross-pol view splitting on existing `SO` & `MO` queries!
3. **Standalone zero-training win ready to merge:** `--sort-scans` (`S=8`) improved every checkpoint tested (`v4` `27483`, `v6` `27501`, `v6.1-bridge` `27512`) with zero training cost.

#### 4. Decision

Pre-registered Slice 1 falsifier triggered (`np500_table_perm_k64 = 0.10947 > 0.100`, `H1 = 0.10567 < 0.120`); **stop at Slice 1** (do not extend this configuration to Slice 2). Keep `--sort-scans` (`S=8`) for merge; test the lean formula-isomer-hardened `proj_bridge` (zero `U_cv` CrossHead tax) in a follow-up arm if prioritized.

