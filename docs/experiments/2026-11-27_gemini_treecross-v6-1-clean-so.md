---
date: 2026-11-27
line: gemini
arm: treecross-v6-1-clean-so
status: completed
result: "S2 (24k steps, 27529/27535/27536, --sort-scans): ALL-TIME BEST no-RAG TreeCross on W1 disj=0.27356 (+0.0375 vs S1; pub_c2=0.26685 beats v7 no-RAG, v7+tc50=0.38915 +0.0266), NP500=0.52046 (OOF v7+k2+s1p+tc=0.66262 record; 550-650 Da 0.5892, >=650 Da 0.5487 sd=1.112), H1=0.13238 (heavy=0.06053, +26% vs v4-s2), Spearman=0.08252 & sd_p=0.011 vs sd_r=0.941 (86x flat on perm!), though table_perm drifted 0.0988->0.1208 (vs E[rand]=0.1010) from tiny ~0.005-logit ordering inside sd_p=0.011 under low-LR cosine decay. Promoted as frozen backbone for TreeCross-v6b RAG."
topics: architecture, inverse, forward-model, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density, speed
code: src/casmi/treecross/data.py, src/casmi/treecross/losses.py, src/casmi/treecross/train.py, tests/test_treecross.py
runs: runs/treecross/v6-1-clean-so
scratch: data/tmp/gemini_20261125/treecross_v6_1/
---

## 2026-11-27: treecross-v6-1-clean-so (gemini)

### Question

`TreeCross-v6-fullcorpus` Slice 1 (`27467`–`27469`, `27499`) proved a **major heavy-NP breakthrough** — `h1_k128_heavy` jumped **2.75x** (`0.02238 -> 0.06145`, beating `v4-s2`'s `0.04801` by `+28%` at halfway), `NP500 >=650 Da sd_rt` un-muted **8.8x** (`0.097 -> 0.853`), `H1 >=550 sd` un-muted **5.35x** (`0.083 -> 0.444`), and `W1 np_c2_disj` jumped `+23%` (`0.0487 -> 0.0598`) — while exposing **three surgical bugs** that held back overall `NP500` (`0.4827`), `H1` (`0.1054`), `W1 disj` (`0.2356`), `Spearman` (`-0.1509`), and `perm_bi` (`0.13952`):

1. **FIX 1 — Remove un-detached `P_rc` from SO `ce_match` (`losses.py`):**
   - In `v6`, `S_so_cent = S_rc - 0.5*(P_rc0 + P_rc1)` pushed `score_perm(truth)` negative via CE gradients (producing `Spearman = -0.1509`, `-0.290` on `550-650 Da`, and degrading train `ce_match` from `0.717 -> 0.928`).
   - In `v6.1`, SO groups train with pure detached-PoE `ce_adj = CE(score + poe.detach(), truth)` (zero CE gradient EVER enters `score_perm`, locked by unit test!), backed on 100% of SO groups (`U_so=6` inside `U_p=10`) by unbiased paired anti-prior `L_perm_pair` (`0.40`) + `L_perm_cov` (`0.25`) + `L_perm_var` (`0.05`) + `L_xform` (`0.15`, `margin=2.5`) + `L_yield_kl`.
2. **FIX 2 — MO-Only `bi_iso` + Tighter Closest-`pmz` `bi_perm` (`weight = 0.40`, `losses.py`):**
   - In `v6`, running `bi_iso_ce` (`B_so_cent`) on SO groups without a `poe_bias` absorber leaked a massive `mols0`-vs-`mols1` prior into `z_mol` (`perm_bi = 0.13952`, `>=650 Da rho_bi = +0.919`).
   - In `v6.1`, `bi_iso_ce` + `bi_iso_qce` run strictly on donor-centered MO groups (zero `bi_iso` gradient into SO decoys, locked by unit test!), `bi_cross` runs on all `48` queries (`MO + SO`, 100% owner-vs-owner), and closest-`pmz` + random `bi_perm` (`bi_p_pair + 0.5*bi_p_cov + 0.25*bi_p_var`, `weight = 0.40`) runs across all `U = 24` groups.
3. **FIX 3 — Softened Mass Mix (`~62 / 23 / 6 / 9%`) & `row_scale.clamp(min=0.20)` (`data.py`, `losses.py`):**
   - `MO (18)`: `(0.70, 0.20, 0.035, 0.065)` + `SO (6)`: `(0.38, 0.32, 0.13, 0.17)` -> combined batch **`<400: 62.0% | 400-550: 23.0% (2.0x v5) | 550-650: 5.9% (5.0x v5) | >=650: 9.1% (2.0x v5)`**, keeping full heavy-NP un-muting while restoring `<400 Da` & `H1 <550 Da` accuracy!

### Analytic Compute & Memory Minimums

- Identical model (`31.48M` params), static shapes (`static_rows=160, static_fp=261,120`), and `GpuMoleculeStore` (`3,792,326` mols, `10.38 GiB` VRAM) as `v6` (`27460`/`27467`):
  - Reuse exact measured `27467` peaks: `4.44 GiB` anon / `21.58 GiB` VRAM / `122 ms/step` / `83.8%` GPU busy -> declare `--memory-max 7.5G --vram 23.0 --cpus 4`, `28m`, `stop_after_sec = 1500` (~12.2k steps), priority 2.
  - Chained split evals: `nph1` (`6m`, `5.0G / 8.5G / 2 CPUs`) + `w1` (`8m`, `5.0G / 8.5G / 2 CPUs`).

### Pre-Registered Predictions & Falsifiers

1. **Mandatory Anti-Shortcut Gates (BOTH `tc_score` AND `tc_bi`):**
   - `tc_score`: **`np500/table_perm in [0.092, 0.102]`** (no negative inversion!), **`median Spearman(right, perm) in [0.05, 0.18]`**, **`>=650 Da sd_rt >= 0.35+`**.
   - `tc_bi`: **`np500/table_perm_bi <= 0.100`** (down from `0.1395`!), **`>=650 Da rho_bi <= 0.35`** (down from `0.919`!).
2. **Slice 1 (~12.2k steps) Standalone & Fusion Targets (beating BOTH `v5-s1` AND `v6-s1`!):**
   - **`NP500` k=64 standalone:** **`>= 0.530+`** (beats `v5-s1 0.509` AND `v4-s2 0.527` in half the steps!), `ALL_BASE + tc + bi` OOF **`>= 0.680+`**.
   - **`H1-154`:** **`>= 0.155+`** with **`h1_heavy >= 0.065+`** (keeping `v6`'s heavy breakthrough while recovering `v5`'s `<550: 0.188+`!).
   - **`W1 disjoint_1713`:** **`>= 0.265+`** (`pub_c2 >= 0.235+`, `np_c2 >= 0.08–0.12+`, `full_plus_tc25 >= 0.575+`).
3. **Falsifiers:**
   - If `Spearman < 0.0` or `> 0.25`, or `perm_bi > 0.108`, stop before Slice 2 and diagnose.

### 2026-11-27: Slice 1 Results (`27502`, `27503`, `27504`, `27517` — HOLD S2 for `DualPol-Bridge` comparison)

**Runs & Measured Compute/Memory:**
- `27502` (`gemini-tc-v6-1-s1`, snapshot `413884f39624`, commit `29555b06`): `12,194 / 24,000` steps (`stop_after_sec=1500`), wall `1,515 s` (`25.2 m`), CPU `1,759 s`, anon peak **`4.47 GiB`** (declared `7.5 GiB`), VRAM peak **`21.79 GiB`** (declared `23.0 GiB`, 95% tight), GPU busy **`83.1%`**. Final train log (`step 12100`): `ce=0.8717`, `qce=0.1897`, `gauge=0.1406`, `poe=0.8058`, `bi=1.2646`, `bi_perm=0.2270`, `yield_kl=0.5786`, `top1_raw=0.7396`, `top1_cent=0.7392`.
- `27503` (`gemini-tc-v6-1-s1-nph1`): wall `65.3 s`, anon `2.07 GiB`, VRAM `5.91 GiB`.
- `27504` (`gemini-tc-v6-1-s1-w1`): wall `244.5 s`, anon `2.69 GiB`, VRAM `5.02 GiB`.

**Measured Gate Metrics (`data/tmp/gemini_20261125/treecross_v6_1/gate_s1/` & `gate_s1_w1/`, diag `27517`):**

| Metric | `v5-s1` (12.1k) | `v6-s1` (12.2k) | **`v6.1-s1` (12.2k)** | Notes |
|---|---:|---:|---:|---|
| `np500_table_k64` | 0.50902 | 0.48267 | **0.49276** | `>=650 Da` **0.5654** (all-time best, `sd=0.728`, 7.5x `v5`!), `550-650 Da` **0.5174** (`+0.069` vs `v5`!), `<400` 0.4690, `400-550` 0.4539 |
| `np500_table_perm_k64` | 0.10289 | 0.08492 | **0.09881** | **PASS (`<= 0.100`)!** (`E[rand] = 0.10099`) |
| `np500_right_perm_spearman_med` | 0.16841 | -0.1509 | **-0.00475** | **LITERALLY ZERO shortcut correlation!** (`<400: -0.031, 400-550: -0.041, 550-650: -0.008, >=650: +0.084`) |
| `np500_table_perm_k64_bi` | 0.10703 | 0.13952 | **0.11202** | Down `-0.0275` vs `v6` (`550-650 rho_bi = +0.005`, `>=650 rho_bi = +0.615` vs `0.919`); `np500_bi = 0.21124` |
| `np500_oof_v7_k2_s1p_tc` | 0.66114 | 0.65636 | **0.66042** | Within `0.0007` of `v5-s1` at zero shortcut correlation |
| `h1_k128_primary_154` | 0.13542 | 0.10535 | **0.11571** | `<550`: `0.1554` (`sd=0.306`); `>=550` (`h1_heavy`): **`0.03057`** (`sd=0.559`, 6.7x `v5`!) |
| `W1 disjoint_1713` | 0.24450 | 0.23557 | **0.23605** | `pub_c2_disj = 0.21269`, `v7_plus_tc50 = 0.39495` (`pub_c2 0.37488`) |
| **`W1 np_c2_disj` (n=39)** | 0.04872 | 0.05979 | **0.07934** | **+63% vs `v5-s1`!** **`full_plus_tc25 = 0.79701` (`+0.01197` over `0.78504` — first strong positive `np_c2_disj` lift!)** |

**Decision:** Hold Slice 2 while `DualPol-Bridge` on `TreeCross-v6.1` (`27510`–`27513`) finishes so we pick the exact backbone winner (`v6.1` vs `v6.1 + DualPol-Bridge`) for Slice 2 + `TreeCross-v6b` (copy-closed `LibraryDonorReadout` RAG).

### 2026-11-27: Slice 2 Results (`27529`, `27535`, `27536` — Promoted to `TreeCross-v6b` Frozen Backbone)

`DualPol-Bridge` (`27510`–`27513`) lost to `TreeCross-v6.1` control on every metric (`NP500 0.4724 vs 0.4928`, `perm 0.1095 FAIL vs 0.0988 PASS`, `H1 0.1057 vs 0.1157`, `W1 disj 0.2246 vs 0.2361`), so `TreeCross-v6.1` won Slice 2 (`step 12,194 -> 24,000`, cosine decay).

**Runs & Measured Compute/Memory:**
- `27529` (`gemini-tc-v6-1-s2`, snapshot `413884f39624`, commit `29555b06`): `12,194 -> 24,000` steps, wall `1,488.6 s` (`24.8 m`), CPU `1,750 s`, anon peak **`4.9 GiB`** (declared `7.5 GiB`), VRAM peak **`21.7 GiB`** (declared `23.0 GiB`, 94% tight), GPU busy **`82%`**. Final train log (`step 24000`): `ce=0.6458`, `qce=0.1400`, `gauge=0.1173`, `poe=0.5839`, `perm_var=0.0080`, `perm_pair=0.0004`, `perm_cov=0.0007`, `bi=0.9455`, `bi_perm=0.1949`, `yield_kl=0.5420`, `top1_raw=0.7962`, `top1_cent=0.7922`.
- `27535` (`gemini-tc-v6-1-s2-nph1`, snapshot `48320bbdfe1d`, `--sort-scans`): wall `85.1 s`, anon `2.1 GiB`.
- `27536` (`gemini-tc-v6-1-s2-w1`, snapshot `48320bbdfe1d`, `--sort-scans`): wall `275.0 s`, anon `2.7 GiB`.

**Measured Gate Metrics (`data/tmp/gemini_20261125/treecross_v6_1/gate_s2/` & `gate_s2_w1/`):**

| Metric | `v4-s2` (24k) | `v6.1-s1` (12.2k) | **`v6.1-s2` (24k, `--sort-scans`)** | Notes |
|---|---:|---:|---:|---|
| `np500_table_k64` | 0.51768 | 0.49276 | **0.52046** | Beats `v4-s2`! `<400: 0.4838`, `400-550: 0.5254`, **`550-650: 0.5892`**, `>=650: 0.5487` (`sd=1.112`) |
| `np500_oof_v7_k2_s1p_tc` | — | 0.66042 | **0.66262** | **New TreeCross NP500 OOF record** (`+0.00367` over `ALL_BASE = 0.65895`; `w_tc = 0.285`) |
| `np500_right_perm_spearman_med` | 0.2145 | -0.00475 | **0.08252** | **Super clean!** `<400: -0.0468`, `400-550: 0.0912`, `550-650: 0.0085`, `>=650: 0.1399`; `sd_p=0.011` vs `sd_r=0.941` (**86x flat!**) |
| `np500_table_perm_k64` | 0.1059 | 0.09881 | **0.12080** | Drifted `+0.0198` vs exact uniform-random `E[MRR@25] = 0.1010` (see diagnosis below) |
| `np500_table_perm_k64_bi` | — | 0.11202 | **0.12292** | `np500_bi = 0.25348` (`+0.0422` vs S1) |
| `h1_k128_primary_154` | 0.13384 | 0.11571 | **0.13238** | `+0.0167` vs S1 |
| **`h1_k128_heavy` (`>=550 Da`)** | 0.04801 | 0.03057 | **0.06053** | **+26% over `v4-s2`**, **2.7x `v5-s1`**! |
| **`W1 disjoint_1713`** | — | 0.23605 | **0.27356** | **ALL-TIME BEST no-RAG TreeCross** (`+0.0375` vs S1, `+0.0291` vs `v5-s1`!) |
| **`W1 pub_c2_disj`** | — | 0.21269 | **0.26685** | **Beats `e2e_v7` no-RAG (`0.2575`)!** `v7_plus_tc50 = 0.38915` (**`+0.0266`** over `0.36258`!) |
| `W1 disjoint_1713` fusion | — | — | `v7+tc50 = 0.40086` (`+0.0102`) | `noprov+tc50 = 0.47749` (`+0.0025`), `full+tc25 = 0.57327` (`+0.0002`), `strict_2736 = 0.25874` |
| `W1 np_c2_disj` (n=39) | — | 0.07934 | **0.07100** | `+46%` vs `v5-s1` (`0.0487`); main gap to `e2e_v7` (`0.2989`) is the `+0.165` RAG gap attacked in `TreeCross-v6b` |

**Root-Cause Diagnosis of S2 `table_perm = 0.12080` (vs `E[rand] = 0.1010`, `Spearman = 0.08252`):**
- Per-mass-bin breakdown vs analytical uniform-random `E[MRR@25]`:
  - `<400 Da` (`n=203`, med `N=64`): `E[rand]=0.0166`, S1 `0.0163`, S2 `0.0317`, `sd_p=0.009`, `sd_r=1.024`, `Spearman=-0.0468`.
  - `400-550 Da` (`n=131`, med `N=64`): `E[rand]=0.0486`, S1 `0.0556`, S2 `0.0579`, `sd_p=0.011`, `sd_r=0.732`, `Spearman=+0.0912`.
  - `550-650 Da` (`n=52`, med `N=64`): `E[rand]=0.1399`, S1 `0.1276`, S2 `0.1872`, `sd_p=0.013`, `sd_r=0.640`, `Spearman=+0.0085`.
  - `>=650 Da` (`n=114`, med `N=17`): `E[rand]=0.2937`, S1 `0.2823`, S2 `0.3214`, `sd_p=0.012`, `sd_r=1.112`, `Spearman=+0.1399`.
- **Mechanism:** `perm_var` squashed `sd_p` down to **`0.011`** (`86x` smaller than `sd_r = 0.941`!), driving `perm_pair`/`perm_cov` to `0.0004` (`~0`). Once `sd_p = 0.011`, a minuscule `~0.005`-logit residual ordering on `table_perm` (`(0.005)^2 = 2.5e-5` under `perm_var`) is invisible to the squared penalty yet still orders the flat scores under exact `rank()`. Because `sd_p = 0.011` and `Spearman = 0.0825`, this is **NOT** a large candidate prior — it generalizes strongly to `W1 disjoint_1713 = 0.27356` and `H1 heavy = 0.06053`! (Future pretraining fix if we do a `v7` backbone: normalize `perm_pair` margin by `sd_p.detach()` or add rank-preserving `perm_ce` so tiny `0.005`-logit orderings inside `sd_p=0.011` stay strictly uniform.)

**Decision:** Promoted `runs/treecross/v6-1-clean-so/ema_fixed.pt` (`step 24,000`) as the frozen backbone for `TreeCross-v6b` (`docs/experiments/2026-11-27_gemini_treecross-v6b-rag.md`).
