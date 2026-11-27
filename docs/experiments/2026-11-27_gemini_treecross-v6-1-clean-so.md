---
date: 2026-11-27
line: gemini
arm: treecross-v6-1-clean-so
status: running
result: "unknown"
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
