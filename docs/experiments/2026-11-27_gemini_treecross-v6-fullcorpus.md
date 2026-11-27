---
date: 2026-11-27
line: gemini
arm: treecross-v6-fullcorpus
status: stopped
result: "MIXED S1 — BREAKTHROUGH heavy-NP un-muting (H1 heavy 2.75x 0.0224->0.0615 beats v4-s2, NP500 >=650 sd 8.8x 0.097->0.853, H1 >=550 sd 5.35x 0.083->0.444, W1 np_c2 0.0487->0.0598, h1_bi 0.078->0.1004); FAIL negative anti-prior bug (Spearman=-0.1509, perm_bi=0.1395, NP500 0.4827, H1 0.1054, W1 disj 0.2356): 27467 (12,224 steps, 25.2m, 4.4G anon / 21.58G VRAM, 84% GPU busy). Root cause proven (27499): un-detached P_rc in S_so_cent pushed score_perm(truth) negative (rho=-0.290 on 550-650 Da), un-detached SO bi_so_cent leaked mols0-vs-mols1 prior into z_mol (rho_bi=+0.919, perm_bi=0.409 on >=650 Da), and <400 Da cut too sharply (83%->48%). Skip S2 -> fixed in TreeCross-v6.1."
topics: architecture, inverse, forward-model, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density, speed
code: src/casmi/treecross/data.py, src/casmi/treecross/losses.py, src/casmi/treecross/train.py, src/casmi/treecross/model.py, tests/test_treecross.py
runs: runs/treecross/v6-fullcorpus
scratch: data/tmp/gemini_20261125/treecross_v6/
---

## 2026-11-27: treecross-v6-fullcorpus (gemini)

### Question

Forensic autopsy of `TreeCross-v5-yield` Slice 1 (`27351`, `27452`, `27458`) showed that `v5` achieved our cleanest-ever anti-shortcut metrics (`median Spearman = 0.16841`, `np500_table_perm = 0.10289` vs uniform random `0.10099`), jumped `+0.020` on `NP500`, `+0.021` on `W1 disjoint`, and beat `v4-s2` on `H1-154` (`0.13542`, `<550 Da 0.1882`) in half the steps — yet remained severely muted on heavy NPs (`>=550 Da sd = 0.083–0.134`, `H1 heavy = 0.0224`, `W1 np_c2_disj = 0.0487`).

Diagnostics `27452` and `27458` isolated **FOUR** concrete defects fixed simultaneously in `TreeCross-v6-fullcorpus`:

1. **Restore ALL 22,363 Rivaled Single-Owner Clean Measured Molecules (+11,100 Heavy NPs >= 400 Da!) Under Strict V4 Zero-Exposure Closure (`data.py`):**
   - `TreeCross`'s `multi-owner >= 2` filter discarded **22,718 clean measured molecules** (`71.5%` non-`e180` NPs/public vs `27.0%` in multi-owner): **60.3%** of all `550-650 Da` NPs (`1,416`), **42.3%** of `400-550 Da` (`8,072`), and **31.9%** of `>=650 Da` (`1,771`).
   - Of these, **22,363 (`98.4%`)** already have clean same-formula DB decoys (`22,099`), `switch1` near-isomers (`21,602`), and/or `generated_far` rivals (`9,693`), all verified present in prebuilt `mols0/1/5/6` under the exact V4 closure (`CLEAN_SERIES` + `blocked-copy-scans.npy` + `s1p_excl` — ZERO leaks!).
   - Every batch of `U=24, K=2` now pairs **`U_so = 6` single-owner groups** (slots `0..5`, each with `1 truth + up to 4 switch1 + up to 2 gen_far + DB decoys` and disjoint multi-scan `K=2` views when `n_scans >= 2`) with **`U_mo = 18` multi-owner groups** (slots `6..23`, full symmetric `(K=2)` donor-centered + quartet contrast).
2. **Exact Algebraic `f(c)` Cancellation on Single-Owner Slates (`losses.py`, `perm_queries = 20`):**
   - Placing all `U_so = 6` single-owner groups inside `U_p = 10` (`perm_queries = 20`: all `6` SO + `4` MO groups) gives **100% of single-owner slates** paired `(p1, p2)` wrong-formula anti-prior (`src_1 = closest-pmz`, `src_2 = random`) AND algebraic perm-centered CE `S_so_cent = S_rc - 0.5*(P_rc0 + P_rc1)` (`d/df = 0` identically, mirroring MO `ce_cent`!).
   - `L_yield_kl`, `L_xform` (`margin = 2.5`), `L_perm_pair`, `L_perm_cov`, `L_perm_var`, and `bi_cross` + `bi_so_cent` + `bi_perm` all train across 100% of restored single-owner NPs!
3. **Mass-Balanced & Minor-Adduct-Boosted Sampling (`data.py`):**
   - Replaces `<400 Da: 83.1% / 400-550: 11.3% / 550-650: 1.18% / >=650: 4.46%` starvation with explicit mass-bin quotas:
     - `MO (18 slots)`: `(0.56, 0.27, 0.05, 0.12)`
     - `SO (6 slots)`: `(0.25, 0.35, 0.18, 0.22)`
     - Combined batch mass mix: **`<400: 48.3%, 400-550: 29.0%, 550-650: 8.3% (7.0x!), >=650: 14.5% (3.3x!)`** (~8–12 passes/owner on heavy NPs per Slice 1, zero overfitting, AND ~5.5 `>=550 Da` groups per batch for true same-mass `closest-pmz` wrong-formula pairing!).
   - Adds mild `minor_adduct_boost = 2.0` (`[M+H]+=1.0, [M-H]-=1.4, other=2.0`) when drawing scans on multi-adduct owners so `[M+Na]+`, `[M+NH4]+`, `[M+CH2O2-H]-`, `[M+Cl]-` are no longer drowned by `[M+H]+`.
4. **Un-Mute Heavy Scale (`row_scale.clamp(min=0.15)`), Trim `frag_dropout` (`0.20 -> 0.08`), and Fix `bi_perm` (`closest-pmz + random`, `weight = 0.30`):**
   - Lowers `row_scale` floor from `0.50 -> 0.15` so heavy queries with `sd in [0.15, 0.50]` stay truly scale-invariant.
   - Reduces `frag_dropout` `0.20 -> 0.08` (+15% more real fragment & `YieldHead` supervision per step).
   - Fixes `bi_perm` to pair each group with its **closest-`pmz` distinct group + random group** (plus `0.15 * bi_p_var`, `bi_perm_weight = 0.30`) and adds `bi_so_cent` on SO groups to crush `>=650 Da rho_bi = 0.814 -> <= 0.30`.

### Analytic Compute & Memory Minimums

- Model: `~31.8M` params (identical to `v5`, `--no-tree-bias`, `use_yield_head=True`, 100% compatible with `eval.py`).
- `GpuMoleculeStore`: `~3.79M` active clean molecules (`238k` owners + `1.90M` DB decoys + `1.41M` switch1 + `248k` gen_far) -> predicted **`~5.4 GiB` VRAM** (`+1.5 GiB` vs `v5`).
- Batch geometry: `U=24 (18 MO + 6 SO), K=2, C=16, P=96, A=80, S=6`, `perm_queries=20` (`U_p=10`), static caps raised (`static_rows=160, static_fp=261,120`) for zero recompiles on heavy-rich batches.
- Predicted GPU step time: **`110–130 ms/step`** (`+12 ms` from `perm_queries 12 -> 20` and denser heavy graphs), **`~4.8 GiB` anon / `~19.0–20.0 GiB` VRAM** -> verify exact peaks & zero recompiles in a 20-step GPU profile before launching Slice 1!
- **Measured 20-step GPU profile (`27460`, snapshot `857ead00a89d`, commit `124a2038`):**
  - `GpuMoleculeStore`: `3,792,326` active clean molecules (`10.38 GiB` VRAM in `21.9 s`).
  - **ZERO recompiles** after step 1 cold compile (`149.1 s`, cached): **`123.69 ms/step` median** (`mean 124.64 ms`, `data=0.44, asm=3.45, fwd=31.62, bwd=79.65, opt=8.29 ms`), `~11.9k` steps per `1500 s` slice.
  - Peaks: `torch.cuda.max_memory_allocated = 19.73 GiB`, `nvidia-smi` VRAM peak **`21.7 GiB`**, host anon peak **`5.61 GiB`** (cold compile).
  - Slice 1 declarations: `--memory-max 7.5G --vram 23.0 --cpus 4`, time limit `28m`, `stop_after_sec = 1500`, chained evals `nph1` (`6m`, `5.0G / 8.5G`) and `w1` (`8m`, `5.0G / 8.5G`).

### Pre-Registered Predictions & Falsifiers

1. **Mandatory Anti-Shortcut Gates (BOTH `tc_score` AND `tc_bi`):**
   - `tc_score`: **`np500/table_perm <= 0.098`**, **`median Spearman(right, perm) <= 0.20`**, **`>=650 Da tc_sd >= 0.35+`** (un-muted >3.5x vs `v5`'s `0.097`!).
   - `tc_bi`: **`np500/table_perm_bi <= 0.098`**, **`>=650 Da rho_bi <= 0.30`** (down from `v5`'s `0.814`!).
2. **Slice 1 (`~11–12k` steps, `28m`) Standalone & Fusion Targets:**
   - **`NP500` k=64 standalone:** **`>= 0.560`** (`550-650 Da >= 0.55+`, `>=650 Da >= 0.58+`), **`ALL_BASE + tc + bi` OOF `>= 0.684+`**.
   - **`H1-154` (0% CE):** **`>= 0.170`** (**`h1_heavy >= 0.08–0.12+`**, 4–5x `v5-s1`'s `0.0224`!).
   - **`W1 disjoint_1713`:** standalone **`>= 0.290`** (**`np_c2_disj >= 0.14+`**, ~3x `v5-s1`'s `0.0487` and matching/beating `e2e_v7_norag 0.1340`!), **`noprov + tc` OOF `>= 0.482+`**, **`full + tc` OOF `>= 0.576+`**.
3. **Falsifiers:**
   - If `table_perm > 0.105` or `Spearman > 0.25` on Slice 1, diagnose SO anti-prior balance before Slice 2.
   - If `>=650 Da tc_sd < 0.20` or `h1_heavy < 0.05` despite 3.3–7x more heavy sampling + full corpus + `row_scale` floor fix, inspect heavy-NP `w_hit` & `poe_bias` saturation before scaling.

### 2026-11-27: Slice 1 Results & Exact Bug Autopsy (`27467`, `27468`, `27469`, `27499` -> STOP before S2)

**Runs & Measured Compute/Memory:**
- `27467` (`gemini-tc-v6-s1`, snapshot `857ead00a89d`, commit `124a2038`): `12,224 / 24,000` steps (`stop_after_sec=1500`), wall `1,510 s` (`25.2 m`), CPU `1,638 s`, anon peak **`4.44 GiB`** (declared `7.5 GiB`), VRAM peak **`21.58 GiB`** (declared `23.0 GiB`, 94% tight), GPU busy **`83.8%`**. Final train log (`step 12200`): `ce=0.9283` (degraded vs `v5` `0.7169`!), `qce=0.2207`, `poe=0.8315`, `bi=1.1651`, `bi_perm=0.2291`, `yield_kl=0.5598`, `top1_raw=0.7233`, `top1_cent=0.7088`.
- `27468` (`gemini-tc-v6-s1-nph1`): wall `71.4 s`, anon `2.05 GiB`, VRAM `5.91 GiB`.
- `27469` (`gemini-tc-v6-s1-w1`): wall `305.0 s`, anon `2.64 GiB`, VRAM `5.02 GiB`.

**Measured Gate Metrics (`data/tmp/gemini_20261125/treecross_v6/gate_s1/` & `gate_s1_w1/`, diag `27499`):**
- **Heavy-NP Un-Muting Breakthrough:**
  - **`h1_k128_heavy = 0.06145`** (**2.75x** `v5-s1`'s `0.02238`, already beats `v4-s2`'s `0.04801` by `+28%` at halfway!), `H1 >=550 sd = 0.444` (**5.35x** `v5-s1`'s `0.083`!).
  - **`NP500 >=650 Da sd_rt = 0.853`** (**8.8x** `v5-s1`'s `0.097`!, with `sd_perm = 0.007`), `550-650 Da rt = 0.4784` (`+0.030` vs `v5-s1`, `sd = 0.243` 1.8x!).
  - **`h1_k128_primary_154_bi = 0.1004`** (`+28%` vs `v5-s1` `0.0783`), **`W1 np_c2_disj = 0.05979`** (`+23%` vs `v5-s1` `0.04872`), **`pub_c2_disj = 0.22197`** (`+0.003` vs `v5-s1`).
- **Two Exact Bugs Exposed (`27499`):**
  1. **Un-detached `P_rc` in `S_so_cent = S_rc - 0.5*(P_rc0 + P_rc1)`:** Because SO truths only appear as truths in `S_rc` and never in `P_rc`, `CE(S_so_cent)` pushed `P_rc(truth)` negative, creating a **negative anti-prior** that tracked SO share bin-for-bin: `<400 rho=-0.059`, `400-550 rho=-0.133`, `550-650 rho=-0.290`, `>=650 rho=-0.190` (`median Spearman = -0.1509`, `np500_table_perm = 0.08492` below uniform random `0.10099`!), fighting `ce_match` (`0.928` vs `0.717`) and hurting overall `NP500` (`0.48267`), `H1` (`0.10535`, `<550: 0.1258`), and `W1 disj` (`0.23557`).
  2. **SO `bi_so_cent` + `bi_iso_ce` without a second owner / `poe_bias`:** Leaked a massive `mols0`-vs-`mols1` prior into `z_mol` (`np500_table_perm_k64_bi = 0.13952` FAIL; `>=650 Da bi_pm = 0.4092`, `rho_bi = +0.919`!).
  3. **Aggressive `<400 Da` down-sampling (`83% -> 48%`):** Combined with bug #1, depressed `<400` (`0.4587`) and `H1 <550` (`0.1258`).

**Decision:** STOP before Slice 2. Launch **`TreeCross-v6.1`** (`2026-11-27_gemini_treecross-v6-1-clean-so.md`) keeping the full 22.4k SO corpus & heavy un-muting while fixing all 3 bugs (`ce_adj`-only on SO with zero CE grad into `score_perm`, MO-only `bi_iso` + all-`U` closest-`pmz` `bi_perm=0.40`, and softened `~62/23/6/9%` mass mix).
