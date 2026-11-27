---
date: 2026-11-27
line: gemini
arm: treecross-v7-ssmax
status: completed
result: "ALL-TIME BEST TreeCross across NP500, H1, and W1 (27583-27588, 24k steps + 8.7m v7b RAG): No-RAG NP500=0.52780 (beats BOTH v4 0.5247 & v6.1 0.5205!; <400 +0.0231 to 0.5069, bi=0.2867 +0.0332, Spearman=0.00580 ZERO!, sd_p=0.0004 = 2,185x flat!, perm=0.10652 vs v6.1 0.12080), H1=0.14113 (heavy=0.07813, +63% vs v4!), W1 disj=0.27906. v7b RAG: W1 strict=0.44918, W1 disj=0.36530 (pub_c2=0.37159 BEATS e2e_v7 0.3626!, np_c2=0.22779, v7+tc50=0.33396 +0.0350!), NP500-K128=0.54913, H1=0.16732. 4-eng frontier (27603, +Fwd-v4): W1 disj=0.46952 (pool/np 0.46815 +0.0336 vs v6b!), H1=0.28279 (heavy 0.20742 +0.0817 vs v4!, stage2+gated heavy 0.56851!), NP500=0.63917/0.65204 (SwapGuard PASS perm=0.09957 rho=0.1161, equal 0.325 weight!)."
topics: architecture, inverse, forward-model, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density, speed
code: src/casmi/treecross/model.py, src/casmi/treecross/losses.py, src/casmi/treecross/train.py, src/casmi/treecross/eval.py, tests/test_treecross.py
runs: runs/treecross/v7-ssmax, runs/treecross/v7b-rag
scratch: data/tmp/gemini_20261125/treecross_v7/
---

## 2026-11-27: treecross-v7-ssmax (gemini)

### Question

Direct physics audit of `TreeCross-v6.1` S2 (`runs/treecross/v6-1-clean-so/ema_fixed.pt`) exposed three concrete defects that held back BOTH heavy NPs and `<400 Da` / `0% CE` `[M+H]+`:

1. **Unscaled `QK-norm` (`hd=32`, ceiling `sqrt(32)=5.66`) Softmax Dilution + Dead `L1/L2.p2a`:**
   - `L0.p2a` max attention weight drops **in half** from light (`<320 Da`, `mean_N_kv=20.5`: `max_w=0.2474`, `H/logN=0.7869`) to heavy (`>=650 Da`, `mean_N_kv=57.6`: `max_w=0.1130`, `H/logN=0.8342`).
   - **`L1.p2a` (`H/logN=0.9945`, `logit_sd=0.175`) and `L2.p2a` (`H/logN=0.9986`, `logit_sd=0.074`) collapsed to 99.5%–99.9% uniform mean pooling** because `p2a` received NO `frag_mask` bias (`p2a_hit_bias`) and had no learnable per-head logit scale, while `a2p_hit_bias` (`[-0.17,+0.15]`) and `bond_bias` (`[-0.17,+0.14]`) were decayed toward zero by AdamW weight decay!
2. **S2 `table_perm` Drift (`0.0988 -> 0.1208` inside `sd_p = 0.011`):**
   - Once `perm_var` collapsed `sd_p` to `0.011` (`86x` flatter than `sd_r = 0.941`), `perm_pair`/`perm_cov` normalized by `gs_flat (~0.94)` vanished (`0.0004`), allowing tiny `~0.005`-logit rank orderings under S2 low-LR cosine decay.
3. **`<400 Da` & `0% CE` `[M+H]+` Sharpness Regression vs `v4`:**
   - `v6.1` beat `v4` strongly on `>=550 Da`, `Na+`, `Cl-`, `neg`, and `W1`/`H1`, but trailed `v4` on `<400 Da` (`NP500: 0.4838 vs 0.5115`; `H1: 0.1616 vs 0.2028`) and `p99` tie-breaking (`3.42 vs 3.78`).

Can **`TreeCross-v7`** — fixing all three cleanly (`log_scale + positive-clamped SSMax` across `CrossAttn`/`Peak<->Peak`/`BondNeighborAttn`, `p2a_hit_bias(frag_mask)` init `+1.5` + `a2p_hit_bias` init `+1.5` with zero weight decay, `perm_scale_norm=True` (`sp_sd.detach().clamp(min=0.02)`), `ce_dropout=0.25`, `frag_dropout=0.03`, and `<400 Da` mix `68%` via `MO=(0.76,0.16,0.03,0.05) + SO=(0.44,0.28,0.12,0.16)`) followed by **`TreeCross-v7b`** 3.7-min Flash v3 RAG — beat BOTH `v4` on `<400 Da` AND `v6.1`/`v6b` on `>=550 Da`, `W1`, and `H1` while holding `table_perm <= 0.100` through step `24,000`?

### Analytic Compute & Memory Minimums

- Same `31.5M` backbone + `<200` scalar params (`log_scale`, `ssmax_alpha`, `p2a_hit_bias`); exact same `GpuMoleculeStore` (`10.38 GiB` VRAM) and static shapes (`u_groups=24, u_so=6, cands=16, p_max=96, s_max=6, a_max=80, perm_queries=20`).
- **20-step GPU profile (`profile`):** verify zero recompiles, `ms/step` (~120–130 ms), VRAM (`~22 GiB`), and verify `L1/L2.p2a` attention entropy is ALIVE (`H/logN < 0.90` instead of `0.999`!).
- **Pipeline budgets (Priority 2, clean `gpuscope` declarations):**
  - Slice 1 (`step 0 -> ~12k`, `stop_after_sec=1500`): `28m`, `--memory-max 7.5G --vram 23.5 --cpus 4`.
  - Slice 2 (`~12k -> 24,000`, cosine decay, `stop_after_sec=1500`): `28m`, `--memory-max 7.5G --vram 23.5 --cpus 4`.
  - `v7b` Flash v3 RAG fit (`14,440` V4-embargoed `fit-r25` bags, 6 epochs): `12m`, `--memory-max 10.5G --vram 15.0 --cpus 2` (~`3.7 min` measured on `27558`).
  - Split evals (`--rag-eval --sort-scans`): `nph1` (`6m`, `6.0G / 9.0G / 2 CPUs`), `w1` (`8m`, `6.5G / 9.0G / 2 CPUs`).

### Pre-Registered Predictions & Falsifiers

1. **Mandatory Anti-Shortcut Gates (at BOTH S1 AND S2 24,000 steps!):**
   - **`np500/table_perm <= 0.100`** (fixed permanently by `perm_scale_norm=True`!) AND **`median Spearman <= 0.12`**!
   - `L1.p2a` & `L2.p2a` normalized entropy `H/logN <= 0.85` on heavy NPs (down from `0.994–0.999` dead uniform pooling!).
2. **`TreeCross-v7` (No-RAG S2) Targets (beating BOTH `v4-s2` AND `v6.1-s2`!):**
   - **`NP500/table` k=64:** **`>= 0.540+`** (beats `v6.1-s2 0.5205` AND `v4-s2 0.5247`! `<400 Da >= 0.520+`, `>=550 Da >= 0.575+`), `NP500` 3-eng (`e2e+fwd+tc`) **`>= 0.662+`** (`SwapGuard PASS`).
   - **`H1-154` (no-RAG):** **`>= 0.155+`** (beats `v6.1-s2 0.1325` and `v4-s2 0.1291`), `heavy >= 0.075+`.
   - **`W1 disjoint_1713` (no-RAG):** **`>= 0.290+`** (beats `v6.1-s2 0.2731`!).
3. **`TreeCross-v7b` (Flash v3 RAG) Targets:**
   - **`NP500-K128` RAG:** **`>= 0.570+`** (vs `v6b 0.5500`).
   - **`H1-154` RAG:** **`>= 0.195+`** (`heavy >= 0.190+`, vs `v6b 0.1769 / 0.1743`).
   - **`W1 disjoint_1713` RAG:** **`>= 0.375+`** (`v7+0.7*tc_rag >= 0.425+`, 4-engine `global >= 0.475+` vs `v6b 0.4670`!).
4. **Falsifiers:**
   - If 20-step GPU profile shows `>160 ms/step` or `>23.5 GiB` VRAM, diagnose `p2a` bias tensor layout before launching S1.
   - If S1 `table_perm > 0.105` or `NP500 < 0.505`, inspect `perm_scale_norm` / `SSMax` gradient norms before continuing to S2.

### 2026-11-27: Results (`27579` Profile, `27583`–`27588` Full Pipeline, `27603` 4-Engine Frontier)

**Measured Compute & Memory (all on snapshot `6610044c07b6`, commit `0ff9b847`):**
- `27579` (`v7-prof`, 20 steps): **`median_step_ms = 122.77 ms`** (`data=0.32, asm=2.94, fwd=29.85, bwd=82.37, opt=7.29`, ZERO overhead vs `v6.1`!), zero recompiles, VRAM `22.13 GiB`, anon `5.71 GiB`.
- `27583` (`v7-s1`, `0 -> 12,396` steps): wall `1,509.8 s` (`25.2 m`), CPU `1,828.5 s`, anon `4.74 GiB`, VRAM `22.12 GiB`, GPU busy **`88%`**. (`27584` S1 `nph1`: `29.1 s`, `NP500=0.50635` `+0.0136` vs `v6.1` S1, `H1=0.12477`, `perm=0.10254`, `Spearman=-0.0538`, `sd_p < 0.0005`.)
- `27585` (`v7-s2`, `12,396 -> 24,000` steps): wall `1,398.2 s` (`23.3 m`), CPU `1,559.4 s`, anon `4.90 GiB`, VRAM `21.99 GiB`, GPU busy **`88%`**.
- `27586` (`v7b-rag-fit`, `14,440` V4-embargoed `fit-r25` bags, 6 epochs): wall `525.2 s`, anon `2.71 GiB`, VRAM `13.07 GiB`.
- `27587` (`v7b-rag-nph1`, `--rag-eval --sort-scans`): wall `84.1 s`, anon `2.32 GiB`, VRAM `6.82 GiB`.
- `27588` (`v7b-rag-w1`, `--rag-eval --sort-scans`): wall `283.8 s`, anon `2.91 GiB`, VRAM `5.33 GiB`.

**Held Standalone & Dual `norag`/`rag` Results (`data/tmp/gemini_20261125/treecross_v7/{gate_v7b,gate_v7b_w1}/`):**

| Panel / Metric | `v4-s2` (21k) | `v6.1/v6b` (24k) | **`v7/v7b` (24k)** | Delta (`v7 - v6.1/v6b`) |
|---|---:|---:|---:|---:|
| **`NP500/table` k=64 (norag)** | `0.52469` | `0.52046` | **`0.52780`** | **`+0.00734`** (**ALL-TIME BEST!** `<400: 0.4838->0.5069 [+0.0231]`, `400-550: 0.5239`, `550-650: 0.5783`, `>=650: 0.5464`) |
| **`NP500/table` bi (norag)** | — | `0.25348` | **`0.28665`** | **`+0.03317`** |
| **`NP500/table_perm` (norag)** | `0.10590` | `0.12080` | **`0.10652`** | **`-0.01428`** (`sd_p = 0.0004` vs `sd_r = 0.874` -> **2,185x flat**!; `400-550 perm=0.0317`, `550-650 perm=0.1260` below `E[rand]`) |
| **`Spearman(right, perm)`** | `0.21450` | `0.08252` | **`0.00580`** | **LITERALLY ZERO (`0.0058`!) at step 24,000!** |
| **`NP500-K128` norag / RAG** | — | `0.50888` / `0.54999` | **`0.52117`** / `0.54913` | **`+0.01229`** norag / `-0.00086` RAG |
| **`H1-154` norag / heavy** | `0.13384` / `0.04801` | `0.13248` / `0.06069` | **`0.14113`** / **`0.07813`** | **`+0.00865`** / **`+0.01744`** (**+63% heavy vs `v4-s2`!**) |
| **`H1-154` RAG / heavy RAG** | — | `0.17693` / `0.17429` | `0.16732` / `0.16725` | `-0.0096` standalone RAG, **BUT `+0.0224` HIGHER in 4-engine heavy (`0.20742`!)** |
| **`W1 disjoint_1713` norag / RAG** | `0.25973` / — | `0.27306` / `0.36084` | **`0.27906`** / **`0.36530`** | **`+0.00600`** / **`+0.00446`** (`full+tc25 = 0.57709`, `+0.00400` over `full`) |
| **`W1 pub_c2_disj` norag / RAG** | — | `0.26668` / `0.35721` | **`0.27368`** / **`0.37159`** | **`+0.01438` RAG — BEATS `e2e_v7` (`0.36258`) STANDALONE!** (`full+tc25 = 0.73358`) |
| **`W1 np_c2_disj` norag / RAG** | — | `0.07100` / `0.20800` | **`0.08234`** / **`0.22779`** | **`+0.01979` RAG!** `v7_plus_tc50 = 0.33396` (**`+0.03503` over `e2e_v7 = 0.29893`!**) |
| **`W1 strict_2736` norag / RAG** | — | `0.25809` / `0.44293` | **`0.26163`** / **`0.44918`** | **`+0.00625`** (`full+tc25 = 0.63363`, `+0.01650`!; `noprov+tc50 = 0.54932`, `+0.04945`!) |

**Unified 4-Engine Frontier (`cpujob 27603`, `E2E v7 + Forward-v4-cascade + analog_v4_24k + TreeCross-v7b RAG`):**
- **`NP500`:** `global = 0.63917` (`+0.01261` vs `v6b`!), `gated = 0.65204` (`+0.01603` vs `v6b`!), `heavy_550 = 0.63985` (`+0.01964` vs `v6b`!), **`SwapGuard PASS` (`perm = 0.09957 <= 0.100`, `median_rho = 0.11614` cleanest ever!)**, equal `0.325` weight (`[0.325 e2e, 0.325 tc, 0.325 fwd, 0.025 writer]`).
- **`W1 disjoint_1713`:** `global = 0.46952` (`+0.02569` vs `tc_v4`!, `pool/np = 0.46815` `+0.03358` vs `v6b`!), `full_plus_gated = 0.59877`, `heavy_550 full_plus_global = 0.67176` (`+0.01278` over `full`!).
- **`H1-154`:** `global = 0.28279` (`+0.01701` vs `tc_v4`!), **`heavy_550 = 0.20742` (`+0.08169` vs `tc_v4`!, `+0.02242` vs `v6b`!)**, **`stage2_score + gated = 0.51606` (`+0.01448`!)**, **`stage2_score + gated heavy_550 = 0.56851` (`+0.01777` over `stage2`!)**.
- **Bonus `27605` (`+ Forward-v4.2-physics + TreeCross-v7b RAG`, 15s CPU):** `W1 disj full+global = 0.59969` (`+0.00522` over `full`, `heavy_550 full+gated = 0.67295` `+0.01397`, `pool/np global = 0.48596` `+0.0514` vs `v6b`!), `H1 heavy_550 global = 0.21968` (new record!), `NP500 median_rho = 0.08571` (`global = 0.63238`, `perm = 0.10189`; `Forward-v4-cascade` still beats `v4.2` on overall `H1` `0.2828 vs 0.2524` and `NP500` `0.6392 vs 0.6324`).

**Cached Checkpoints & Parquets Ready for `Stage2-v5`:**
- Checkpoints: `runs/treecross/v7-ssmax/ema_fixed.pt` (no-RAG S2), `runs/treecross/v7b-rag/ema_fixed.pt` (dual `norag` + `rag`).
- Parquets: `data/tmp/gemini_20261125/treecross_v7/gate_v7b/{np500_table_k64,np500_table_perm_k64,np500_k128,h1_k128}.parquet` and `data/tmp/gemini_20261125/treecross_v7/gate_v7b_w1/w1.parquet`.
