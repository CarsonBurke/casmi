---
date: 2026-11-27
line: gemini
arm: treecross-v7-ssmax
status: planned
result: "unknown"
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
