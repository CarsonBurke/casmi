---
date: 2026-11-26
line: gemini
arm: treecross-v5-yield
status: planned
result: "unknown"
topics: architecture, inverse, forward-model, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density, speed
code: src/casmi/treecross/model.py, src/casmi/treecross/losses.py, src/casmi/treecross/data.py, src/casmi/treecross/train.py, src/casmi/treecross/eval.py, tests/test_treecross.py
runs: runs/treecross/v5-yield
scratch: data/tmp/gemini_20261125/treecross_v5/
---

## 2026-11-26: treecross-v5-yield (gemini)

### Question

`TreeCross-v4-dualbi` Slice 2 (`21,328` steps) cleared BOTH anti-shortcut gates (`np500/table_perm = 0.09992 <= 0.100`, `median Spearman = 0.20858`), set an all-time `NP500` 5-fold family-OOF record (`ALL_BASE + tc + bi = 0.67858`, `+0.01450`), and delivered `+0.00514` on `W1 noprov` (`2.2x` `e2e_v7`, `pub_c2 +0.0194`). However, standalone MRR@25 (`NP500 0.5269`, `W1 0.2612`, `W1 np_c2 0.0631`, `H1 0.1291`) still trailed `e2e_v7` (`0.625 / 0.391 / 0.299 / 0.211`) and `Forward-v3.1` (`0.580 / 0.283 / 0.203`).

Forensic autopsy + ruthless red-team audit uncovered **FIVE** concrete root causes that `TreeCross-v5-yield` fixes simultaneously:

1. **SHOWSTOPPER FIX — Double-`sqrt` `I^(1/4)` intensity bug + post-`take` renormalization + water-filling quota (`data.py`, `eval.py`):**
   - `SpectrumPart.inten` already stores `sqrt(I / I_max)` (`casmi/inverse/store.py:265,347`); `treecross/data.py` took `np.sqrt()` a second time, feeding `I^(1/4)` (top-1 median `0.060`, entropy `0.974` — near-uniform noise!) during training while eval fed true `sqrt(I)` (`w.npy`, top-1 `0.11–0.14`).
   - Also fixed `trunc_bag` 1% linear floor (`0.10 * max(sqrt(I))`), post-`take` per-scan renormalization (`sum(p_w) == 1.000` in both train and eval, eliminating the 26–47% dropped `w` on `>=5`-scan `H1`/`NP500` queries), and water-filling dynamic peak quota `(P - p_cursor) // (n_sc - s_i)`.
2. **Unbiased Anti-Prior + Group-Level `frag_dropout = 0.20` + Zero `-n_frags(c)` Leak (`model.py`, `losses.py`):**
   - Blunt `L_perm_var = 0.50 * Var_c(S_perm)` penalized `Var(g(S_perm, c))` alongside `Var(f(c))`, causing an **8.1x score-std collapse** on heavy/minor-adduct NPs (`13/19` worst NP500 misses muted at `-4.1` even when `hit2_w = 0.59–0.74` and our own `tc_bi` ranked them `#1–#5`).
   - Replaced with **unbiased paired anti-prior** over 2 distinct wrong-formula spectra per `(U_p, K=2)` group (`src_1 = closest-pmz`, `src_2 = random distinct group`, single-source-of-truth `perm_q_idx`):
     - `0.40 * mean_u(ReLU(mean_c(p1 * p2)))` (bounded `>= 0`, exact `O(f)` grad, 10:1 Signal:Bias)
     - `+ 0.25 * 0.5 * mean_u((mean_c(r1.detach() * p1))^2 + (mean_c(r2.detach() * p2))^2)` (detached `r`, zero L1 mute derivative, 16x smaller `Var(g)` bias)
     - `+ 0.05 * mean(p^2)` (5x lower total `Var(g)` collateral penalty: `0.50 -> 0.105` while keeping full `Var(f)` suppression!).
   - Applied the exact same unbiased anti-prior to raw `cos_bi` across **all `U=24` groups** (`bi_perm_weight = 0.20`, `<0.05 ms` overhead) to crush `>= 650 Da rho_bi = 0.548` and bring `tc_bi` under `table_perm <= 0.095` too.
   - Added group-level `frag_dropout = 0.20` on real `S_right` queries (preserving exact `(U, K=2)` donor-centering) and clamped `w_2c_excess = (w_2c - exp_rand).clamp(min=0.0)` to eliminate `-n_frags(c)` leakage on 0-hit/dropped queries.
3. **Intensity-Free `YieldHead` + Shared-Peak `(U, K=2)` Quartet Contrast + Detached Yield-Residual Peak Features (`model.py`, `losses.py`):**
   - Directly targets the `78.7%` (W1) / `69.2%` (H1) / `47.2%` (NP500) shared-peak severe misses identified by `codex-frontier-autopsy` + `codex-shared-yield`.
   - Intensity-free `YieldHead` reads ONLY `(frag_pool, cleaved_emb, f_code, f_stat, ann_proj, peak_coord_emb(mz, loss, pmz, adduct, polarity, ce))` — verified `0.000000` invariant to `w` & `s_energy` in unit tests.
   - Supervised on non-dropped groups by `0.35 * L_yield_kl` (truth per-scan KL against true linear TIC `p_obs = w^2 / sum_s(w^2)`) + `0.20 * L_yield_quartet` (shared-peak conditional `n_shared >= 2, tic_shared >= 0.05` softplus margin + double-difference on `(U, K=2)` measured isomer pairs).
   - Feeds **strictly detached** `log_q.detach()` residuals into zero-init `yield_res_in` (`[log_q/5, log_p_obs/5, (log_q - log_p_obs)/5, p_obs * log_q]`) AND `IntensityBudget` (`[yield_kl_mean/5, yield_kl_min/5, yield_cos_mean]`), zeroed on `frag_dropped` groups.
4. **Scale-Invariant Cross-Formula Mean Margin (`0.15 * L_xform`) + Drop Dead `FragTreePairBias` (`--no-tree-bias`):**
   - Lifts true-formula truth above wrong-formula `mean_c(score_perm)` by `2.0 * grp_scale` (fixes `10.1%` W1 / `15.9%` `pub_c2` wrong-formula blockers with zero effect on within-query `table_perm`).
   - Drops confirmed dead-weight `FragTreePairBias` (`+0.00053` in `v4-s2`), saving compute and VRAM.
5. **100% Certified Zero-Exposure V4 Closure (`data.py`):**
   - Enforces the strict union of `casmi.data.held_panels.exclusion(CLEAN_SERIES)` (`series-guard-v2` + `weights-v3` + `wfsr-tuebingen-v2`) AND Omni-V4 `blocked-copy-scans.npy` (`477,600` scans, sha256 `85236609...`), yielding `1,595,737` clean spectra across `21,753` multi-owner groups (`215,593` multi-owner mols).

### Analytic Compute & Memory Minimums

- Model: `~31.8M` params (`--no-tree-bias` drops `FragTreePairBias` GEMM & activations; `YieldHead` adds `< 0.5M` params and ~2 ms/step).
- Batch geometry: `U=24, K=2, C=16, P=96, A=80, S=6`, `B_perm=12`, `steps=28,000` (2 slices x `28m`, `stop_after_sec=1500`).
- Predicted GPU step time: **`95–112 ms/step`** (~10–15% faster than `v4`'s `108 ms/step` thanks to `--no-tree-bias`), **`~4.8 GiB` anon / `~17.5–18.5 GiB` VRAM** -> verify exact peaks in 20-step profile (`--memory-max 7.5G --vram 19.0 --cpus 4`) before launching Slice 1!
- Split chained eval gates: `nph1` (`6m`, `5.0G / 8.5G`) + `w1` (`8m`, `5.0G / 8.5G`) at `eval_s_max=8, eval_p_max=128` (and optional `eval_p_max=192` check on `NP500` & `H1`).

### Pre-Registered Predictions & Falsifiers

1. **Mandatory Anti-Shortcut Gates (BOTH `tc_score` AND `tc_bi`!):**
   - `tc_score`: **`np500/table_perm <= 0.095`** (with clean margin below `0.100`), **`median Spearman(right, perm) <= 0.22`**, **`>=650 Da tc_sd >= 0.35+`** (3x un-muted vs `v4`'s `0.124`!).
   - `tc_bi`: **`np500/table_perm_bi <= 0.098`** (down from `v4`'s `0.1053`), **`>=650 Da rho_bi <= 0.30`** (down from `0.5475`!).
2. **Slice 1 (`~12–14k` steps, `28m`) Standalone & Fusion Targets (vs `v4-s1` / `v4-s2`):**
   - **`NP500` k=64 standalone:** **`>= 0.560`** at Slice 1 (beating `v4-s2`'s `0.5269` in half the steps!), **`ALL_BASE + tc + bi` OOF `>= 0.683+`**.
   - **`H1-154` (0% CE):** **`>= 0.165`** (heavy `>= 0.085`, nearly 2x `v4-s2`'s `0.0480`!).
   - **`W1 disjoint_1713`:** standalone **`>= 0.295`** (`np_c2_disj >= 0.14+`, 2x+ jump over `v4-s2`'s `0.0631`!; wrong-formula blockers `< 6%` vs `10.1%`!), **`noprov + tc` OOF `>= 0.483+`** (`>= +0.008`), **`full + tc` OOF `>= 0.576+`** (`>= +0.003`).
3. **Slice 2 (`~14k -> 28k` steps, full cosine annealing tail):**
   - Target **`NP500 >= 0.60–0.63+`** (`ALL_BASE + tc + bi >= 0.690+`), **`H1-154 >= 0.20+`** (`heavy >= 0.12+`), **`W1 disjoint_1713 >= 0.34+`** (`noprov + tc >= 0.488+`, `full + tc >= 0.578+`).
4. **Falsifiers:**
   - If `table_perm > 0.100` or `Spearman > 0.25` on Slice 1, STOP before Slice 2 and diagnose whether `YieldHead` or `L_perm_pair` weight needs tightening.
   - If `yield_kl` fails to drop below `1.2` nats or `>=650 Da tc_sd` stays `< 0.20`, diagnose `YieldHead` / anti-prior balance before scaling.
