---
date: 2026-11-26
line: gemini
arm: treecross-v5-yield
status: stopped
result: "MIXED S1 (all-time cleanest Spearman=0.1684, NP500 0.5090 +0.020 vs v4-s1, H1-154 0.1354 beats v4-s2, W1 disj 0.2445 +0.021 vs v4-s1; FAIL heavy >=550 Da mute sd=0.097 & H1 heavy 0.0224 & W1 np_c2 0.0487): 27351 (12,081 steps, 25.2m, 4.3G anon / 17.03G VRAM). Forensic autopsy (27452, 27458) exposed 4 exact causes: (1) multi-owner>=2 filter dropped 22,718 single-owner molecules (60.3% of 550-650 Da NPs, 11,259 >=400 Da NPs) & 550-650 Da got only 1.18% of steps (<400 Da 83.1%); (2) row_scale.clamp(min=0.5) broke scale-invariance for heavy queries with sd<0.5; (3) frag_dropout=0.20 slowed S1 (ce 0.717 vs v4 0.611); (4) bi_perm used random mass-mismatched spectra (rho_bi=0.814 on >=650 Da). Superseded by TreeCross-v6-fullcorpus (skip S2)."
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

### 2026-11-27: Slice 1 Results & Forensic Diagnosis (STOP before Slice 2 -> `TreeCross-v6-fullcorpus`)

**Runs & Measured Compute/Memory:**
- `27351` (`gemini-tc-v5-s1`): `12,081 / 24,000` steps (`stop_after_sec=1500`), wall `1,514 s` (`25.2 m`), CPU `1,636 s`, anon peak **`4.3 GiB`** (declared `7.5 GiB`), VRAM peak **`17.03 GiB`** (declared `17.5 GiB`, 97% tight!), GPU busy `79.2%`. Final train log (`step 12000`): `ce=0.7169`, `qce=0.1380`, `gauge=0.1638`, `poe=0.6269`, `pv=0.0111`, `pp=0.0005`, `pc=0.0005`, `xf=0.0225`, `bi=0.8221`, `bi_perm=0.1589`, `yield_kl=0.5847` (cleared `< 1.2` falsifier easily!), `yield_quartet=0.4118`, `top1_raw=0.7998`, `top1_cent=0.7906`.
- `27352` (`gemini-tc-v5-s1-nph1`, `eval_s_max=8, eval_p_max=128`): wall `33.7 s`, anon `2.17 GiB`, VRAM `5.31 GiB`.
- `27353` (`gemini-tc-v5-s1-w1`, `eval_s_max=8, eval_p_max=128`): wall `103.8 s`, anon `2.74 GiB`, VRAM `5.02 GiB`.

**Measured Gate Metrics (`data/tmp/gemini_20261125/treecross_v5/gate_s1/` & `gate_s1_w1/`):**

| Metric | `v4-s1` (~12k) | `v4-s2` (21.3k) | **`v5-s1` (12.1k)** | Notes |
|---|---:|---:|---:|---|
| `np500_table_k64` | 0.4891 | 0.52687 | **0.50902** | **+0.020** vs `v4-s1`; `>=5` scans **0.5026** (beats `v4-s2` 0.4826!), `>=650 Da` **0.5583** (beats `v4-s2` 0.5459!), `[M+Na]+` **0.4049** (+0.046 vs `v4-s1`), `other` **0.5740** (+0.048 vs `v4-s2`) |
| `np500_table_k64_bi` | 0.2848 | 0.3510 | **0.32281** | **+0.038** vs `v4-s1` |
| `np500_table_perm_k64` | 0.1003 | 0.09992 | **0.10289** | Exact analytical uniform-random null `E[rand] = 0.10099` (`2000 MC = 0.10081 +- 0.00630`, `+0.30 sigma` of pure random) |
| `np500_table_perm_k64_bi` | 0.1014 | 0.1053 | 0.10703 | `>=650 Da rho_bi = 0.814` (FAIL vs `<=0.30` target) |
| `np500_right_perm_spearman_med` | 0.215 | 0.20858 | **0.16841** | **ALL-TIME CLEANEST** (`<400: 0.079`, `400-550: 0.089`, `>=650: 0.200`) |
| `NP500` 5-fold OOF (`ALL_BASE+tc+bi`) | 0.67476 | 0.67858 | 0.67394 | `tc` weight rose `0.261 -> 0.322`, `bi` weight dropped `0.260 -> 0.046` |
| `h1_k128_primary_154` | 0.10281 | 0.12905 | **0.13542** | **Beats `v4-s2` in half the steps!** `<550 Da` **0.1882** (+0.021 vs `v4-s2`), `[M+H]+` **0.2673** (+0.088 vs `v4-s2`), `bi = 0.07826` (1.94x `v4-s2`) |
| `h1_k128_heavy` (`>=550 Da`, n=49) | 0.0132 | 0.04801 | **0.02238** | Still muted (`sd_tf = 0.083`); triggered `>=650 Da tc_sd < 0.20` falsifier |
| `W1 disjoint_1713` | 0.22395 | 0.26123 | **0.24450** | **+0.0206** vs `v4-s1`; `pub_c2` 0.21877 (`wf_loss` cut `-39%`: `0.0137 -> 0.0084`!), `full_plus_tc25` **0.57336** (`pub_c2` **0.73081** vs `0.72911`) |
| `W1 np_c2_disj` (n=39) | 0.04657 | 0.06311 | **0.04872** | `>=550 Da` (n=14): `0.0278` (`sd=0.161` vs `e2e_v7_norag 0.1128`, `sd=1.459`) |

**Forensic Diagnosis (`autopsy_v5.py`, `autopsy_v5_deep.py`, `27452`, `27458`):**
1. **Did `>=650 Da tc_sd` un-mute?** **NO** — `NP500` `sd_rt` stayed `<400: 1.126 | 400-550: 0.448 | 550-650: 0.134 | >=650: 0.097` (vs `v4-s2`: `1.000 / 0.438 / 0.162 / 0.109` and `e2e_v7`: `4.30 / 4.99 / 4.38 / 1.99`). On `H1 heavy`, `v5-s1` had `sd_tf = 0.083` (`bag=124`: `v4-s1 0.042 -> v4-s2 1.499`, `v5-s1 0.086`; `bag=18`: `v4-s1 0.205 -> v4-s2 0.730`, `v5-s1 0.120`).
2. **Root Cause #1 (SHOWSTOPPER CORPUS BUG + MASS STARVATION):** The `multi-owner >= 2` formula filter dropped **22,718 clean measured molecules** (`71.5%` non-`e180` NPs/public vs `27.0%` in multi-owner!), discarding **60.3% of all 550-650 Da NPs (`1,416`)**, **42.3% of 400-550 Da (`8,072`)**, and **31.9% of >=650 Da (`1,771`)** — **11,259 heavy NPs lost before training began!** Of those 22,718 dropped molecules, **22,363 (`98.4%`) already have clean same-formula DB/switch1/generated_far rivals** (`22,099` DB, `21,602` switch1, `9,693` gen_far). Worse, `grp_weights` sent **83.10%** of training steps to `<400 Da` and only **1.18%** to `550-650 Da` (`320` groups) and **4.46%** to `>=650 Da`!
3. **Root Cause #2 (`row_scale.clamp(min=0.5)` non-scale-invariant floor):** Every heavy query (`>=400 Da`) started with `sd < 0.5`, so `clamp(min=0.5)` broke scale-invariance and let `L_perm_var` & `L_gauge` suppress heavy-NP variance.
4. **Root Cause #3 (`frag_dropout=0.20`):** Wiped 20% of real fragment & `YieldHead` updates, slowing S1 (`ce 0.717` vs `v4-s1 0.611`) and compressing variance on sparse-hit heavy NPs.
5. **Root Cause #4 (`bi_perm` mass-mismatched pairing):** `bi_perm` paired group `u` with random `(u+1)%U` / `(u+2)%U` (`83% <400 Da`), leaving `>=650 Da rho_bi = 0.814` and `np500_table_perm_bi = 0.10703`.
6. **External Context (`27452`):** `e2e_v7` gains `+0.1649` on `np_c2_disj` (`0.2989` vs `0.1340` no-RAG) and `+0.1051` on `pub_c2_disj` (`0.3626` vs `0.2575`) from spectral-library RAG alone, while `NP500 oracle_max(v7, tc4, tc5) = 0.73040`.

**Decision:** Do NOT burn Slice 2 compute on the truncated corpus. Launch **`TreeCross-v6-fullcorpus`** restoring all 22,363 rivaled single-owner molecules (+11,100 heavy NPs), mass-balanced MO+SO sampling, `row_scale.clamp(min=0.15)`, `frag_dropout=0.08`, closest-`pmz` `bi_perm`, and algebraic `S_perm`-centered single-owner CE!
