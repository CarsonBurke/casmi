---
date: 2026-12-06
line: specworld
arm: gc-fh-posterior-top5
status: completed
result: "NO-GO (strictly fixed-budget GC v4 live-FP16 paired test, 0 leaks, 0 NIST, 0 H2): Adaptive Posterior-Weighted FH Top-5 (both linear tau=0.05 [52/204 z_np, 5/97 W1] and tempered tau=0.02/gamma=0.75 [58/204 z_np, 6/97 W1]) achieves EXACT +0 net hits across ALL 8 paired cells (masked z_np raw 39->39, SU@24 39->39 [19H, 0 empty_only], SU@32 39->39, CI [0.0,0.0], gained=[] lost=[]; v4clean z_np 2->2 [1H, 0 empty_only]; masked W1 C3/np FH-Top2 36->36 @24 [raw 38->38]; v4clean W1 C3/np 37->37 @24 [raw 39->39]; native@24/32 also +0 everywhere). Adaptive tail gating completely eliminated Top-1/Top-2 dilution (0 lost), but all 17 newly-covered z_np rank-3..5 truths missed because 6/17 lack any SpecEmbed-v3 donor >=0.62 cos and the remaining 11/17 (incl. 4 heavy >=500 Da with cos>=0.78) cannot be solved in 1-3 fixed-budget donors (10-28 draws); GC v5 verifier issuance skipped (0 net-new hits)."
topics: formula-adduct, generation, writer, c3-absent-truth, eval-protocol
parent: 2026-12-05_specworld_gc-v5-guided-search-verifier.md
scratch: data/tmp/gc_fh_top5_20261206/
---

## 2026-12-06: Adaptive Posterior-Weighted FormulaHead Top-5 for GC v4 + GC v5

### Prior findings cited (`casmi.records find`)
- `2026-11-28_ranker-union_latent-formula-top5.md`: Uniform Top-5 for DB `V7` retrieval gained `+0.040` on `NP500` but lost `-0.058` on `H1` by diluting Top-1 when the posterior was already peaked.
- `2026-12-05_specworld_graph-completion-v4-wrong-core.md`: `GC v4` live FP16 with `FH Top-2` hit `39/204` (`19H`, `0` empty_only) on masked `z_np`, `2/204` (`1H`) on v4clean `z_np`, and `41/97` masked / `40/97` v4clean on `W1 C3/np` (using `blind_formula`, `2/97` unresolved).
- `2026-12-05_specworld_gc-v6-fullcorpus-n2.md`: Post-mortem showed `47/204` `z_np` truths miss `FH Top-2` (`157/204`), whereas `FH Top-5` covers `177/204` (`+20` truths; `173/204` with `tail2 > 0.05` & `p_k >= 0.015`).
- `2026-12-05_specworld_gc-v5-guided-search-verifier.md`: `GC v5` (`GC v4` + local regio/FG moves + `Fwd6b` + OOF challenger verifier) lifted `z_np` EmptyDB `+57.5%` and `W1 C3/np` `+21.7%`.

### Question & Hypothesis
Can **Adaptive Posterior-Weighted FormulaHead Top-5 (`k=1..5`)** under a **strictly fixed total draw budget (`<= Top-2`)** recover net-new exact-key hits on `z_np` (`204q`, `masked` and `v4clean`) and `W1 C3/np` (`97q`, `masked` and `v4clean`) without diluting Top-1/Top-2 hits?

Because `152/204` (`74.5%`) of `z_np` queries (including `36/39` baseline masked hits) and `92/97` (`94.8%`) of `W1 C3/np` queries have `tail2 = 1 - (p1 + p2) <= 0.05`, gating Top-5 expansion on `tail2 > tau` leaves confident queries **100% bit-exact identical** to Top-2 while opening `16–17` previously unreachable rank-3..5 truths on `z_np` (`+1` on `W1 C3/np`, plus resolving `qid=432` and `qid=661` when `fh_w1.parquet` is used on `W1 C3/np`).

### Treatment & Control (Strictly Fixed Budget, Zero Leakage, Zero NIST, Zero H2)
- **Control (`top2`)**: Current `GC v4` (`runs/specworld/gc_real_distill_v4/best.pt`, live FP16 autocast, `max_donors=12`, `draws_per_donor=8`, `draws_empty=16`, `rounds=12`, seed `20261205`) with `plan_gc_formula_quotas(formula_policy='top2')`.
  - `z_np`: `data/tmp/modular_np_v2_20261204/fh_blind_454q.parquet` (`panel='z_np'`).
  - `W1 C3/np`: `data/tmp/v11_unify_20261203/caches/fh_w1.parquet` (FH Top-2 control, plus comparison to archived `blind_formula` control).
- **Treatment A (`post_top5_tau05`)**: `formula_policy='posterior_top5'`, `tail_tau=0.05`, `min_prob=0.015`, `weight_gamma=1.0`. Triggers on `52/204` `z_np` and `5/97` `W1 C3/np`. Largest Remainder apportionment of `k_cap`, `max_donors=12`, and `draws_empty=16` (`<=` Top-2's `18..20`), with rank-3..5 donor draws capped at `draws_per_donor=8` so `total_draws(Top-5) <= total_draws(Top-2)` on every query.
- **Treatment B (`post_top5_tau02_g75`)**: `formula_policy='posterior_top5'`, `tail_tau=0.02`, `min_prob=0.008`, `weight_gamma=0.75` (tempered posterior to give rank-3..5 hypotheses 2 donors instead of 1 when `p_k ~ 0.03–0.05`). Triggers on `58/204` `z_np` and `6/97` `W1 C3/np`.

### Pre-Run Predictions
1. **`z_np` masked (`204q`)**: `post_top5_tau05` recovers `+2` to `+5` net exact-key hits at `@24` / `@32` over `top2` (`39/204 -> 41..44/204`), with `<= 1` dilution loss among the `3` touched baseline hits (`[145284, 259464, 266694]`). `post_top5_tau02_g75` recovers `+3` to `+6` net hits (`+1` to `+2` more than linear `tau=0.05` on low-`p_k` rank-3/4 truths). `empty_only` hits remain `0` (or `<= 1`).
2. **`z_np` v4clean (`204q`)**: `+0` to `+1` net hits (`2/204 -> 2..3/204`), since v4clean lacks close cross-formula donors on most `z_np` queries.
3. **`W1 C3/np` (`97q`)**: `FH Top-2` itself already fixes `qid=270, 594, 661` vs `blind_formula`; `post_top5` adds `+0` to `+1` net hits (`qid=432` or `584`) with `0` Top-1/Top-2 dilution.
4. **Verifier issuance (`GC v5`)**: If masked `z_np` gains `>= +2` net hits at `@24`/`@32`, `GC v5` OOF challenger verifier converts `>= 50%` of net-new `Fwd6b`-scored hits into positive `EmptyDB` / `DBdecoys` MRR@25 delta.

### Analytic Compute & Memory Budget
Because untouched queries (`tail2 <= tau`) produce bit-exact identical `GCPlannedJob`s, we decode all `204` `z_np` + `97` `W1 C3/np` queries ONCE for `top2` (just `Rret_Rdec` for `masked` and `v4clean`), and ONLY decode the `52..58` `z_np` + `5..6` `W1 C3/np` delta queries for Treatments A and B:
- **Phase 1 (`retrieve_donors`, GPU `SpecEmbed-v3`)**: 204 `z_np` + 97 `W1 C3/np` x 2 regimes. Analytic floor ~3 GPU-s; predicted wall 15–35 s, peak VRAM `<= 4 GiB`, anon `<= 4 GiB` (`gpuscope --mem 6G --vram 6`, `--time-limit 120`).
- **Phase 2 (`cpu_plan`, CPU `cpujob --threads 4 --mem 4G`)**: Donor subgraph extraction & job planning for `top2` + delta queries (`~430` query-plans x 2 regimes). Analytic floor ~15 CPU-s; predicted wall 15–45 s, peak RSS `<= 1.5 GiB`.
- **Phase 3 (`gpu_decode`, GPU `GC v4` FP16)**: ~`25.5k + 7k + 7.5k` = `~40k` draws/regime x 2 regimes = `~80k` draws total (vs `~220k` in full 6-arm `eval_graph_completion_v4.py`). Analytic floor ~90 GPU-s on 5090; predicted wall 180–360 s, peak VRAM `~6.6 GiB`, anon `<= 5 GiB` (`gpuscope --mem 8G --vram 10`, `--time-limit 600`).
- **Phase 4 (`cpu_render_eval`, CPU `cpujob --threads 4 --mem 6G` + `SpecUni` GPU rerank `gpuscope --mem 6G --vram 6`)**: Render unique graphs, compute `(qid, formula)` FP scores + `SpecUni` rerank, evaluate `@24`/`@32` paired bootstrap CIs, and (if net hits > 0) score net-new candidates with `Fwd6b` + `GC v5` OOF challenger verifier. Predicted total: ~60–120 s CPU + ~40–90 s GPU.

### 2026-12-06 · Measured Results & Forensic Diagnosis (NO-GO)

All 5 decoupled phases completed cleanly on `GC v4` (`runs/specworld/gc_real_distill_v4/best.pt`, live FP16 autocast, seed `20261205`, 0 leaks, 0 NIST, 0 H2). Fixed-budget parity held tightly on every panel (`+0.09%..+0.22%` on `z_np`, `-0.33%..-0.43%` on `W1 C3/np`).

#### 1. Paired Exact-Key Hit Table (Top-2 Control vs Posterior-Weighted Top-5)

| Panel & Regime | Arm | Triggered (`>2` formulas) | Total Draws (`delta`) | Valid Rate | Raw Hits (`empty_only`) | `SU@24` Hits (`delta`, 95% CI) | `SU@32` Hits (`delta`, 95% CI) | `Native@24` (`delta`) | Gained / Lost (`@24`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `z_np` masked (204q) | `top2` | 0/204 | 25,567 | 0.9978 | 39 (0) | 39 (19H) | 39 (19H) | 34 | — |
| `z_np` masked (204q) | `post_top5_tau05` | 52/204 | 25,623 (`+56`) | 0.9978 | 39 (0) | 39 (`+0`, `[0.0, 0.0]`) | 39 (`+0`, `[0.0, 0.0]`) | 34 (`+0`) | `[]` / `[]` |
| `z_np` masked (204q) | `post_top5_tau02_g75` | 58/204 | 25,615 (`+48`) | 0.9978 | 39 (0) | 39 (`+0`, `[0.0, 0.0]`) | 39 (`+0`, `[0.0, 0.0]`) | 34 (`+0`) | `[]` / `[]` |
| `z_np` v4clean (204q) | `top2` | 0/204 | 24,661 | 0.9977 | 2 (0) | 2 (1H) | 2 (1H) | 2 | — |
| `z_np` v4clean (204q) | `post_top5_tau05` | 52/204 | 24,689 (`+28`) | 0.9977 | 2 (0) | 2 (`+0`, `[0.0, 0.0]`) | 2 (`+0`, `[0.0, 0.0]`) | 2 (`+0`) | `[]` / `[]` |
| `z_np` v4clean (204q) | `post_top5_tau02_g75` | 58/204 | 24,683 (`+22`) | 0.9977 | 2 (0) | 2 (`+0`, `[0.0, 0.0]`) | 2 (`+0`, `[0.0, 0.0]`) | 2 (`+0`) | `[]` / `[]` |
| `W1 C3/np` masked (97q, `fh_w1`) | `top2` | 0/97 | 13,117 | 0.9915 | 38 (0) | 36 | — | 33 | — |
| `W1 C3/np` masked (97q, `fh_w1`) | `post_top5_tau05` | 5/97 | 13,074 (`-43`) | 0.9914 | 38 (0) | 36 (`+0`, `[0.0, 0.0]`) | — | 33 (`+0`) | `[]` / `[]` |
| `W1 C3/np` masked (97q, `fh_w1`) | `post_top5_tau02_g75` | 6/97 | 13,061 (`-56`) | 0.9914 | 38 (0) | 36 (`+0`, `[0.0, 0.0]`) | — | 33 (`+0`) | `[]` / `[]` |
| `W1 C3/np` v4clean (97q, `fh_w1`) | `top2` | 0/97 | 12,985 | 0.9914 | 39 (1) | 37 | — | 34 | — |
| `W1 C3/np` v4clean (97q, `fh_w1`) | `post_top5_tau05` | 5/97 | 12,942 (`-43`) | 0.9913 | 39 (1) | 37 (`+0`, `[0.0, 0.0]`) | — | 34 (`+0`) | `[]` / `[]` |
| `W1 C3/np` v4clean (97q, `fh_w1`) | `post_top5_tau02_g75` | 6/97 | 12,931 (`-54`) | 0.9913 | 39 (1) | 37 (`+0`, `[0.0, 0.0]`) | — | 34 (`+0`) | `[]` / `[]` |

Note on `W1 C3/np`: `fh_w1.parquet` Top-2 (`36/97` masked, `37/97` v4clean `@24`) is lower than archived `blind_formula` (`41/97` masked, `40/97` v4clean) because `blind_formula` already resolves `qid=863` (FH rk=6) and `qid=1259` (FH rk=5, `p=0.005`) while `fh_w1` splits draw budget with a second formula on `W1`.

#### 2. Forensic Failure Locus (Why `+0` Net Hits Despite `+16..+17` Formula Ceiling)
- **Adaptive gating worked as intended**: `lost=[]` across all 8 paired comparisons (zero Top-1/Top-2 dilution).
- **Why all 17 newly covered `z_np` rank-3..5 truths missed under fixed budget**:
  1. `6/17` (`4915, 75649, 175796, 208118, 253155, 258116`) have **zero** `SpecEmbed-v3` cross-formula donors passing `cos >= 0.62`.
  2. `7/17` (`18135, 79299, 87922, 127093, 137141, 216102, 232634`) have only moderate donors (`top_cos = 0.63–0.72`) and received `1–3` donors (`10–28` draws).
  3. Only `4/17` (`20643, 29100, 80675, 217038`) had strong donors (`top_cos = 0.78–0.97`), and **all 4 are heavy `>= 500 Da` molecules** (`C41H42N4O8`, `C42H79N2O7P`, `C39H67N7O10`, `C32H38N2O4`), where `2–3` fixed-budget donor attempts (`19–28` draws) did not recover the exact key.
- **`GC v5` verifier issuance**: Skipped because net-new hits = `0` across every cell (guaranteed `0.00000` issuance delta).
- **Recommendation**: **NO-GO** on switching live `GC v4 + GC v5` from `top2` to `posterior_top5`. Keep default `formula_policy='top2'`. Breaking `z_np` reach requires stronger donor retrieval / scaffold-level search (or dedicated heavy-molecule expansion), not spreading fixed `GC v4` draws thinner across rank-3..5 formulas.

#### 3. Measured Compute & Memory Peaks
- `retrieve_donors` (job `33445`, GPU): `11 s` wall.
- `cpu_plan` (job `33451`, 4 CPUs): `311.9 s` wall, `1050.3 CPU-s`, peak anon `3.31 GB` (of 4 GB cap).
- `gpu_decode` (job `33458`, GPU FP16): `669.4 s` wall (`~105k` delta draws), peak VRAM `0.605 GiB`, peak anon `2.00 GB` (of 8 GB cap).
- `cpu_render` (job `33478`, 4 CPUs): `472.1 s` wall (`37,014` unique graphs), `1858.6 CPU-s`, peak anon `3.59 GB` (of 6 GB cap).
- `gpu_rerank` (job `33489`, GPU): `122.7 s` wall (`35,017` unique `(qid, smi)` pairs), peak anon `4.13 GB` (of 6 GB cap).

Cited receipts: [report_gc_fh_top5.json](../../data/tmp/gc_fh_top5_20261206/report_gc_fh_top5.json) · [plan_summary.json](../../data/tmp/gc_fh_top5_20261206/plan_summary.json).
