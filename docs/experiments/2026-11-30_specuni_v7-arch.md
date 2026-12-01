---
date: 2026-11-30
line: specuni
arm: v7-arch
status: planned
result: unknown
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-11-30: v7-arch (specuni) — Architectural Leap (`Real frag_atoms` + `NeutralLossPairBias` w/ Rank-8 Triangle + Attention/PMA Pooling Overhaul)

### Question
Does fixing three major representation/information bottlenecks diagnosed in the `SpecUni-Next` audit on a fast-iteration `d=256`, `4L` `TreeCrossAxialLayer` + `3L` `SpecDuel` `CandidateAxisBlock` (`33.14M` params, `+0.94M` vs `v4`, `LayerScale=0.28`, `freeze_bottom_gnn=0` with `0.05x/0.10x` layer-wise LR, domain-rebalanced sampling, `B=8 K=24`, `12,000` steps = `96k` bags + 6-ep cached RAG + `SpecUni-TTA`) deliver a clear standalone breakthrough over `SpecUni v3`/`v4`/`v6` while staying `<= 6.0 GiB` FP16 VRAM on Kaggle 2xT4?
1. **Upgrade 0 (Prereq Bugfix — `use_real_frag_atoms=True`):** Project actual Head-1 matched fragment atom bitmasks (`raw["frag_lo"]` / `raw["frag_hi"]`, probability-weighted by `ew`) onto `(B_q, C, P, A_max)` instead of marking all heavy atoms of the molecule — unlocking `out_mean`, `_cleaved_bond_features` (`in_b_mean`, `out_b_mean`, `c_feat`), `FragTreePairBias`, and `p2a_hit_bias`/`a2p_hit_bias` (all previously dead/constant in `v1..v6`).
2. **Upgrade 1 (`use_nl_pair_bias=True, use_nl_triangle=True`):** `NeutralLossPairBias` (`O(B_q)` once per bag in FP64 -> 55 features: 3 directional/same-ion + 32 exact monoisotopic chemical neutral losses + 16 multi-scale Fourier + 3 precursor-loss complementarity + 1 log-intensity ratio) + Rank-8 Soft Triangle Update, zero-init residual injected into both `MultiScanBagEncoder` (`p_bias`) and `SpecUni.run_head2_cross` (`pair_bias`).
3. **Upgrade 2 (`use_attn_pooling=True`):** Replace `max`/`mean`/`sum` pooling bottlenecks with:
   - Cross-Scan Transformer (`H=4`, scan-pair bias from `dCE, |dCE|, both_ce, same_pol, same_add, is_stepped`) + 2-slot PMA with `rel_logit` key bias in `SpecUniDuelHead`;
   - 4-head observed/absent peak pooling with learnable per-head `alpha_h * log(peak_w)` initialized to `[1.0, 0.5, 0.1, 0.0]`;
   - 4-head atom-delta attention pooling (`delta_a = a - a_init`) + 4-slot peak PMA with 4-token self-attention in `SpecUni.run_head2_cross`;
   - Emission-weighted `form_emb` per formula in `SpecUni.run_head1_forward`.

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-11-30_specuni_v3.md`: `4L/3L`, `freeze_bottom_gnn=2`, 16k steps: `H1-k128 .31791`, `W1 disj .43333`, `W1 strict .48147`, `NP500-k128 .65719` TTA, `SG .6417/.0972/rho .1076` PASS.
- `2026-11-30_specuni_v4.md`: `4L/3L`, `freeze_bottom_gnn=0` (`0.05x/0.10x`), domain-rebalanced sampling, 20k steps (`100k` bags): `H1-k128 .31870` TTA, `W1 disj .4282`, `W1 strict .4812`, `NP500-k128 .65701` TTA, `SG .6348/.0990/rho .1532` PASS.
- `2026-11-30_specuni_v6.md`: `6L/4L + LayerScale 0.28 + 6% writer-HN`: all-time NP500 C3 `.19900`, Head-1 `ll_fwd` SG `.63790` / NP500 `.62966`, `v2+v3+v4+v6` beats `v2+v3+v4` on all 5 panels (`W1 strict .49693`, `W1 disj .44241`, `H1 .32177`, `NP500 .67340`, `SG .6602/.0954/.1137` PASS).

### Falsifiable Pre-Run Predictions
1. **Unit Tests & Backward Compatibility:** 100% bit-identical output when all 4 flags are `False`; non-zero `out_mean` & `_cleaved_bond_features` when `use_real_frag_atoms=True`; exact step-0 parity (`r_cross=0, s_duel=0, score=ll_fwd`); exact candidate-permutation equivariance & antisymmetry; FP16 finite (`P = 0.99`, verified before GPU run).
2. **Mandatory Step-4,000 SwapGuard Kill Gate:** `right >= .652`, `perm <= .097`, `median_rho <= .14` (`P = 0.80`).
3. **Final 5-Panel Standalone (12k steps + 6-ep RAG):** Beats `SpecUni v3/v4` (`4L/3L` baseline) on `W1 disj >= .440` (+0.007 vs `v3`), `H1-k128 >= .325` (+0.006 vs `v4`), `NP500-k128 >= .665` (+0.008 vs `v3/v4`), `W1 strict >= .486`, `SwapGuard PASS (perm <= .097, rho <= .13)` (`P = 0.70`).
4. **Ensemble & Kaggle 2xT4 Serving:** `v2+v3+v4+v6+v7` beats `v2+v3+v4+v6` on `W1 disj` and `H1-k128`; FP16 peak VRAM at `K=128, S=12, P=160` stays `<= 4.5 GiB` (`<= 6.0 GiB` cap, `P = 0.95`).

### Analytic Compute & Memory Budget (Predicted)
- **Model size:** `33,144,205` (`33.14M`) params (`+0.94M` vs `v4`).
- **Stage 2a (`4L/3L + LayerScale 0.28 + --v7-arch`, `B=8, K=24`, `12,000` steps = `96k` bags, 3x 4k chunks):**
  - Analytic minimum: `~190–230 ms/step` on 5090 with `SpecUni-MakeFast` (`~35–42 bags/s`), `~0.75 GPU-h` total; peak VRAM `~20–24 GiB` (declare `--vram 26` for `B=8`, fallback `B=6` if heavy-frag spike hits cap); peak host anon `~4.0 GiB` (declare `--mem 6G`).
- **Step-4,000 SwapGuard Kill Gate:** `~90s` (`0.03 GPU-h`), peak host anon `~2.8 GiB` (`--mem 5G --vram 10`).
- **Stage 2b (6-ep cached frozen-trunk Flash v3 RAG, `C=24`):** `~7–9 min` (`~0.13 GPU-h`), peak host anon `~5.6 GiB` (`--mem 8G --vram 14`).
- **Full 5-Panel Eval + TTA (`SwapGuard`, `NP500-k128`, `H1-k128`, `W1 strict`, `W1 disj`) + 2xT4 Bench:** `~10 min` (`~0.17 GPU-h`), peak host anon `~3.5 GiB` (`--mem 6G --vram 14`).
- **Total predicted GPU budget:** `~1.08 GPU-h`.
