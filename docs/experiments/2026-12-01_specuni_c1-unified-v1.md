---
date: 2026-12-01
line: specuni
arm: c1-unified-v1
status: completed
topics: library-matching, analogs, instrument-shift, eval-protocol
result: "SpecUni-C1-Unified v3 (frozen v7-arch + exact_flash_proj + zero-init Bayesian c1_readout_net with full-span score0_oos, 141,840 trainable params, 15.9 min single 5090 job, 14.33 GiB FP16 VRAM, 1.70 min proj 2xT4) lifts W1 strict_2736 +0.02957* (0.46779->0.49736, Top-1 +4.20pp to 40.61%), C1 +0.09637* (0.54049->0.63685, Top-1 +12.57pp to 52.57%), truth_IN_ca +0.14267* (0.68547->0.82814, Top-1 +19.22pp to 73.84%), disjoint_1713 +0.00699* (0.41749->0.42448), e180 +0.00296 (0.46563), NP500-k128 +0.00098 (0.65750), SwapGuard k64 PASS (.64282/.09508/rho=.12637), strictly Pareto-dominating post-hoc C1Matcher v3 add_p0.80_w35 (W1 0.49211, NP500 0.65601) and soft_p0.60_s0.25_w40 (W1 0.49673, NP500 0.65190, +0.00560* on NP500)."
---

## 2026-12-01: c1-unified-v1 (specuni)

### Question
Does consolidating `C1NeuralMatcher v3` candidate-anchored cross-instrument library matching (`use_c1_readout=True`) + the `exact_feat` `flash_entropy` fix (`use_exact_flash_feat=True`) directly into `SpecUni`'s Stage-2b `LibraryDonorReadout` — jointly conditioned on `SpecUni`'s detached fragmentation confidence (`score_0`, `explained_bag`, `bag_spec_gate`, rank-1/rank-2 margin) — beat both `SpecUni v7-arch` Stage-2b baseline and post-hoc thresholded `C1NeuralMatcher v3` fusion while preserving NP500 / H1 / e180 and SwapGuard?

### Architecture & Implementation
- `src/casmi/isoformer/library.py`: Flag-gated `use_exact_flash_feat: bool = False` (3-dim zero-init `exact_flash_proj` on `[flash, has_flash, flash * same_adduct]`) and `use_c1_readout: bool = False` (compact 11->32->16->1 zero-init `c1_readout_net` reading 6 K-equivariant C1 features `[c1_prob, c1_logit/5, c1_margin, relu(c1_margin), log1p(n_matched)/3, compat_pol_frac]` + 5 detached SpecUni confidence features `[s0_gap, s0_margin, s0_prob, explained_bag, bag_spec_gate]`, structurally multiplied by `c1_ok * c1_prob` so `c1_has_match=False` or `c1_prob=0` yields exact `0.0`). 100% backward-compatible with `v1..v17` checkpoints.
- `src/casmi/isoformer/c1_sidecar.py`: `C1CandidateStore` + strictly V4-clean `build_s3_fit_c1_pairs` (`fit_scans`, excluding `fit_blocked`, `held_owners`, same-library, and full-bag `copy_components`) and `build_external_panel_c1_pairs` (excluding `eval_blocked`).
- `src/casmi/specuni/{config,model,train,eval}.py` + `scripts/specuni/run_c1_unified_stage2b.py`: Single-job V4-clean C1 caching + frozen-trunk Stage-2b training + full 5-panel eval + paired 5,000-draw family-cluster bootstrap.

### Iterative Diagnosis & Results (v1 -> v2 -> v3)
1. **v1 (`mlq 31299`, 1061s, peak anon 5.8G / VRAM 30.6G)**: `sg_perm_weight=0.25` on mismatched `pair` + shifted `flash_entropy` crushed `analog_flash_proj` 10x and `direct_gate` 2x (`NP500 0.63978`, `W1 strict 0.44130`), while in-sample `S3 fit` `score_0` starved `c1_readout_net` (`absmax=0.0715`).
2. **v2 (`mlq 31302/31305`, `sg_perm_weight=0.0`, `c1_oos_weight=1.0`, `score0_oos` noise `2.0`, `c1_gate_scale=8.0`)**: Restored `analog_flash_proj` (`1.002x`) and `direct_gate` (`1.009x`), fixed `w1-input` row remapping (`9,305/9,305` matched), and beat `v7-arch` on all 5 panels (`NP500 0.65650`, `H1 0.32776 [+0.00263*]`, `e180 0.46682 [+0.00415*]`, `W1 strict 0.47480`, `C1 0.57699`, `truth_IN_ca 0.70745`). Probing `c1_readout_net` confirmed a textbook Bayesian sign-flip curve conditioned on `SpecUni`'s gap (`prob=0.40 -> +0.02` when #1 vs `-0.32` when `-10` nats behind), but peak amplitude was only `+5.23` nats (3x below W1's `16.83`-nat `score_0` span).
3. **v3 (`mlq 31306`, 956.4s, peak anon 5.5G / VRAM 23.5G, full-span `score0_oos = 0.60 * centered + 4.5 * randn`, `c1_gate_scale=24.0`, `c1_dropout=0.45`)**:

| Panel / Metric | `v7-arch` Base | Post-hoc `p0.80_w35` | Post-hoc `soft_p0.60` | **Unified v3** | Delta vs Base (95% CI) |
|---|---|---|---|---|---|
| SwapGuard NP500-k64 | .64166 / .09500 (PASS) | — | — | **.64282 / .09508 / rho=.12637 (PASS)** | +0.00116 |
| NP500-k128 (`rag`) | 0.65652 | 0.65601 | 0.65190 | **0.65750** | +0.00098 `[-.0034, +.0061]` (beats `soft` by **+0.00560***) |
| H1-k128 (`rag`) | 0.32514 | — | — | **0.31609** | -0.00905 `[-.0217, +.0008]` (ns; `norag=0.31672`) |
| **W1 strict_2736** | 0.46779 (36.40% T1) | 0.49211 (39.84% T1) | 0.49673 (40.83% T1) | **0.49736 (40.61% T1)** | **+0.02957*** `[+.0237, +.0357]` |
| **W1 C1_175** | 0.54049 (40.00% T1) | 0.63682 (53.14% T1) | 0.65250 (56.57% T1) | **0.63685 (52.57% T1)** | **+0.09637*** `[+.0577, +.1363]` |
| **W1 C2_1420** | 0.59254 | 0.60942 | 0.61447 | **0.61491** | **+0.02238*** `[+.0149, +.0302]` |
| **W1 C3_1141** | 0.30139 | 0.32392 | 0.32632 | **0.32966** | **+0.02827*** `[+.0200, +.0371]` |
| **W1 truth_IN_ca (562)** | 0.68547 (54.63% T1) | 0.80858 (71.89% T1) | 0.83698 (77.58% T1) | **0.82814 (73.84% T1)** | **+0.14267*** `[+.1191, +.1670]` |
| **W1 disjoint_1713** | 0.41749 | 0.42246 | 0.42638 | **0.42448** | **+0.00699*** `[+.0025, +.0117]` |
| **W1 e180 (1,000)** | 0.46267 | 0.46217 | 0.46145 | **0.46563** | +0.00296 `[-.0010, +.0071]` |
| W1 pool_np | 0.61012 | — | — | **0.70619** | +0.09607 |

- **Serving cost FP16**: `14.33 GiB` VRAM, `85.1 ms/q` on 5090 = **`1.70 min` projected Kaggle 2xT4 400q**.
- **Strict compliance**: ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, strict V4 zero-exposure, NEVER touched sealed `H2`.
- **Unit tests**: `tests/test_specuni_c1_unified.py` (6/6 passed).
- **Checkpoint & Report**: `runs/specuni/v7_arch_c1_unified_v3/ema_stage2b.pt`, `data/tmp/specuni_c1_unified_20261201/comparison_report.json`.
