---
date: 2026-11-30
line: specuni-makefast
arm: v2
status: completed
result: "SpecUni-MakeFast v2 accelerates 6L/4L d=256 (B=8, K=24, S=6) training on RTX 5090 by 1.59x vs pre-v2 baseline (323.9 -> 203.8 ms/step, 24.70 -> 39.26 bags/s, 363.5 -> 453.0 W, peak VRAM 28.85 -> 26.02 GiB) and 1.426x in interleaved A B A B vs leaf-compiled control (290.6 -> 203.8 ms/step), while scaling 6L/4L d=384 to 247.2 ms/step (32.36 bags/s, 474.3 W, 25.51 GiB — faster than old d=256). Root fixes: (1) replaced 45,000-way tl.atomic_add gather in MultiScanBagEncoder._scan_bias with zero-atomic M @ sb @ M.T matmuls (21.58 ms/step -> ~0.03 ms/step); (2) full-graph torch.compile of SpecUniDuelHead, _head2_pre/_head2_post, ionize_head.forward_dense, run_head4_absent, fragment_context, _energy_capped, combine_energies_and_observe, censored_absence_score, noise_logits; (3) presorted=True on all sorted segment_sum/softmax/gather ops in SpecUniDuelHead + K<=chunk_k direct path; (4) single packed bmm in _cleaved_bond_features + single-clamp pair_bias; (5) async CUDA stream H2D double-buffering + cached _ema_update + background packing prefetch in eval.py for T4 serving. Exact FP32 parity: max_abs_diff = 2.86e-06 (ll_fwd=2.86e-06, r_cross=4.77e-07, s_duel=1.17e-07, h_cand=1.49e-06); 10/10 forward+backward unit tests pass."
topics: speed, architecture, neural-ranker, kaggle-serving
---

## 2026-11-30: v2 (specuni-makefast) — Eliminating 21.6 ms Atomic Scan-Bias Contention, Full-Graph `torch.compile`, `presorted` Segment Sums, and Async H2D Double-Buffering

### Question
Can we push `SpecUni` `6L/4L` (`d=256`, `B=8, K=24, S=6`) training on our 575 W RTX 5090 from its pre-v2 baseline (`323.9 ms/step`, `24.70 bags/s`, `363.5 W`) to `>= 1.4x` faster (`>= 38+ bags/s`, `450+ W`), and scale `d_cross=384` cleanly, with exact numerical parity (`max_abs_diff < 1e-4` in FP32) and zero accuracy regression?

### Prior Findings Checked
`python -m casmi.records find specuni makefast`:
- Commit `d11323ab` (`specuni-makefast` v1): atomic-free gathers, SDPA `CrossAttn`, cuDNN `peak_self`, zero-sync losses, fused L2SP/EMA/AdamW.
- Baseline profile (`mlq 31144`, `6L/4L d=256 B=8 K=24`): `323.9 ms/step` (`24.70 bags/s`, `363.5 W`, `27.84 GiB` peak VRAM), `Self CPU = 1.164s` vs `Self CUDA = 583.7ms` per 2 steps (~11,730 kernel launches/step).
- Exact root cause of the `21.58 ms/step` Triton kernel (`triton_poi_fused_add_bitwise_not_bitwise_or_constant...`) extracted from Inductor FX graph `fzyofzyeuud2l4lb...`: `MultiScanBagEncoder.forward` (`src/casmi/treecross/model.py:474-477`) expanded `(B, H, S, S)` `sb` to `(B, H, P, P)` via `gather(1, pair_idx)`, causing `1.64M` backward threads to `tl.atomic_add` into `36` floats (`S*S`) — 45,000-way atomic contention.

### Falsifiable Pre-Run Predictions
1. Replacing `gather(1, pair_idx)` with `M @ sb @ M.T` eliminates the `21.58 ms/step` Triton kernel with `< 1e-5` FP32 parity (`P = 0.99`).
2. Full-graph `torch.compile` of `SpecUniDuelHead`, `_head2_pre`/`_head2_post`, Head-1 dense ops (`fragment_context`, `_energy_capped`, `combine_energies_and_observe`, `censored_absence_score`, `noise_logits`), `ionize_head.forward_dense`, and `run_head4_absent`, plus `presorted=True` on all sorted segment ops, packed `_cleaved_bond_features` `bmm`, and async H2D double-buffering will deliver `>= 1.4x` speedup in interleaved `A B A B` (`>= 1.5x` vs pre-v2 baseline) and cut peak VRAM (`P = 0.85`).
3. `6L/4L d_cross=384` at `B=8, K=24` will run faster than the old `d=256` baseline (`< 290 ms/step`, `< 28 GiB` VRAM) (`P = 0.80`).

### Analytic Compute & Memory Budget
- Profiling & interleaved `A B A B` benchmarks (`mlq 31144`, `31159`, `31166`, `31169`): ~0.45 GPU-h total, declared `--memory 9G --vram 29G --cpus 4`.
- Tested & rejected: single-combine `_compact_op -> combine_energies_and_observe -> _edge_op` in `run_head1_forward` differed by `1.41e-01` in `spec_ll` on stepped-CE scans vs `combine(all_bits)`, so it was intentionally NOT changed to preserve strict checkpoint parity.
- Tested & rejected: `grad_checkpoint_layers=False` at `B=8, K=24` OOM'd (`> 31.8 GiB`), and compiling `_head1_post` (which takes a per-batch varying Python `int` `U`) caused per-step Dynamo recompiles; both were reverted.

## 2026-11-30: Measured Results

### 1. Interleaved `A B A B` Benchmark & `d=384` Scaling (`mlq 31169`, `6L/4L`, `B=8, K=24, S=6`)
| Configuration | ms/step | bags/s | Mean W | Peak VRAM | Speedup vs Pre-v2 | Speedup vs `A` |
|---|---:|---:|---:|---:|---:|---:|
| Pre-v2 Baseline (`mlq 31144`, `d=256`, before `M@sb@M.T`) | `323.9` | `24.70` | `363.5 W` | `27.84 GiB` | `1.000x` | — |
| Control `A` (`A1=290.2, A2=291.1`, old leaf-compile + sync H2D) | `290.6` | `27.53` | `429.6 W` | `28.85 GiB` | `1.115x` | `1.000x` |
| **MakeFast v2 `B` (`B1=203.7, B2=203.9`, full-compile + async H2D)** | **`203.8`** | **`39.26`** | **`453.0 W`** | **`26.02 GiB`** | **`1.590x`** | **`1.426x`** |
| **MakeFast v2 `d_cross=384` (`B=8, K=24`)** | **`247.2`** | **`32.36`** | **`474.3 W`** | **`25.51 GiB`** | **`1.310x`** | **`1.176x`** |

### 2. Strict Numerical Parity (`mlq 31169`, perturbed non-zero heads on real S3 batch)
- **FP32 (TF32 off):** `score = 2.86e-06`, `ll_fwd = 2.86e-06`, `r_cross = 4.77e-07`, `s_duel = 1.17e-07`, `h_cand = 1.49e-06` (all `<< 1e-4` PASS).
- **BF16:** `score = 1.13e-02`, `r_cross = 7.48e-03`, `s_duel = 1.50e-02` (normal BF16 ULP rounding for ~10-magnitude logits).
- **Unit tests:** `tests/test_specuni_makefast.py` 10/10 PASS (including forward+backward `atol=1e-5` tests for bilinear scan bias, packed `_cleaved_bond_features`, and `presorted=True` + direct `K <= chunk_k` `SpecUniDuelHead`).

### 3. Changes & Serving Transfer
- `src/casmi/treecross/model.py`: Zero-atomic `M @ sb @ M.T` in `MultiScanBagEncoder.forward`; `pair_bias_preclamped` flag in `TreeCrossAxialLayer.forward`.
- `src/casmi/specduel/model.py`: `presorted` option in `_seg_softmax`.
- `src/casmi/specuni/model.py`: `presorted` + direct `chunk_k >= K` path + batched `ce_w` `_seg_sum` in `SpecUniDuelHead.forward`; single packed `bmm` in `_cleaved_bond_features`; `_head2_pre`/`_head2_post` + `_head1_post` extraction; single-clamp `pair_bias`.
- `src/casmi/specuni/data.py`: `presorted=True` passed from `run_unified_step_from_raw`.
- `src/casmi/specuni/train.py`: Full-graph `torch.compile` in `_maybe_compile_model`; `_AsyncDevicePrefetcher` CUDA stream double-buffering; cached `_ema_update`.
- `src/casmi/specuni/eval.py`: 1-worker background packing prefetch in `score_specuni_panel` (automatically accelerates Kaggle T4 FP16 serving via `serve_specuni.py` alongside the model-level wins with zero extra VRAM).
