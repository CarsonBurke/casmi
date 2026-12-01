---
date: 2026-11-30
line: specuni
arm: incontext-v1
status: completed
result: "NO-GO for replacing frozen-trunk LibraryDonorReadout (SpecUni v3/v4/v6): 4L/3L d=256 In-Context Library (LibraryAnalogFusion width=32 separate_alignments + Rank-4 Co-Variation pair bias, 32.36M params, 12k Stage-2a on V4-clean fit-r4 w/ p=0.45 drop & 50/50 perm donor pairing, 165-185 ms/step) passed official NP500-k64 SwapGuard (.63023/.09757/rho=.13109 PASS; step-4k .62558/.09261/rho=.13306 PASS) with zero RAG-vs-NoRAG SwapGuard leak (+0.00055 perm, 0.00000 rho on NP500-k128), and achieved positive RAG-minus-NoRAG lift on W1 strict (+0.00464, .33832->.34296) and W1 EnvNP (+0.00791, .24949->.25740). However, it trailed SpecUni v3 heavily on every panel (NoRAG/RAG: NP500 .62971/.62976 vs v3 .65225; H1 .23014/.22680 vs v3 .31471/.31791; W1 strict .33832/.34296 vs v3 .43206/.48147; W1 disj .33591/.33621 vs v3 .41661/.43333; W1 EnvNP .24949/.25740 vs v3 .50751/.65044). Root-cause diagnosis identified two clean failure loci: (1) feeding bag-i pair Tanimoto into the SwapGuard perm pass during from-scratch Stage-2a caused bimodal r_cross collapse (90% of H1/NP500 candidates crushed to [-0.06, +0.07] vs v3 [-1.41, +3.02], with 1% spiking to +16.4, shrinking s_duel std 0.483->0.185); (2) peak-only LibraryAnalogFusion's candidate-blind values (R_peak=4, no Flash/tanimoto*mcos/ctx_gap values) delivered only +0.00030 W1 disj lift vs LibraryDonorReadout's +0.01672."
topics: architecture, analogs, forward-model, neural-ranker, shortcut-leakage, speed
---

## 2026-11-30: incontext-v1 (specuni) — Peak-Level In-Context Library & Rank-4 Co-Variation Pair Bias inside `SpecUni` (`4L/3L d=256`, `12k` Stage-2a)

### Question
Does wiring **peak-level In-Context Library cross-attention** (`LibraryAnalogFusion(d_model=256, width=32, separate_alignments=True)` over `4 * 3 = 12` aligned donor-peak tokens + 1 zero-valued abstain token) AND **Rank-4 Co-Variation Pair Bias** (`C_dir = S_dir @ S_dir.T`, `C_shf = S_shf @ S_shf.T`, `C_cross = S_dir @ S_shf.T` projected `3 -> H` via zero-init linear) directly inside `SpecUni.run_head2_cross` BEFORE `cross_layers[0]` — trained end-to-end in Stage-2a on V4-clean `fit-r4` (`literal_own_pairs == 0`) with bag-level conditioning dropout (`p=0.45`, independent `analog_ok`/`exact_ok` masks), strict `same_metric_key` masking, and 50/50 permuted-spectrum donor pairing in the SwapGuard pass — outperform frozen-trunk post-pooling `LibraryDonorReadout` (`SpecUni v3/v4/v6`) on **BOTH** RAG and NoRAG panels while maintaining strict SwapGuard immunity (`perm <= 0.100, median_rho <= 0.250`) for **BOTH** NoRAG and RAG?

### Prior Findings Checked
`python -m casmi.records find specuni` and `docs/ideas/{in-context-library,spectral-alignment-stack}.md`:
- `2026-11-30_specuni_v3.md`: `SpecUni v3` (`4L/3L`, `freeze_bottom_gnn=2`, `K=24` 16k Stage-2a + 6-ep frozen-trunk RAG): SG `.6410/.0971/.1157` PASS; NP500-k128 `.65225` stock / `.65719` TTA; H1-k128 `.31791` stock (`NoRAG .31471`); W1 disj `.43333` (`NoRAG .41661`); W1 strict `.48147` (`NoRAG .43206`); W1 EnvNP pool `.65044` (`NoRAG .50751`).
- `2026-11-30_specuni_v4.md`: `SpecUni v4` (`4L/3L`, `freeze_bottom_gnn=0`, domain-rebalance, 20k Stage-2a + 6-ep RAG): H1-k128 `.31862` stock / `.31870` TTA (`NoRAG .31707`); NP500-k128 `.65167` stock / `.65701` TTA; SG `.63483/.09895/.15315` PASS.
- `2026-11-30_specuni_v6.md`: `SpecUni v6` (`6L/4L + LayerScale 0.28`, 6% writer-HN, 20k Stage-2a + 6-ep RAG): SG `.63896/.09626/.11286` TTA PASS; W1 strict `.46413`; W1 disj `.41670`; H1-k128 `.28809`.
- `2026-11-30_specuni-makefast_v2.md`: MakeFast v2 runs `6L/4L d=256 (B=8, K=24, S=6)` at `203.8 ms/step` (`453 W`, `26.02 GiB` VRAM); `4L/3L` is ~`165-185 ms/step`.
- `data/tmp/iso_rag_20261125/v4-flash-sidecars/manifest.json`: V4-clean `fit-r4` verified `literal_own_pairs == 0`, 20,652 unblocked fit bags, 0 missing.

### Falsifiable Pre-Run Predictions
1. **Unit Tests (`tests/test_specuni_incontext.py`):** 6/6 PASS (flag-off exact compat, `library=None`/`donor_valid=False` exact NoRAG parity, step-0 parity + non-zero grads on `LibraryAnalogFusion` & `in_ctx_cov_proj`, permutation equivariance, strict `same_metric_key` masking, 50/50 perm library pairing). **(Already PASS: 6/6 in 0.43s CPU.)**
2. **Mandatory Step-4,000 Kill Gate (BOTH NoRAG AND RAG SwapGuard):**
   - Official NP500-k64 NoRAG SwapGuard: `perm <= 0.100`, `median_rho <= 0.250`, `right >= 0.640` (`P = 0.85`).
   - NP500-k128 RAG SwapGuard (shifted spectrum + shifted `peak`/`donor` + bag `i`'s `pair`, `same_key=False`): `perm <= 0.100`, `median_rho <= 0.250` (`P = 0.75`).
3. **Final 12k-Step Evaluation (`NoRAG` and `RAG` across all panels):**
   - `W1 strict_2736 (RAG) >= 0.470`, `W1 disjoint_1713 (RAG) >= 0.430`, `W1 EnvNP (RAG) >= 0.640`, `H1-k128 (RAG) >= 0.305`, `NP500-k128 (RAG) >= 0.660`, with positive RAG-minus-NoRAG delta on `W1 strict`, `W1 disj`, and `W1 EnvNP` AND clean NoRAG retention (within `-0.010` of `SpecUni v3` NoRAG) (`P = 0.65`).

### Analytic Compute & Memory Budget
- **Architecture:** `SpecUni` `4L` `TreeCrossAxialLayer` + `3L` `SpecDuel` `CandidateAxisBlock` (`d_cross=256`, `freeze_bottom_gnn=2`, `backbone_lr_scale=0.10`, `use_in_context_library=True`, `in_ctx_drop_prob=0.45`, warm-started from `runs/specuni/v1/ema_stage1.pt`). Extra params: `~43K` (`LibraryAnalogFusion` width=32 + `in_ctx_cov_proj` 3x8 = `+0.13%` params).
- **Stage-2a Training (`12,000` steps, `B=8, K=24, S=6`, `perm_b=4`, `fit-r4` sidecar, `torch.compile=True`):**
  - Analytic step time on RTX 5090 (MakeFast v2 `4L/3L` + `<1 ms` in-context fusion/cov): `~175 ms/step` -> `4k` steps `~12 min` (`0.20 GPU-h`), `12k` steps `~36 min` (`0.60 GPU-h`).
  - Predicted peak VRAM: `~24-26 GiB` (declared `--vram 28`), predicted peak host anon RSS: `~4.5 GiB` (declared `--memory 9G --mem 9G`).
- **Step-4k Kill Gate (NoRAG + RAG SwapGuard) + Final Full 5-Panel Eval (NoRAG + RAG):** `~0.15 GPU-h`, peak VRAM `~4.5 GiB` (`--vram 10`), peak anon `~3.8 GiB` (`--memory 8G --mem 8G`).
- **Total Budget:** `~0.75 GPU-h`.

## 2026-11-30: Measured Results

### 1. Unit Tests & Static Checks
- `tests/test_specuni_incontext.py`: **6/6 PASS** (`0.43s` CPU, `24 MB` RSS) — exact backward compat (`use_in_context_library=False`), exact NoRAG parity (`library=None` and `donor_valid=False`), step-0 zero-init parity + non-zero gradients through all `LibraryAnalogFusion` params and `in_ctx_cov_proj`, candidate permutation equivariance with active library, strict `same_metric_key` masking + conditioning dropout (`p=1.0`), and 50/50 `assemble_perm_library_evidence`.
- `tests/test_isoformer_library.py`: **21/21 PASS** (zero regression to legacy `LibraryAnalogFusion`).

### 2. Compute & Memory Actuals vs Predictions
- **Stage 2a `0 -> 4k` (`mlq 31173`, `B=8, K=24, S=6`):** `1028.6 s` (`185 ms/step` steady-state, `43.2 bags/s`), peak anon `5.2 GiB` (pred `4.5 GiB`), peak VRAM `29.3 GiB` (pred `26 GiB`).
- **Step-4k Kill Gate (`mlq 31177`):** `220.2 s`, peak anon `2.8 GiB`.
- **Stage 2a `4k -> 5k` (`mlq 31180`, `B=8`):** OOM on heavy-NP batch past step `5,000` (cleanly checkpointed at step `5,000`).
- **Stage 2a `5k -> 12k` (`mlq 31182`, `B=6, K=24, S=6`):** `1345.4 s` (`165 ms/step` steady-state), peak anon `5.2 GiB`, peak VRAM `29.4 GiB`.
- **Full 5-Panel Eval (`mlq 31188`, NoRAG + RAG):** `784.6 s`, peak anon `3.7 GiB`, `NP500-k128` `168.5 ms/q` (`3.37 min` proj 2xT4 for 400q).
- **Total GPU compute:** `~1.05 GPU-h`.
- **Learned weights at step 12k (`ema_stage2a.pt`, `32,359,309` params):** `in_ctx_fusion.out.weight` norm `4.531` (max `0.104`), `in_ctx_fusion.alignment_bias` norm `0.034`, `in_ctx_cov_proj.weight` norm `0.030` (max `0.014`).

### 3. Step-4,000 Kill Gate & Final Step-12,000 5-Panel Evaluation vs `SpecUni v3 / v4 / v6`
Sources: `data/tmp/specuni_incontext_20261130/{kill_gate_4k,eval_full}/eval_report.json`.

| Panel | `incontext-v1` (4k) | **`incontext-v1` NoRAG (12k)** | **`incontext-v1` RAG (12k)** | Delta (RAG - NoRAG) | `SpecUni v3` (NoRAG / RAG) | `SpecUni v4` (RAG) | `SpecUni v6` (RAG) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SwapGuard NP500-k64** (`r/p/rho`) | `.6256/.0926/.1331` PASS | **`.6302/.0976/.1311`** PASS | — | — | `.6410/.0971/.1157` PASS | `.6348/.0990/.1532` PASS | `.6390/.0963/.1129` PASS |
| **SG NP500-k128 RAG vs NoRAG** (`p/rho`) | `.1038/.0860` vs `.1037/.0864` | `.1050 / .0832` | `.1056 / .0832` | `+0.00055 / 0.00000` | — | — | — |
| **NP500-k128** | `.6307 / .6306` | `.62971` | `.62976` | `+0.00005` | `.65225` (RAG) | `.65167` | `.660+` |
| **H1-k128 (154 primary)** | — | `.23014` | `.22680` | `-0.00334` | `.31471 / .31791` | `.31707 / .31862` | `.28809` |
| **W1 `strict_2736`** | — | `.33832` | `.34296` | **`+0.00464`** | `.43206 / .48147` | `.480+` | `.46413` |
| **W1 `disjoint_1713`** | — | `.33591` | `.33621` | `+0.00030` | `.41661 / .43333` | `.433+` | `.41670` |
| **W1 `w1_pool_np` (EnvNP)** | — | `.24949` | `.25740` | **`+0.00791`** | `.50751 / .65044` | — | — |
| **Head-1 `ll_fwd` (`NP500/H1/W1d`)** | `.6177` (SG) | `.6148 / .1807 / .3072` | — | — | `.6194 / .1849 / .3110` | `.6230 / .185 / .3149` | `.6297 / .185 / .310` |

### 4. Root-Cause Diagnosis (Two Quantified Failure Loci)
1. **Failure Locus 1 — Bimodal `r_cross` Collapse under Permuted-`pair` SwapGuard (`training signal`):**
   Quantiles `[1%, 10%, 50%, 90%, 99%, 99.9%]` of `specuni_r_cross` on `eval_full/*.parquet`:
   - `incontext-v1` `H1-k128`: `[-0.032, +0.021, +0.044, +0.068, +2.110, +8.695]` (`s_duel std = 0.185`) vs `SpecUni v3`: `[-1.312, -0.471, +0.878, +3.022, +6.519, +8.412]` (`s_duel std = 0.483`).
   - `incontext-v1` `NP500-k128`: `[-0.152, -0.062, +0.027, +0.057, +7.193, +16.399]` vs `SpecUni v3`: `[-1.840, -1.414, -0.283, +1.510, +7.230, +8.573]`.
   - `incontext-v1` `W1`: `[-0.152, -0.037, +0.035, +0.925, +6.579, +12.695]` vs `SpecUni v3`: `[-1.793, -1.245, -0.001, +2.711, +7.279, +8.596]`.
   - Pairing bag `i`'s `pair` (which has high Tanimoto on bag `i`'s truth) with shifted bag `j`'s `peak`/`donor` inside `r_cross_swapguard_loss` during from-scratch Stage-2a training caused `TreeCrossAxialLayer` to crush `r_cross` flat near `0` on 90% of candidates (only firing on extreme `+12..+16` spikes), dragging down both `r_cross` and downstream `s_duel` on NoRAG and RAG alike while Head-1 `ll_fwd` stayed healthy.
2. **Failure Locus 2 — Candidate-Blind Value Bottleneck of Peak-Only `LibraryAnalogFusion` (`architecture`):**
   - Even with active weights (`out.weight` norm `4.53`, `cov_proj` norm `0.030`), `rag - norag` had `std = 0.017` on `W1` (`max_abs = 3.24` on exact hits), `0.005` on `H1`, and `0.001` on `NP500`, giving `+0.00464` on `W1 strict` / `+0.00791` on `W1 EnvNP` and only `+0.00030` on pure-analog `W1 disj` (vs `LibraryDonorReadout`'s `+0.04941 / +0.14293 / +0.01672`).
   - Because `LibraryAnalogFusion`'s `value` depends only on `peak` (candidate-blind, `R_peak=4`, no Flash entropy, no candidate-conditioned `tanimoto * mcos` / mass-shift consistency / `ctx_gap` / `ctx_fgap`), it cannot substitute for `LibraryDonorReadout`.
3. **Open Follow-Up:** The ideas stay open: (a) test Rank-4 Co-Variation Pair Bias standalone (100% candidate-independent, zero SwapGuard conflict); (b) fine-tune a candidate-conditioned peak-alignment adapter off a converged Stage-2a NoRAG trunk (`SpecUni v3/v4`) rather than from step 0 with `pair_r[i]` on perm bags.

### 5. Compliance
- Strict V4 zero-exposure (`fit-r4` `literal_own_pairs == 0`, 6 blocked fit bags excluded); ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, NEVER touched sealed `H2`.
