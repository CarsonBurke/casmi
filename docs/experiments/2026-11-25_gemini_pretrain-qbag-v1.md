---
date: 2026-11-25
line: gemini
arm: pretrain-qbag-v1
status: running
result: "unknown"
topics: architecture, inverse, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density
code: src/casmi/isoformer/pretrain_qbag.py, src/casmi/isoformer/model.py, src/casmi/isoformer/contrastive.py
runs: runs/isoformer/pretrain-qbag-v1
scratch: data/tmp/gemini_20261125/pretrain_v6/
---

## 2026-11-25: pretrain-qbag-v1 (gemini)

### Question

In our exact orthogonal decomposition of `IsoFormer-E2E v4` on W1 (`disjoint_1713`, `n=1,713`), `S1-P`'s pure physics bi-encoder (`inv_mean`, zero domain token, zero library donors, zero `MAX_K=3` cleavage cliff) still adds **`+0.04903` on `pub_c2_disj` (`n=435`)**, **`+0.02536` on `np_c2_disj` (`n=39`)**, and **`+0.02141` on all `disjoint_1713`**, while `IsoFormer-E2E v4`'s own `MolContrastiveHead` (`7,168`-dim CountFP) was trained from random weights on only `~15K` S2+S3 molecules (`100x` less spectral data, `10x` smaller FP tower, `4x` coarser Fourier grid, zero cross-formula InfoNCE, and stalled `direct_con_scale = 0.037`).

Can **Stage A full-corpus pretraining** of `IsoFormer`'s **own native wide, density-stripped multi-scan `Q_bag`** (`d_q=384, q_heads=8, q_layers=6, q_ffn_mult=4, n_fourier=64, q_peak_mlp=True, q_strip_density=True, spec_energy_physics=True, n_adducts=22`) + **wide dense-GEMM CountFP `MolContrastiveHead`** (`7168 -> 1536 -> 1536 -> 512`, `d_con=512`) on the entire **series-guard-v2 audited V4 corpus** (`262,318` owners, `1,601,698` acquisitions, `934,845` audited same-formula rivals — **100.00% covered** in existing `switch-pack` `FpSidecar`, zero RDKit!):
1. Train in **`<= 20 min` (`<= 30m` cap)** using `<= 8 GiB` VRAM (backfill-friendly!),
2. Pass ALL **standalone hard gates** (`np500/table_perm <= 0.10`, `top30` dense-e180 truncation stability, zero `e180` density shortcut) via CSLS column-centering (`alpha=1.0`), `e180_share=0.30`, `q_strip_density=True`, random intensity-floor/top-K truncation (`p=0.40`), `ce_dropout=0.50`, formula-grouped batching + `K=8` audited same-formula rivals + donor-centered `offdiag_gauge` + auxiliary-only 7,168-bit `BitHead` (discarded at score time), AND
3. Deliver **`>= .43+` standalone on `NP500-K128`**, **`>= .24+` standalone on `W1`**, and **`>= +.018` on `disjoint_1713` / `>= +.040` on `pub_c2_disj`** orthogonality lift on top of `IsoFormer-E2E v4` BEFORE Stage B joint `IsoFormer-E2E v6` training?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Model: `Q_bag` (`10.6M` params) + `fp_mlp` (`14.3M` params) + aux-only `BitHead` (`7.9M` params) = `~32.8M` params.
- Per step (`B=256` multi-scan bags, `P=128`, `M <= 2,304` unique molecules):
  - `Q_bag` 6L `d=384` bf16 fwd+bwd: `~1.8 TFLOPs` -> `~5 ms` on RTX 5090.
  - `fp_mlp` `(2304, 7168 -> 1536 -> 1536 -> 512)` bf16 GEMM fwd+bwd: `~0.4 TFLOPs` -> `~1.5 ms`.
  - CSLS InfoNCE + `iso_infonce` + `offdiag_gauge` + `BitHead` + NorMuon/AdamW + EMA: `~10–20 ms`.
  - Analytic total: `~20–40 ms/step` -> `20,000` steps (`5.12M` multi-scan bags = `~3.2x` full corpus passes, `70%` NP/pub-weighted!) in **`~7–14 min`** (capped at `28m`).
- Memory minimum: mmap spectra + mmap `switch-pack` sidecar + `2` CPU workers -> host anon peak `~3.0–4.0 GiB` (declare `6.0G`), GPU VRAM peak `~4.0–5.5 GiB` (declare `8.0G`, backfill-friendly alongside larger jobs!).
- **Submitted Chain (snapshot `b61012d82a6a`, `HEAD 8151bef2`, `dirty: false`):** resumable `16,000`-step fit (`--save-every 2000 --stop-after-sec 1350`, `5.5G/8.5G`, `4` CPUs, `28m` per slice): `s1=26600 -> s2=26601 -> s3=26602`, standalone eval gate `mlq 26603` (`8m`, `5.0G/6.0G`, `2` CPUs, `--after-success 26602`). (Earlier uncheckpointed `26596` reached step `6600` with `top1_iso 87.24% / top1_bi 80.06%` before 5-way GPU contention made `20k` impossible in one `28m` slice; cancelled to run resumably.)

### Pre-Registered Predictions & Falsifiers

1. **Hard Gate A — Zero Popularity Leakage (`np500/table_perm`, true `kin2.parquet` k=64):**
   - `np500_table_perm_k64 <= 0.10` (target `<= 0.085`), strictly below the `0.11` project gate.
2. **Hard Gate B — Density-Shortcut Resistance (`top30` truncation on dense `e180` W1 queries):**
   - `top30_e180_z_corr >= 0.90`, `top30_e180_z_mae <= 0.25`.
3. **Standalone & Orthogonality Target (Matching/Beating `S1-P` `inv_mean` Natively Inside `IsoFormer`):**
   - **`NP500-K128` standalone `s_con`:** **`>= .43+`** (matching `S1-P inv_mean .437` with zero `Omni`!).
   - **`H1-K128` (`0%` CE) standalone `s_con`:** **`>= .12+`**.
   - **`W1 Copy-Qual` standalone `s_con`:** **`>= .24+`** (beating `S1-P inv_mean .196`!).
   - **Orthogonality vs `E2E v4` (`e2e_v4 + 0.5z(pre_s_con)`):** **`>= +.018` on `disjoint_1713`** (`.3937 -> >= .412`) and **`>= +.040` on `pub_c2_disj`** (`.3809 -> >= .421`).
4. **Falsifiers:**
   - If `np500_table_perm_k64 > 0.10`, increase `gauge_weight` (`0.15 -> 0.40`) or verify CSLS masking on `members.parquet` metric_key duplicates.
   - If `W1` standalone `< .20` or `NP500 < .38`, inspect `top1_iso` / `tau` convergence and check whether `trunc_prob = 0.40` was too aggressive or `steps` needs scaling to `30,000`.
