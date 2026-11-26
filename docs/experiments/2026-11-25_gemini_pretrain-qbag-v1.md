---
date: 2026-11-25
line: gemini
arm: pretrain-qbag-v1
status: completed
result: "FAIL standalone hard gate (rejected for Stage B): np500_k128 .1902, np500_table_perm_k64 0.1212 FAIL (>0.10), W1 strict .1904 / disj .2005 / pub_c2 .1531 / np_c2 .0197 (hurt E2E v5 .4775 -> .4741); top30 density PASS (corr 0.9784, mae 0.1334). Forensic root cause: csls_alpha=1.0 cone collapse (z_mol mean pairwise cos 0.7335; mean-centering jumped 200q NP500 +.0628) + unnormalized CountFP nnz bias (corr +0.323 on table_perm: truth 378 vs rival 228 bits) + fp_mlp memorization (train 0.955 vs NP500 0.190)."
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

### Results (2026-11-25, `mlq 26600/26601/26602` fit + `mlq 26616` gate — REJECTED)

- **Measured Compute & Memory:**
  - `s1` (`26600`, steps `0 -> 12,336`): `1,362 s`, `anon peak 3.4 GiB`, `VRAM peak 6.2 GiB`, `exit 0`.
  - `s2` (`26601`, steps `12,336 -> 16,000`): `495 s`, `anon peak 3.1 GiB`, `VRAM peak 6.4 GiB`, `exit 0` (`s3=26602` skipped in `7 s`).
  - Final training metrics (step `16,000`): `top1_iso = 0.9416`, `top1_bi = 0.8765`, `iso = 0.1693`, `bi = 0.5037`, `gauge = 0.8442`, `bit = 0.0703`, `tau = 54.598` (hit `exp(4.0)` cap).
  - Gate (`26616`, snapshot `cce50f57213a`): `exit 0`, `anon peak 2.5 GiB`, evidence `data/tmp/gemini_20261125/pretrain_v6/gate_v1.json`.
- **Standalone Gate Measurements:**
  - **Hard Gate A (`np500_table_perm_k64 <= 0.10`):** **`0.12121` — FAIL!**
  - **Hard Gate B (`top30_e180` density stability):** `z_corr = 0.9784`, `z_mae = 0.1334` — **PASS** (`q_strip_density` + truncation worked cleanly).
  - **Standalone Ranking & Orthogonality — FAIL:**
    - `NP500-K128`: **`0.19018`** (target `>= .43+`; `np500_table_k64 = 0.21130`; `[0:64]` low-mass easy slice `.4503` vs `[64:128]` `.1462` and `[128:200]` `.1245`; forced `CE=NaN` on `[0:64]` stayed `.4480`, ruling out CE bugs).
    - `H1-K128`: **`0.09002`** (target `>= .12+`).
    - `W1 strict_2736`: **`0.19039`** (`pre_trunc 0.17460`), `disjoint_1713`: **`0.20048`**, `pub_c2_disj`: **`0.15308`**, `np_c2_disj`: **`0.01972`**.
    - `e2e_v5 + 0.5z(pre_s_con)`: hurt `E2E v5` (`strict .4775 -> .4741`, `disj .3928 -> .3922`, `np_c2 .3063 -> .2306`).

### Forensic Root-Cause Diagnosis (Proved Experimentally)

1. **`csls_alpha = 1.0` induced severe cone collapse (`z_mol` mean pairwise cosine = `0.7335`, `std = 0.0557`):**
   Because CSLS subtracted `r_mol(j)` inside the training loss while inference scored raw `<z_spec, z_mol>`, the training loss had a zero-gradient nullspace along the mean embedding direction. Mean-centering `z_mol` and `z_spec` post-hoc immediately jumped 200-query `np500/table` by **`+0.0628`** (`0.2676 -> 0.3304`).
2. **Unnormalized `CountFP` `nnz` bias leaked onto `table_perm` (`corr(s_con, fp_nnz) = +0.3227`):**
   On `np500/table_perm`, NP truths have mean `377.8` active CountFP bits vs `227.5` for DB rivals (`1.66x`). Combined with cross-batch `bi_infonce` + `AuxBitHead` over a mixed `e180`/NP corpus, `s_con` learned an NP-complexity/density bias that persisted even after post-hoc mean-centering (`0.1333`) and CSLS eval (`0.1395`).
3. **`fp_mlp` (`14.3M` params, `tau = 54.6`) memorized training Morgan hashes instead of learning isomer physics:**
   Training 50-bag same-formula `MRR@25 = 0.955` vs held-out `NP500 = 0.190` and `np_c2_disj = 0.020` (`truth s_con = 0.4171` vs `rival = 0.4175`). By contrast, `S1-P`'s config (`runs/inverse/inverse2-s1-p/config.json`) uses `mol_tower="graph"` (6L Graphormer + 2-cut fragments + 2L cross-encoder, `csls_alpha=0.0`, zero CountFP).
4. **Action:** Reject `pretrain-qbag-v1` for Stage B (never transfer a checkpoint that fails its standalone gate). Launch `E2E v6` cleanly on `--use-omni-readout + --scalar-lr-mult 10.0 + --n-fourier 64 --q-peak-mlp --q-strip-density` first, and redesign Stage A (`pretrain-qbag-v2`) around cached `Omni v4` Graphormer molecule embeddings (`csls_alpha=0.0`, isotropy loss, `tau <= 20`, same-formula-dominant objective, zero CountFP).
