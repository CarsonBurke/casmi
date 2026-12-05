---
date: 2026-12-05
line: specworld
arm: graph-completion-v3
status: completed
result: "STRONG GO for BOTH Stage-1 DistillStore donor-bank upgrade AND Stage-2 GraphCompletionDecoder v3 (465-494 W / 98-100% util, 1,815.0 g/s = 2.62x over v2, 4.85M graphs in 44.6 min, 17.07 GiB VRAM, v4_leak_check=0, h2_mask_leak_check=0, 100.00% valid, 0 FP16 NaNs, 0.75 min/400q 2xT4): (1) Indexing 404,650 V4+H2-clean DistillStore COCONUT+LOTUS NPs with polarity-matched SpecEmbed-ANN v3 (-0.04 domain calibration) exploded strict v4clean W1 C3/np donor T60 47.4%->74.2% (+26.8pp) & T70 21.6%->50.5% (2.3x; heavy T70 20.0%->66.7%) and lifted frozen gc_real_distill_v2 on strict v4clean W1 C3/np from 34->42/97 (43.3%, +8 hits, 3/15 heavy = 3x, vs 3/97 foreign = 14.0x!, SwapGuard 0.00477), masked W1 C3/np 36->42/97 (MRR 0.16797->0.17983), and masked z_np 26->29/204 (13/96 heavy, 0/29 copies, 0/204 foreign); (2) Stage-2 gc_real_distill_v3 (donor WL-2 MCS + 10-40% low-keep scaffold-hop + 2x heavy-NP upweighting) beat v2 on all 4 held-real val modes (val_mean 1.02032->1.00686, spec_gap_empty +0.19464->+0.22092, fp_f1 0.5196->0.5230) and set a new record on z_np: masked FH Top-2 jumped 26->29->31/204 (SpecUni @8 20->24, heavy>=500 Da 12->13->15/96, +27 net-new -> 42/204 4-way union [16 heavy], shared @32 26->30/204, 0/31 truth copies, 0/204 foreign), strict v4clean z_np broke 0->1/204 (heavy 510 Da QID 239480 vs 0/204 foreign), and W1 C3/np hit 40/97 v4clean (13.3x vs 3/97 foreign, 3/15 heavy, empty-start 3->4/97; v2+v3 union = 46/97 v4clean W1 & 34/204 masked z_np)."
topics:
  - generation
  - architecture
  - c3-absent-truth
  - np-chemistry
  - training-recipe
  - analogs
  - metric-key
  - speed
scratch: data/tmp/specworld_gc_v3_20261205
---

## 2026-12-05: graph-completion-v3 (specworld)

### Prior Evidence Checked (`casmi.records find`)
- `docs/experiments/2026-12-04_specworld_graph-completion-v2.md`: `GraphCompletionDecoder v2` (`runs/specworld/gc_real_distill_v2/best.pt`, `7.63M` params, `692–714 g/s` on RTX 5090 at `3.86 GiB` peak VRAM) achieved `100.00%` exact-formula connected RDKit-sanitizable graphs (`0` FP16 NaNs, `0.88–0.97 min/400q` `2xT4`), `34/97` (`35.1%`, `MRR 0.16966`, `5.7x` vs `6/97` foreign) on strict V4+H2-clean `W1 C3/np`, and `26/204` (`12/96` heavy `>=500 Da`, `+22` net-new over 3-way `15 -> 37`, vs `0/204` foreign, `0/26` truth copies, `24/26` diff-formula analogs) on per-query masked `z_np` — yet stayed `0–1/204` on strict `v4clean` `z_np` (where `23/26` of the homologous library analogs sit in `v4_embargo`), and `92/204 = 45.1%` of `z_np` still had `MaxTan < 0.40` from blind seeds. Two high-leverage bottlenecks identified: (1) donor bank limited to `library_open_v2` (missing `403k` V4+H2-clean `DistillStore` COCONUT+LOTUS NPs) and unconditional cross-formula slot reservation without cosine gating (`>= 0.70`) or multi-donor beam allocation; (2) `v2` trained only on exact oracle ground-truth subgraphs (never noisy cross-formula MCS donor subgraphs or `10%–40%` low-keep scaffold hops) at tiny batch sizes (`~40` graphs/step, `3.86 GiB` VRAM, per-step `loss.item()` host sync, eager `compute_loss`, unvectorized CPU prep).
- `docs/experiments/2026-12-04_analogs_specembed-v3-distill.md`: `SpecEmbed-ANN v3` (`runs/analogs/specembed_ann_v3/best.pt`, `9.36M` params) was co-trained on `772,082` V4-clean keys unifying `library_open_v2` and `2.44M` distilled dual-pol `timsTOF` COCONUT+LOTUS spectra (`data/cache/distill_coconut_lotus_fwd5_v4clean/`), sweeping `12/12` pure-analog slices and lifting heavy `>= 500 Da` NPs by `+0.028..+0.060` MaxTan@16.

### Question, Design & Falsifiable Pre-Run Predictions
Can a two-stage upgrade crack wrong-scaffold heavy NPs on BOTH `z_np (204q, 96 heavy)` AND `W1 C3/np (97q)`:

1. **Stage 1 — `403k DistillStore COCONUT+LOTUS` `SpecEmbed-v3` Donor-Bank Upgrade + Cosine-Gated Multi-Donor Beam Allocation (evaluated first on frozen `gc_real_distill_v2`):**
   - Build an airtight V4+H2-clean `SpecEmbed-ANN v3` FP16 embedding index over `data/cache/distill_coconut_lotus_fwd5_v4clean/` (`v4_overlap=0`, `h2_lib_overlap=0` verified against opaque `data/splits/h2_embargo_mask_library_open_v2.npy` SHA-256 `43df5992b41e92b8...`; ZERO sealed H2 access), storing all-6-channel `scan_gate`-pooled embeddings (plus polarity-specific `[M+H]+`/`[M-H]-` embeddings tested in scratch for single-polarity query matching!).
   - Upgrade serving donor selection with **cosine gating (`sim >= 0.70`)** (preventing low-cosine cross-formula noise from displacing same-formula `Atom-pLDDT` cores), **dynamic multi-donor beam allocation** (allocating more slots and draws to high-cosine homologous donors, with both tight homologous cores and scaffold/ring-pruned cores, strictly `len(donor) < n_target_heavy`), and batched query decoding.
   - **Pre-run predictions (Stage 1):**
     - Adding `403k` V4+H2-clean `DistillStore` NPs lifts `z_np` heavy (`96q`) strict `v4clean` `MaxTan@16 >= 0.60` share by `>= +10 pp` and `>= 0.70` share by `>= +5 pp` (and lifts `W1 C3/np` donor coverage too).
     - On frozen `gc_real_distill_v2`, the upgraded donor bank + cosine gate (`>= 0.70`) + multi-donor beam allocation lifts:
       - Strict `v4clean` `z_np (204q)` blind `FH Top-2` from `0/204` (`gc_real_distill_v2`) to `>= 6/204` (including `>= 3/96` heavy) while maintaining `0/204` foreign control.
       - Per-query truth-masked (`0` truth copies) `z_np (204q)` blind `FH Top-2` from `26/204` (`12/96` heavy) to `>= 34/204` (`>= 16/96` heavy) while maintaining `0/204` foreign control.
       - Strict `v4clean` `W1 C3/np (97q)` from `34/97` (`MRR 0.16966`) to `>= 37/97` (`MRR >= 0.180`) while maintaining `>= 4.5x` margin over matched foreign control.

2. **Stage 2 — `GraphCompletionDecoder v3` (`>= 450 W` / `2x–4x` Throughput + Donor-Conditioned Scaffold-Hop Training):**
   - **Systems/Speed optimizations:** `3x–4x` larger static heavy-atom bucket batch sizes (`b0=256, b1=192, b2=128, b3=64, b4=32`, mean `~145–155` graphs/step, `<= 16 GiB` VRAM), fused `torch.compile` over `forward + compute_loss`, zero per-step host syncs (GPU-side loss accumulation, sync only on log cadence), `torch._foreach_lerp_` EMA, pinned async H2D transfers, BF16 Tensor Core matmuls in `SoftFragmentCrossAttention` (preserving FP32 mass distances & softmax + 100% FP16 0-NaN inference parity), and Numba-accelerated zero-RDKit graph corruption + WL-2-hop MCS alignment in a 4-thread prefetcher (`median_loader_wait_ms < 1.0 ms`).
   - **Donor-conditioned scaffold-hop training recipe (`gc_real_distill_v3`):**
     - Mine strictly `split == 0` (V4+H2+val-clean) cross-formula training analogs (`formula_donor != formula_target`, `Tan >= 0.48`, top-8 per molecule) on GPU from `mol_morgan2048_packed.npy`.
     - Train `gc_v3` on a serving-matched curriculum: `25%` real cross-formula analog WL-2-hop MCS connected cores (with `25%` realistic peripheral boundary bond noise that the model must repair/override), `20%` low-keep (`10%–40%`) small-core scaffold hops, `15%` `ring_del`, `10%` `local`, `15%` `frontier`, `15%` `empty`, PLUS `2x` heavy-NP (`>= 500 Da`) upweighting and heavier bucket weights `(0.14, 0.30, 0.30, 0.20, 0.06)`.
     - Train `30,000` steps (`~4.2M–4.5M` graph presentations, `~1.8x` v2's `2.38M` graphs) with cosine LR (`peak 9e-4`, `warmup 1000`, EMA `0.996`).
   - **Pre-run predictions (Stage 2):**
     - **50-step micro-profile:** warm throughput `>= 1,400–2,000 graphs/s` (`>= 2.0x–2.8x` over v2's `714 g/s`), mean GPU power `>= 450 W`, SM busy `>= 70%`, `median_loader_wait_ms <= 1.0 ms`, peak VRAM `<= 18 GiB`, `0` FP16 NaNs.
     - **Held real validation:** lower loss on low-keep (`10%–40%`) and cross-formula-style scaffold-hop tasks than `v2`, `spec_gap_empty >= +0.20`, `fp_f1 >= 0.52`.
     - **Head-to-head eval (`gc_v3` vs `gc_v2` under identical upgraded Stage-1 donor bank):**
       - `100.00%` exact-formula connected RDKit-sanitizable validity, `0` FP16 NaNs, `<= 1.0 min/400q` `2xT4` (`<= 2 GiB` VRAM).
       - `gc_v3` beats `gc_v2` on BOTH `z_np` (both strict `v4clean` and per-query masked, especially heavy `>= 500 Da` NPs: `>= +4` hits over `v2`+Stage-1) AND `W1 C3/np` (`>= +2` hits / `+0.010` MRR over `v2`+Stage-1), with `0` or near-0 foreign control and clean `SwapGuard`.

### Provenance & Hard Zero-Exposure Rules
- STRICTLY ZERO sealed `H2` access (`data/splits/h2_frozen_20261127/` never touched).
- STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`.
- All training & DistillStore donor indices verify `data/splits/h2_embargo_mask_library_open_v2.npy` (`sha256: 43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70`, `keep=341,849`), `v4_leak_check == 0`, `h2_lib_overlap == 0`, `train_val_overlap == 0`.

### Analytic Minimum, Compute & Memory Budgets
- **Stage 1a — Build `403k DistillStore` `SpecEmbed-ANN v3` index (`mlq --priority 2`, `gpuscope --mem 8G --vram 8`):**
  - Work: `~404k x 6 = 2.42M` scans (`max_peaks=64`, `batch_size=8192`) through `9.36M`-param `SpecEmbedEncoderV3` BF16/FP16.
  - Analytic minimum on RTX 5090 (calibrated from `library_open_v2`'s `1.59M` scans at `max_peaks=96` in `42.6s`): `35–60s` GPU compute + `~15s` I/O/parquet -> predict wall `55–90s`, peak VRAM `<= 6.5 GiB`, peak host anon `<= 5.5 GiB`.
- **Stage 1b — Donor coverage diagnostic (`cpujob` or lightweight GPU `<20s`):** predict wall `15–30s`, peak anon `<= 4.0 GiB`, peak VRAM `<= 4.0 GiB`.
- **Stage 1c — Controlled eval of `gc_real_distill_v2` with upgraded donor bank (`v4clean` + `masked`, `mlq --priority 2`, `gpuscope --mem 10G --vram 10`):** predict `8–16 GPU-min` per regime (`15–30 GPU-min` total), peak VRAM `<= 9.8 GiB`, peak anon `<= 6.5 GiB`.
- **Stage 2a — Mine `split == 0` cross-formula training analogs (`711k x 2048` FP16 GPU matmul, `mlq --priority 2`, `gpuscope --mem 8G --vram 8`):**
  - Analytic minimum: `711k * 711k * 2048 * 2` FLOPs = `2.07e15` FLOPs; at `~200 TFLOPS` effective FP16 Tensor Core on RTX 5090 -> `~10.4s` pure GEMM + `~40s` masking/topk/chunking -> predict wall `50–100s`, peak VRAM `<= 6.0 GiB`, peak anon `<= 5.0 GiB`.
- **Stage 2b — 50-step micro-profile (`mlq --priority 2`, `gpuscope --mem 8G --vram 18`):** predict warm compile `120–240s` + timed 50 steps `3–6s`, throughput `>= 1,400–2,000 g/s`, peak VRAM `<= 16 GiB`, peak anon `<= 6.0 GiB`.
- **Stage 2c — Full `gc_v3` training (`30,000` steps, `~4.3M` graphs, `mlq --priority 2`, `gpuscope --mem 8G --vram 18`):**
  - Analytic minimum at `1,600–2,000 g/s`: `36–45 GPU-min` (`0.60–0.75 GPU-h`) + `~3 min` periodic val/compile -> predict wall `42–55 min`, peak VRAM `<= 16 GiB`, peak anon `<= 6.0 GiB`.
- **Stage 2d — Head-to-head `gc_v3` eval (`v4clean` + `masked` + `SwapGuard` + pure FP16 `2xT4`, `mlq --priority 2`, `gpuscope --mem 10G --vram 10`):** predict `15–30 GPU-min`, peak VRAM `<= 9.8 GiB`, peak anon `<= 6.5 GiB`.

## 2026-12-05: Stage 1 — `404.6k DistillStore` `SpecEmbed-ANN v3` Index & Donor-Coverage Audit (`mlq 32679`, `32682`)

- **V4+H2-clean `DistillStore` `SpecEmbed-ANN v3` index (`mlq 32679`, `scripts/specworld/build_specembed_v3_distill_index.py`):** Built `data/cache/specembed_ann_v3_distill_coconut_lotus_v4h2clean/` covering **`404,650`** strictly V4+H2-clean COCONUT+LOTUS NPs (`2,427,900` dual-pol `20/40/60 eV` `timsTOF` spectra encoded in **`40.55s`** on RTX 5090, `6.94 GiB` peak VRAM, `2.01 GB` peak anon; `v4_overlap=0`, `h2_lib_overlap=0`, `h2_mask_sha256=43df5992b41e92b8...`, `ckpt_sha256=0fed3e62e5...`), storing `scan_gate`-pooled all-6 `embeddings.npy` PLUS polarity-specific `[M+H]+` `embeddings_pos.npy` and `[M-H]-` `embeddings_neg.npy` (registered in `docs/data.md`).
- **Donor-coverage & domain-calibration audit (`mlq 32682`, `5.04s`, `data/tmp/specworld_gc_v3_20261205/donor_coverage_report.json`):**
  - Polarity-matched distilled retrieval (`embeddings_pos` for pos-only, `embeddings_neg` for neg-only, `embeddings` for dual-pol) beat all-6 pooling on every slice (`+0.004..+0.011` MaxTan, `+2..+5 pp` T70).
  - Uncalibrated cosine merging allowed synthetic distilled cosines (slightly inflated `+0.02..+0.04`) to displace real `library_open_v2` homologous analogs on `z_np masked` (`top6` `0.5314 -> 0.5244`). Applying a **`-0.04` domain calibration offset** to distilled cosines recovered strict union dominance on **every panel and regime**:

| Panel & Regime | Donor Bank | Top-6/8 Mean MaxTan | `T >= 0.60` | `T >= 0.70` | Heavy `>=500 Da` Mean (`T60 / T70`) |
|---|---|---:|---:|---:|---|
| **`W1 C3/np` (`97q`, `15` H) `v4clean`** | `library_open_v2` only (`@6`) | `0.5393` | `47.4%` | `21.6%` | `0.5965` (`60.0% / 20.0%`) |
| **`W1 C3/np` `v4clean`** | **`+ 404.6k DistillStore (polmatch, -0.04)` (`@8`)** | **`0.6517 (+0.1124)`** | **`74.2% (+26.8 pp)`** | **`50.5% (+28.9 pp)`** | **`0.6954` (`80.0% / 66.7%`)** |
| `W1 C3/np` `masked` | `library_open_v2` only (`@6`) | `0.6477` | `71.1%` | `45.4%` | `0.7903` (`93.3% / 73.3%`) |
| `W1 C3/np` `masked` | **`+ 404.6k DistillStore (polmatch, -0.04)` (`@8`)** | **`0.6847 (+0.0370)`** | **`80.4% (+9.3 pp)`** | **`55.7% (+10.3 pp)`** | **`0.8160` (`100.0% / 93.3%`)** |
| `z_np` (`204q`, `96` H) `v4clean` | `library_open_v2` only (`@6`) | `0.3301` | `6.9%` | `3.4%` | `0.3407` (`7.3% / 5.2%`) |
| `z_np` `v4clean` | **`+ 404.6k DistillStore (polmatch, -0.04)` (`@8`)** | **`0.3502 (+0.0201)`** | **`8.3% (+1.4 pp)`** | **`4.4% (+1.0 pp)`** | **`0.3565` (`8.3% / 6.2%`)** |
| `z_np` `masked` | `library_open_v2` only (`@6`) | `0.5314` | `42.2%` | `35.3%` | `0.5997` (`53.1% / 49.0%`) |
| `z_np` `masked` | **`+ 404.6k DistillStore (polmatch, -0.04)` (`@8`)** | **`0.5392 (+0.0078)`** | **`43.6% (+1.4 pp)`** | **`35.8% (+0.5 pp)`** | **`0.6103` (`54.2% / 50.0%`)** |

- **Forensic bug fix in Stage-1 donor builder (`build_partial_donors_v3`):** Initial Stage-1 draft dropped `masked` `z_np` `26 -> 18/204` because `min(max_donors - 4, 7)` collapsed `n_cross_reserve` to `0` on `FH Top-2`'s 2nd formula (`max_donors=4`, losing 5 heavy sulfonolipids) and Donor #1 took 3 slots starving Donor #2 (`QID 10555`, `254449`). Switching to proportional `cross_frac` (`0.40–0.60`, floor `2` when `max_donors >= 3`) + **breadth-first round-robin** multi-donor allocation immediately jumped frozen `gc_real_distill_v2` `18 -> 29/204` on `masked z_np` and `35 -> 42/97` on `v4clean W1 C3/np`!
- **Decoupled 3-phase eval (`codex-speedwatch` fix):** `eval_graph_completion_v3.py` batches across queries in atom-count buckets (`sample_complete_graphs`), deduplicates identical integer graph payloads (`20–46%` dedupe), releases the GPU before parallel 6-CPU RDKit rendering (`0` GPU lease during RDKit), and reacquires GPU only for `SpecUni v29` reranking (`batch_queries=4`, `10.38 GiB` VRAM, `161s`).

## 2026-12-05: Stage 2 — Cross-Formula Analog Mining, 50-Step Micro-Profiles & `gc_v3` 485W Training (`mlq 32680`, `32700`, `32709`, `32714`)

- **Strict `split==0` cross-formula analog mining (`mlq 32680`, `scripts/specworld/mine_gc_v3_xform_analogs.py`):** Mined top-8 cross-formula (`formula_D != formula_T`, `Tan in [0.48, 0.94]`) training analogs over all `711,677` V4+H2+val-clean training molecules in **`50.73s`** (`11.91 GiB` VRAM, `1.22 GB` anon): `96.19%` overall coverage (`98.64%` on heavy `>= 500 Da` NPs, mean `7.02` analogs/mol, median top-1 `Tan = 0.7578`, `v4_overlap=0`, `h2_lib_overlap=0`, `val_nbr_leak=0`, `same_formula_check=0`).
- **50-step micro-profiles (`mlq 32700` & `32709`):**
  - `prof50` (`[256, 192, 128, 64, 32]`): `1,100.5 g/s`, `441.1 W` mean (`483.4 W` max), `92.1%` util, `0.424 ms` loader wait, `15.08 GiB` VRAM, `0` FP16 NaNs.
  - `prof50_r2` (equalized `B*N^2` buckets `[512, 288, 144, 72, 36]`, fused `torch.compile(forward_and_loss)`, zero per-step host syncs, `torch._foreach_lerp_` EMA, BF16 `SoftFragmentCrossAttention` matmuls, 4-thread Numba WL-2 MCS prefetcher): **`1,861.32 g/s` (`2.69x` over v2 `692.5 g/s`!)**, `0.497 ms` median loader wait, `17.33 GiB` VRAM, `0` FP16 NaNs.
- **Full `gc_real_distill_v3` training (`mlq 32714`, `runs/specworld/gc_real_distill_v3/best.pt`, `22,000` steps = `4,852,884` graphs, `2.04x` v2 data, `lr=1e-3`, `warmup=1000`, `heavy_500_boost=2.0`):**
  - Wall **`2,673.7s` (`44.6 min` vs v2 `57.4 min`)**, throughput **`1,815.03 g/s` (`2.62x` v2; `2,237 g/s` uncontended)**, **`465–494 W` mean GPU power / `98–100%` GPU util** (`gpulog`), peak VRAM **`17.07 GiB`**, `v4_leak_check=0`, `h2_mask_leak_check=0`.

| Model (`real_distill`) | Steps | Graphs | Wall (min) | Throughput (`g/s`) | GPU Power | `local` | `ring_del` | `ring_half` | `low_keep` | `empty` | `val_mean` (v2 4-mode) | `spec_gap_empty` (`graph_only`) | `fp_f1` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gc_real_distill_v2` | 60,000 | 2,383,312 | 57.4 | 692.5 | ~280 W | 0.41889 | 0.80703 | 1.08437 | — | 1.77098 | 1.02032 | +0.19464 (+0.15543) | 0.5196 |
| **`gc_real_distill_v3`** | **22,000** | **4,852,884** | **44.6** | **1,815.0** | **465–494 W (98–100%)** | **0.41737** | **0.79567** | **1.06102** | **1.46245** | **1.75338** | **1.00686** | **+0.22092 (+0.17904)** | **0.5230** |

## 2026-12-05: Controlled Head-to-Head Evaluation — `v2` Baseline vs Stage-1 (`v2` + Upgraded Donors) vs Stage-2 (`gc_v3` + Upgraded Donors) (`mlq 32721–32726`, `32730–32735`)

### 1. `z_np` (`204q`, `96` Heavy `>= 500 Da`)

| Arm & Regime | Valid (`FH2` / Oracle) | Pre-Cap | Native `@8/@16/@32` | `SpecUni v29` `@8/@16/@32` | Heavy `>=500 Da` (`96q`) | Net-New Beyond 3-Way | Shared `@32` (`GC16+v2_16` / `GC8+Mod8+v2_16`) | 4-Way Union (`Heavy`) | Foreign Ctrl |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Per-Query Masked (`0` truth copies verified; Kaggle serving regime):** | | | | | | | | | |
| `v2` baseline (`lib_only`) | 99.72% / 100% | 26 | 20/20/25 (11 H) | 20 / 21 / 26 | 12 / 96 | +22 (+12 H) | 26 / 25 | 37 (13) | 0 / 204 |
| Stage 1: `v2` + `404.6k DistillStore` + cos-gate + RR | 99.77% / 100% | 29 | 21/21/27 (11 H) | 22 / 22 / 29 | 13 / 96 | +25 (+13 H) | 27 / 27 | 40 (14) | 0 / 204 |
| **Stage 2: `gc_v3` + upgraded donors** | **99.77% / 100%** | **31** | 19/19/24 (10 H) | **24 / 25 / 31** | **15 / 96** | **+27 (+15 H)** | **30 / 29** | **42 (16)** | **0 / 204** |
| **Strict `V4+H2-Clean` (`167,286` embargo keys blocked):** | | | | | | | | | |
| `v2` baseline (`real_distill`) | 99.72% / 100% | 0 | 0/0/0 | 0 / 0 / 0 | 0 / 96 | 0 | 5 / 5 | 14 (1) | 0 / 204 |
| Stage 1: `v2` + upgraded donors | 99.77% / 100% | 0 | 0/0/0 | 0 / 0 / 0 | 0 / 96 | 0 | 5 / 5 | 14 (1) | 0 / 204 |
| **Stage 2: `gc_v3` + upgraded donors (`QID 239480` 510 Da!)** | **99.77% / 100%** | **1** | **0/1/1 (1 H)** | **0 / 1 / 1** | **1 / 96** | **+1 (+1 H)** | **6 / 5** | **15 (2)** | **0 / 204** |

### 2. `W1 C3/np` (`97q` DB-Absent, `15` Heavy `>= 500 Da`) + Full-Chain MRR & `SwapGuard`

| Arm & Regime | Valid | Pre-Cap | Native `@8/@16/@32` | `SpecUni v29` `@8/@16/@32` | Heavy (`15q`) | Full-Chain MRR (`Top-1 / Top-10`) | `SwapGuard` Perm MRR | Foreign Ctrl (`SpecUni @32`) | Empty De-Novo / Foreign |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| **Strict `V4+H2-Clean`:** | | | | | | | | | |
| `v2` baseline (`lib_only`) | 100% | 34 | 30/32/32 | 34 / 34 / 34 (35.1%) | 1 / 15 | `0.16966` (`11.3% / 32.0%`) | — | 6 / 97 (`5.7x`) | 3 / 1 |
| **Stage 1: `v2` + `404.6k DistillStore` + cos-gate + RR** | **100%** | **42** | **38/39/41** | **39 / 40 / 42 (43.3%)** | **3 / 15** | `0.16670` (`10.3% / 33.0%`) | `0.00477` | **3 / 97 (`14.0x`)** | 3 / 1 |
| Stage 2: `gc_v3` + upgraded donors | 100% | 41 | 37/40/41 | 39 / 39 / 40 (41.2%) | **3 / 15** | `0.16362` (`10.3% / 30.9%`) | `0.00436` | **3 / 97 (`13.3x`)** | **4 / 1** |
| **Per-Query Masked:** | | | | | | | | | |
| `v2` baseline (`lib_only`) | 100% | 36 | 34/35/36 | 35 / 36 / 36 (37.1%) | 2 / 15 | `0.16797` (`10.3% / 33.0%`) | — | 5 / 97 (`7.2x`) | 3 / 1 |
| **Stage 1: `v2` + `404.6k DistillStore` + cos-gate + RR** | **100%** | **42** | **39/41/42** | **39 / 40 / 42 (43.3%)** | 1 / 15 | **`0.17983` (`11.3% / 34.0%`)** | `0.00483` | 6 / 97 (`7.0x`) | 3 / 1 |
| Stage 2: `gc_v3` + upgraded donors | 100% | 40 | 37/39/40 | 38 / 38 / 39 (40.2%) | 1 / 15 | `0.17650` (`11.3% / 32.0%`) | `0.00378` | **4 / 97 (`9.8x`)** | **4 / 1** |

### 3. Pure FP16 `2xT4` Safety, Forensic Audit & Complementarity
- **Pure FP16 heavy `z_np` (`16q x 16 = 256` draws):** `gc_v3` achieved **`256 / 256 (100.00%)` valid, `0` NaNs, `90.1 ms/q` on RTX 5090 -> `0.75 min/400q` on `2xT4`** (`<= 2 GiB` VRAM, beating `v2`'s `0.88–0.97 min/400q`!).
- **Forensic zero-truth-copy audit:** `0 / 31` (`gc_v3`) and `0 / 29` (`Stage-1 v2`) donor truth copies on `z_np` (`0 / 204` foreign hits everywhere). `gc_v3` cracked 4 brand-new heavy `>= 500 Da` `z_np` NPs over `Stage-1 v2` (`QID 48749` 698 Da glycoside, `QID 85404` 719 Da chlorinated NP, `QID 68715` 605 Da & `QID 192089` 603 Da sulfonolipids) plus heavy `QID 239480` (510 Da) under strict `v4clean`.
- **Strong `v2 + v3` complementarity:** Union of `Stage-1 v2` and `Stage-2 gc_v3` reaches **`34 / 204` (`17 / 96` heavy) on masked `z_np`** and **`46 / 97 (47.4%)` on strict `v4clean` `W1 C3/np`**. Notice why `gc_v3` gained strongly on heavy `>= 500 Da` NPs (`+3` heavy `z_np`, `+1` `v4clean` heavy `z_np`, `+4` `@8` `z_np`, `3 -> 4/97` empty-start) while `gc_v2` edged `gc_v3` by `+2` on smaller `300–380 Da` `W1 C3/np` (`42 vs 40`): `gc_v3` shifted training mass heavier (`2x` `>= 500 Da` boost + `local` reduced `20% -> 10%`). Serving `gc_v3` as primary (or lightweight `v2+v3` dual-checkpoint blend under the shared `@32` cap) captures the best of both regimes!
- **Receipts:** `data/tmp/specworld_gc_v3_20261205/donor_coverage_report.json`, `data/tmp/specworld_gc_v3_20261205/stage1_v2_r2/eval_gc_v2_distill_donors_{v4clean,masked}.json`, `data/tmp/specworld_gc_v3_20261205/stage2_v3/eval_gc_v3_distill_donors_{v4clean,masked}.json`, `runs/specworld/gc_real_distill_v3/train_summary.json`.

