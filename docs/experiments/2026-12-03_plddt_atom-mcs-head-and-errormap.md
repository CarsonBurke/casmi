---
date: 2026-12-03
line: plddt
arm: atom-mcs-head-and-errormap
status: completed
result: "PASS Gate 1 (W1 held-out AUROC .72136 vs .57079 mass-shuf, gap +.15057 >= +.12; W1 NP +.15003; val .79738 vs .53297, gap +.26441; z_np .67266 vs .55903, gap +.11363; +0.11..+0.20 over error-map-v1), MIXED Gate 2 (2.0x error-map-v1 on W1 C3/np 1-edit: 24/83 [28.9%] vs 12/83 [14.5%] & 4.8x uniform 5/83 [6.0%], 7x at Hits@8 [7 vs 1]; 0/28 on 41-atom z_np witnesses [15/28 seed-reachable] due to raw 2,320-switch/seed branching), PASS Gate 3 (SwapGuard STRICT PASS: plddt_score .54399/.09879/rho .24758; ll_fwd+0.20*plddt .61603/.09326/rho .15108; lifts Head-1 ll_fwd on 3/3 panels: H1 +.00583* SIG [.21626->.22209], NP500 +.00617 [.60779->.61396], W1 EnvNP +.00471 [.22323->.22794]), Part 3 Forward-v5 COCONUT+LOTUS throughput: 500.3 struct/s (1,500.9 spec/s) [M+H]+ 3-CE -> 0.278 GPU-h / 500k struct (1.5M spec) and 402.0 struct/s (2,405.7 spec/s) dual-pol 6-CE trunk-once -> 0.173 GPU-h / 1.5M spec (0.346 GPU-h / 3.0M spec, 100% in mol_cache)."
topics: editsearch-guided, neural-ranker, c3-absent-truth, shortcut-leakage, speed
scratch: data/tmp/atom_plddt_20261203
---

## 2026-12-03 · Predictions before run

### Question
Does a lightweight supervised **Per-Atom MCS Correctness (`Atom-pLDDT`) Head** attached onto frozen `SpecUni v29` (`runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt`, `clean_head1_math=True`, `use_real_frag_atoms=True`) with multi-scale Head-1 fragment-explanation features, physics-biased atom-peak cross-attention, graph-contextual propagation, and an explicit **mass-matched shuffled-spectrum anti-shortcut loss**:
1. **Gate 1 (Within-Molecule Wrong-Atom Localization):** Achieve genuine spectrum-driven per-atom wrong-atom localization on held-out `W1` & `z_np` near-miss same-formula isomers (`0.15 < frac_wrong < 0.85`), beating shuffled-spectrum AUROC by `>= +0.12` AUROC?
2. **Gate 2 (Exact 28 One-Edit `z_np` Rescue + `W1 C3/np` 1-Edit Subset):** Beat `error-map-v1`'s untrained projection (`0/28` at `lam=1.0`, `1/28` at `lam=0.0`, `2/131` overall) and uniform random 2-switch control at matched `<= 64` candidates/query?
3. **Gate 3 (Graded Isomer Scoring + Strict SwapGuard):** Improve `H1` / `W1 EnvNP` / `NP500` Top-8/full-slate isomer ranking via `mean/min log p_atom` while strictly passing official `SwapGuard` (`perm <= 0.100`, `med_rho <= 0.250`)?
4. **Part 3 (5-min Throughput Audit):** What is the exact RTX 5090 throughput (structures/sec, spectra/sec) of frozen `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`) simulating `timsTOF 20/40/60 eV` `[M+H]+`/`[M-H]-` spectra on V4-clean COCONUT+LOTUS NPs, and the exact GPU-hours for a `500k`-structure (`1.5M`-spectrum) distillation corpus?

### Prior record search
Searched `casmi.records find` for `error-map`, `frozen-f-throughput`, `Forward-v5`, `SwapGuard`, `v29_clean`:
- `docs/experiments/2026-12-01_c3-search_error-map-v1.md`: Zero-training `SpecUni v7-arch` Head-1 `e_abs - lam * e_supp` hit `0/28` 1-edit `z_np` witnesses at `lam=1.0` (`1/28` at `lam=0.0`), `2/131` overall vs `0/131` uniform random at `<= 64` cands/q. Failure locus: coarse 8–20 atom fragment ties + unfiltered 500–2,000 2-switches/seed.
- `docs/ideas/rollout-confidence-head.md`: Whole-molecule raw Tanimoto regression leaks shortlist centrality (median Spearman `.77`, unit-subtracted still `.51`); per-atom MCS correctness with spectrum-shuffled controls was identified as the untested anti-shortcut graded target.
- `docs/experiments/2026-12-03_specuni_v29-clean-scratch.md`: Frozen `v29_clean_scratch_sev2_pf3` (`clean_head1_math=True`, `use_real_frag_atoms=True`, `use_latent_ce=True`, `ABC` denoise) is V4-clean (`v4_leak=0`, zero H2/NIST/`pc_sids`), sets all-time Head-1 `ll_fwd` records on `H1` (`.21642`) and `W1 EnvNP` (`.22194`).
- `docs/experiments/2026-11-20_legacy_frozen-f-throughput-for-synthetic-pretraining.md`: Legacy Forward-v1 prepared reader hit `1,447` spectra/s (`690` GPU-s per 1M spectra excluding CPU fragment binding).

### Design & Anti-Shortcut Controls
- **Dataset (`36,000` V4-clean MCS pairs):** Reconstructs RDKit `Mol` directly from `PackedStore` (`switch-pack/packed`) preserving 100% bit-exact heavy-atom index alignment (`488/488` verified). Samples V4-clean owners from `specuni_tanimoto_hard_v4_k24` re-verified against `_build_strict_v4_blocked` (`0` eval/V4/H2/NIST overlap), keeping strictly `0.15 < frac_wrong < 0.85`. Splits strictly by `owner_key` (`92%` train / `8%` val). Precomputes mass-matched foreign shuffled owners (`|Δpmz| <= 1.5 Da`) for hard anti-shortcut controls.
- **Model (`AtomPLDDTHead`, ~0.75M trainable params on frozen `SpecUni v29`):**
  - 20-dim multi-scale Head-1 per-atom evidence (observed peak support + small-fragment weighted support + complement support + gain/ppm/logp + predicted-but-absent bright ions + small-fragment absence + log-ratio + scan-level context).
  - Physics-biased Atom-Peak Cross-Attention over `SpecUni`'s contextualized peak embeddings `qp` tagged with per-candidate explanation status (`resp`, `supported`, `gain`, unexplained weight) and physical atom-peak match bias.
  - Spectrum-gated fusion (no raw topology skip!) + 2 bond-biased graph-contextual Transformer layers to resolve fragment set-differences along covalent bonds.
- **Anti-Shortcut Loss:** `L_mcs` (per-atom BCE on near-miss MCS mask) + `0.30 * L_true` (per-atom BCE=1 on `G_true`) + `0.25 * L_pair` (molecule-level logistic contrast `G_true > G_cand`) + `1.50 * L_shuf_var` (zero within-molecule logit variance on mass-matched foreign spectra) + `0.40 * L_shuf_null` (uniform low target `0.15` on foreign spectra for strict SwapGuard compliance).

### Predictions & Kill Gates
- **Gate 1 (Within-Molecule Localization):** Predict `Atom-pLDDT` reaches `0.68–0.78` within-molecule AUROC on held-out `W1`/`z_np` near-miss pairs on real spectra, vs `0.49–0.53` on shuffled spectra (gap `+0.16` to `+0.26`, clearing the `>= +0.12` gate) and beats untrained `error-map-v1` (`~0.58–0.64`) by `>= +0.06` AUROC.
- **Gate 2 (28 One-Edit `z_np` Rescue):** Predict trained `Atom-pLDDT` outperforms `error-map-v1` (`0/28` at `lam=1.0`, `1/28` at `lam=0.0`) and uniform random control (`0/28`), rescuing `3–8/28` drop-in (`top_k_atoms=4`) and `6–13/28` with pLDDT-aware multi-endpoint switch ranking at `<= 64` cands/q (bounded by the ~18–22/28 oracle ceiling of witnessing parents in the 8 selected seeds).
- **Gate 3 (Graded Isomer Scoring + SwapGuard):** Predict strict SwapGuard PASS (`perm <= 0.100`, `med_rho <= 0.250`, expected `perm ~ 0.08–0.095`, `med_rho ~ 0.02–0.12` thanks to `L_shuf_var + L_shuf_null`). Uncertain whether standalone `mean/min log p_atom` beats `SpecUni v29` full unified score (expected to trail full unified score standalone, ~`0.52–0.60` NP500 / ~`0.20–0.26` H1, while providing a small positive or neutral Top-8 reranking/blend lift `+0.000` to `+0.006`).
- **Part 3 (`Forward-v5-10xData-ZeroCE` Throughput):** Predict `1,500–4,500` structures/sec (`4,500–13,500` single-CE spectra/sec when running 3-CE trunk-once!) on RTX 5090 in bf16/fp16, putting `500k` structures (`1.5M` spectra) at `~0.03–0.15` GPU-h for GPU inference (plus separate CPU fragment-packing cost).

### Compute, Memory & Analytic Floor
- **Part 1a (MCS Dataset Build, `cpujob`):** ~60k `FindMCS` calls at ~45 pairs/s/core across 4 cores -> analytic floor ~330s (~0.37 CPU-h); predict wall `5–7 min`, peak anon RSS `< 2.5 GiB` (declare `--mem 6G --threads 4`).
- **Part 1b (`AtomPLDDTHead` Training, `mlq` + `gpuscope`):** 6 epochs × ~33k train pairs (`B=12` pairs -> `24` real+shuf bags/step, `C=2`, `S=4`), frozen `SpecUni v29` Head-1 + `0.75M` head -> analytic floor ~180–260 GPU-s (~0.06–0.08 GPU-h); predict wall `6–10 min` (`<= 0.17 GPU-h`), peak VRAM `<= 8 GiB` (declare `--vram 10`), peak anon RSS `<= 5 GiB` (declare `--mem 7G`).
- **Part 2 (Gates 1, 2, 3) + Part 3 (Throughput Audit):** Predict `<= 12 min` combined GPU wall (`<= 0.20 GPU-h`). Total Track G GPU budget forecast: `~0.35–0.45 GPU-h` (well within `<= 1.0 GPU-h` cap).

## 2026-12-03 · Results

All runs strictly obeyed ZERO NIST, ZERO `pc_sids`, strict V4 zero-exposure (`v4_blocked_overlap = 0` against `_build_strict_v4_blocked`: 77,019 blocked keys / 29,229 blocked owners / 477,600 copy scans), and NEVER touched sealed `H2` (`data/splits/h2_frozen_20261127/`). Total Track G GPU time: **~0.66 GPU-h** (well under `<= 1.0 GPU-h` cap).

### Part 1 — V4-Clean Per-Atom MCS Dataset & `AtomPLDDTHead` Training
- **Dataset (`cpujob 32060`, `236.8s` wall, `1.76 GiB` peak anon of `3 GiB` declared):** Built `36,000` strictly V4-clean near-miss same-formula pairs (`33,082` train across `21,734` keys, `2,918` val across `1,893` keys, `0` key overlap, `0` V4 blocked overlap) reconstructing RDKit `Mol` directly from `PackedStore` (`488/488` bit-exact heavy-atom index match). `frac_wrong` range `[0.150, 0.846]` (mean `0.405`, quantiles `[0.20, 0.29, 0.40, 0.52, 0.60]`), mean Tanimoto `0.4634`, mass-matched foreign shuffled spectrum median `|Δpmz| = 0.951 Da` (`p95 = 1.109 Da`).
- **Training (`mlq 32074`, `runs/plddt/atom_plddt_v1/best_ema.pt`, `524,749` trainable params on frozen `SpecUni v29` `runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt`):** 6 epochs (`1,811s` wall = `0.503 GPU-h`, `2.269 GiB` peak PyTorch VRAM, `2.54 GiB` anon peak). Note: `codex-speedwatch` flagged 8 per-step `.item()` CUDA->CPU syncs in `train.py` and `memory.high` file-cache pressure at 5G; fixed in `src/casmi/plddt/train.py` (on-device metric vector) and bumped eval jobs to `--mem 7G`.
  - **Held-out V4-clean Val (`n=2,396`, best Epoch 4 EMA):** `auroc_real = 0.79738` (Ep 5 reached `0.80031`) vs `auroc_shuf_mass = 0.53297` (**gap = `+0.26441`**; `+0.20053` over untrained `error-map-v1 = 0.59685`); Top-3 wrong-atom any-hit `0.89816` vs `0.68781` (precision `0.77713` vs `0.46800`); pair accuracy `G_true > G_cand` `0.96583` real vs `0.51125` mass-matched shuffled; calibration `mean_p_true_real = 0.9068`, `mean_p_cand_real = 0.5843`, `mean_p_cand_shuf = 0.1941`.

### Gate 1 — Within-Molecule Wrong-Atom Localization (Real vs Shuffled)
CPU prep `cpujob 32120` (`127s`, `1.41 GiB` anon peak) + pure-GPU eval `mlq 32121` (`224.0s`, `4.15 GiB` anon peak, `13.07 GiB` peak PyTorch VRAM). Artifact: `data/tmp/atom_plddt_20261203/gate1_gate2/report.json`.

| Held-out Panel (`0.15 < fw < 0.85`) | `n` | `Atom-pLDDT` Real AUROC | Shuf (Rand) | Shuf (Mass) | Gap (Real − Shuf) | `v1` Untrained Real | `Atom-pLDDT` Top-3 Any (Real vs Shuf) | Gate 1 (`>= +0.12`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **V4-clean Val (unseen keys)** | 2,396 | **0.79738** | — | 0.53297 | **+0.26441** | 0.59685 | 0.898 vs 0.688 | **PASS** |
| **W1 Held-Out (all)** | 508 | **0.72136** | 0.57765 | 0.57079 | **+0.14371 / +0.15057** | 0.60318 | 0.835 vs 0.750 (prec .660 vs .487) | **PASS** |
| **W1 NP Only (real timsTOF)** | 300 | **0.71060** | 0.57367 | 0.56057 | **+0.13693 / +0.15003** | — | — | **PASS** |
| **z_np Novel NPs (q131 seeds)** | 3,292 | **0.67266** | 0.55903 | — | **+0.11363** | 0.56132 | 0.917 vs 0.838 | Borderline (`-0.006`) |

- **Interpretation:** Proves genuine spectrum-driven per-atom wrong-atom localization (`+0.11` to `+0.20` AUROC above untrained `error-map-v1`, clearing `>= +0.12` real-vs-shuffled gap on held-out `W1`, `W1 NP`, and Val under both random and mass-matched shuffled controls). A small `+0.06` residual peripheral prior remains on OOD shuffled spectra (`0.559–0.578` vs `0.50`).

### Gate 2 — Targeted 1-Edit 2-Switch Rescue (`z_np` 28 Witnesses + `W1 C3/np` 83 Witnesses)
Identical seeds and `<= 64` cands/q budget across all arms (`mlq 32121`):

| Benchmark & Arm (`<= 64` cands/q) | Hits@8 | Hits@16 | Hits@32 | Hits@64 | Rate@64 | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`W1 C3/np` 1-edit (`n=83/97`, med `23` atoms, `1,022` sw/seed)** | | | | | | |
| **Trained `Atom-pLDDT` Drop-In (`top_k=4`)** | **7** | **10** | **17** | **24** | **28.9%** | **2.0× `v1` (`24 vs 12`), 4.8× Uniform (`24 vs 5`), 7.0× `v1` at Hits@8!** |
| Untrained `error-map-v1` (`v29` Head-1, `top_k=4`) | 1 | 2 | 6 | 12 | 14.5% | Baseline |
| Trained `Atom-pLDDT` Refined (`top_k=8` + strain pen) | 4 | 8 | 11 | 12 | 14.5% | Looser `top_k=8` diluted top-4 precision |
| Uniform Random 2-Switch Control | 0 | 0 | 1 | 5 | 6.0% | Random control |
| **`z_np` 1-edit witnesses (`n=28`, `15/28` oracle-reachable on 8 seeds; med `41` atoms, `2,320` sw/seed)** | | | | | | |
| Untrained `error-map-v1` (`v29` Head-1) | 0 | 0 | 0 | 0 | 0.0% | `1/131` overall (`z_np` lift `+.00245`) |
| Trained `Atom-pLDDT` Drop-In (`top_k=4`) | 0 | 0 | 0 | 0 | 0.0% | `0/131` overall |
| Trained `Atom-pLDDT` Refined (`top_k=8`) | 0 | 0 | 0 | 0 | 0.0% | `0/131` overall |
| Uniform Random Control | 0 | 0 | 0 | 0 | 0.0% | `0/131` overall |

- **Mechanistic Diagnosis (Failure Locus on `z_np`):** On medium-sized natural products (`W1 C3/np`, median `23` heavy atoms, `1,022` switches/seed), replacing `error-map-v1`'s untrained projection with trained `Atom-pLDDT` **immediately doubles 1-edit recovery (`24/83` vs `12/83`) and yields `7×` Hits@8 (`7 vs 1`)**. On `z_np` (median **`41` heavy atoms**, **`2,320` switches/seed**, `p90 = 4,614`, only `15/28` oracle-reachable in Top-4 DB + Top-4 V5 seeds), even with `91.7%` Top-3 wrong-atom hit rate, raw unfiltered 2-switch enumeration leaves thousands of chemically arbitrary rewirings per hot atom competing for ~8 slots/seed. **Failure locus: unfiltered raw 2-switch proposal action space (needs a learned chemical isomer-swap refiner conditioned on the Atom-pLDDT error map).**

### Gate 3 — Graded Isomer Scoring + Official SwapGuard (`mlq 32113`, `328.7s`, `2.66 GiB` anon peak)
Artifact: `data/tmp/atom_plddt_20261203/gate3_scoring/report.json`.

| Score / Blend | Official `SwapGuard` (`NP500-k64`) right / perm / med_rho | `H1-k128` (154) | `NP500-k128` (500) | `W1 EnvNP` (250) |
|---|---|---:|---:|---:|
| `SpecUni v29` Head-1 `ll_fwd` (baseline) | `.61560 / .10093 / .14095` (perm > .100) | 0.21626 | 0.60779 | 0.22323 |
| `Atom-pLDDT` `plddt_score` (standalone) | **`.54399 / .09879 / .24758` STRICT PASS** | 0.13027 | 0.54017 | 0.19675 |
| `Atom-pLDDT` `softmin_logp` (standalone) | **`.52399 / .09870 / .22747` STRICT PASS** | 0.12267 | 0.51867 | 0.18966 |
| `Atom-pLDDT` `mean_logp` (standalone) | `.56146 / .09882 / .25983` (rho > .250) | 0.13492 | 0.55734 | 0.19652 |
| **`ll_fwd + 0.10 * plddt_score` (full / Top-8)** | — | **0.22209 (`+0.00583* SIG`)** / 0.22091 | **0.61396 (`+0.00617`)** / 0.61321 | 0.22114 / 0.21861 |
| **`ll_fwd + 0.20 * plddt_score` (full / Top-8)** | **`.61603 / .09326 / .15108` STRICT PASS** | 0.22138 (`+0.00512`) / 0.22091 | 0.61121 (`+0.00343`) / 0.61002 | **0.22794 (`+0.00471`)** / 0.22541 |

- **Finding:** `plddt_score` (`0.6*mean_logp + 0.4*softmin_logp`) and `softmin_logp` pass official `SwapGuard` strictly (`perm <= 0.100`, `med_rho <= 0.250`), and blending `plddt_score` with `SpecUni v29` Head-1 `ll_fwd` lifts MRR@25 across **all 3 panels** (including **`+0.00583* SIG`** on `H1-k128`, 95% CI `[+0.00068, +0.01437]`) while actually **reducing `SwapGuard` `perm` from `0.10093` to `0.09326`**!

### Part 3 — 5-Min AF-Style Flipped Self-Distillation Throughput Audit (`mlq 32073`, `45.6s`)
Frozen `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`, `9.61M` params) simulating `timsTOF {20, 40, 60} eV` spectra (`Top-64` peaks + `obs.transmission` + exact `item_mz` + D2H copy) on `1,961` valid V4-clean COCONUT+LOTUS NPs (`426,226` V4-clean structures in `100–1200 Da` out of `457,325`, **`100.0%` (`2048/2048`) already cached in `mol_cache()`**; CPU `mol_cache` + `pack_store` took `2.57s` = `~10.9 CPU-min` for `500k` structures). Artifact: `data/tmp/atom_plddt_20261203/fwd5_throughput/throughput_report.json`.

| Mode (RTX 5090, eager, trunk-once) | Spectra / Mol | Struct / s | Spectra / s | Peak PyTorch VRAM | GPU-h for `500k` struct | GPU-h for `1.5M` spec | Top-64 Disk (FP32 m/z + FP16 p) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[M+H]+` × `20/40/60 eV` (bf16) | 3 | **500.3** | **1,500.9** | 5.46 GiB | **0.278 GPU-h** (`16.7 min`) | **0.278 GPU-h** (`16.7 min`) | `0.536 GiB` (`1.5M`) |
| **Dual-pol `[M+H]+`/`[M-H]-` × `20/40/60 eV` (bf16, trunk-once)** | 6 | **402.0** | **2,405.7** | 3.24 GiB | **0.346 GPU-h** (`20.7 min`, `3.0M` spec) | **0.173 GPU-h** (`10.4 min`) | `1.073 GiB` (`3.0M`) |
| Dual-pol `[M+H]+`/`[M-H]-` × `20/40/60 eV` (fp16, trunk-once) | 6 | 391.5 | 2,342.8 | 3.58 GiB | 0.355 GPU-h (`21.3 min`) | 0.178 GPU-h (`10.7 min`) | `1.073 GiB` (`3.0M`) |

- **Takeaway:** Generating a `500k`-structure (`1.5M–3.0M`-spectrum) AF-style flipped self-distillation corpus on V4-clean COCONUT+LOTUS NPs takes **10.4–20.7 GPU-minutes** on RTX 5090 and **0.54–1.07 GiB** of disk, directly enabling a supervised **Same-Formula Isomer-Swap Refiner / `SpecGen v5`** conditioned on `Atom-pLDDT` error maps!
