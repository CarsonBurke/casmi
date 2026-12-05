---
date: 2026-12-04
line: specworld
arm: graph-completion-v2
status: completed
result: "v2 breakthrough on W1 C3/np & masked cross-formula z_np (0/26 copies, 100% valid, 0 FP16 NaNs, 0.88-0.97 min/400q 2xT4): spec_gap_empty jumped 2.8-3.3x (+0.1946/+0.2200 vs v1 +0.0698, Morgan2 F1 0.520-0.524); strict V4+H2-clean W1 C3/np jumped 13->34/97 (35.1%, vs 6/97 foreign = 5.7x!) and SpecUni v29 MRR 3.0x (0.0568->0.1697, +0.0247 over Real-Only); on z_np (204q, 96 heavy), per-query masked library_open_v2 (0/26 copies, 24/26 diff-formula analogs) jumped 0->26/204 (12/96 heavy, 8 sulfonolipids via dynamic S:2->4->6, +22 net-new -> 37/204 4-way union, 26/204 shared @32, vs 0/204 foreign), while strict V4+H2-clean (167k embargo keys blocked) stayed 0-1/204 (1/96 heavy non-1-edit QID 226191 @8 on Real-Only; empty-start 3/97 W1 vs 0-1/97 foreign)."
topics:
  - generation
  - architecture
  - c3-absent-truth
  - np-chemistry
  - training-recipe
  - metric-key
  - speed
scratch: data/tmp/specworld_graph_completion_v2_20261205
---

## 2026-12-04: graph-completion-v2 (specworld)

### Prior Evidence Checked (`casmi.records find`)
- `docs/experiments/2026-12-04_specworld_graph-completion-decoder.md`: v1 proved `99.1-100.0%` exact-formula connected RDKit validity across `39,000+` eval draws and pure FP16 heavy NPs (`758 g/s` on RTX 5090), `5x` spectrum-driven empty-start de-novo lift under `DistillStore` co-training (`5/97` vs `1/97` foreign on `W1 C3/np`, `2/97` Real-Only), and exact 41-heavy-atom missing-ring reconstruction (`Tan=1.000` on `z_np QID 2973`), but scored `0/204` on `z_np` and `13/97` (= `14/97` foreign) on `W1 C3/np` hybrid due to 5 diagnosed defects: (1) target-derived valence leak in `comp_mass` & `cur_rem`, (2) proton-only (`-1.007276`) `SoftFragmentCrossAttention` without negative/carrier adducts or noise dustbin, (3) all-pairs non-bond-dominated proposal score (`final_logp`), (4) frozen Round-0 valence blocking `S(2->4->6)` / `P(3->5)` and duplicate isolated-atom flooding of Top-K, and (5) weak spectral supervision (`spec_gap_empty = +0.070`, `24k` steps still climbing) + unwired `Atom-pLDDT` / missing single-ring deletion & cross-formula `SpecEmbed-v3` donor cores.

### Question, Design & Predictions
Does fixing all 5 v1 defects in `GraphCompletionDecoder v2`:
1. **Zero target-valence leak:** compute `comp_mass`, `cur_rem`, `max_rem`, `cur_charges`, `progress` strictly from the observed partial graph (`elements_z`, `cur_bonds`, `donor_atom_mask`, `donor_charges`, `h_target`) — verified by unit test asserting bit-identical inputs across distinct target completions sharing the same partial frontier;
2. **Signed adduct-aware `SoftFragmentCrossAttention` + learned dustbins + mid-stack cross-attention + Morgan2-2048 BCE head on `ScanBagEncoder` `h_query`:** exact carrier & polarity mass offsets (`[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+K]+`, `[M+Cl]-`, `[M+HCOO]-`, `[M-H2O+H]+`), per-head learned dustbin logits in both peak->atom responsibility and atom->peak attention, second `SoftFragmentCrossAttention` after block 3, and 2048-bit Morgan2 BCE (`pos_weight=4.0`) directly on `h_query`;
3. **Dynamic hypervalent `S(2<->4<->6)` / `P(3<->5)` + symmetry-deduplicated Top-K + serving-matched corruptions + reversible non-bridge edit + taken-frontier scoring:** keep `S`/`P` hypervalent transitions live across decoding rounds, deduplicate isomorphic isolated-atom moves with exact symmetry-equivalent legal-action probability sum, train with whole-ring deletion (`ring_del`), connected BFS frontier (`frontier`), imperfect-prefix perturbations, and symmetry-marginalized frontier + global element-pair bond-count losses, and score rollouts by taken-frontier + bonded-edge log-probability + predicted Morgan2 soft-Tanimoto;
4. **Serving-time donor cores & `SpecUni v29` reranking:** supply `Atom-pLDDT`-pruned + single-ring-deleted + cross-formula `SpecEmbed-v3` formula-pruned donor cores alongside empty-start draws, with canonical `metric_key` dedupe BEFORE cap, matched-RNG foreign-spectrum controls (with shuffled spectrum for `SpecEmbed-v3` and `Atom-pLDDT` too!), and `SpecUni v29` reranking;
5. **Longer training (`60k` steps `Real+Distill` primary + `60k` steps `Real-Only` control):**

**Predictions before running:**
- **Spectral grounding (`spec_gap_empty`):** jumps from v1 `+0.070` to `>= +0.20` (`3x+`), with held real Morgan2-2048 soft-F1 `>= 0.45`.
- **Validity & FP16 safety:** `100.0%` exact-formula connected RDKit-sanitizable validity on all supported formulas including sulfonolipids/organophosphates, `0` FP16 NaNs.
- **`W1 C3/np` (`97q`):** empty-start `>= 10/97` (up from `5/97`) beating matched foreign control decisively; hybrid beats matched foreign control decisively and lifts full-chain `SpecUni v29` MRR over v1 (`0.0568`).
- **`z_np` (`204q`, `96` heavy `>=500 Da`):** break past `0/204` toward `>= +12` net-new exact keys at shared canonical `@32` (including heavy `>=500 Da` hits), decisively beating matched foreign control.

### Provenance & Hard Zero-Exposure Rules
- Reuses V4+H2-clean `713,721`-graph CSR prep (`data/tmp/specworld_graph_completion_20261204/prep/`, `h2_mask_sha256=43df5992b41e92b8...`, `v4_overlap=0`, `h2_lib_overlap=0`, `train_val_overlap=0`) + aligned Morgan2-2048 packed sidecar (`data/tmp/specworld_graph_completion_v2_20261205/mol_morgan2048_packed.npy`, 182 MB).
- STRICTLY ZERO `H2` file access (`data/splits/h2_frozen_20261127/` never touched), ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`.

### Analytic Minimum, Compute & Memory Predictions
- **Model size:** `~7.7M` parameters (`+0.86M` Morgan2-2048 head, `+0.22M` mid-stack `SoftFragmentCrossAttention`, `+0.04M` hypervalent/dustbin layers; `~31 MiB` FP32 weights).
- **Morgan2 sidecar CPU prep (`cpujob --mem 12G --threads 4`):** reads cached `FingerprintCache(morgan2-2048)` for `713,721` molecules, RDKit only for cache misses. Predict wall `20-60s`, peak anon `<= 6.5 GiB`.
- **50-step GPU profile (`mlq --priority 2`, `gpuscope --mem 6G --vram 6`):** Predict warm throughput `>= 450 graphs/s` (analytic FLOPs within 3% of v1 since Morgan head & mid-stack frag-attn add `<0.15 GFLOP/graph`), peak VRAM `<= 4.5 GiB`, peak host anon `<= 4.0 GiB`, `0` FP16 NaNs.
- **Training (`60k` steps `Real+Distill` + `60k` steps `Real-Only`, `~2.4M` graph presentations each):** Predict `50-85 GPU-min` (`0.9-1.4 GPU-h`) per arm on RTX 5090, peak VRAM `<= 4.5 GiB`, peak host anon `<= 4.5 GiB` (`gpuscope --mem 6G --vram 5`).
- **Blind & Oracle Eval (`z_np 204q` + `W1 C3/np 97q` + `SpecEmbed-v3` + `Atom-pLDDT` + `SpecUni v29` rerank & MRR + pure FP16 safety):** Predict `<= 20 GPU-min`, peak VRAM `<= 9.0 GiB` (`gpuscope --mem 10G --vram 9`), `0` FP16 NaNs.

## 2026-12-04: Morgan2-2048 Sidecar & 50-Step GPU Profile (`mlq 32625`, `mlq 32626`)

- **Morgan2-2048 sidecar (`mlq 32625`, `cpujob --mem 12G --threads 4`):** Built `data/tmp/specworld_graph_completion_v2_20261205/mol_morgan2048_packed.npy` (`182.7 MB`, `(713721, 256)` uint8 big-endian packed bits) aligned 1-to-1 with `data/tmp/specworld_graph_completion_20261204/prep/` (`0` `n_heavy` mismatches, **`713,329 / 713,329` cache hits / `0` RDKit misses** from `data/cache/rdkit-2026.03.3/morgan2-2048`, `5.98s` wall, `1.20 GB` peak anon).
- **Unit & leak tests (`tests/test_specworld_graph_completion.py`):** `13 / 13` passed (`0` ruff errors), including bit-identical zero-target-valence-leak verification across `CCCCS(=O)(=O)O` (`S(V=6)`) vs `SCC(O)C(O)CO` (`S(V=2)`), dynamic `S(2<->4<->6)` & `P(3<->5)` expansion/contraction with `100%` validity, negative-mode `[M-H]-` & `[M+Na]+` mass-match + dustbin suppression, and pure FP16/BF16 parity.
- **50-step GPU profile (`mlq 32626`, RTX 5090, `7,633,651` params, `torch.compile(..., dynamic=False)`, co-running beside 2 other GPU jobs):**
  - Warm throughput: `372.36 graphs/s` under 3-job contention (`0.320 ms` loader wait), peak VRAM `3.861 GiB` alloc / `4.025 GiB` reserved, peak anon `4.5 GiB` during cold Inductor compile (`231.7s`), **`0` FP16 NaNs**.

## 2026-12-04: 60k-Step v2 Training (`mlq 32627`, `mlq 32628`) — Real+Distill vs Real-Only

Both arms trained for `60,000` steps (`~2.38M` graph presentations each) on RTX 5090 (`gpuscope --mem 6G --vram 5`, BF16 autocast, `lr=5e-4`, AdamW + cosine, EMA `0.996`). Held validation evaluates the exact same disjoint `2,044` real `library_open_v2` molecules across `local`, `ring_del`, `ring_half`, `empty`, and `empty_shuf`.

| Arm | Job | Steps | Graphs | Wall (s) | Throughput (g/s) | Peak VRAM (GiB) | Peak Anon (GiB) | `local` | `ring_del` | `ring_half` | `empty` | `empty_shuf` | `val_mean` | `spec_gap_empty` (`graph_only`) | `fp_f1` (real / shuf) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `real_distill` (`gc_real_distill_v2`) | `32627` | 60,000 | 2,383,312 | 3,441.9 | 692.5 | 3.928 (3.861 alloc) | 3.2 / 6.0 | 0.41889 | 0.80703 | 1.08437 | 1.77098 | 1.96562 | 1.02032 | **+0.19464** (+0.15543) | **0.5196** / 0.4566 |
| `real_only` (`gc_real_only_v2`) | `32628` | 60,000 | 2,384,488 | 3,339.2 | 714.1 | 3.928 (3.861 alloc) | 3.2 / 6.0 | 0.40669 | 0.78350 | 1.07675 | 1.74540 | 1.96535 | **1.00309** | **+0.21995** (+0.17391) | **0.5242** / 0.4594 |

- **Spectral grounding jump (`2.8x–3.3x` over v1):** `spec_gap_empty` jumped from v1 `+0.0673/+0.0698` to **`+0.19464` (`real_distill`) / `+0.21995` (`real_only`)** — and even stripping out the `1.5 * loss_fp` term, the graph-head-only gap (`+0.1554 / +0.1739`) is **`2.2x–2.6x` v1**.
- **Checkpoints:** `runs/specworld/gc_real_distill_v2/best.pt`, `runs/specworld/gc_real_only_v2/best.pt`.

## 2026-12-04: Airtight Blind & Oracle Evaluation — Strict V4+H2-Clean & Per-Query Masked (`mlq 32634`, `32635`, `32644`, `32645`)

Evaluated under TWO explicitly separated `SpecEmbed-v3` donor-bank regimes (mirroring `Modular NP v2`'s exact `v4clean` vs `masked` convention), with canonical `metric_key` dedupe BEFORE `@8/@16/@32` capping, pre-cap raw hit logging, RNG-matched foreign-spectrum controls (with shuffled query spectra also used for `SpecEmbed-v3`, `Atom-pLDDT`, and `SpecUni v29` reranking!), ONE shared canonical `@32` union, `W1 C3/np` full-chain MRR (`casmi.metric.grouped_rr`, 1 rival/key), and pure CUDA FP16 heavy-NP safety (`16q x 16 = 256` draws):
- **Strict `V4+H2-clean` proper-subgraph receipts (`167,286` `v4_embargo + h2_lib_embargo + eval_truth` keys blocked from `SpecEmbed-v3`, `len(donor) < n_target_heavy` enforced):** `data/tmp/specworld_graph_completion_v2_20261205/eval_real_distill_v2_v4clean.json` (`mlq 32644`, `5.88 GB` peak anon, `9.766 GiB` reserved VRAM) and `eval_real_only_v2_v4clean.json` (`mlq 32645`, `5.89 GB` peak anon, `9.688 GiB` reserved VRAM).
- **Per-query masked `library_open_v2` receipts (`truth_key` + `truth_ik14` masked per query; forensic audit confirmed `0 / 26` truth/tautomer copies and `24 / 26` different-formula homologous analogs):** `eval_real_distill_v2.json` (`mlq 32634`, `8.906 GiB` reserved VRAM) and `eval_real_only_v2.json` (`mlq 32635`, `8.729 GiB` reserved VRAM).

### 1. Validity & Pure FP16 `2xT4` Safety

| Panel / Regime | `real_distill` v2 Valid | `real_only` v2 Valid | Notes |
|---|---:|---:|---|
| `z_np` (`204q`) Oracle Hybrid | `19,584 / 19,584 (100.00%)` | `19,584 / 19,584 (100.00%)` | 100% exact-formula connected RDKit-sanitizable |
| `z_np` (`204q`) Blind `FH Top-2` Hybrid | `20,030 / 20,086 (99.72%)` | `20,030 / 20,086 (99.72%)` | 56/20,086 drop is 1 unsupported exotic FH formula |
| `W1 C3/np` (`97q`) Blind Hybrid & Empty | `9,312 / 9,312 (100.00%)` / `3,104 / 3,104 (100.00%)` | `9,312 / 9,312 (100.00%)` / `3,104 / 3,104 (100.00%)` | 100% valid across all hybrid & empty draws |
| Pure FP16 Heavy `z_np` (`16q x 16 = 256` draws) | `256 / 256 (100.00%)`, **`0` NaNs**, `105.6 ms/q` (**`0.88 min/400q` `2xT4`**) | `256 / 256 (100.00%)`, **`0` NaNs**, `116.1 ms/q` (**`0.97 min/400q` `2xT4`**) | Faster than v1 (`1.44–1.77 min`) |

### 2. `W1 C3/np` (`97q` DB-Absent, `15` Heavy `>=500 Da`) — Strict `V4+H2-Clean` & Full-Chain MRR

| Arm & Regime | Pre-Cap | Native `@8/@16/@32` | `SpecUni v29` Rerank `@8/@16/@32` | Heavy (`15q`) | Full-Chain MRR (`ll_fwd + 0.15*pLDDT`, `Top-1 / Top-10`) |
|---|---:|---:|---:|---:|---|
| v1 `real_distill` (baseline) | 13 | 11 / 13 / 13 | — | 0 / 15 | `0.05679` (`3.09% / 11.34%`) |
| **v2 `real_distill` — Strict V4+H2-Clean Blind Hybrid** | **34** | **30 / 32 / 32** | **34 / 34 / 34 (35.1%)** | **1 / 15** | **`0.16519` nat32 / `0.16966` rr32 (`11.34% / 31.96%`)** |
| v2 `real_distill` — Strict V4+H2-Clean Foreign Ctrl | 10 | 8 / 9 / 9 | 2 / 3 / 6 (6.2%) | 0 / 15 | — |
| v2 `real_distill` — Blind Empty De-Novo / Foreign Ctrl | 3 / 1 | 3 / 3 / 3 vs 1 / 1 / 1 | 3 / 3 / 3 vs 1 / 1 / 1 | 0 / 15 | — |
| v2 `real_only` — Strict V4+H2-Clean Blind Hybrid | 31 | 26 / 29 / 30 | 30 / 30 / 31 (32.0%) | 1 / 15 | `0.13960` nat32 / `0.14493` rr32 (`9.28% / 27.84%`) |
| v2 `real_only` — Strict V4+H2-Clean Foreign Ctrl | 9 | 7 / 9 / 9 | 2 / 4 / 6 (6.2%) | 0 / 15 | — |
| v2 `real_only` — Blind Empty De-Novo / Foreign Ctrl | 3 / 0 | 3 / 3 / 3 vs 0 / 0 / 0 | 3 / 3 / 3 vs 0 / 0 / 0 | 0 / 15 | — |
| v2 `real_distill` — Per-Query Masked Hybrid / Foreign | 36 / 9 | 34 / 35 / 36 vs 8 / 9 / 9 | 35 / 36 / 36 vs 2 / 3 / 5 | 2 / 15 | `0.16642` nat32 / `0.16797` rr32 (`10.31% / 32.99%`) |
| v2 `real_only` — Per-Query Masked Hybrid (`+QID 55` net-new vs `v2+v4`!) | 34 / 8 | 30 / 32 / 32 vs 7 / 7 / 8 | 31 / 31 / 34 vs 1 / 3 / 5 | 2 / 15 | `0.14251` nat32 / `0.14732` rr32 (`9.28% / 28.87%`) |

- **`DistillStore` co-training beat `Real-Only` clearly on `W1 C3/np`:** **`34/97` & `MRR 0.16966`** vs `31/97` & `MRR 0.14493` (`+0.02473` MRR, `+3` hits under strict V4+H2-clean), and crushed its matched foreign control by **`5.7x`** (`34/97` vs `6/97` `SpecUni`-reranked; `32/97` vs `9/97` native)!

### 3. `z_np` (`204q`, `96` Heavy `>=500 Da`) — Both Strict `V4+H2-Clean` AND Per-Query Masked Regimes

| Arm & Donor-Bank Regime | Pre-Cap | Native `@8/@16/@32` | `SpecUni v29` `@8/@16/@32` | Heavy `>=500 Da` (`96q`) | Net-New Beyond 3-Way Portfolio | Shared `@32` (`GC16+v2_16` / `GC8+Mod8+v2_16`) | 4-Way Union (`Heavy`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Strict V4+H2-Clean (`167k` embargo keys blocked; 3-way baseline `14/204`, `1/96` heavy):** | | | | | | | |
| `real_distill` — Blind `FH Top-2` Hybrid / Foreign | 0 / 0 | 0/0/0 vs 0/0/0 | 0/0/0 vs 0/0/0 | 0 / 96 | 0 | 5 / 5 | 14 (1) |
| `real_distill` — Blind `FH Top-2` Same-Formula Only (`QID 228367`) | 1 | 1 / 1 / 1 | 0 / 1 / 1 | 0 / 96 | 1 | — | — |
| `real_distill` — Oracle Hybrid (`QID 228367`) | 1 | 1 / 1 / 1 | 0 / 0 / 1 | 0 / 96 | 1 | 5 / 5 | 15 (1) |
| **`real_only` — Blind `FH Top-2` Hybrid (`QID 226191` heavy 596 Da!) / Foreign** | **1 / 0** | **1 / 1 / 1** vs 0/0/0 | **1 / 1 / 1** vs 0/0/0 | **1 / 96** | **+1 (+1 heavy!)** | **6 / 6** | **15 (2)** |
| `real_only` — Blind `FH Top-2` Same-Formula Only (`QID 228367`) | 1 | 1 / 1 / 1 | 0 / 1 / 1 | 0 / 96 | +1 | — | — |
| `real_only` — Oracle Hybrid (`QID 226191`, `228367`) | 2 | 2 / 2 / 2 | 1 / 1 / 2 | 1 / 96 | +2 (+1 heavy) | 6 / 6 | 16 (2) |
| **Per-Query Masked `library_open_v2` (`truth_key+ik14` masked, `0/26` copies, `24/26` diff-formula; 3-way baseline `15/204`, `1/96` heavy):** | | | | | | | |
| **`real_distill` — Blind `FH Top-2` Hybrid** | **26** | **20 / 20 / 25** | **20 / 21 / 26 (12.8%)** | **12 / 96** | **+22 (+12 heavy!)** | **26 / 25** | **37 (13)** |
| `real_distill` — Blind `FH Top-2` Foreign Control | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 96 | — | — | — |
| `real_distill` — Oracle Hybrid | 32 | 30 / 30 / 30 | 29 / 30 / 32 (15.7%) | **17 / 96** | **+28 (+17 heavy!)** | **35 / 34** | **43 (18)** |
| `real_only` — Blind `FH Top-2` Hybrid / Foreign | 24 / 0 | 19/19/24 vs 0/0/0 | 19/19/24 vs 0/0/0 | **13 / 96** | **+22 (+13 heavy!)** | **24 / 24** | **37 (14)** |
| `real_only` — Oracle Hybrid | 29 | 29 / 29 / 29 | 26 / 28 / 29 | 17 / 96 | +27 (+17 heavy) | 33 / 31 | 42 (18) |

### 4. Forensic Autopsy & Key Lessons for Serving / v3
1. **Forensic audit of the 26 `masked` `z_np` hits (`mlq 32634`):** Zero truth/tautomer copies (`same_mk_leak = 0/26`, `keys.parquet != structures.parquet = 0/406,198`), **`24 / 26` top-1 `SpecEmbed-v3` donors had a DIFFERENT molecular formula**, and **`0 / 204`** hit on the matched foreign-spectrum control. The 12 heavy hits include **8 heavy `>=600 Da` sulfonolipids (`QID 42289, 130349, 192089, 206181, 217756, 218247, 230752, 259534`)** directly proving that dynamic `S(2->4->6)` hypervalent expansion + signed negative-mode `[M-H]-` attention solved the exact v1 sulfonolipid failure mode!
2. **Why `masked` (`26/204`) vs `v4clean` (`0–1/204`) diverged:** `23 / 26` of the top-1 `SpecEmbed-v3` homologous-series analogs live in `v4_embargo` (because `z_np` holds out clustered novel NP families together). At Kaggle test time, the open reference spectral library (`library_open_v2`, Zero-NIST) is 100% legal and available (`masked` regime for truly unknown test compounds), AND expanding the `SpecEmbed-v3` donor bank to ALSO index the **`403k` distilled `COCONUT+LOTUS` NPs (`DistillStore`)** will bring homologous NP coverage to the strictly `v4clean` regime too!
3. **Why empty-start stayed at `3/97` `W1` (`0/204` `z_np`):** v2 trained only 20% empty-start and ran only `12` decoding rounds (committing `5–10` bond units per round blindly from zero bonds) with `draws=32` and no beam search. In v3: (a) gate cross-formula `SpecEmbed-v3` donors by cosine similarity (`>= 0.70`) so weak `v4clean` cross-formula donors never displace `Atom-pLDDT` same-formula cores (recovering `QID 228367` alongside `QID 226191`), (b) index `DistillStore` COCONUT+LOTUS NPs into `SpecEmbed-v3` donor retrieval for strictly V4-clean homologous NP coverage, and (c) use step-by-step beam search / more rounds for pure empty-start de-novo.

