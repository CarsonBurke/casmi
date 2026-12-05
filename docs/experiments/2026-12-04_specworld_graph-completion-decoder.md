---
date: 2026-12-04
line: specworld
arm: graph-completion-decoder
status: completed
result: "v1 NO-GO for serving (0/204 z_np, 0/96 heavy, 0 net-new vs 3-way portfolio; W1 C3/np hybrid 12-13/97 matches foreign-spectrum control 12-14/97); architectural proof: 99.1-100.0% formula-valid connected graphs (0 FP16 NaNs, 1.4-1.8 min/400q 2xT4), 5x spectrum-driven empty-start lift under DistillStore co-training (5/97 vs 1/97 foreign on W1 C3/np, +QID 435), and exact 41-atom heavy missing-ring recovery on z_np QID 2973; 3 confirmed v1 model/data bugs + 2 autopsy bottlenecks logged for v2."
topics:
  - generation
  - architecture
  - c3-absent-truth
  - np-chemistry
  - training-recipe
  - metric-key
  - speed
scratch: data/tmp/specworld_graph_completion_20261204
---

## 2026-12-04: graph-completion-decoder (specworld)

### Prior Evidence Checked (`casmi.records find`)
- `docs/experiments/2026-11-27_specworld_gen-v1.md`: One-NFE CVAE without in-search validity constraints collapsed (`17/54,864` formula-valid draws, `0/204` `z_np`, `1,519/1,536` prior draws disconnected).
- `docs/experiments/2026-12-04_distill_isorefine-v2-cotrain.md` & `docs/experiments/2026-12-04_modular-np_v2-clean-and-donor-retriever.md`: Current 3-way Pass-2 writer portfolio (`IsoRefine v2 + Modular NP v2 + SpecGen v4`) reaches `89/97` on `W1 C3/np`, `227/250` on `envnp_250`, but only `16/204` on `z_np` (`2/96` heavy `>=500 Da`) because 1-edit SMILES refinement and monomer-coupling cannot construct novel multi-ring scaffolds or multi-edit heavy natural products.

### Question & Design
Does putting an **exact formula-conserving constrained bond frontier (`BondFrontierState`)** INSIDE a **6-block, width-192 pair-aware transformer (`GraphCompletionDecoder`)** with multi-scan MS/MS encoding, soft fragment responsibilities (`R^T diag(w) R` co-fragmentation pair potential + exact partial-component mass matching), and multi-scale corruption curriculum (local substituent deletion, missing-ring/half-core removal, intermediate frontier states, and 100% empty-start de-novo assembly):
1. Guarantee **`>= 99%` (target `100%`) RDKit-sanitizable, exact-formula-matching, connected validity** across small, medium, and heavy `>=500 Da` NPs in both partial-donor completion and empty-start modes;
2. Improve held real-spectrum completion loss when co-trained with `DistillStore` (`COCONUT+LOTUS` `Forward-v5` timsTOF NPs) vs matched Real-Only (`library_open_v2` V4+H2-clean);
3. Break the `z_np` ceiling (target **`>= +12` net-new `z_np` exact keys at matched `@32`** over the 3-way portfolio `16/204`, `2/96` heavy) and lift `W1 C3/np` (`97q`) reach and end-to-end MRR under `SpecUni v29` / `Forward-v5` reranking?

### Provenance & Hard Zero-Exposure Rules
- ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `H2` access (never touches `data/splits/h2_frozen_20261127/`).
- Real arm trains strictly on `data/library_open_v2` filtered by BOTH `data/splits/h2_embargo_mask_library_open_v2.npy` (`sha256: 43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70`, `341,849` clean molecules) AND `load_v4_embargo_keys` + blind eval truth keys (`z_np`, `W1`, `envnp_250`).
- Real+Distill arm adds `data/cache/distill_coconut_lotus_fwd5_v4clean/` filtered against `v4_embargo`, all `72,052` H2-embargoed `library_open_v2` keys, and the disjoint held real validation split (`2,048` owners).

### Analytic Minimum, Compute & Memory Predictions
- **Model size:** `~6.8M` parameters (`~27 MiB` FP32 weights, `~108 MiB` FP32 optimizer + EMA state).
- **CPU Prep (`cpujob --mem 10G --threads 6`):** Reads pre-parsed `DrawnCache` (`mol_cache().graphs`, zero SMILES parsing) and Kekulizes aromatic graphs once into compact CSR arrays (`~220 MB` on disk). Analytic floor `~60-120 CPU-s`; predict wall `30-90s`, peak anon RSS `<= 4.5 GiB`.
- **Analytic FLOPs per graph (6 pair blocks, `d=192`, `d_pair=192`, `tri_rank=32`, fwd+bwd):**
  - `b0 (N<=20, B=64)`: `~3.5 GFLOP/graph` (`~224 GFLOP/step`)
  - `b1 (N=21..35, B=48)`: `~11 GFLOP/graph` (`~528 GFLOP/step`)
  - `b2 (N=36..50, B=32)`: `~23 GFLOP/graph` (`~736 GFLOP/step`)
  - `b3 (N=51..72, B=16)`: `~44 GFLOP/graph` (`~704 GFLOP/step`)
  - `b4 (N=73..96, B=8)`: `~78 GFLOP/graph` (`~624 GFLOP/step`)
- **GPU Profile (50 real steps, `mlq --priority 2`, `gpuscope --mem 6G --vram 6`):** Predict warm throughput `>= 150 graphs/s` (well above `25-60 graphs/s` target), peak VRAM `<= 4.5 GiB`, peak host anon `<= 3.5 GiB`.
- **Training (`Real-Only` baseline & `Real+Distill` arm, `~640k+` graph presentations each):** Predict `15-35 GPU-min` per arm on RTX 5090 (`<= 0.6 GPU-h` per arm), peak VRAM `<= 5.0 GiB`, peak host anon `<= 4.0 GiB`.
- **Blind Eval (`z_np` 204q + `W1 C3/np` 97q, predicted-formula & oracle-formula, partial-donor & empty-start, `@32` + `W1` MRR + pure FP16 T4 parity):** Predict `<= 15 GPU-min`, `0` NaNs in pure FP16, `100%` exact-formula connected validity.

## 2026-12-04: CPU prep & 50-step GPU profile (`mlq 32578`, `mlq 32583`)

- **CPU prep (`mlq 32578`, 4 CPUs):** Built `data/tmp/specworld_graph_completion_20261204/prep/` (`234 MB` on disk, `94.3s` build, `5.69 GB` peak anon of `10 GB` declared) with **`713,721`** invariant-verified pre-Kekulized molecules: `307,907` real `library_open_v2` train (`1,297,684` HR scans), `2,044` disjoint held real val, `403,770` `DistillStore` COCONUT/LOTUS NPs (`h2_mask_sha256 = 43df5992b41e92b8...`, `v4_overlap = 0`, `h2_lib_overlap = 0`, `train_val_overlap = 0`).
- **50-step GPU profile (`mlq 32583`, RTX 5090, `torch.compile(..., dynamic=False)` on 5 static buckets `b0..b4`, `6,541,331` params):**
  - Warm throughput: **`507.31 graphs/s`** (`13.91 steps/s`, median `47.3 ms/step`, loader wait **`0.248 ms`**) — projecting **`0.35 GPU-h` per `640k` presentations** (exceeding `25-60 graphs/s` target by `>8x`).
  - Peak VRAM: **`3.796 GiB` allocated / `3.930 GiB` reserved**; peak host anon **`4.1 GiB`** (resized training admission to `--memory 6G --vram 5G` for clean headroom).
  - Pure CUDA FP16 check (`16` graphs across `b0..b3`): **`0` NaNs**.

## 2026-12-04: v1 Training (`mlq 32587`, `mlq 32588`) — Real-Only vs Real+Distill

Both arms trained on RTX 5090 (`6,541,331` params, `torch.compile(..., dynamic=False)`, BF16 autocast, `lr=5e-4`, AdamW + cosine schedule, `gpuscope --mem 6G --vram 5`, co-running at `414 W` mean / `99%` SM util). Held validation evaluates the exact same disjoint `2,044` real `library_open_v2` molecules (real MS/MS scans) under four fixed regimes: local edit (`local`), missing ring/half-core (`ring_half`), empty start (`empty`), and shuffled-spectrum empty start (`empty_shuf`).

| Arm | Job | Steps | Graphs | Wall (s) | Throughput (g/s) | Peak VRAM (GiB) | Peak Anon (GiB) | `local` | `ring_half` | `empty` | `empty_shuf` | `val_mean` | `spec_gap_empty` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_only` (`gc_real_only_v1`) | `32587` | 20,000 | 793,944 | 1,075.7 | 738.1 | 3.852 (3.796 alloc) | 3.1 / 6.0 | 0.19710 | 0.84589 | 1.59218 | 1.65950 | **0.87839** | +0.06732 |
| `real_distill` (`gc_real_distill_v1`) | `32588` | 24,000 | 956,960 | 1,262.1 | 758.1 | 3.852 (3.796 alloc) | 3.0 / 6.0 | 0.19797 | 0.85324 | 1.60531 | 1.67507 | 0.88551 | **+0.06976** |

- **Training trajectory note:** In both arms `spec_gap_empty = empty_shuf - empty` climbed monotonically from `+0.004/+0.005` at step 2k to `+0.0673/+0.0698` at step 20k/24k without plateauing, yet still represented only `~4.2%` of total empty-start NLL (`~1.66`), indicating under-trained spectral conditioning.
- **Checkpoint paths:** `runs/specworld/gc_real_only_v1/best.pt`, `runs/specworld/gc_real_distill_v1/best.pt`.

## 2026-12-04: Airtight v1 Blind & Oracle Benchmark (`mlq 32622`, `mlq 32623`)

Evaluated with canonical `metric_key` deduplication BEFORE `@8/@16/@32` capping, pre-cap hit logging across all attempted draws, matched-formula + shared-RNG-seed foreign-spectrum controls (`shuffle_spec=True`), ONE shared canonical `@32` union alongside separate-cap unions, `W1 C3/np` full-chain MRR (`SpecUni v29 ll_fwd` + `Atom-pLDDT`, `casmi.metric.grouped_rr`, 1 rival/key), and pure CUDA FP16 heavy-NP safety (`16` heavy `>=500 Da` `z_np` queries x 16 draws = 256 draws).
- Receipts: `data/tmp/specworld_graph_completion_20261204/eval_real_only_final.json` (`mlq 32622`: `352 W` co-running, `3.7 GiB` anon, `7.613 GiB` PyTorch reserved / `8.5 GiB` process peak VRAM during `SpecUni v29` MRR scoring) and `data/tmp/specworld_graph_completion_20261204/eval_real_distill_final.json` (`mlq 32623`: `285 W` co-running, `3.8 GiB` anon, `8.355 GiB` PyTorch reserved / `9.2 GiB` process peak VRAM — note: declare `--vram 9` for v2 eval scripts that load `SpecUni v29`).

### 1. Validity & Pure FP16 `2xT4` Safety

| Panel / Regime | Real-Only Valid | Real+Distill Valid | Notes |
|---|---:|---:|---|
| Unit tests (`tests/test_specworld_graph_completion.py`) | `55 / 55 (100.00%)` | `55 / 55 (100.00%)` | Diverse NPs up to `1024 Da / 72` heavy atoms |
| `z_np` (`204q`) Oracle Hybrid | `12,792 / 12,792 (100.00%)` | `12,792 / 12,792 (100.00%)` | 100% exact-formula connected RDKit-sanitizable |
| `z_np` (`204q`) Blind `FH Top-2` Hybrid | `11,830 / 11,886 (99.53%)` | `11,830 / 11,886 (99.53%)` | 56/11,886 drop is 1 unsupported exotic FH formula |
| `z_np` (`204q`) Blind `FH Top-2` Empty | `6,472 / 6,528 (99.14%)` | `6,472 / 6,528 (99.14%)` | Same 1 unsupported exotic FH formula |
| `W1 C3/np` (`97q`) Blind Hybrid | `6,112 / 6,112 (100.00%)` | `6,112 / 6,112 (100.00%)` | Exact formula + connected |
| `W1 C3/np` (`97q`) Blind Empty | `3,104 / 3,104 (100.00%)` | `3,104 / 3,104 (100.00%)` | Exact formula + connected |
| Pure FP16 Heavy `z_np` (`16q x 16 = 256` draws) | `256 / 256 (100.00%)`, **`0` NaNs**, `212.9 ms/q` (`1.77 min/400q` `2xT4`) | `256 / 256 (100.00%)`, **`0` NaNs**, `173.1 ms/q` (`1.44 min/400q` `2xT4`) | Pure FP16 safe on T4 |

### 2. `z_np` (`204q`, `96` Heavy `>=500 Da`) — Blind `FH Top-2` & Oracle Formula

| Arm & Regime | Pre-Cap Hits | `@8` | `@16` | `@32` | Heavy `>=500 Da` (`96q`) | Net-New vs 3-Way Portfolio (`15/204`, `1/96` heavy) | Shared `@32` (`GC16+v2_16` / `GC8+Mod8+v2_16`) |
|---|---:|---:|---:|---:|---:|---:|---|
| Real-Only — Blind `FH Top-2` Hybrid | 0 | 0 | 0 | 0 | 0 / 96 | 0 | 5 / 5 |
| Real-Only — Blind `FH Top-2` Foreign Ctrl | 0 | 0 | 0 | 0 | 0 / 96 | — | — |
| Real-Only — Blind `FH Top-2` Empty | 0 | 0 | 0 | 0 | 0 / 96 | 0 | — |
| Real-Only — Oracle Hybrid | 0 | 0 | 0 | 0 | 0 / 96 | 0 | 5 / 5 |
| Real+Distill — Blind `FH Top-2` Hybrid | 0 | 0 | 0 | 0 | 0 / 96 | 0 | 5 / 5 |
| Real+Distill — Blind `FH Top-2` Foreign Ctrl | 0 | 0 | 0 | 0 | 0 / 96 | — | — |
| Real+Distill — Blind `FH Top-2` Empty | 0 | 0 | 0 | 0 | 0 / 96 | 0 | — |
| Real+Distill — Oracle Hybrid | 0 | 0 | 0 | 0 | 0 / 96 | 0 | 5 / 5 |

*(Note: 3-way portfolio baseline inside `eval_graph_completion.py` is `15/204` (`1/96` heavy) under canonical `metric_key` dedupe on this panel; v1 adds `0` net-new keys.)*

### 3. `W1 C3/np` (`97q` DB-Absent, `15` Heavy `>=500 Da`) — Reach & Full-Chain MRR

| Arm & Regime | Pre-Cap Hits | `@8` | `@16` | `@32` | Heavy (`15q`) | Net-New vs `v2+v4` (`89/97`) | Shared `@32` (`GC16+v2_16`) | Hit QIDs (`@32`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Real-Only — Blind Hybrid | 12 | 11 | 12 | 12 (12.4%) | 0 / 15 | 0 | 87 | 259,302,405,489,749,1013,1061,1659,1709,1956,2418,2714 |
| Real-Only — Blind Foreign Ctrl (matched seed) | 12 | 12 | 12 | 12 (12.4%) | 0 / 15 | — | — | 23,259,302,405,489,749,845,1013,1061,1351,1659,2714 |
| Real-Only — Blind Empty De-Novo | 2 | 2 | 2 | 2 (2.1%) | 0 / 15 | 0 | — | 259, 489 |
| Real-Only — Blind Empty Foreign Ctrl | 1 | 1 | 1 | 1 (1.0%) | 0 / 15 | — | — | 489 |
| Real-Only — Oracle Hybrid | 12 | 11 | 12 | 12 (12.4%) | 0 / 15 | 0 | 87 | same 12 |
| **Real+Distill — Blind Hybrid** | **13** | 11 | 13 | **13 (13.4%)** | 0 / 15 | 0 | 87 | 44,259,302,405,489,749,1013,1351,1659,1709,1831,2418,2714 |
| Real+Distill — Blind Foreign Ctrl (matched seed) | 14 | 12 | 12 | 14 (14.4%) | 0 / 15 | — | — | 23,259,302,405,489,749,1013,1061,1351,1659,1709,1831,1872,2418 |
| **Real+Distill — Blind Empty De-Novo** | **5** | 2 | 3 | **5 (5.2%)** | 0 / 15 | 0 | — | **259, 435, 489, 1351, 2714** |
| Real+Distill — Blind Empty Foreign Ctrl | 1 | 1 | 1 | 1 (1.0%) | 0 / 15 | — | — | 489 |
| Real+Distill — Oracle Hybrid | 13 | 11 | 13 | 13 (13.4%) | 0 / 15 | 0 | 87 | same 13 |

**`W1 C3/np` End-to-End MRR (`casmi.metric.grouped_rr`, 1 rival/key):**
- `DB only`: reach `0/97`, `MRR = 0.00000`, `Top-1 = 0.00%`, `Top-5 = 0.00%`, `Top-10 = 0.00%`.
- `DB + GC Real-Only`: reach `12/97`, `SpecUni v29 ll_fwd MRR = 0.04535` (`Top-1 2.06%`, `Top-5/10 9.28%`), `ll_fwd + 0.15*pLDDT MRR = 0.04719`.
- `DB + GC Real+Distill`: reach `13/97`, `SpecUni v29 ll_fwd MRR = 0.05616` (`Top-1 3.09%`, `Top-5 9.28%`, `Top-10 11.34%`), `ll_fwd + 0.15*pLDDT MRR = 0.05679`.

### 4. Key Empirical Findings & Autopsy
1. **Constrained bond-frontier completely solves validity (`0.03% -> 99.1–100.0%`):** Zero invalid draws on every supported formula across `39,000+` evaluation draws and pure FP16 heavy NPs, compared to `17/54,864 (0.03%)` in `gen-v1`.
2. **Real `5x` spectrum-driven empty-start lift from `DistillStore` co-training:** On pure empty-start de-novo generation (`W1 C3/np`, zero donor subgraph!), `Real+Distill` jumped from `2/97` (`Real-Only`) to **`5/97` (`5.15%`, 100% valid)** while its matched-seed foreign-spectrum control stayed at **`1/97` (`1.03%`)** — `+4` net spectrum-driven de-novo hits, including `QID 435` which hybrid donor-seeded mode missed.
3. **Matched-seed foreign control exposes why hybrid mode stalled:** On `W1 C3/np` hybrid mode, `Real-Only` (`12/97` vs `12/97` foreign) and `Real+Distill` (`13/97` vs `14/97` foreign) achieved identical hit rates with wrong spectra. Hybrid partial-donor completion in v1 is dominated by the structural completion prior rather than MS/MS evidence.
4. **8-query `z_np` autopsy (`QID 2973` heavy breakthrough):** When given an 85% oracle core missing the entire fluorophenyl ring on heavy non-1-edit `z_np` `QID 2973` (`C32H47FN4O4`, 41 heavy atoms), `gc_real_distill_v1` reconstructed the **exact 41-atom target (`Tanimoto = 1.000`, exact hit)** in 4 draws, and empty-start de-novo assembled the fluorobenzamide + polyamine-linked amide motif from zero atoms. Conversely, sulfonates (`QID 42289`/`45313`) failed because Round-0 valence sampling froze `S` at `V=2` instead of `V=6`.

### 5. Confirmed v1 Bugs & Exact v2 Fix List (Failure Loci)
Three concrete model/data bugs were identified by `codex-ambition` during v1 inspection and explain the weak spectral conditioning and proposal-ranking failure; two additional decoding/donor bottlenecks came from the `z_np` autopsy:
1. **Target-derived component mass leak (`src/casmi/specworld/graph_completion_data.py:281`):** `comp_mass` during training used target-derived remaining valence (`rem_exact = tv - cur_deg`), which is privileged target information unavailable at serving time. **v2 fix:** Compute component mass strictly from the current frontier state (`BondFrontierState` / neutral current-degree H-estimate or min/max mass interval).
2. **Adduct/polarity mismatch & missing noise slot in soft fragment attention (`src/casmi/specworld/discrete_generator.py:615`):** `SoftFragmentCrossAttention` subtracted a single proton (`1.007276 Da`) from ALL scans regardless of negative polarity or carrier adducts (`[M-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+Cl]-`), and had no learned background/noise assignment slot (forcing unassignable/rearrangement peaks onto wrong atoms). **v2 fix:** Use per-scan adduct mass-offset table + polarity-aware ion mass formula, and add a learned background/noise dustbin logit before softmax over components.
3. **Non-bond-dominated proposal score (`src/casmi/specworld/discrete_generator.py:1285`):** `sample_complete` scored finished graphs by averaging pre-action `final_logp` across all `N*(N-1)/2` pairs (~95% non-bonds). **v2 fix:** Score each rollout by the sum/mean log-probability of the actual taken frontier bond transitions (or re-score top unique candidates with `SpecUni v29` / `Forward-v5`).
4. **Round-0 hypervalent freezing (`S(V=6)`, `P(V=5)`):** Freezing per-atom valence at Round 0 locked sulfonates (`QID 42289`/`45313`) into `S(V=2)`. **v2 fix:** Allow hypervalent transitions dynamically during bond assembly (`S: 2 -> 4 -> 6`, `P: 3 -> 5`) or sample valence conditioned on diagnostic `SO3`/`PO3` neutral losses.
5. **Weak spectral supervision & heuristic eval donors:** `ScanBagEncoder` received gradient only through multi-round pair CE (`spec_gap_empty = 4.2%` of NLL), and eval donors lacked `Atom-pLDDT` atom pruning, single-ring deletion, and `SpecEmbed-v3` cross-formula analog cores. **v2 fix:** Add direct auxiliary spectral supervision (Morgan/substructure/functional-group BCE from `h_query`), train longer (`50k–80k` steps) once bugs 1–2 are fixed, and supply `Atom-pLDDT`-pruned + single-ring-deleted + cross-formula `SpecEmbed-v3` donor cores.

