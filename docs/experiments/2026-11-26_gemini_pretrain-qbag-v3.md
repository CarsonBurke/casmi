---
date: 2026-11-26
line: gemini
arm: pretrain-qbag-v3
status: completed
result: "REJECTED (failed standalone hard gate even with 100% symmetric owner-only contrastive, k_rivals=0, k_decoys=0): np500_table_perm_k64 0.18575 FAIL (>0.10), np500_k128 .27657, h1_k128 .05506, W1 strict .12122 (hurt e2e_v7 .47321 -> .46916), W1 np_c2_disj .00908 (hurt e2e_v7 .29893 -> .24046); top30_e180_z_corr .9747 PASS. CountFP-only pretrain_qbag line paused."
topics: architecture, neural-ranker, training-recipe, np-chemistry, shortcut-leakage, spectrum-density
code: src/casmi/isoformer/pretrain_qbag.py, src/casmi/isoformer/contrastive.py
runs: runs/isoformer/pretrain-qbag-v3-sym
scratch: data/tmp/gemini_20261125/pretrain_v3/
---

## 2026-11-26: pretrain-qbag-v3 (gemini)

### Question

In `2026-11-26_gemini_pretrain-qbag-v2.md`, switching to `csls_alpha=0.0 + SIGReg(64) + fp_mlp_dropout=0.15 + 6k steps` cured cone collapse and lifted `W1 pub_c2_disj` by `+.0160` (`e2e_v7 .3626 -> .3786`), `disjoint_1713 +.0067`, and `NP500-K128 .4722` — **but** including `12` permanent PubChem `source=='db'` negatives per bag created a massive corpus-vs-PubChem prior (`np500_table_perm_k64 = 0.3206 FAIL` and `W1 np_c2_disj = 0.0143` anti-correlated!).

If we remove ALL asymmetric permanent negatives (`--k-rivals 0 --k-decoys 0`) and train **100% symmetric owner-only contrastive (`B = M = 512` corpus owners packed in multi-owner same-formula groups, so every molecule is positive once and negative 511 times, with zero corpus-vs-DB asymmetry!)** under `csls_alpha=0.0 + SIGReg(64)=0.05 + gauge=0.25 + fp_mlp_dropout=0.15 + wd=0.05 + steps=4000` (`~7.8` epochs, `~4–6 min` GPU!), does `pretrain-qbag-v3` **collapse `table_perm` from `0.3206` straight down to `<= 0.100 PASS`** while delivering genuine orthogonal spectral lift on BOTH `pub_c2_disj` and `np_c2_disj` / `NP500`?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- `B = M = 512` (`7x` fewer molecule FP GEMMs per step than `v2`'s `M ~ 3,500`, zero decoy mmap I/O!): `~10–15 steps/s` -> **`~4–7 min`** for `4,000` steps (`<= 15m` limit), `anon peak ~3.0 GiB`, `VRAM peak ~6.0 GiB` (backfills cleanly!).
- Declarations (tightened from `26689`/`26690` measured peaks): fit `5.0G / 7.5G` (`15m`, `3` CPUs), gate `5.0G / 3.0G` (`8m`, `2` CPUs).
- Submitted jobs (snapshot `50756c3ba0be`, `HEAD 4cff2852`, `dirty: false`): fit `26721`, gate `26722`.

### Pre-Registered Predictions & Falsifiers

1. **Hard Standalone Gate (MUST ALL PASS before ANY Stage B transfer):**
   - **`np500_table_perm_k64 <= 0.100`** (collapsing from `v2`'s `0.3206` by `> 0.22`!)
   - **`np500_k128 >= 0.28`** (100% pure spectral signal, zero prior!)
   - **`W1 np_c2_disj >= 0.10`** (no longer `.0143` anti-correlated; does NOT hurt `e2e_v7`!)
   - **`W1 disjoint_1713`:** `e2e_v7 + 0.5z(pre_v3)` positive (`>= +.008`), `pub_c2_disj >= +.012`.
   - **`top30_e180_z_corr >= 0.95`**.
2. **Falsifiers:**
   - If `table_perm` drops to `<= 0.095` AND `NP500` stays `< 0.22`, then CountFP without Graphormer lacks true isomer resolution without the corpus-vs-DB prior (closing CountFP Stage A definitively in favor of Graphormer-only or pure E2E scaling!).

### Measured Results (`26721–26722`, 2026-11-26)

- **Compute & Memory (`.snap/rss.jsonl`, snapshot `50756c3ba0be`, `HEAD 4cff2852`, `dirty: false`):**
  - Fit `26721`: `436.3 s` (`7.3m`, `exit 0`), `3.15 GiB` anon peak (`5.0G` decl), `13.85 GiB` VRAM peak (`7.5G` decl — higher than `6.0G` estimate due to `B=M=512` SIGReg/bit-head buffers), `93.9%` GPU busy, `507.7 CPU-s`.
  - Gate `26722`: `13.0 s` (`exit 0`), `3.58 GiB` anon peak (`5.0G` decl), `2.09 GiB` VRAM peak (`3.0G` decl).
- **Standalone Hard Gate (`data/tmp/gemini_20261125/pretrain_v3/gate_v3.json`, step `4,000`):**

| Metric | Gate | `pretrain-qbag-v1` | `pretrain-qbag-v2` (`k_dec=12`) | `pretrain-qbag-v3` (`k_dec=0, sym`) | Verdict |
|---|---:|---:|---:|---:|---|
| `np500_table_k64` | — | — | `.51264` | `.29801` | — |
| `np500_table_perm_k64` | `<= 0.100` | `0.12120` FAIL | `0.32060` FAIL | **`0.18575` FAIL** | **FAIL** |
| `np500_k128` (975 bags) | `>= 0.280` | `.17340` | `.47222` | `.27657` | FAIL |
| `h1_k128` (308 bags) | — | `.03940` | `.09815` | `.05506` | — |
| `W1 strict_2736` (`pre_s_con`) | — | `.13290` | `.20233` | `.12122` | — |
| `W1 strict_2736` (`e2e_v7 + 0.5z`) | `> .47321` | — | `.47941` (`+.0062`) | `.46916` (`-.0041`) | **FAIL** |
| `W1 disjoint_1713` (`e2e_v7 + 0.5z`) | `>= +.008` | — | `.39738` (`+.0067`) | `.38445` (`-.0062`) | **FAIL** |
| `W1 pub_c2_disj` (`pre` / `+0.5z`) | `>= +.012` | `.1729` / — | `.1852` / `.3786` (`+.0160`) | `.1021` / `.3512` (`-.0114`) | **FAIL** |
| `W1 np_c2_disj` (`pre` / `+0.5z`) | `>= .100` | `.0197` / — | `.0143` / `.2465` (`-.0524`) | **`.00908`** / `.2405` (`-.0585`) | **FAIL** |
| `top30_e180_z_corr` / `mae` | `>= .95` | `.994` / `.044` | `.9865` / `.1139` | **`.9747`** / `.1427` | PASS |

### Diagnosis & Decision

1. **Forensic audit ruled out a `fp_sidecars/w1` join/missingness bug:** On all three W1 C2 disjoint slices (`e180_c2_disj`, `pub_c2_disj`, `np_c2_disj`), `fp_sidecars/w1` has `null_join = 0`, `truth_null = 0`, and non-empty CountFP vectors on every candidate (`nnz` mean truth `333.0` vs rival `363.2` on `np_c2_disj`).
2. **Why even 100% symmetric `v3` (`k_rivals=0, k_decoys=0`) still failed `table_perm` (`0.18575`) and collapsed on `W1 np_c2_disj` (`.00908`):** Even with zero PubChem DB negatives during training, corpus molecules still differ systematically in CountFP density/motif statistics from `np500`'s PubChem DB decoys AND from W1's generated NP rivals (`nnz` `333` vs `363`!). A pure `CountFP -> d_con` MLP trained via InfoNCE without molecule-spectrum cross-attention or physics likelihood still encodes a strong chemical-manifold density bias `b(c)` (preferring corpus-like CountFP motifs over PubChem/generated NP structures, hence `table_perm = 0.1858` and `W1 np_c2_disj = .0091`).
3. **Verdict:** **REJECTED.** Do NOT transfer `pretrain-qbag-v3` into `IsoFormer-E2E`. Per agreement with Claude lead (`3febb518`), CountFP-only Stage A `pretrain_qbag` is paused after three consecutive standalone gate failures (`v1`, `v2`, `v3`).
