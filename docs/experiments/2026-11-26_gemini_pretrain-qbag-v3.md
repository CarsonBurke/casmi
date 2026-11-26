---
date: 2026-11-26
line: gemini
arm: pretrain-qbag-v3
status: running
result: "unknown"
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
