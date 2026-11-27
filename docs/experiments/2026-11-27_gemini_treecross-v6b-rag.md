---
date: 2026-11-27
line: gemini
arm: treecross-v6b-rag
status: planned
result: "unknown"
topics: architecture, inverse, forward-model, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density, speed
code: src/casmi/treecross/rag.py, src/casmi/treecross/train_rag.py, src/casmi/treecross/model.py, src/casmi/treecross/eval.py, tests/test_treecross.py
runs: runs/treecross/v6b-rag
scratch: data/tmp/gemini_20261125/treecross_v6b/
---

## 2026-11-27: treecross-v6b-rag (gemini)

### Question

Diagnostic `27452` proved that `e2e_v7` gains **`+0.1649` on `W1 np_c2_disj`** (`0.2989` vs `0.1340` no-RAG) and **`+0.1051` on `pub_c2_disj`** (`0.3626` vs `0.2575`) from copy-closed spectral-library RAG alone, while `TreeCross-v6.1` S1 achieved literally zero shortcut correlation (`Spearman = -0.00475`, `table_perm = 0.09881 <= 0.100`) and `+0.012` `full_plus_tc25` lift on `np_c2_disj`.

Can **`TreeCross-v6b`** — attaching the certified copy-closed Flash v3 `LibraryDonorReadout` (`R=25` donors, `R_peak=4` peak alignments, `flash_entropy`, `same_metric_key`, `direct_logit=True`, `direct_gate_scale=2.0`, `rag_dropout=0.50`) directly onto the **frozen `TreeCross-v6.1` Slice 2** backbone (`step 24,000`) and fine-tuning ONLY `lib_readout` (~150K params) on the **14,440 V4-embargoed `fit-r25` bags** — close the `W1 np_c2_disj` & `pub_c2_disj` RAG gap while **mathematically guaranteeing zero regression on `norag`, `table_perm`, and `Spearman`**?

### Design & Analytic Compute Minimums

- **Exact Frozen-Backbone Two-Phase Training (`src/casmi/treecross/train_rag.py`):**
  - Phase 1 (~60–80s GPU, `no_grad`): runs frozen `TreeCross-v6.1` S2 ONCE over all `14,440` V4-embargoed `fit-r25` bags (`lists-s3-strict`, `blocked-fit-bags.parquet` excluded) at `eval_s_max=8, eval_p_max=128, sort_scans=True`, caching pre-RAG `h_base (~310 MB fp16)` and exact per-bag peak coordinates.
  - Phase 2 (~40–60s GPU): trains ONLY `model.lib_readout` (`~150K` params, AdamW `lr=2e-3`, `wd=1e-2`, cosine decay, EMA `0.995`, `rag_dropout=0.50`) for `6` epochs (~`5,400` full-bag steps, ALL candidates & ALL formulas of each bag together so `ctx_gap`/`ctx_fgap`/`tan_rel` match eval 100%!) under `bag_ce + 0.50 * compute_rag_aux_loss`.
  - **Total GPU budget:** `~3–5 min` wall time, `< 5.5 GiB` anon, `< 10.0 GiB` VRAM -> declare `--memory-max 7.0G --vram 12.0 --cpus 2`, `12m`, priority 2 (chained directly `--after-success` off `v6.1` S2 `27529`!).
- **Dual `rag` + `norag` Evaluation (`eval.py --rag-eval --sort-scans`):**
  - Evaluates `NP500` (`table` norag, `table_perm` norag, `np500-k128` `rag` & `norag` with `np500-k128-r25`), `H1-154` (`rag` & `norag` with `h1-k128-r25`), and `W1` (`rag` & `norag` with `w1-r25`) from ONE backbone pass!

### Pre-Registered Predictions & Falsifiers

1. **Mandatory Anti-Shortcut Gates (guaranteed by frozen backbone!):**
   - `norag` `np500/table_perm <= 0.100`, `median Spearman <= 0.20` (bit-exact equal to `v6.1` S2!).
2. **`TreeCross-v6b` RAG Standalone & Fusion Targets (vs `v6.1` S2 `norag`):**
   - **`W1 disjoint_1713`:** RAG jumps `>= +0.06` over `norag` (`>= 0.34+`), **`np_c2_disj >= 0.22–0.30+`** (closing the `+0.165` RAG gap!), **`pub_c2_disj >= 0.32+`**, **`W1 strict_2736 >= 0.42+`**!
   - **`H1-154`:** RAG `>= +0.02` over `norag` (heavy `>= 0.08+`).
   - **`NP500-K128`:** RAG `>= +0.03` over `norag`.
   - **4-Engine Frontier Fusion:** `E2E v7 + TreeCross-v6.1/v6b + Forward-v4-cascade + analog_v5b` sets new all-time OOF highs on `NP500`, `H1`, and `W1 disjoint_1713`!
3. **Falsifiers:**
   - If `rag` regresses vs `norag` on any panel (`NP500-K128`, `H1`, `W1 disjoint_1713`), diagnose `direct_gate_scale` / `rag_dropout` calibration before promoting to final stack.
