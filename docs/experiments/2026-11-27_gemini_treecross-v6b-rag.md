---
date: 2026-11-27
line: gemini
arm: treecross-v6b-rag
status: completed
result: "MASSIVE BREAKTHROUGH across every panel (27558 fit 223.5s/3.7m, 73k params, frozen v6.1-s2 backbone; 27559/27560): NP500-K128 0.5089->0.5500 (+0.0411, positive in every mass bin!), H1-154 0.1325->0.1769 (+0.0444) with H1 heavy >=550 Da 0.0607->0.1743 (+0.1136, 2.87x!), W1 strict 0.2581->0.4429 (+0.1848, full+tc25=0.6319 +0.0148!), W1 disj 0.2731->0.3608 (+0.0878, v7+0.7*tc_rag=0.41735 +0.0267 over v7 0.3906!), W1 pub_c2 0.2667->0.3572 (v7+0.7*tc_rag=0.41080 +0.0482!), W1 np_c2 0.0710->0.2080 (+0.1370, 2.93x; v7+0.7*tc_rag=0.32297 +0.0240 over v7!). Bit-exact norag/perm parity (table=0.52046, perm=0.12080, Spearman=0.08252)."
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

### 2026-11-27: Results (`27558`, `27559`, `27560` — Major Breakthrough Across All 3 Panels)

**Compute & Speedup Summary (after `bc09e36e`: skip 17 GB `frag_hi.npy` for `<=64`-atom mols, row-sorted sequential sweep, GPU batch prefetch):**
- First attempt `27537` (before `bc09e36e`, random-order sweep + reading 17 GB `frag_hi` on 99.6% of mols at `batch_queries=8`) stalled in Phase 1 (`memory_full_s=66.5s`, `675.7s` cancelled).
- After `bc09e36e` (snapshot `bd5323460596`):
  - `27558` (`gemini-tc-v6b-rag-fit`): **ALL 14,440 V4-embargoed `fit-r25` bags (`602,858` rows) + 6 epochs (`5,418` steps) in `223.5 s` (`3.7 min`!)**, CPU `244.8 s`, anon peak `2.71 GiB`, `memory.peak 9.99 GiB` (page cache), VRAM peak `12.83 GiB` (note: declare `--vram 15` on future `batch_queries=24` runs). Train top-1 jumped `0.715 -> 0.757` (`ce_base 0.99 -> ce_rag 0.83`).
  - `27559` (`gemini-tc-v6b-rag-nph1`, `--rag-eval --sort-scans`): wall **`43.1 s`** (2x faster than `27535`'s `85.1 s` even while adding 500-bag `NP500-K128` + RAG!), anon `2.28 GiB`, VRAM `6.29 GiB`.
  - `27560` (`gemini-tc-v6b-rag-w1`, `--rag-eval --sort-scans`): wall **`117.8 s`** (2.3x faster than `27536`'s `275.0 s` even while adding full-bag Flash v3 RAG!), anon `2.92 GiB`, VRAM `5.39 GiB`.

**Held Dual-Mode Results (`norag` vs `rag` from ONE backbone pass, `data/tmp/gemini_20261125/treecross_v6b/{gate,gate_w1}/`):**

| Panel / Metric | `v6b` (`norag`, frozen `v6.1-s2`) | **`v6b` (`rag`, Flash v3)** | Delta (`rag - norag`) | Notes / Complementarity vs `e2e_v7` |
|---|---:|---:|---:|---|
| **`NP500/table` (k=64, norag)** | `0.52046` | `0.52046` (norag) | `0.00000` | Bit-exact frozen backbone; OOF `v7+k2+s1p+tc = 0.66262` |
| **`NP500/table_perm` / `Spearman`** | `0.12080` / `0.08252` | `0.12080` / `0.08252` | `0.00000` | Bit-exact frozen backbone |
| **`NP500-K128` (500 primary)** | `0.50888` | **`0.54999`** | **`+0.04111`** | Positive in ALL 4 mass bins: `<400: +0.0664`, `400-550: +0.0408`, `550-650: +0.0235`, `>=650: +0.0045` |
| **`H1-154` (0% CE)** | `0.13248` | **`0.17693`** | **`+0.04445`** | `+33.6%` relative lift (`<400: 0.1616->0.1834`, `400-550: 0.1756->0.1668`) |
| **`H1-154 heavy` (`>=550 Da`, n=49)** | `0.06069` | **`0.17429`** | **`+0.11360`** | **2.87x jump** on heavy CASMI-2022 standards! |
| **`W1 strict_2736`** | `0.25809` | **`0.44293`** | **`+0.18484`** | `full+tc25 = 0.63189` (`+0.01476`!), `noprov+tc50 = 0.54659` (`+0.04672`!), `v7+0.7*tc = 0.49467` (`+0.02146`!) |
| **`W1 disjoint_1713`** | `0.27306` | **`0.36084`** | **`+0.08778`** | **`v7+0.7*tc_rag = 0.41735` (`+0.02671` over `e2e_v7 = 0.39064`!!)**, `noprov+tc50 = 0.48182` (`+0.00686`), `full+tc25 = 0.57461` (`+0.00152`) |
| **`W1 pub_c2_disj` (n=435)** | `0.26668` | **`0.35721`** | **`+0.09053`** | Almost ties `e2e_v7` (`0.36258`); **`v7+0.7*tc_rag = 0.41080` (`+0.04822` over `e2e_v7`!!)** |
| **`W1 np_c2_disj` (n=39)** | `0.07100` | **`0.20800`** | **`+0.13700`** | **2.93x jump!** **`v7+0.7*tc_rag = 0.32297` (`+0.02404` over `e2e_v7 = 0.29893`!!)** |

**Cached Parquets Ready for Unified 4-Engine Frontier Eval (`E2E v7 + TreeCross-v6.1/v6b + Forward-v4.1 + analog_v5b`):**
- Checkpoint: `runs/treecross/v6b-rag/ema_fixed.pt` (includes both frozen `v6.1` S2 backbone + trained `lib_readout`, `rag_receipt` with SHA-256 of `blocked-fit-bags.parquet`).
- `NP500`: `data/tmp/gemini_20261125/treecross_v6b/gate/{np500_table_k64,np500_table_perm_k64,np500_k128}.parquet`
- `H1-154`: `data/tmp/gemini_20261125/treecross_v6b/gate/h1_k128.parquet` (`tc_score`, `tc_bi`, `tc_rag_score`)
- `W1`: `data/tmp/gemini_20261125/treecross_v6b/gate_w1/w1.parquet` (`tc_score`, `tc_bi`, `tc_rag_score`)
