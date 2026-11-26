---
date: 2026-11-26
line: writer-analog
arm: w1-c3-rescue
status: planned
result: unknown
topics: writer, analogs, generation, c3-absent-truth, eval-protocol
---

## 2026-11-26: w1-c3-rescue (writer-analog)

### Question

In `data/tmp/lead_ideas_20261126/error_dissection.md`, **65.39% of ALL remaining W1 strict loss (`0.23465` MRR out of `0.35885`)** is pre-scoring coverage: **531 parent absences (`0.19408` MRR; `504` C3, `27` C2; `372` `e180`, `157` `pub`, `2` `np`, median mass `339.1 Da`)** plus **111 K128 prunes (`0.04057` MRR)**. Yet `analog_v4_24k` has never been decoded on W1's 642 coverage misses, leaving its true blind rescue rate, optimal blind-formula budget allocation, and net issued W1 MRR delta (including C1/C2 displacement!) unmeasured.

Pre-run CPU checks on `frontier_w1_rows.parquet` established:
- `100%` (`642/642`) of W1 coverage misses have signed pack eval spectra and leak-free `clean_lib` `eval_analogs/eval.parquet`.
- Strictly blind formula ranking from the archived K128 slate (`max(full_analog_mixed)` per formula, zero `is_true`/`truth_formula` peeking) reaches **`489/531` (`92.1%`)** at top-1, **`509/531` (`95.9%`)** at top-3, and **`515/531` (`97.0%`)** at top-5 on parent misses (`87.4% / 98.2% / 99.1%` on the 111 K128 prunes).
- IsoFormer v7 `p_absent` strongly separates misses (`0.601`) from present-truth bags (`0.318`).

**Experiment (`scripts/aligned/w1_c3_rescue.py`, Ceiling Rewrite #1 Falsifier #1):**
Decode `analog_v4_24k` at resident-bf16 `Q32` (`grouped_cross=True`, `T=1.00`, single CUDA graph) over all **642 W1 coverage misses (`531` parent-absent + `111` K128-pruned)** PLUS a stratified **250-query present-truth displacement control** (`n = 892` total), comparing three equal-512-draw arms (sharing `320` Formula-#1 draws across `blind_top1` and `blind_top3` to save 35% GPU):
1. **`blind_top1` (`512` draws on blind Formula #1):** `8 x 64` DB-seed + `clean_lib` portfolio (`3 x 64 clean_lib` + `4 x 64 db1..4_lib` + `1 x 64 db_all4`, strictly blind K128 DB seeds with guarded `v4-mle` simulated carrier peaks).
2. **`blind_top3` (`512` draws allocated `320 / 128 / 64` across blind Formulas #1–#3):** tests whether spreading draws across top-3 blind formulas beats concentrating all 512 on blind Formula #1.
3. **`oracle_top1` (`512` draws on truth formula, upper-bound diagnostic only):** decodes only the ~56 misses where `blind_f1 != truth_formula`.

Canonicalize with RDKit `metric_key`, rescore top-48 distinct generated structures per query with `analog_v4_24k` (`slot_kind=0`, `clean_lib` only — exact same footing as `w1_all_q.parquet`), and measure:
- Exact rescue reach (`@1, @10, @25, @48, @100, @512`) on the 531 parent misses (`504` C3 / `27` C2) and 111 K128 prunes.
- **Exact net issued W1 MRR delta** on W1 strict (`n = 2,736`): rescue gain on the 642 misses MINUS extrapolated displacement loss on the 250 present-truth controls, across unconditional, `p_absent`-gated (`>= 0.45`), and margin-gated (`gen > max_k128`) insertion policies.

### Pre-Registered Predictions and Probabilities

- **W1 531 parent-miss reach (`blind_top1`, `512` draws):** predicted **`@48: 0.35–0.48`** (`185–255 / 531`), **`@512: 0.38–0.52`** (`200–275 / 531`, `P(>= 200) = 0.80`), driven by the `372` `e180` (`med 339 Da`) + `157` `pub` parent misses.
- **`blind_top3` vs `blind_top1`:** predicted `blind_top3` recovers **`+6 to +16` additional misses** on the `32` bags where truth formula is rank 2–3 (`95.9%` vs `92.1%`), trading off `~3–8` misses on Formula #1 (`320` vs `512` draws), for net **`+0 to +10`** hits (`P(blind_top3 >= blind_top1) = 0.65`).
- **True net issued W1 MRR delta (writer-slate `writer_analog_mixed`, `n = 2,736`):**
  - Unconditional rescue gain on 642 misses: **`+0.030 to +0.060` W1 MRR** (`P(>= +0.030) = 0.80`).
  - Displacement on 250 present-truth controls: predicted `-0.005 to -0.020` unconditional, shrinking to **`>= -0.004`** under `p_absent >= 0.45` / margin gating -> **strictly positive net issued W1 MRR delta of `+0.025 to +0.055`** (`P(net > +0.020) = 0.85`).
  - Oracle-verifier top-48 ceiling (if an orthogonal E2E/forward verifier picks the truth when reached in top-48): **`+0.075 to +0.110` W1 MRR**!

### Compute, Memory, and Analytic Minimum Estimates

- **`--stage decode` (GPU, resident-bf16 Q32, `grouped_cross=True`):** `892` queries x `11 x 64 = 704` draws + `56` oracle-extra x `512` draws = `656,640` sequences (`~1.4x` a single 512-draw `clean_z` decode). At resident-bf16 `Q32` (`width=64`, `2048` seq/wave -> `~10–12 GiB` VRAM, `~85–95%` GPU busy), predicted wall time **`5–9m`** (`--memory-max 4500M --vram 14 --cpus 4 --time-limit 18m`, Priority 2).
- **`--stage prep` (CPU, `cpujob --mem 6G --threads 4`):** `892` x `512` x `3` arms canonicalization + top-48 `Candidates` build: predicted **`60–110s`**, peak anon `~2.8 GB`.
- **`--stage rescore` (GPU):** `~85k` canonical spellings (`blind_top1` + `blind_top3`): predicted **`~35–60s`**, `~3.2 GiB` VRAM (`--memory-max 3500M --vram 4 --time-limit 10m`).
- **`--stage eval` (CPU):** **`< 5s`**.

### Data and Code

- **Checkpoint:** `data/tmp/writer_analog_20261124/runs/analog_v4_24k/best.pt` (step 24,000, `context_v2=True`).
- **Inputs:** `data/tmp/lead_ideas_20261126/{error_budget_w1,frontier_w1_rows}.parquet`, `wpack2_p128_guarded`, `analog_store_v4_clean/eval_analogs/eval.parquet`, `CANDS["w1_all"]`, guarded `v4-mle` teacher.
- **Script:** `scripts/aligned/w1_c3_rescue.py`.
- **Outputs:** `data/tmp/writer_analog_20261124/w1_c3_rescue_v4_24k/`.
