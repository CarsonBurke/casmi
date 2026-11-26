---
date: 2026-11-25
line: writer-analog
arm: c3-portfolio-db-seed
status: running
result: unknown
topics: writer, analogs, generation, c3-absent-truth, np-chemistry, eval-protocol
---

## 2026-11-25: c3-portfolio-db-seed (writer-analog)

### Question

In `2026-11-25_writer-analog_stage2-v3-clean-synth.md`, `analog_v3_synth` (`w = 0.0`, 512 draws on a single `clean_lib` prompt) hit `np500` C3 `reach@25 = 0.2600`, `reach@100 = 0.2980`, `reach@512 = 0.3040`, C3 MRR@25 `= 0.1205`, and `clean_z` C3 `reach@25 = 0.1016`, `reach@100 = 0.1599`, `reach@512 = 0.1762`, C3 MRR@25 `= 0.0247`.

Two structural diagnostics exposed massive headroom at the **exact same 512-draw budget**:
1. **Single-prompt draw saturation:** Draws `101..512` added only `+0.0060` (`+3` truths!) on `np500` and `+0.0163` on `clean_z`.
2. **DB decoy Tanimoto gap (truth strictly excluded from DB):**
   - On `np500`, `clean_lib` top-4 measured analogs reach `Tani >= 0.7` to the missing C3 truth on only **`0.6%`** (`>= 0.6`: `13.4%`, `>= 0.5`: `28.8%`, `< 0.3`: `47.8%`).
   - Top-4 same-formula DB decoys ranked by `IsoFormer-E2E v5` reach **`Tani >= 0.7` on `23.0%` (38x!)**, `>= 0.6` on `33.4%`, and UNION (`clean_lib` + DB top-4) hits `>= 0.5` on `54.0%`, `>= 0.6` on `39.4%`, cutting `< 0.3` from `47.8% -> 23.8%`.
   - On `clean_z`, UNION (`clean_lib` + `analog_v3_synth` top-4 DB decoys) raises `>= 0.5` `21.0% -> 27.6%` and `>= 0.6` `14.4% -> 19.7%`.

**Zero-Shot Phase 2A Probe (`scripts/aligned/c3_portfolio_decode.py`):** Test an equal-budget **512-draw Multi-Prompt Portfolio (`8 x 64` draws)** on our existing `analog_v3_synth` checkpoint (ZERO retraining!):
- Slice 0 (`T=1.00`, 64): `clean_lib` `[L1, L2, L3, L4]`
- Slice 1 (`T=1.15`, 64): `clean_lib` `[L1, L2, L3, L4]`
- Slices 2–5 (`T=1.00`, 4 x 64): focused single-DB-seed `[DB_rank_i, L1, L2, L3]` (`DB_rank_i` from `IsoFormer-E2E v5` on `np500`, `analog_v3_synth` on `clean_z`, strictly `is_true == False`, with guarded `v4-mle` simulated monoisotopic carrier peaks -> exact `fill_peak_analog` + rank-calibrated `c_feat` in `[0.35, 0.85]`)
- Slice 6 (`T=1.00`, 64): pure DB seeds `[DB1, DB2, DB3, DB4]`
- Slice 7 (`T=1.15`, 64): `blind` (`k = 0`)

Per-slice `slice_id` and exact `seed_ik14` are logged so we separately measure (a) temperature/prompt diversity lift vs (b) net DB-seed lift vs (c) verbatim DB-seed re-emission rate, AND decide whether `analog_v4_24k` needs explicit `delta_m = 0` isomer-refinement supervision (`slot_kind`, `unexplained_pool`, `frac_decoy_absent`).

### Pre-Registered Predictions and Probabilities

Equal-budget 512 draws vs single-prompt `analog_v3_synth` `mixed` baseline (`np500`: `r@25 .2600`, `r@100 .2980`, `r@512 .3040`, C3 MRR@25 `.1205`; `clean_z`: `r@25 .1016`, `r@100 .1599`, `r@512 .1762`, C3 MRR@25 `.0247`):
- **`np500` `reach@100` / `reach@512`:** predicted **`.330–.380` / `.355–.415`** (`+.032 to +.082` over single-prompt `.2980`, `P(>= .330 @100) = 0.75`), with focused DB slices `2–5` contributing **`>= 25` net-new truths** missed by `clean_lib` slices `0–1` (`P = 0.80`).
- **`np500` C3 canonical MRR@25 (rescored under `analog_v3_synth` `analog_mixed`):** predicted **`.130–.160`** (`+.010 to +.040` over `.1205`, `P(> .1205) = 0.75`).
- **`clean_z` `reach@100` / `reach@512`:** predicted **`.170–.205` / `.190–.230`** (`+.010 to +.045` over `.1599/.1762`, `P(> .1599) = 0.75`), C3 MRR@25 **`.026–.036`** (`P(> .0247) = 0.70`).
- **Verbatim DB-seed re-emission diagnostic:** predicted `5%–20%` of draws on slices `2–6` equal an input DB seed (higher if `analog_v3_synth` lacks `delta_m = 0` anti-copy / residual localization, directly quantifying the headroom for `analog_v4_24k`'s `unexplained_pool` + `frac_decoy_absent` + `slot_kind`).

### Compute, Memory, and Analytic Minimum Estimates

- **GPU decode (`np500` & `clean_z`, 2 parallel leases, `q_batch = 12, width = 64` = `768` sequences/step, `compact_cross=True`, `--memory-max 4G --vram 8 --cpus 2`, `18m` limit):**
  - `v4-mle` DB seed simulation (`1,800–2,500` unique molecules x 2 conditions): `~3–6 s` GPU.
  - `8` slices x `64` draws (`512` draws/query): analytic minimum **`~500 s` (`np500`)** and **`~720 s` (`clean_z`)**, peak anon `~2.5–3.2 GiB` (`4G` cap), peak VRAM `~5.5–6.5 GiB` (`8G` cap).
- **CPU prep (`stage1_guided_eval.py --prep-rescore`, `cpujob 4G / 4 CPUs`):** `~70 s`.
- **GPU canonical rescore (`stage1_guided_decode.py --rescore-dir`, `6m`, `--memory-max 3500M --vram 4 --cpus 2`):** `~45 s`.
