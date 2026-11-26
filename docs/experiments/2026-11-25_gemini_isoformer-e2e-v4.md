---
date: 2026-11-25
line: gemini
arm: isoformer-e2e-v4
status: running
result: "queued (snap 884c3b0064ce, HEAD 209ee399: fit 26499 [30m], w1 26500, transfer 26501, perm 26503, read+fusion 26504)"
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/model.py, src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/data.py, src/casmi/isoformer/contrastive.py, src/casmi/isoformer/intensity.py, src/casmi/isoformer/library.py
runs: runs/isoformer/e2e-v4-omni-v4-s2full
scratch: data/tmp/gemini_20261125/e2e_v4/
---

## 2026-11-25: isoformer-e2e-v4 (gemini)

### Question

In `2026-11-25_gemini_isoformer-e2e-v3.md`, our 14.6-minute `IsoFormer-E2E v3` (`2,400` steps, `--s2-every 2`) shattered 85-minute frozen-Omni Flagship `Stage 3 v4` (`9,576` steps) across **3 of 4 standalone panels**, **true `table_perm`**, and **W1 fusion**:
- `W1 Copy-Qual (2,736)`: **`.47694`** (`+.01855` vs `v4`; `np_c2 +.1008`, `pub_c2 +.0302`, `AUROC .7274` record),
- `H1-K128 (154)`: **`.22787`** (`+.03618` vs `v4`; heavy `>=550 Da` `.1868` [`+.0815`!], minor `.1504` [`+.0321`!]),
- `Held-Native (358)`: **`.87316 / 0.91165 NLL`** (all-time records),
- `True np500/table_perm`: **`0.09252` PASS** (`median_rho_r_iso 0.2444`, cleanest ever!),
- `W1 Fusion Hard Gate #1`: `oof_full .63271` (`+.01558` over `full`, record), `np_nonmember .75498` (`+.09246` over `full`, `+.04224` over `v4`).

Our mechanistic autopsy of the **sole remaining gap (`NP500-K128`: `.60092` vs 85m `v4 .63248`, `-.03156`)** ruled out `library_donor` (`RAG .6009 > norag .5917`), `--ce-dropout` (`has_ce=False +.0016 / has_ce=True -.0018`), and CountFP prior (`table_perm 0.0925, med_rho_r 0.244`), and isolated the **three exact levers**:
1. **4x lower S2 same-formula isomer training dose (`1,200` vs `4,788` S2 updates in 85m `v4`):** The gap concentrates sharply in hard close isomers (`nn_tanimoto >= 0.8`: `-.0506`; `n_keys <= 32`: `-.0670`; `n_scans == 1`: `-.0523`). **Fix:** scale the proved `E2E v3` recipe to **`--s2-every 1 --fixed-steps 3000`** (`3,000` S2 same-formula isomer updates — **2.5x** `v3` — plus `3,000` S3 updates, fitting cleanly in `~23 min <= 30 min` hard cap!).
2. **Unused `table_perm` headroom (`0.0925` vs `0.11` gate):** Relaxing S2 gauge from `.20/.25` to **`--gauge-weight .12 --truth-gauge-weight .18`** lets close-isomer `r_iso` sharpen while staying well below `0.11` (`<= 0.105`).
3. **Residual `mol_gnn -> RowHead` `tok_h` rotation (`e2e_ll = .5496` vs `v4 .5739`):** Moderating `--backbone-lr-scale .20 -> .12`, `--backbone-l2-sp-weight 5e-3 -> 1e-2`, and `--gen-loss-weight .06 -> .08` (keeping `--detach-ll-in-ce --backbone-emission-lr-scale .03`), plus gentle `--ce-dropout .30`.

Can **`IsoFormer-E2E v4`** (`~23 min <= 30 min`) **sweep ALL FOUR standalone panels over 85-minute Flagship `Stage 3 v4` (`W1 >= .488+`, `NP500 >= .635+`, `H1 >= .232+`, `Held >= .878+`) while clearing W1 fusion (`oof_full >= .635+`) and `table_perm <= 0.105`**?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Exact same architecture & compiled graphs as `E2E v3` (`mlq 26453`: `878 s` for `2,400` steps at `s2_every=2` = `317 ms/step` steady + `~110 s` init/warm compile; `anon peak 4.6 GiB`, `VRAM peak 18.6 GiB`).
- At `--s2-every 1` (`2.0` micro-batches/step vs `1.5`), steady step time scales `4/3x` to `~422 ms/step`: `3,000 * 0.422 + 110 s = ~1,376 s = 22.9 min` (safely inside the `30 min` hard cap!).
- Declarations (from `26453–26456` measured peaks): fit `--memory-max 6.5G --vram 21.0 --cpus 4` (`30m` limit); evals `w1` `5.0G/14.0G` (`12m`), `transfer` `5.0G/20.0G` (`16m`), `perm` `5.0G/19.0G` (`12m`).

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet`):**
   - `table_perm score <= 0.105` (strictly `<= 0.11`), `median_rho_r_iso <= 0.32`.
2. **ALL-4-Panel Standalone Sweep Over 85-Min Flagship `Stage 3 v4`:**
   - **`NP500-K128 (500)`:** **`>= .635+`** (`>= +.034` over `E2E v3 .6009`, beating 85m `v4 .6325`!), with `e2e_ll >= .562+` and `nn_tanimoto >= 0.8` recovering `>= +.035`!
   - **`W1 Copy-Qual ALL (2,736)`:** **`>= .488+`** (`>= +.011` over `E2E v3 .4769`, `>= +.030` over 85m `v4 .4584`), `no_exact_donor >= .410+`, `pub_c2_no_exact >= .395+`, `np_c2_no_exact >= .330+`.
   - **`H1-K128 (154)`:** **`>= .232+`** (`>= +.040` over `v4 .1917`), heavy `>=550 Da >= .190+`.
   - **`Held-Native (358)`:** `present_mrr25 >= .878+`, `joint_NLL <= 0.905`.
3. **Hard Gate #1 (W1 Fusion Lift via `w1_fusion_audit.py`):**
   - `oof_full_e2e >= .635+`, `oof_noprov_e2e >= .552+`, `np_nonmember oof_full >= .760+`.
4. **Falsifiers:**
   - If `NP500-K128` gains `< +.015` despite `2.5x` S2 updates and looser gauge, then the `v4` vs `E2E` `NP500` gap is architectural (`graph_adapter_layers=2` + `frag_atom_bind=True` on frozen V4 vs `graph_adapter_layers=0` + unfrozen `mol_gnn`), NOT training-dose — immediately test a 14m A/B adding a `1`-layer `GraphAdapter` / `frag_atom_bind` on top of unfrozen/top-gnn `Omni V4`!
   - If `table_perm > 0.11`, tighten `gauge` back to `.18/.22`.
