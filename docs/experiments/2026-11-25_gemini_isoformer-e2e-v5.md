---
date: 2026-11-25
line: gemini
arm: isoformer-e2e-v5
status: running
result: "unknown"
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, analogs, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/model.py, src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/library_topology.py, src/casmi/isoformer/library_route_plan.py, src/casmi/isoformer/route_kernel.py, src/casmi/isoformer/eval.py
runs: runs/isoformer/e2e-v5-omni-v4-s2full-modifinder
scratch: data/tmp/gemini_20261125/e2e_v5/
---

## 2026-11-25: isoformer-e2e-v5 (gemini)

### Question

In `2026-11-25_gemini_isoformer-e2e-v4.md` (`23.75 min`, `3,000` steps `--s2-every 1`), our S2-dose + `mol_gnn 0.12` recipe vaulted `NP500-K128` by **`+0.02937`** (`.6009 -> .6303`, `r_iso .6123`, `norag .6199`), preserved near-exact V4 `e2e_ll` (`W1 ll .2916`, `no_exact ll .3114` record, `e180_c2 .7449` record), pushed `W1` `np_nonmember` fusion to **`0.77090`** (`+.1084` over `full`, `+.0582` over 85m `v4`), and slashed `table_perm` `median_rho_r_iso` to **`0.1354`** (`2.3x` cleaner than frozen 85m `v4`). Meanwhile `E2E v3` (`--ce-dropout .50`) hit **`.22787` on `H1-K128`** (`+.0362` over `v4`, heavy `.1868` `+.0815`!) and **`.8732 / 0.9117 NLL` on `Held-Native`**.

Now `iso-rag` (`0b066073`, merged onto `main 2bee3eec`) has shipped BOTH:
1. A **17x faster (`0.48–0.59 ms`, ZERO syncs!) CPU-staged differentiable ModiFinder route kernel** (`--library-topology --library-route-events live`), routing live gradients from analog MCS core/modified peak shifts directly through `Omni`'s kinetic responsibilities (`EdgeTable.log_share`), AND
2. **All four full signed R=25 topology companions** (`fit`: `e2e-topology-lanes/fit`, `w1`: `e2e-topology-w1-full/w1-r25` covering all `2,736` copy-qualified bags / `22,304` MCS pairs / `721,960` ions, `held`, `np500-k128`, `h1-k128`), all matching the exact parent Flash sidecar SHAs bit-for-bit!

Can **`IsoFormer-E2E v5`** — combining:
1. `E2E v4`'s proved `3,000`-step `--s2-every 1`, `--backbone-lr-scale .12 --backbone-emission-lr-scale .03 --backbone-l2-sp-weight 1e-2 --detach-ll-in-ce`, `--gauge-weight .12 --truth-gauge-weight .18`,
2. `E2E v3`'s proved **`--ce-dropout .50`** (recovering `.220+` missing-CE `H1` synergy on top of `v4`'s `.630+` `NP500`!), AND
3. **First full 4-panel live differentiable ModiFinder (`--library-topology --library-route-events live`)** on all 4 sealed topology companions,
**cleanly sweep ALL FOUR standalone panels over 85-minute `Stage 3 v4` (`W1 >= .488+`, `NP500 >= .635+`, `H1 >= .220+`, `Held >= .872+`) AND push W1 fusion (`oof_full >= .635+`, `np_nonmember >= .775+`) while holding `table_perm <= 0.105` in `~24.5 min <= 30 min`**?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Base `E2E v4` (`mlq 26499`, `3,000` steps `--s2-every 1`): `1,425 s = 23.75 min`, `anon peak 4.5 GiB`, `VRAM peak 18.6 GiB`.
- Added cost of CPU-staged `--library-topology --library-route-events live` (`iso-rag 26538` measured): `+0.55 ms/step` on `501` site-bearing S3 steps (`< 0.3 s` total GPU across entire fit!) + `< 0.15 GiB` VRAM + tiny `5`-param zero-init `LibraryTopologyReadout`.
- Predicted wall time: **`~24.0–24.5 min`** (safely under the `30m` hard cap!).
- Declarations (from `26499–26566` measured peaks): fit `--memory-max 6.5G --vram 21.0 --cpus 4` (`30m`); evals `w1` `5.0G/14.0G` (`12m`), `transfer` `5.0G/20.0G` (`16m`), `perm` `5.0G/19.0G` (`12m`).
- **Submitted Chain (snapshot `77848c3b78b6`, `HEAD 0f0b0d99`, `dirty: false`):** fit `mlq 26581`, W1 `mlq 26583`, transfer (`held` + `np500` + `h1`) `mlq 26584`, `table_perm` `mlq 26586`, read + W1 fusion `mlq 26587`.

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet`, no-RAG):**
   - `table_perm score <= 0.105` (strictly `<= 0.11`), `median_rho_r_iso <= 0.20`.
2. **Clean ALL-4-Panel Standalone Sweep Over 85-Min Flagship `Stage 3 v4`:**
   - **`W1 Copy-Qual ALL (2,736)`:** **`>= .485+`** (`>= +.010` over `E2E v4 .4753`, `>= +.027` over 85m `v4 .4584`), with `no_exact_donor >= .405+`, `np_c2_no_exact >= .315+`, `pub_c2_no_exact >= .390+`.
   - **`NP500-K128 (500)`:** **`>= .635+`** (beating both `E2E v4 .6303` and 85m `v4 .6325`!).
   - **`H1-K128 (154)`:** **`>= .218+`** (recovering `v3`'s `.2279` missing-CE synergy via `--ce-dropout .50`, beating 85m `v4 .1917` by `>= +.026`!).
   - **`Held-Native (358)`:** `present_mrr25 >= .870+`, `joint_NLL <= 0.915`.
3. **Hard Gate #1 (W1 Fusion Lift via `w1_fusion_audit.py`):**
   - `oof_full_e2e >= .634+`, `oof_full2q_e2e >= .635+`, `np_nonmember oof_full >= .775+`.
4. **Falsifiers:**
   - If `LibraryTopologyReadout.sites.weight` stalls near zero under `3,000` steps (`|w| < 0.05` on only `501` site-bearing steps), verify its learned weights and consider scaling `sites` output or extending fit topology coverage beyond 2,400 steps.
   - If `H1` still trails `E2E v3 .2279` by `> .015` despite `--ce-dropout .50`, then `backbone_lr_scale .20` (vs `.12`) is what gave `v3` its extra heavy-NP H1 lift.
