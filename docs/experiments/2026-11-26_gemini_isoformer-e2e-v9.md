---
date: 2026-11-26
line: gemini
arm: isoformer-e2e-v9
status: running
result: "unknown"
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, forward-model, library-matching, shortcut-leakage, spectrum-density, c3-absent-truth
code: src/casmi/isoformer/train_s3.py, src/casmi/isoformer/backbone.py, src/casmi/omni/pathways.py
runs: runs/isoformer/e2e-v9-native-physics-3600
scratch: data/tmp/gemini_20261125/e2e_v9/
---

## 2026-11-26: isoformer-e2e-v9 (gemini)

### Question

In `2026-11-26_gemini_isoformer-e2e-v8.md`, over-tightening the backbone (`bb_lr=0.05`, `bb_l2_sp=0.025`, `bb_clip=0.50`) plus `--s2-accum 2` improved `W1 disjoint_1713` (`.3953`) and `H1-heavy` (`.1775`), but starved `NP500` (`-.0132`) and diluted exact-donor & C3 calibration (`exact_donor_1023 -.0272`, `Held Brier .1787`). Meanwhile, `omni-np`'s matched `iso-e2e-native-ab` (`26521`, `paired-read.json`) proved at only `1,050` no-RAG steps that replacing legacy `--conserved-peak-mass` with **`--native-gen-physics --fragment-energy-pathways`** (width-8 per-fragment nonlinear CE/adduct FiLM + conserved linear-intensity JSD + strongest-unmatched-ion censored absence penalty) lifts **`NP500 >= 550 Da` by `+.03566` (`CI95 [+.0073, +.0641]`)**, **`>= 650 Da` by `+.03884` (`CI95 [+.0010, +.0777]`)**, **`W1 np_C2 ll` by `+.02322`**, **`W1 e180_C2 ll` by `+.01626`**, and drops **`table_perm` from `0.0920 -> 0.0886`**!

If we combine **`E2E v7`'s exact winning backbone & library recipe** (`bb_lr=0.12`, `bb_emission_lr=0.03`, `bb_l2_sp=0.01`, `omni_r_dropout=0.50`, `scalar_lr_mult=8.0`, `s2_accum=1`, `lib_aux_weight=0.30`) with:
1. **`--native-gen-physics --fragment-energy-pathways`** (`gen_loss_weight=0.08`),
2. **`--shuffle-s2`** (covering diverse S2 groups without diluting S3 exact-donor/C3 ratio!),
3. **`3,600` steps** (20% deeper than `v7`'s `3,000`, running in ONE single `~20 min` GPU slice via `codex-e2e-perf` `1.51x` speedup on `main 6a4a9150`!),
4. Plus a zero-retrain `--p-max-eval 256` H1/NP500 peak-cap check (`h1_gap_autopsy.md`: `P=160` drops `>29%` of H1 sqrt-intensity!),

does **`IsoFormer-E2E v9`** beat `E2E v7` cleanly across ALL 4 panels (`NP500 >= .645+`, `NP500 >=550 Da >= .625+`, `W1 strict >= .480+`, `disjoint_1713 >= .400+`, `H1 >= .220+`, `table_perm <= 0.095`) AND push `W1 strict oof_full >= .636+`?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- On `main 6a4a9150` (`codex-e2e-perf` `271 ms/step` + `~35 ms/step` for `fragment-energy-pathways` per `26476`): `~305–320 ms/step` -> `3,600` steps = **`~18.5–19.5 min` hot + `~1.5 min` warm compile/load = `~20–21 min`** (analytic floor `~15 min` at 85% GPU busy; limit `28m`, strictly `<= 30m`).
- Memory from `26476` & `E2E v7` (`26666`): peak anon `4.50 GiB`, peak VRAM `18.39–18.50 GiB` -> declare **`6.5G / 21.0G`** (`4` CPUs, Priority 2).
- Evals use `eval.py --also-norag-out --max-units 4` (`3–4x` faster): `w1` `5.0G / 15.0G` (`10m`), `transfer` (incl. `h1-k128-p256`) `5.0G / 20.0G` (`10m`), `perm` `5.0G / 18.0G` (`6m`), `read+fusion` `2.5G / 0G` (`6m`, tightened from `26697`'s `1.2G` peak).
- Submitted chain (snapshot `413f58ddde9c`, `HEAD affb2c18`, `dirty: false`): `fit=26764`, `w1=26766`, `transfer=26767`, `perm=26768`, `read+fusion=26769`.

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet` k=64, no-RAG):**
   - `table_perm <= 0.095` (strictly `<= 0.11`), `median_rho_r_iso <= 0.25`, `right >= .633+` (vs `v7 .6254`).
2. **All-4-Panel Standalone Upgrade Over `E2E v7`:**
   - **`NP500-K128 (500)`:** **`>= .642+`** (`>= 550 Da` lifting `>= +.020` over `v7`!, `norag >= .632+`).
   - **`W1 strict_2736`:** **`>= .478+`** (`disjoint_1713 >= .398+`, `exact_donor_1023 >= .610+` — restoring `v8`'s exact-donor regression cleanly!).
   - **`H1-K128 (154, 0% CE)`:** **`>= .218+`** (`heavy >= .175+`; `--p-max-eval 256` check `>= +.005` on `>160`-peak bags).
   - **`Held-Native (358)`:** `present_mrr25 >= .872`, `brier <= 0.160`, `native_joint_nll <= 0.930`.
3. **Hard Gate #1 — W1 Fusion Audit (`w1_fusion_audit.py`):**
   - `strict_2736`: `oof_full >= .635+` (vs `v7 .6334`), `full2q+25 >= .637+`, `oof_noprov >= .552+`.
   - `np_nonmember (97)`: `oof_full >= .760+`.
4. **Falsifiers:**
   - If `NP500` fails to beat `v7` (`.6341`) OR `W1 strict` drops below `.472`, then `native-gen-physics` clashes with `v7`'s `library_topology`/`omni_r_dropout` at `3,600` steps -> keep `v7` as Omni pillar and focus 100% on Pillar 2 (`TreeCrossFormer`).
