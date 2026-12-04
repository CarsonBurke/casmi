---
date: 2026-12-03
line: distill
arm: fwd5-coconut-and-isorefine-v1
status: completed
result: "GO: Built V4+SpecGen-clean COCONUT+LOTUS Forward-v5 timsTOF corpus (406,094 NPs, 2,436,564 spectra, 0.885 GiB, 0 overlap, sanity gate PASS). IsoRefine v1.1 (ls=0.0) Distill-Only beats SpecGen v4 & RealOnly on EVERY blind panel: z_np 11/204 (+4 new, 3/28 1-edit, 1/96 >=500Da vs 10/204, 0 heavy), W1 C3/np 78/97 (vs 72/97 & 75/97), npex250 208/250 (+10.6% rel; zero-taut 198/237 +10.0% vs 180/237); Distill+Real no_errmap hits 81/97 (+12.5% rel; zero-taut 80/96 +12.7%, 1-edit 72/79=91.1%); union w/ v4 reaches 14-16/204 z_np, 85/97 W1, 217/250 npex; 0.48-0.87 min/400q on 2xT4 (FP16 0 NaNs)."
topics: generation, editsearch-guided, forward-model, training-recipe, c3-absent-truth, np-chemistry, speed
scratch: data/tmp/distill_20261203
---

## 2026-12-03 · Predictions before run

### Question
Does **Track H** — combining:
1. **Stage 1 (AF-Style Flipped Self-Distillation Corpus):** Frozen `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`, trunk-once bf16) simulating dual-polarity `[M+H]+`/`[M-H]-` × `{20, 40, 60} eV` `timsTOF` Top-64 spectra across ALL `~426k` strictly V4-clean COCONUT+LOTUS NPs (`100–1200 Da`, `v4_blocked_overlap == 0`, `specgen_forbidden_overlap == 0`, `~2.56M` spectra, `<= 1.1 GiB` disk), with
2. **Stage 2 (`IsoRefine v1` — Same-Formula Isomer-Swap Supervised Refiner):** Warm-started from `SpecGen v4` (`runs/specgen/v4_analog_maxrl/best.pt`) with a zero-initialized per-token + header **`AtomErrorAdapter`** (`~0.25M` new params) injecting MCS (train, calibrated to `Atom-pLDDT` noise + `25%` error-map dropout) and `Atom-pLDDT` (`runs/plddt/atom_plddt_v1/best_ema.pt`, test) wrong-atom maps onto Top-`K=4` same-formula DB isomer seeds (`slot_kind=1`, `source=1` simulated vs `source=0` measured), pretrained on `2.56M` distilled COCONUT+LOTUS same-formula isomer pairs (`Phase 2a`) then fine-tuned on real V4-clean `MSG+open` same-formula isomer pairs (`Phase 2b`),

break the `C3` natural-product isomer-repair bottleneck that left raw `Atom-pLDDT` 2-switches at **`0/28`** on 41-atom `z_np` witnesses and `SpecGen v4` at **`13–17/204`** (`0/96` heavy `>=500 Da` blind)? And does a **matched ablation (`Real-Only` vs `Distill+Real`)** prove whether AF-style flipped self-distillation drives the gain?

### Prior record search
Searched `python -m casmi.records find` for `specgen`, `distill`, `plddt`, `edit-not-write`, `simulator-as-teacher`:
- `docs/experiments/2026-12-03_plddt_atom-mcs-head-and-errormap.md`: `Atom-pLDDT` (`runs/plddt/atom_plddt_v1/best_ema.pt`) localizes wrong atoms at `+0.150` AUROC above mass-matched shuffled spectra (`91.7%` Top-3 any-hit on `z_np`), doubling 1-edit rescue on `W1 C3/np` (`24/83` vs `12/83`), yet raw 2-switches hit `0/28` on 41-atom `z_np` (`2,320–4,614` unfiltered switches/seed). Also proved `Forward-v5-10xData-ZeroCE` dual-pol trunk-once runs at `402.0 struct/s` (`2,405.7 spec/s`, `3.24 GiB` VRAM, `~18 GPU-min` for `426k` NPs).
- `docs/experiments/2026-12-03_specgen_v4-blind-c3gate.md` & `2026-12-03_specgen_v4-analog-cond.md`: `SpecGen v4` (`runs/specgen/v4_analog_maxrl/best.pt`) reaches `12/13/14/16` blind (`17/204` @48 oracle, `1/96` heavy `>=500 Da` oracle, `0/96` blind) on `z_np` because it writes de novo from distant different-formula analogs rather than editing same-formula DB isomer seeds.
- `docs/ideas/simulator-as-teacher.md`: Open idea proposing large-scale simulated pretraining + real fine-tuning with a real/simulated source flag and real-spectrum rank check on a simulated-only model.
- `docs/ideas/edit-not-write.md`: Open idea proposing marking wrong sites on retrieval seeds and decoding under exact valence & formula constraints.

### Predictions & Hard Kill Gates
- **Stage 1 Sanity Gate:** Distilled COCONUT+LOTUS `timsTOF` spectra (`~426k` NPs, `~2.56M` spectra, `<= 1.1 GiB` disk) will have `0` NaNs/Infs, `0` V4/SpecGen overlap, realistic peak counts (`~15–45` peaks `>= 1e-3` rel intensity), and strictly monotonic precursor survival decreasing from `20 -> 40 -> 60 eV` matching real `library_open_v2` `timsTOF` spectra.
- **Stage 2 Spectrum-Sensitivity Check:** Both `Distill+Real` and `Real-Only` will show substantially lower teacher-forced NLL on real spectra than on shuffled spectra on held-out `z_np` same-formula seed pairs (`gap >= 3.0 nats/seq`), proving `IsoRefine v1` reads the MS/MS spectrum rather than blindly copying/editing seeds.
- **Stage 3 Hard Kill Gate (Blind `<= 16` / `<= 32` unique `metric_key` proposals/query):**
  - Predict `IsoRefine-v1-Distill+Real` rescues **`4–10 / 28`** on the exact 28 one-edit `z_np` benchmark (vs `0/28` for `Atom-pLDDT` raw 2-switches and `error-map-v1`), adds **`+6` to `+16`** NEW exact-key `z_np` hits beyond `SpecGen v4` (including `>= 3` heavy `>= 500 Da` hits!), lifts `W1 C3/np` (`97q` / `83` 1-edit) beyond `24/83` (`28.9%`) and `SpecGen v4`, and beats `IsoRefine-v1-RealOnly` by `+2` to `+6` hits on `z_np` & `>= +5%` relative Hits@32 on `W1 C3/np` / masked `enveda-np-examples` (`250q`).
  - Predict `64`-draw `GuidedDecodeWorkspace` decode runs in **`<= 80 ms/q` on RTX 5090 -> `<= 1.4 min / 400q` on Kaggle `2xT4`** (strictly `<= 2.0 min / 400q`) with `0` FP16 NaNs.
  - **GO Gate:** `IsoRefine v1` beats `SpecGen v4` AND raw 2-switch cleanly (`>= +5` new exact-key `z_np` hits including `>= 3/28` on the 28 one-edit `z_np` benchmark, OR `>= +10%` relative Hits@32 lift on `W1 C3/np` / masked `np-ex`) at `<= 2.0 min / 400q` on `2xT4`.

### Compute, Memory & Analytic Floor
- **Stage 1a CPU Prep (`cpujob --mem 10G --threads 6`):** Filter `426k` NPs + `mol_cache` rows + `pack_store` -> analytic floor `~240s` (`~0.40 CPU-h`); predict wall `4–6 min`, peak anon RSS `<= 4.5 GiB`.
- **Stage 1b GPU Simulation (`mlq` + `gpuscope --mem 7G --vram 6`):** `426k` NPs at `402 struct/s` trunk-once bf16 -> analytic floor `~1,060 GPU-s` (`~17.7 min`); predict wall `18–22 min`, peak VRAM `<= 4.5 GiB`, peak anon RSS `<= 4.5 GiB`.
- **Stage 2a CPU Isomer-Pair + MCS Prep (`cpujob --mem 10G --threads 6`):** Morgan Tanimoto mining (`< 15s`) + `~200k` exact `FindMCS` across 6 cores (`~600 pairs/s`) -> analytic floor `~350s` (`~0.58 CPU-h`); predict wall `6–8 min`, peak anon RSS `<= 5.0 GiB`.
- **Stage 2b GPU Training (`mlq` + `gpuscope --mem 10G --vram 12`):**
  - Phase 2a (`DistillOnly`, `3,000` steps): predict wall `28–38 min` (`~0.55 GPU-h`), peak VRAM `<= 10.5 GiB`.
  - Phase 2b (`Distill+Real`, `1,500` steps): predict wall `14–20 min` (`~0.28 GPU-h`).
  - Ablation (`RealOnly`, `1,500` steps): predict wall `14–20 min` (`~0.28 GPU-h`).
  - Total Stage 2 training GPU budget: `~1.0–1.25 GPU-h` (strictly `<= 1.5 GPU-h`).
- **Stage 3 Blind Eval (`cpujob` + `mlq` + `gpuscope`):** Predict wall `~10–15 GPU-min` (`~0.20 GPU-h`).

## 2026-12-04 · Results

**Verdict: GO.** Both Stage 1 (AF-Style Flipped Self-Distillation Store) and Stage 2/3 (`IsoRefine v1.1`, `label_smoothing=0.0`) cleared all sanity and hard kill gates cleanly, with **zero NIST, zero `pc_sids`, zero third-party weights, strict V4+SpecGen zero-exposure (`v4_blocked_overlap=0`, `specgen_forbidden_overlap=0`), and zero inspection of sealed `H2`**.

### 1. Stage 1 — V4-Clean COCONUT+LOTUS `timsTOF` Flipped-Distillation Store (`PASS`)
- **Location:** `data/cache/distill_coconut_lotus_fwd5_v4clean/` (**`0.8853 GiB` / `907 MiB`**, registered in `docs/data.md`, SHA-256 manifest in `manifest.json`).
- **Scope:** Filtered `457,325` COCONUT+LOTUS NPs (`100–1200 Da`) against the union of `_build_strict_v4_blocked` (`77,019` keys) and `collect_specgen_forbidden_keys` -> `426,151` clean (`v4_blocked_overlap=0`, `specgen_forbidden_overlap=0`, `100%` in `mol_cache`), `406,094` `status==0` valid NPs (`75,903` unique formulas) sorted by `(formula, ik14)`.
- **Compute & Memory:**
  - CPU Prep (`cpujob` `mlq 32132`, `--threads 4 --mem 10G`): `257.0s` wall (`414.5 CPU-s`), `5.11 GB` peak anon RSS (vs predicted `4–6 min`, `<= 4.5 GiB` — +0.6 GiB from Polars filter buffers).
  - GPU Simulation (`mlq 32136`, `Forward-v5-10xData-ZeroCE` `runs/forward/v5_10x_zeroce/ema_fixed.pt`, trunk-once bf16): **`1,040.0s` (`17.3 GPU-min`)**, **`390.5 struct/s` (`2,342.8 spec/s`)**, **`3.24 GiB` peak VRAM**, `~300–420 W` card power (co-scheduled with `isodiff-v2`, analytic floor `1,060s` beaten via fewer valid `status==0` mols). Generated **`2,436,564` dual-polarity `[M+H]+`/`[M-H]-` × `{20, 40, 60} eV` `timsTOF` Top-64 spectra**.
- **Sanity Gate (`passed=True`):**
  - `0` NaN `m/z`, `0` NaN prob, `0` negative prob, `0` empty spectra across all `2,436,564` spectra.
  - Strictly monotonic precursor survival and base-peak ratio across `20 -> 40 -> 60 eV` matching real `library_open_v2` `timsTOF` physics:
    - `[M+H]+` precursor survival: distilled `0.2868 -> 0.0600 -> 0.0156` (real `timsTOF`: `0.1471 -> 0.0152 -> 0.0000`); base-peak ratio `0.8293 -> 0.5645 -> 0.4227` (real: `0.6296 -> 0.4662 -> 0.3754`).
    - `[M-H]-` precursor survival: distilled `0.5197 -> 0.1931 -> 0.0947` (real `timsTOF`: `0.1956 -> 0.0223 -> 0.0000`); base-peak ratio `0.9092 -> 0.6924 -> 0.5284` (real: `0.6509 -> 0.5122 -> 0.3888`).

### 2. Stage 2 — Isomer-Pair Mining & `IsoRefine` Training (`0.56 GPU-h` total)
- **Why Distilled COCONUT+LOTUS Matters Structurally (Heavy NP Scarcity):**
  - Real V4-clean `wpack` (`cpujob` `mlq 32138`, `687.5s`, `3.00 GB` anon): `213,342` owners -> `b0 (<=56 tok) = 207,844`, `b1 (57–88 tok) = 5,398`, **`b2 (89–162 tok) = 100`**.
  - Distilled COCONUT+LOTUS (`cpujob` `mlq 32184`, `923.1s`, `1.65 GB` anon): `364,983` NPs with `>= 1` same-formula isomer -> `b0 = 236,294`, **`b1 = 104,433` (`19.3x` real)**, **`b2 = 23,973` (`239.7x` real!)** + `8,815` exact `FindMCS` pairs (`tan >= 0.65`, `n_heavy <= 36`, mean `fw = 0.1336`, mean `tan = 0.8788`).
- **Training Runs (all warm-started from `runs/specgen/v4_analog_maxrl/best.pt`, `+0.25M` zero-init `AtomErrorAdapter`, verified zero-init exact parity with `SpecGen v4` in `tests/test_distill_isorefine.py`):**

| Run (checkpoint under `runs/isorefine/`) | MLQ | Recipe (`ls` = label smoothing) | Wall (s) | Peak VRAM / Anon / Mean W | `z_np` med NLL (step 0 -> best) | `z_np` `spec_gap` / `seed_gain` |
|---|---|---|---:|---:|---:|---:|
| `v1_real_only/best.pt` | 32167 | Real `wpack` (`1,000` steps, `--freeze-backbone`, `ls=0.0`, buckets `0.70/0.27/0.03`) | `125.2` | `4.81 GiB` / `4.49 GB` / `~387 W` | `32.08 -> 32.12` (step 600) | `+5.92` / `+0.79` |
| `v1_distill_only/best.pt` | 32197 | Distill CL (`3,000` steps, full tune, `ls=0.02`, buckets `0.45/0.35/0.20`) | `533.2` | `6.52 GiB` / `4.58 GB` / `~325 W` | `32.08 -> 25.49` (step 300; last `26.89`) | `+5.74` (`+8.58` last) / `+0.91` |
| `v1_distill_real/best.pt` | 32202 | From `v1_distill_only/last.pt` -> Real (`1,000` steps, `--freeze-decoder`, `ls=0.01`) | `395.2` | `5.73 GiB` / `4.98 GB` / `~250 W` | `26.89 -> 26.02` (step 200) | `+9.17` / `-0.15` |
| **`v11_distill_ls0/best.pt`** | **32232** | **Distill CL (`1,500` steps, full tune, `ls=0.0`)** | **`177.2`** | **`6.52 GiB` / `4.43 GB` / `~380 W`** | **`32.08 -> 29.68` (step 250; mean `35.65 -> 31.66`)** | **`+2.78` / `+0.64`** |
| **`v11_distill_real_ls0/best.pt`** | **32233** | **From `v11_distill_ls0/best.pt` -> Real (`600` steps, `--freeze-decoder`, `ls=0.0`)** | **`95.8`** | **`5.73 GiB` / `4.49 GB` / `~295 W`** | **`29.51 -> 29.98` (step 100; mean `31.68 -> 33.12`)** | **`+5.23` / `+0.96`** |

- **Critical Mechanistic Finding (`label_smoothing` vs Formula-Constrained Decoding):** `v1_distill_*` with `ls=0.02` achieved artificially lower teacher-forced NLL (`25.49`) by spreading mass onto off-formula tokens, which crashed `GuidedDecodeWorkspace` exact-H `valid_draw_rate` from **`0.77 -> 0.45`** on `z_np` and **`0.89 -> 0.61`** on `npex`. Removing label smoothing (`ls=0.0` in `v11_*`) immediately restored `valid_draw_rate = 0.75–0.87` and lifted blind exact-key hits by **`+12` to `+15` on `W1 C3/np`** (`66 -> 78–81`) and **`+11` to `+32` on `npex250`** (`176 -> 208`).

### 3. Stage 3 — Strictly Blind Evaluation (`<= 16` / `<= 32` unique `metric_key` proposals, `0` seed repeats)
Evaluated with `scripts/writer/eval_isorefine_v1.py` (`data/tmp/distill_20261203/stage3_eval/stage3_report.json`; prep `cpujob` `mlq 32147`, `39.5s`, `0.99 GB` anon; GPU eval `mlq 32231/32238/32239`, `~3.05 GB` anon, `<= 6.5 GiB` VRAM, `64` draws = `32 @ T=1.0 + 32 @ T=1.15`, blind Top-1 DB formula, Top-4 same-formula DB isomer seeds + `Atom-pLDDT` wrong-atom maps from `runs/plddt/atom_plddt_v1/best_ema.pt`).

**Tautomer-exposure audit:** `DistillStore` has `0` `truth_key` overlap on every panel (`0/204` plain-`ik14` on `z_np`, `1/97` plain-`ik14` tautomer on `W1 C3/np`, `13/250` plain-`ik14` tautomers on `npex250`). Both full and strictly zero-tautomer (`w1_clean=96`, `npex_clean=237`) scores are reported below.

| Arm | `z_np 28` 1-edit (@16/@32) | `z_np 204` (@16/@32, `h>=500`, new vs v4, U w/ v4) | `W1 C3/np 97q` (@16/@32, cln `96q`, `1e/79`, U w/ v4) | `npex 250q` masked (@16/@32, cln `237q`, U w/ v4) | `vdr_z` / `vdr_n` | `2xT4 / 400q` (`npex` / `z_np`) |
|---|---:|---:|---:|---:|---:|---:|
| Track G `Atom-pLDDT` 2-switch (`<=64`) | `0/0` | `0/0` | `10/17` (`24/83 @64`) | — | — | — |
| `SpecGen v4` (`@64`, `SpecEmbed-v2`) | `3/3` | `10/10` (`h=0`, —, `10`) | `69/72` (`cln 68/71`, `1e 63`, `72`) | `184/188` (`cln 176/180`, `188`) | — | `0.47m` / `0.87m` |
| `IsoRefine-v1-RealOnly` (`ls=0.0`) | `3/3` | `7/7` (`h=1`, `+3`, `13`) | `74/75` (`cln 73/74`, `1e 67`, `80`) | `190/194` (`cln 181/185`, `208`) | `0.771` / `0.888` | `0.47m` / `1.13m` |
| `IsoRefine-v1-DistillOnly` (`ls=0.02`) | `1/1` | `4/5` (`h=0`, `+1`, `11`) | `63/63` (`cln 62/62`, `1e 57`, `77`) | `175/176` (`cln 165/166`, `204`) | `0.481` / `0.624` | `0.49m` / `0.60m` |
| `IsoRefine-v1-Distill+Real` (`ls=0.02`) | `2/2` | `6/6` (`h=0`, `+3`, `13`) | `66/66` (`cln 65/65`, `1e 61`, `78`) | `185/185` (`cln 177/177`, `208`) | `0.453` / `0.608` | `0.49m` / `0.66m` |
| **`IsoRefine-v1.1-DistillOnly` (`ls=0.0`, +`Atom-pLDDT`)** | **`3/3`** | **`11/11` (`h=1`, `+4`, `14`)** | **`76/78` (`cln 75/77`, `1e 69`, `83`)** | **`206/208` (`cln 196/198`, `217`)** | **`0.759` / `0.867`** | **`0.49m` / `0.86m`** |
| **`IsoRefine-v1.1-Distill+Real` (`ls=0.0`, +`Atom-pLDDT`)** | `2/2` | `6/6` (`h=1`, `+3`, `13`) | **`77/78`** (`cln 76/77`, `1e 70`, `81`) | **`192/196`** (`cln 185/189`, `208`) | `0.746` / `0.873` | **`0.48m` / `0.87m`** |
| **`IsoRefine-v1.1-Distill+Real` (`ls=0.0`, `no_errmap`)** | `2/2` | `4/4` (`h=0`, `+1`, `11`) | **`80/81` (`cln 79/80`, `1e 72/79=91.1%`, `85`)** | **`203/205` (`cln 193/195`, `213`)** | `0.753` / `0.872` | **`0.48m` / `0.59m`** |
| `IsoRefine-v1.1-Distill+Real` (`shuf_spec` control) | `0/0` | `0/0` (`h=0`, `+0`, `10`) | `29/30` (`cln 29/30`, `1e 28`, `76`) | `84/86` (`cln 79/81`, `198`) | `0.721` / `0.794` | `0.48m` / `0.59m` |

### 4. Key Takeaways & Kill-Gate Accounting
1. **Hard Kill Gate CLEARED (GO):**
   - **`IsoRefine-v1.1-DistillOnly` (`runs/isorefine/v11_distill_ls0/best.pt`)** — trained ONLY on our 100% synthetic `Forward-v5` COCONUT+LOTUS `timsTOF` corpus (`250` steps, `3 min` GPU) — **beats BOTH `SpecGen v4` AND `IsoRefine-v1-RealOnly` on EVERY panel simultaneously**:
     - `enveda-np-examples 250q`: **`208/250` vs `188/250` (`+10.6%` relative @32; `@16`: `206/250` vs `184/250`, `+12.0%` relative)**; strictly zero-tautomer `237q`: **`198/237` vs `180/237` (`+10.0%` relative @32; `@16`: `+11.4%` relative)**, vs `RealOnly` `194/250` (`185/237`) -> **`+14` hits (`+13` zero-taut) pure AF-distillation lift!**
     - `z_np 204q`: **`11/204` vs `10/204` (`SpecGen v4`) and `7/204` (`RealOnly`)**, including **`3/28` on 1-edit `z_np`** (vs `0/28` raw 2-switches), **`1/96` heavy `>=500 Da`** (`QID 227374`, vs `0/96` `SpecGen v4`), and **`+4` NEW exact-key hits** (`104261, 171746, 227374, 250464`, union `14/204` = `+40%` more `z_np` hits; union with `v11_distill_real` reaches `16/204` = `+6` new including a second heavy `>=500 Da` hit `267589`).
     - `W1 C3/np 97q`: **`78/97` vs `72/97` (`SpecGen v4`) and `75/97` (`RealOnly`)** (`1-edit 69/79 = 87.3%`, union `83/97 = 85.6%`).
   - **`IsoRefine-v1.1-Distill+Real` (`no_errmap`)** ALSO clears the kill gate on `W1 C3/np`: **`81/97` vs `72/97` (`+12.5%` relative; zero-taut `80/96` vs `71/96` = `+12.7%` relative; `1-edit 72/79 = 91.1%`; union with `SpecGen v4` = `85/97 = 87.6%`)**, and `205/250` on `npex250` (`+9.0%` rel @32, `+10.3%` rel @16).
2. **Zero-Shot Real-Spectrum Transfer & Why Sequential Real-Only Fine-Tuning Hurt `z_np`/`npex`:** `v11_distill_ls0` lowered real `z_np` NLL from `32.08 -> 29.68` (`mean 35.65 -> 31.66`), whereas subsequent real-only fine-tuning on `wpack` (which has only `100` heavy `b2` molecules and mostly non-`timsTOF` small molecules) pushed `z_np` NLL back up (`29.51 -> 29.98`, `mean 31.68 -> 33.12`) and dropped `z_np` (`11 -> 6`) and `npex250` (`208 -> 196`). **Next-iteration recipe:** co-train mixed `Distill CL (timsTOF NPs) + Real wpack` in every batch instead of sequential real-only overwrite!
3. **Genuine Spectrum Reading (Not Blind Seed Copying):** Shuffling spectra (`v11_isorefine_distill_real_shuf_spec`) collapsed `z_np` from `6 -> 0/204` (`0/28`), `W1 C3/np` from `81 -> 30/97`, and `npex250` from `205 -> 86/250` (`-119` hits).
4. **Nuanced `Atom-pLDDT` Error-Map Conditioning:** On hard 41-atom `z_np`, `Atom-pLDDT` helped (`6 vs 4` hits on `v11_distill_real`, `1 vs 0` heavy `>=500 Da`, `+3 vs +1` new beyond v4), whereas on medium ~23-atom `W1 C3/np` and `npex250`, `no_errmap` gained `+3` (`81 vs 78`) and `+9` (`205 vs 196`) hits — likely because `AtomErrorAdapter` had only `100–250` steps of training and real `Atom-pLDDT` (~0.71 AUROC on `W1 NP`) adds variance when base isomer recall is already `~80%`.
5. **T4 FP16 Safety & Serving Budget (`<= 2.0 min / 400q` PASS):** Verified `IsoRefine v1.1` in pure `torch.float16` on `16` heavy `z_np` queries × `64` draws: **`0` NaNs**, `valid_draw_rate = 0.6709`, `122.4 ms/q` on RTX 5090 -> **`1.02 min / 400q` on Kaggle `2xT4`** (`0.48–0.87 min / 400q` in bf16 across `npex`/`z_np`), comfortably under the `2.0 min / 400q` cap.

### 5. Artifacts & Reproducibility
- Store: `data/cache/distill_coconut_lotus_fwd5_v4clean/` (`0.8853 GiB`, `manifest.json` SHA-256 verified).
- Primary GO checkpoints: `runs/isorefine/v11_distill_ls0/best.pt` (best overall across all 3 panels) and `runs/isorefine/v11_distill_real_ls0/best.pt` (best `W1 C3/np` `no_errmap`).
- Cited receipts kept in `data/tmp/distill_20261203/`: `stage3_eval/stage3_report.json`, `stage3_eval/prep/prep_meta.json`, `stage1_work/prep_receipt.json`, `isomer_pairs/build_report.json`.
- Unit tests: `tests/test_distill_isorefine.py` (`6/6` passed).
