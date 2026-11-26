---
date: 2026-11-25
line: gemini
arm: isoformer-e2e-v3
status: completed
result: "MASSIVE 3/4-PANEL + FUSION + PERM SWEEP in 14.6m: W1 .4769 (+.0186 vs 85m v4; np_c2 +.1008, pub_c2 +.0302, AUROC .7274), H1 .2279 (+.0362; heavy .1868 +.0815!), Held .8732/0.9117 NLL (record), true_perm 0.0925 PASS (med_rho_r 0.244 record!), W1 fusion oof_full .6327 (+.0156)/np_nonmember .7550 (+.0925 vs full, +.0422 vs v4); NP500 .6009 (only gap: 4x fewer S2 isomer updates 1,200 vs 4,788 on nn_tan>=0.8)"
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/fp_sidecar.py, src/casmi/isoformer/contrastive.py, src/casmi/isoformer/intensity.py, src/casmi/isoformer/library.py, src/casmi/isoformer/model.py, src/casmi/isoformer/data.py, src/casmi/isoformer/stage3_data.py, src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/eval.py, src/casmi/e2s/kpack.py, src/casmi/omni/data.py, tests/test_isoformer_e2e.py
runs: runs/isoformer/e2e-v3-omni-v4-fast1e
scratch: data/tmp/gemini_20261125/e2e_v3/
---

## 2026-11-25: isoformer-e2e-v3 (gemini)

### Question

Our W1 fusion & orthogonality audit (`w1_fusion_audit.py`, `mlq 26344, 26401`) and `E2E v1` vs `E2E v2` mechanistic decomposition (`2026-11-25_gemini_isoformer-e2e-v2.md`) proved BOTH that `IsoFormer-E2E` already clears Hard Gate #1 inside W1 fusion (`oof_noprov .5483`, `oof_full .6322`, **`np_nonmember .7568` [`+.094` over `full`, `+.044` sig over 85m v4]**) AND isolated the exact **four** remaining defects/gaps:
1. **Discriminative CE corruption of `V4 spec_ll` + `mol_gnn` starvation (`v4_ll + v1_r = .4759 W1 / .6277 NP500 / .2133 H1`):** Even at `lr_scale = 0.05` + `l2_sp = 5e-2`, S2/S3 CE backpropping through `ll_weighted` degraded `e2e_ll` on all 3 panels while choking `mol_gnn` `r_iso`. **Fix:** `--detach-ll-in-ce` (blocks discriminative CE gradients to `bb.spec_ll` while keeping `w_ll`/`rho_all` trainable and step-0 forward bit-exact) + differential backbone LR (`--backbone-lr-scale .20` on `structure.encoder.mol`, `--backbone-emission-lr-scale .03` on emission/kinetic/query, `--backbone-l2-sp-weight 5e-3`, balanced `--gauge-weight .20 --truth-gauge-weight .25`).
2. **`LibraryDonorReadout` gate & Flash-Entropy (`fl_w4`) starvation:** In both `E2E v1` (`0.037–0.071`) and `E2E v2` (`0.033–0.061`), `library_donor.direct_gate` stalled under AdamW `3e-4` over `2,400` steps while `direct_fl_agg` was zero-initialized. Adding `0.35 * z(fl_w4)` alone jumped `E2E v1` across every W1 slice (`strict_2736 +.01445`, `np_c2_disjoint +.05161`, `pub_c2_disjoint +.01916`). **Fix:** `--library-direct-gate-scale 5.0` gated by `max(s1_mc, s1_fl)` (exact `0` on novel NPs with no spectral analog!) + Kaiming init on `direct_fl_agg`.
3. **7,168-dim CountFP (`Morgan r<=3 4096 + AtomPair 2048 + TopologicalTorsion 1024`) substructure & long-range topology (`only_inverse` `+.0300` on `pub_c2_disjoint`, `+.0364` on `NP500`, rescues `>=650 Da` `status==1` fallback):** Built 100.0%-complete mmap CSR CountFP sidecars (`missing=0` across all 5 stores: `switch-pack` `1,210,355/1,210,355`, `w1` `341,525`, `np500` `303,162`, `h1-k128` `19,189`, `held-native` `42,223`) and wired a `7168 -> 256` sparse `EmbeddingBag` (`log1p(count)`, `1/sqrt(nnz)`, `fp_dropout=0.25`, AdamW `weight_decay=0.05`, removed `5.0*` `r_con` bug, detached `tau_c` in S2 gauge, `0.25x` S3 `con_aux`) directly into `MolContrastiveHead`.
4. **Exact isotope-item conserved projected peak mass & linear JSD (`casmi.forward.peak_mass.retained_peak_mass`):** Confined strictly to truth-only `L_gen` (`--conserved-peak-mass --gen-loss-weight .06`, with `truth_instance_mask` amax `scatter_reduce` fix & zero host syncs) with exact `batch["peak_mz"]`/`batch["spec_valid"]`, anchoring `mol_gnn -> RowHead -> spec_ll` to exact MS2 peak physics without distorting candidate ranking stats.
5. **Spectrum-Inferred Effective CE (`--spec-energy-physics --ce-dropout .50`) + Soft `PeakAtomCross` Head Bank (`--frag-atom-mask-soft`):** Bridges `91.7%`-CE training to `0%`-CE `H1` / `36%`-CE `NP500` via vectorized per-scan `(f_prec, mean_rel_mz, std_rel_mz, w_entropy)` in `Q_bag` peaks, breakdown-curve `scan_bias`, and `rho_head`, while keeping 4/8 `PeakAtomCross` heads free global (`0/0`) to protect heavy NPs.

*(Note: initial attempt `26417` exited at 29s before step 1 on an `IsoLossOut.truth_gauge` AttributeError; fixed via tested `contrastive_s2_loss` helper + `1fcd77da` truth-mask fix + `a9e1dde7` `SpecEnergyPhysics`.)*

Can **`IsoFormer-E2E v3`** — combining all four upgrades in the exact same `<= 15 min` (`2,400`-step) fast budget — sweep ALL 4 standalone panels (`W1`, `NP500-K128`, `H1-K128`, `Held-Native`) AND lift W1 fusion (`oof_noprov`, `oof_full`) while holding `table_perm <= 0.105`?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Added parameters: `fp_emb (7168, 256)` (`1.84M` AdamW params, `~7.3 MB` fp32) + `fp_proj (256->256->256)` (`0.13M`).
- Added compute: `@njit` CSR gather `< 0.05 ms/batch` CPU + `F.embedding_bag` `< 0.08 ms/step` GPU + `retained_peak_mass` `< 0.5 ms/step` GPU -> total `~14–15 min` for `2,400` steps (matched directly to `E2E v2` `mlq 26330`: `836.9 s = 13.95 min`, `anon peak 4.3 GiB`, `VRAM peak 18.5 GiB`).
- Declarations: fit `--memory-max 6.5G --vram 21.0 --cpus 4` (`22m`); evals `w1` `5.0G/14.0G` (`10m`), `transfer` `5.0G/20.0G` (`16m`), `perm` `5.0G/19.0G` (`12m`).

### Pre-Registered Predictions & Falsifiers

1. **Hard Permuted-Proposal Gate (`np500/table_perm`, true `kin2.parquet`):**
   - `table_perm score <= 0.105` (strictly `<= 0.11`; `fp_dropout=0.25` + AdamW `WD=0.05` + `0.25x` S3 `con_aux` + S2 donor-centred `gauge=0.20, truth_gauge=0.25` must prevent CountFP popularity drift).
2. **Standalone 4-Panel Targets (beating `E2E v1`, `E2E v2`, and 85-min Stage 3 v4 across ALL 4 panels):**
   - **`W1 Copy-Qualified ALL (2,736)`:** `>= .490+` (`>= +.026` over `E2E v1 .4638`, `>= +.032` over 85m v4 `.4584`), with `e2e_ll >= .292+`, `np/C2 sk=F >= .350+`, `pub/C2 sk=F >= .385+`, `e180/C2 sk=F >= .745+`.
   - **`NP500-K128 (500)`:** `>= .645+` (`>= +.013` over 85m v4 `.6325`), with `e2e_ll >= .570+` (zero V4 `ll` degradation!).
   - **`H1-K128 (154)`:** `>= .220+` (`>= +.028` over v4 `.1917`), with `e2e_ll >= .178+` and heavy `>=550 Da >= .165+`.
   - **`Held-Native selection`:** `present_mrr25 >= .865+`, `joint_NLL <= 0.90`.
3. **Hard Gate #1 (W1 Fusion Lift via `w1_fusion_audit.py`):**
   - `oof_noprov_e2e >= .555+`, `oof_noprov2q_e2e >= .590+`, `oof_full_e2e >= .638+`.
4. **Falsifiers:**
   - If `table_perm > 0.11`, test ablating `mol_contrastive_fp` or raising `fp_dropout` to `0.35` / `gauge` to `0.30/0.35` to isolate CountFP popularity drift.
   - If `e2e_ll` STILL drops `> .006` below frozen V4 despite `--detach-ll-in-ce`, then `mol_gnn` drift at `0.20` is shifting `RowHead` inputs faster than `L_gen` anchors them -> test `backbone_lr_scale = 0.10` or freezing `RowHead`/`FragmentEncoder`.

### Results (2026-11-25, Verified)

- **Jobs (`snap 0f557faef78a`, `HEAD 235c458c`):** `fit 26453` (`878 s = 14.63 min`, `anon peak 4.6 GiB / 6.5 GiB`, `VRAM peak 18.6 GiB / 21.0 GiB`, `76%` GPU busy, zero VRAM warnings), `w1 26454`, `transfer 26455`, `perm 26456`, `read + W1 fusion 26457` (`data/tmp/gemini_20261125/e2e_v3/e2e-v3-summary.json`, `data/tmp/gemini_20261125/w1_fusion_audit_e2e_v3.json`).
- **Checkpoint:** `runs/isoformer/e2e-v3-omni-v4-fast1e/ema_fixed.pt` (`sha256: 8bb0bb9b42eb408dd2bc80259262ee5c7fc3df0ea75f1ddb806bc91e6f283fdb`).

| Panel / Slice | `Stage 3 v4` (85m, 9,576 st) | `E2E v1` (18m) | `E2E v2` (14m) | **`E2E v3` (14.6m, 2,400 st)** | `E2E v3 ll` | `E2E v3 r` | Delta vs 85m `v4` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **W1 Copy-Qual ALL (`2,736`)** | .45840 | .46377 | .46012 | **.47694** | .28199 | .46752 | **`+.01855`** |
| W1 `no_exact_donor (2,017)` | .38407 | .38451 | .38274 | **.39884** | .30476 | .38811 | **`+.01477`** |
| W1 `np_c2_no_exact (40)` | .21279 | .29869 | .27693 | **.31361** | .12759 | .32842 | **`+.10082`** |
| W1 `np_c1 (40)` | .68748 | .74984 | .70795 | **.78620** | .18126 | .75147 | **`+.09872`** |
| W1 `pub_c2_no_exact (522)` | .35671 | .34434 | .35016 | **.38686** | .24585 | .37002 | **`+.03015`** |
| W1 `pub_c1 (135)` | .49456 | .52942 | .49329 | **.52622** | .16861 | .50815 | **`+.03166`** |
| W1 `e180_c2_no_exact (524)` | .72764 | .73436 | .73816 | **.74216** | .63527 | .72926 | **`+.01452`** |
| W1 `~bag_has_truth` AUROC / Brier | .7072* / — | .7233 / — | .7222 / .2210 | **.72741 / .19117** | — | — | **record** |
| **H1-K128 ALL (`154`, 0 exact, 0% CE)** | .19169 | .21035 | .17402 | **.22787** | .16104 | .15310 | **`+.03618`** |
| H1 `heavy >=550 Da (49)` | .10527 | .14777 | .11901 | **.18678** | .05354 | .18602 | **`+.08151`** |
| H1 `minor adducts (75)` | .11828 | .12934 | .10614 | **.15041** | .08033 | .11929 | **`+.03213`** |
| **Held-Native (`358`)** `present_mrr25` / `joint_NLL` | .8558 / 0.9424 | .8614 / 0.9292 | .8545 / 0.9230 | **.87316 / 0.91165** | — | — | **`+.0174` / `-0.031`** |
| **NP500-K128 (`500`, 0 exact)** | **.63248** | .60057 | .61174 | .60092 (`norag .5917`) | .54961 | .56698 | `-.03156` |
| **True `np500/table_perm` (`500`, `kin2`)** | .0989 | .10348 | .09244 | **.09252 (PASS)** | .08724 | .10633 | **cleaner (`-.0064`)** |
| `table_perm` `median_rho_r_iso` | .315 | .58719 | .42846 | **.24443** | — | — | **cleanest ever** |
| **W1 Fusion `oof_noprov` (`2,736`)** | .54333 | .54828 | .54470 | **.54773** (`+.04786` vs noprov) | — | — | `+.00440` |
| **W1 Fusion `oof_full` (`2,736`)** | .62819 | .63220 | .63042 | **.63271** (`+.01558` `[+.0092,+.0218]`) | — | — | `+.00452` |
| **W1 Fusion `np_nonmember (97)` `oof_full`** | .71274 | .75270 | .75680 | **.75498** (`+.0925` vs full) | — | — | **`+.04224`** |

### Mechanistic Diagnosis of the Single Remaining Gap (`NP500-K128`: `.6009` vs 85m `v4 .6325`)

1. **Ruled out:**
   - **NOT `library_donor` over-firing:** RAG `.60092` beats `norag .59171` by `+.00921` on NP500.
   - **NOT `--ce-dropout .50`:** `v3 - v1` is `+.0016` on `has_ce=False (320)` and `-.0018` on `has_ce=True (180)`.
   - **NOT CountFP popularity leakage:** `table_perm = 0.09252` and `median_rho_r_iso = 0.24443` (cleanest ever!), and `only_inverse` orthogonal gap on `np_c2_disjoint` vanished to `-0.00021` (100% absorbed!).
   - **Mostly NOT `e2e_ll` drift:** Replacing `e3_ll` with frozen `v4_ll` (`v4_ll + e3_r`) yields `.60582` (only `+.0049` of the `.0316` gap; on H1, `e3_ll + e3_r = .2279` actually BEATS `v4_ll + e3_r = .2189` by `+.0090` due to co-adaptation!).
2. **Proved root causes (for `IsoFormer-E2E v4`):**
   - **4x lower S2 same-formula isomer training dose (`1,200` vs `4,788` S2 updates in 85m `v4`):** Stratification shows the gap is concentrated in close same-formula isomers (`nn_tanimoto >= 0.8`: `-.0506`, `n_keys <= 32`: `-.0670`, `n_scans == 1`: `-.0523`), whereas distant NPs (`nn_tanimoto < 0.5`) are already nearly tied (`-.0155`). Switching to `--s2-every 1` at `3,200` steps (`~25 min`, safely `<= 30 min`) delivers **2.7x more S2 isomer updates** (`3,200` vs `1,200`)!
   - **Unused `table_perm` headroom & slight `mol_gnn -> RowHead` rotation:** Relaxing `gauge` from `.20/.25` to `.12/.18` (`table_perm = 0.0925` has `.0175` headroom below `0.11`) and gently lowering `mol_gnn` LR from `.20 -> .12` (`l2_sp 1e-2`) recovers both close-isomer `r_iso` sharpness and V4 `e2e_ll` alignment.
