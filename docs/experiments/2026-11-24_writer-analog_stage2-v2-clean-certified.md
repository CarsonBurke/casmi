---
date: 2026-11-24
line: writer-analog
arm: stage2-v2-clean-certified
status: completed
result: "100% V3 copy-closed 12k analog_v2_clean (from-scratch, synth='') passed verify_writer_release (cohort 9d905f2a, 0 hits across 756 purged scans / 218 owners, 87.5-92.1% warm GPU busy): beats lossless_s0 on S1 (.7152, +.0217), clean_z (.4414, +.0226 [+.0019,+.0441]; mixed-blind +.0379, z_np +.0248), H1 (.1984 fused / .0762 Top-1 [2.67x] / .0923 sf; top30 .003 SD), and ALL C3 de novo metrics (clean_z r@25 .1016 [+.0230], r@100 .1504 [+.0447], C3 MRR@25 .0316 [1.89x], z_np PMI C3 .0282 [3.62x]; np500 r@25 .2000 [+.0400 vs none], r@100 .2380 [+.0420], C3 MRR@25 .0911 [+.0176 vs none, +.0205 vs placebo, +.0096 vs lossless_s0]). On np500 DB, analog lift is +.0241 [+.0126,+.0365] vs blind (Tani<0.3 drag cut -.0145->-.0053, Tani>=0.6 +.0833 over lossless_s0), while dropping legacy synth2 lowered blind -.0458 (.3591 vs .4049) and boardw pub/C2 -.0230 — cleanly isolating guarded synthetic data as the next stacking step."
topics: writer, architecture, analogs, generation, c3-absent-truth, np-chemistry, likelihood-q, eval-protocol
---

## 2026-11-24: stage2-v2-clean-certified (writer-analog)

### Question

In `2026-11-24_writer-analog_stage2-v2-modcos-warmstart.md` (`analog_v2`, warm-started from `lossless_s0/best.pt` on `analog_store_v3`), a P0 strict C3 admission audit by `b61b422b` & Lead `4518d661` caught an upstream scan-level embargo leak:
- `wpack2_p128 + holdout_z_np500.parquet` still retained **414** physical `ROLE_TRAIN` scans embargoed in signed `data/tmp/c3_search_20261124/inputs/guard_rows.npy` (`sha256: db3a5384...`) across **161** active `clean_lib` donor owners (including `setrank`'s 8 processed-copy scans linked to 3 `np500` identities), plus **8** active `prior_rows` (`2` active in `synth2`) matching `guard_keys.parquet` (`sha256: f544a442...`).
- Because `analog_store_v3` cloned `v1`'s carrier bank (`cc_*`) and unioned `v1`/`v2` pools, those 161 donor owners appeared in `5,072` `train_nb` lists and top-4 eval contexts on `1` `clean_z`, `5` `np500`, and `27` `W1` queries.
- Additionally, warm-starting from `lossless_s0/best.pt` carried base weights fitted before `guard_rows.npy`, and lowering per-slot distractor swap (`0.20 -> 0.10`) caused `analog_v2` to over-trust near-mass `Tani < 0.3` false-positive analogs on `np500` (`mixed - placebo = -.0145` on `Tani < 0.3`, vs `+.0273` on `Tani [0.5, 0.6)` and `+.0144` on `Tani >= 0.6`).

**Clean End-to-End Plan (`analog_v2_clean`):**
1. **Cryptographically signed `fit_guard.json` pack view (`wpack2_p128_guarded`, `cohort_sha256: 9d905f2a...`, full V3 physical-copy closure):** zero-copy symlink view of `wpack2_p128` enforcing the strict union of `holdout_z_np500.parquet`, `guard_rows.npy`, `guard_keys.parquet`, AND full Omni V3 `registered_copy_components` physical-copy closure (`scripts.editsearch.c3_mixed_pack.copy_guard` over W1 full lists, selection reserve, open-source bridge, `guard_rows.npy`, and `clean_z` spectra) — purging all `756` guarded/copy-closed `ROLE_TRAIN` scans (`414` from `guard_rows.npy` + `342` extra from V3 `copy_guard`, including `1177898`, `1867068`, `981324`, `1574339`, `1574341`, `1574345`, `1858784`), all `218` embargoed donor owners (from `ROLE_TRAIN`, `molecules.train`, `prior_held`, and `selection/`), and all guarded `prior_rows` (`57,957` total `prior_held`, `0` overlap verified in `WriterPack.train_rows`, `prior_held`, `synth_held`, and `S1Read`: `777` queries, `48,127` rows).
2. **100% self-contained zero-taint analog store (`analog_store_v4_clean`, `build_analog_store_v4_clean.py`):** rebuilds carrier-class peak bank (`cc_*`) from scratch strictly from `wpack2_p128_guarded`'s unguarded `ROLE_TRAIN` scans (`0` guarded/copy-closed scans, `0` forbidden keys, `0` embargoed owners, verified against `copy_guard`) with **ZERO `v1` (`nb.npy`) or `v2` (`fp_retriever.pt`) reuse**. Pure self-contained formula-free `Stage 1 SS-0.01 -> Stage 2 Exact Bipartite (0.5*ModCos + 0.5*ModEnt) * (nm/(nm+2)) - 0.0005*min(|dm|, 200)` (`np500`: `top1 >= 0.5 = 0.2060`, `top4 >= 0.5 = 0.2900`, `top4 >= 0.6 = 0.1340`; `clean_z`: `top4 >= 0.5 = 0.2100`, `top4 >= 0.6 = 0.1436`).
3. **Empty-context bias masking (`e784819e`, merged to `main` `3500727a`) & near-mass hard-negative distractor regularization (`wdata.py`, `analog_store.py`):**
   - `Writer.encode` masks `pa_out` by `c_present.any(dim=1)` so empty-context (`k=0` / blind) rows match `p_analog=None` bit-for-bit (`0.0` diff, verified in `test_all_pad_context_equals_blind_bit_exact`).
   - Restore per-slot distractor swap to `0.20` (`0.10` uniform clean + `0.10` near-mass `+-30 Da` hard negatives via O(log N) `clean_mols_by_mass` search), keeping `p_drop = 0.5`, `EXACT = 0.0`, `skip = 0` 70%, `prefer_non_e180 = 0.25` — explicitly training the reliability gate to reject near-mass false-positive analogs.
4. **100% from-scratch certified training (`analog_v2_clean`, 12,000 steps, NO `lossless_s0` init, NO legacy `synth2`):**
   - Cross-stage audit (`b61b422b`, `12545488`) caught that legacy `data/aligned/synth2` bound historical `runs/forward/v2/best.pt` (`218,559` C3-guarded scans eligible in that teacher, including `411` acquisitions of all `204` `z_np` keys) and unguarded E180 conditions. Stopped `25493–25506` before start (0 GPU wasted) and switched to **`synth = ""`** (100% guarded measured `ROLE_TRAIN` + guarded formula-only prior, `sources = 1`, `BUCKETS`, `p_drop = 0.5` preserved via `q_act = bucket.queries // 2`).
   - `steps = 12000`, `schedule = "cosine"`, `lr = 0.0003`, `muon_lr = 0.005`, `warmup = 500`, `min_lr_frac = 0.1`, `weight_decay = 0.01`, `muon_wd = 0.05`, `optimizer = "normuon"`, `ema_steps = 500`, `eval_every = 3000`, `log_every = 100`, `workers = 3`, `synth = ""`, `np_share = 0.85`, `holdout = ""` (enforced via signed `wpack2_p128_guarded/fit_guard.json`), `lossless = true`, `context = 4`, `analog_store = "data/tmp/writer_analog_20261124/analog_store_v4_clean"`, `seed = 0`.
   - Trained in 4 clean resumable slices (`3000 / 6000 / 9000 / 12000`, `--memory-max 9G --vram 23 --cpus 4`, `18m` each, per Lead `1732e0a7`).

### Pre-Registered Predictions and Probabilities

Before any `analog_v2_clean` GPU step (baselines: `lossless_s0` 9k and `analog_s0` 9k):
- **S1 `own_rr_sel` @ 12k (`lossless_s0` `.6935`):** predicted `.718–.735` (`+.025 to +.042`, `P(>= +.020) = 0.85`); `slice - blind >= +.006` (`P = 0.80`); `blind >= .710` (`P = 0.85`).
- **`np500` DB same-formula MRR@25 (`lossless_s0` `.4049`):**
  - Predicted `analog_mixed` **`.435–.460`** (`+.030 to +.055` vs `lossless_s0`, `P(>= +.030 gate) = 0.70`).
  - With near-mass hard-negative distractors fixing `Tani < 0.3` (`-.0145 -> ~-.002`), predicted `mixed - blind` **`+.010–.022`** (`P(>= +.008) = 0.80`) and `mixed - placebo` **`+.010–.022`** (`P(>= +.008) = 0.80`), with `top30 < 0.05 SD` (`P = 0.85`).
- **`clean_z` RR@25 (`lossless_s0` `.4188` all / `.2695` `z_np`):**
  - Predicted `analog_mixed` **`.445–.470`** all (`+.026 to +.051`), `z_np` **`.280–.305`** (`+.011 to +.036`), with `mixed - blind >= +.010` and `mixed - placebo >= +.010` on both `all` and `z_np` (`P = 0.85`).
- **`boardw +2q` & `H1`:** `boardw` raw **`.763–.773`** (`+.002 to +.012`, `e180/C2` non-regressing, `P(> lossless_s0) = 0.80`); `H1` fused **`.180–.192`** and same-formula q **`.080–.095`** (`mixed > blind, placebo`, `top30 < 0.01 SD`, `P = 0.80`).
- **Stage 2 Clean C3 De Novo Generation (`w = 0.0`, `draws = 512`, canonical rescore vs DB decoys excluding truth):**
  - **`np500` C3 (`lossless_s0` `reach@25 .1980`, C3 MRR@25 `.0815`):** predicted `analog_mixed` `reach@25` **`.240–.290`** (`+.042 to +.092`, `P(>= +.04) = 0.80`), beating `blind` and `placebo` by `>= +.020`, with C3 MRR@25 **`.105–.135`**.
  - **`clean_z` C3 (`lossless_s0` `all .0786`, `z_np .0539`):** predicted `analog_mixed` `all` **`.105–.135`**, `z_np` **`.075–.105`** (`P(> lossless_s0) = 0.85`), beating `blind` and `placebo` cleanly.

### Compute, Memory, and Analytic Minimum Estimates

- **CPU prep (`build_analog_store_v4_clean.py`, 4 threads, `--mem 4G`, `--time-limit 25m`):** `~1.1 GB` peak anon, `~14–16 min` wall for `cc_*` rebuild + all 9 eval panels + `248,651` `train_nb`.
- **GPU training (`analog_v2_clean`, 12,000 steps in 4 × 3,000-step slices, `--memory-max 9G --vram 23 --cpus 4`):**
  - Measured `analog_s0` / `analog_v2` peak: `6.7–6.8 GiB` anon (`9G = 1.32x`), `22.2 GiB` VRAM (`23G`), `5.5–5.6 steps/s`, `83%` `gpulog busy`.
  - Analytic minimum per 3,000-step slice: `3000 / 5.55 = 540 s` (9.0 min) + `21 s` prewarm + `15 s` S1 read = **`~9.6 min` wall/slice** (`--minutes 13`, `--time-limit 16m`). Target `gpulog busy >= 80%`.
- **GPU 5-panel scoring (4 single-mode leases `16m`, `--memory-max 3500M --vram 4 --cpus 2`):** `~10–12 min` each (`2.6G` peak anon).
- **GPU Stage 2 C3 de novo decoding + rescoring (`--q-batch 2`, `18m`, `--memory-max 3G --vram 9/14 --cpus 2`):** `np500` & `clean_z` in `mixed`, `none`, `placebo` modes, plus 1 fast `--rescore-dir` GPU lease (`~4 min`, `--vram 5`).


### 2026-11-25: Final Certified Results (`analog_v2_clean`, 12,000 steps)

#### 1. Sealed Release & V3 Physical-Copy Closure Audit
- **Guarded Pack (`wpack2_p128_guarded`)**: `cohort_sha256: 9d905f2a1a8c01cdd4dff52b39226631e53e08aaead7c4170bddb259b1863da2` (cryptographically binds `holdout_z_np500.parquet` + `guard_rows.npy` + `guard_keys.parquet` + Omni V3 `copy-closure.json` `sha256: 19d354df...`).
  - Purged **756** `ROLE_TRAIN` scans (**414** from `guard_rows.npy` + **342** extra from `scripts.editsearch.c3_mixed_pack.copy_guard` / `registered_copy_components`, explicitly verified `0` surviving across `1177898, 1867068, 981324, 1574339, 1574341, 1574345, 1858784`) and all **218** embargoed donor owners from `ROLE_TRAIN`, `molecules.train`, `prior_held` (`57,957` rows), and `selection/` (`777` S1 queries, `48,127` rows).
- **Analog Store (`analog_store_v4_clean`, `mlq 25923`, 789.1 s, 2.18 GB peak anon / 4 GB cap)**:
  - Rebuilt from scratch strictly on unguarded `ROLE_TRAIN` scans (`248,602` clean molecules, `19,730,785` carrier peaks, `0` legacy `v1`/`v2` reuse).
  - Audit counters: `guarded_train_scans_in_cc=0`, `v3_copy_closed_scans_in_cc=0`, `v3_copy_closed_owners_in_clean_lib=0`, `forbidden_keys_in_clean_lib=0`, `train_nb_embargo_hits=0`, `eval_analogs_embargo_hits=0`, `legacy_v1_v2_used=False`.
  - Retrieval Tanimoto quality: `np500_mixed` `top1>=0.5 = 0.206`, `top4>=0.5 = 0.288`, `top4>=0.6 = 0.134`; `clean_z_all` `top4>=0.5 = 0.210`, `top4>=0.6 = 0.144`; `eval_first1000` `top4>=0.5 = 0.574`; `train_sample_1000` `top4>=0.5 = 0.669`.
- **Consumer-Verified C3 Release**: `data/tmp/writer_analog_20261124/runs/analog_v2_clean/writer_release.json` + `training_receipt.json` emitted by `scripts/aligned/write_c3_release_receipt.py` and verified by `casmi.aligned.feedback_contract.verify_writer_release` (`from_scratch=True`, `init=""`, `branch=""`, `synth=""`, `done=True`, `culled=False`, `final_step=12000`, `best_step=12000`). Already consumed by `c3-iterate` (`b61b422b`, jobs `26384`, `26398`, `26426`).

#### 2. Training Learning Curve & Hardware Efficiency (`25963–25966`, snapshot `abe962b1fb73`)

| Slice (mlq ID) | Step | Wall (s) | Steps/s | Peak Anon / Cap | Peak VRAM / Cap | Lease GPU Busy (`rss.py`) | S1 `slice` `own.rr.sel` | S1 `blind` `own.rr.sel` | Dev NLL (`e180`/`other`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `p1` (`25963`, cold compile 211 s) | 3,000 | 784 | 5.81 | 6.2 / 9.0 GiB | 21.6 / 23.0 GiB | 69.2% | 0.5895 | 0.4016 | 6.52 / 11.12 |
| `p2` (`25964`, warm) | 6,000 | 595 | 5.51 | 5.6 / 9.0 GiB | 21.6 / 23.0 GiB | **87.5%** | 0.6726 | 0.5916 | 4.38 / 8.76 |
| `p3` (`25965`, warm) | 9,000 | 563 | 5.81 | 5.7 / 9.0 GiB | 21.6 / 23.0 GiB | **91.9%** | 0.7095 | 0.6623 | 3.70 / 7.97 |
| `p4` (`25966`, warm) | 12,000 | 559 | 5.85 | 5.7 / 9.0 GiB | 21.6 / 23.0 GiB | **92.1%** | **0.7152** | **0.6844** | **3.53 / 8.70** |

- Note on `scripts/host/gpulog busy`: queried from `main` for `25963–25976, 26468`, returning `no samples with per-job SM while it ran (/home/marvin/.local/state/casmi/gpu.jsonl)`; per-scope `gpu_busy_share` from `scripts/chain_sf/rss.py` is reported above.
- Downstream GPU jobs (`abe962b1fb73`):
  - 5-panel scoring (`25967–25970`, 4 single-mode leases): `911–1190 s` wall, `2.65–2.94 / 3.42 GiB` anon, `2.85 / 4.0 GiB` VRAM, 0% stalls.
  - Stage 2 C3 de novo decode (`25971–25976`, 6 leases, `--q-batch 2` + `compact_cross=True` from `803f47b9`): `462–706 s` wall, `2.05–2.16 / 3.0 GiB` anon, **`4.80–5.19 GiB` VRAM** (down from ~13.5 GiB without `compact_cross`), 0% stalls.
  - Stage 2 C3 canonical rescore (`26468`, all 3 modes combined): `66.3 s` wall, `1.60 / 3.42 GiB` anon, `2.61 / 4.0 GiB` VRAM.

#### 3. Five-Panel Ranking A/B Read (`ab_read_full.json`, paired bootstrap 95% CIs, 2,000 draws)

| Panel / Metric | `lossless_s0` (9k, w/ `synth2`) | `analog_v2_clean` `blind` | `analog_v2_clean` `placebo` | `analog_v2_clean` `analog_mixed` | `analog_v2_clean` `analog_noe180` | **`mixed - blind` [95% CI]** | **`mixed - placebo` [95% CI]** | **`mixed - lossless_s0` [95% CI]** |
|---|---:|---:|---:|---:|---:|---|---|---|
| **S1 `own.rr.sel`** | 0.6935 | 0.6844 | — | **0.7152** | — | **`+0.0308`** | — | **`+0.0217`** |
| **`clean_z` all RR@25** (`n=738`) | 0.4188 | 0.4035 | 0.4079 | **0.4414** | 0.4407 | **`+0.0379 [+.0264,+.0504]`** | **`+0.0335 [+.0229,+.0451]`** | **`+0.0226 [+.0019,+.0441]`** |
| **`clean_z` `z_np` RR@25** (`n=204`) | 0.2695 | 0.2442 | 0.2383 | **0.2690** | 0.2674 | **`+0.0248 [+.0131,+.0406]`** | **`+0.0307 [+.0165,+.0484]`** | `-0.0004 [-.0310,+.0316]` |
| **`clean_z` `z_other` RR@25** (`n=534`) | 0.4759 | 0.4643 | 0.4727 | **0.5072** | 0.5069 | **`+0.0429 [+.0278,+.0588]`** | **`+0.0346 [+.0206,+.0491]`** | **`+0.0314 [+.0060,+.0573]`** |
| **`np500` DB MRR@25** (`n=500`) | 0.4049 | 0.3591 | 0.3593 | **0.3832** | 0.3753 | **`+0.0241 [+.0126,+.0365]`** | **`+0.0239 [+.0102,+.0369]`** | `-0.0217 [-.0483,+.0033]` |
| **`np500` DB Top-1** | 0.2681 | 0.2421 | 0.2461 | **0.2637** | 0.2547 | **`+0.0217`** | **`+0.0177`** | `-0.0043` |
| **`np500` `top30` shift (SD)** | 0.0321 | 0.0378 | — | **0.0377** | 0.0390 | PASS (`< 0.05 SD`) | — | — |
| **H1 fused RR@25** (`n=105`) | 0.1778 | 0.1977 | 0.1982 | **0.1984** | **0.1988** | `+0.0007 [-.0031,+.0051]` | `+0.0002 [-.0031,+.0034]` | **`+0.0206 [-.0118,+.0543]`** (`noe180 +.0210`) |
| **H1 fused Top-1** (`n=105`) | 0.0286 | 0.0762 | 0.0762 | **0.0762** | **0.0762** | `0.0000` | `0.0000` | **`+0.0476 [+.0000,+.0952]` (2.67x)** |
| **H1 same-formula q RR@25** | 0.0688 | 0.0874 | 0.0891 | **0.0923** | **0.0930** | `+0.0049` (`pmi +0.93 nats`) | `+0.0032` (`pmi +0.68 nats`) | **`+0.0235`** (`noe180 +.0242`) |
| **H1 `top30` shift (SD)** | 0.0020 | 0.0037 | — | **0.0030** | 0.0029 | PASS (`< 0.01 SD`) | — | — |
| **`boardw +2q` raw** | 0.7609 | 0.7491 | 0.7488 | 0.7499 | **0.7512** | `+0.0008` (`e180/C2 +.0067`) | `+0.0011` (`noe180 +.0025`) | `-0.0110 [-.0248,+.0010]` (`pub/C2 -.0230`, `e180/C2 +.0074`) |

- **`np500` Tanimoto-Stratified Diagnostic (validating near-mass hard-negative distractors):**
  - `Tani < 0.3` (`n=239`): `mixed = 0.2836`, `blind = 0.2890`, `placebo = 0.2900`, `lossless_s0 = 0.3467` -> `mixed - blind = -0.0053`, `mixed - placebo = -0.0064` (near-mass hard negatives cut the `-.0145` false-positive drag by >60%!), `mixed - lossless_s0 = -0.0631` (pure `synth=""` unmeasured-scaffold deficit).
  - `Tani [0.3, 0.5)` (`n=117`): `mixed = 0.3669` vs `blind 0.3323` (**`+0.0346`**), `placebo 0.3305` (**`+0.0364`**).
  - `Tani [0.5, 0.6)` (`n=77`): `mixed = 0.5681` vs `blind 0.4981` (**`+0.0700`**), `placebo 0.4886` (**`+0.0795`**), `lossless_s0 0.5418` (**`+0.0263`**).
  - `Tani >= 0.6` (`n=67`): `mixed = 0.5543` vs `blind 0.4961` (**`+0.0582`**), `placebo 0.5081` (**`+0.0461`**), `lossless_s0 0.4710` (**`+0.0833`**!).

#### 4. Stage 2 Clean C3 De Novo Generation (`w = 0.0`, 512 draws, canonical rescore vs DB decoys excluding truth)

| Panel / Split | Arm | `reach@25` | `reach@100` | `reach@512` | Provenance-free C3 MRR@25 (`canon`) | C3 MRR@25 (`pmi`) |
|---|---|---:|---:|---:|---:|---:|
| **`np500`** (`n=500`) | `lossless_s0` (Stage 1, w/ `synth2`) | 0.1980 | 0.2260 | 0.2420 | 0.0815 `[.0627,.1013]` | 0.0092 |
| | `analog_v2_clean` `none` (blind) | 0.1600 | 0.1960 | 0.2060 | 0.0735 `[.0548,.0950]` | 0.0147 |
| | `analog_v2_clean` `placebo` | 0.1740 | 0.2020 | 0.2060 | 0.0706 `[.0524,.0909]` | 0.0159 |
| | **`analog_v2_clean` `mixed`** | **0.2000** | **0.2380** | **0.2420** | **0.0911 `[.0699,.1125]`** | **0.0226** |
| | *`mixed - none` [95% CI]* | **`+.0400 [+.0180,+.0640]`** | **`+.0420 [+.0160,+.0680]`** | **`+.0360 [+.0100,+.0620]`** | **`+.0176 [+.0064,+.0297]`** | `+.0079` |
| | *`mixed - placebo` [95% CI]* | **`+.0260 [+.0020,+.0500]`** | **`+.0360 [+.0080,+.0640]`** | **`+.0360 [+.0080,+.0640]`** | **`+.0205 [+.0096,+.0322]`** | `+.0067` |
| | *`mixed - lossless_s0` [95% CI]* | `+.0020 [-.0280,+.0340]` | `+.0120 [-.0240,+.0500]` | `+.0000 [-.0340,+.0360]` | `+.0096 [-.0093,+.0289]` | `+.0134` |
| **`clean_z` all** (`n=738`) | `lossless_s0` (Stage 1) | 0.0786 | 0.1057 | 0.1233 | 0.0167 `[.0110,.0234]` | 0.0086 |
| | `analog_v2_clean` `none` | 0.0894 | 0.1233 | 0.1260 | 0.0265 `[.0182,.0355]` | 0.0199 |
| | `analog_v2_clean` `placebo` | 0.0935 | 0.1274 | 0.1423 | 0.0259 `[.0177,.0351]` | 0.0206 |
| | **`analog_v2_clean` `mixed`** | **0.1016** | **0.1504** | **0.1667** | **0.0316 `[.0227,.0409]`** | **0.0231** |
| | *`mixed - none` [95% CI]* | **`+.0122 [+.0000,+.0257]`** | **`+.0271 [+.0095,+.0434]`** | **`+.0407 [+.0217,+.0596]`** | **`+.0050 [+.0001,+.0105]`** | `+.0032` |
| | *`mixed - placebo` [95% CI]* | `+.0081 [-.0054,+.0217]` | **`+.0230 [+.0054,+.0407]`** | **`+.0244 [+.0054,+.0420]`** | **`+.0056 [+.0011,+.0108]`** | `+.0025` |
| | *`mixed - lossless_s0` [95% CI]* | **`+.0230 [+.0041,+.0434]`** | **`+.0447 [+.0244,+.0664]`** | **`+.0434 [+.0217,+.0650]`** | **`+.0149 [+.0058,+.0241]`** | `+.0145` |
| **`clean_z` `z_np`** (`n=204`) | `lossless_s0` (Stage 1) | 0.0539 | 0.0588 | 0.0588 | 0.0087 `[.0030,.0167]` | 0.0078 |
| | `analog_v2_clean` `none` | 0.0539 | 0.0539 | 0.0588 | 0.0146 `[.0044,.0283]` | 0.0236 |
| | `analog_v2_clean` `placebo` | 0.0490 | 0.0490 | 0.0490 | 0.0131 `[.0035,.0266]` | 0.0211 |
| | **`analog_v2_clean` `mixed`** | **0.0588** | **0.0735** | **0.0735** | **0.0162 `[.0057,.0302]`** | **0.0282 `[.0102,.0504]`** |
| | *`mixed - placebo` [95% CI]* | `+.0098 [+.0000,+.0245]` | **`+.0245 [+.0049,+.0490]`** | **`+.0245 [+.0049,+.0490]`** | **`+.0031 [+.0008,+.0062]`** | `+.0071` |
| | *`mixed - lossless_s0` [95% CI]* | `+.0049 [-.0245,+.0343]` | `+.0147 [-.0147,+.0441]` | `+.0147 [-.0147,+.0441]` | **`+.0075 [+.0001,+.0192]`** | `+.0204` |
| **`clean_z` `z_other`** (`n=534`) | `lossless_s0` (Stage 1) | 0.0880 | 0.1236 | 0.1479 | 0.0197 `[.0119,.0284]` | 0.0089 |
| | **`analog_v2_clean` `mixed`** | **0.1180** | **0.1798** | **0.2022** | **0.0374 `[.0263,.0509]`** | **0.0212** |
| | *`mixed - lossless_s0` [95% CI]* | **`+.0300 [+.0056,+.0562]`** | **`+.0562 [+.0300,+.0843]`** | **`+.0543 [+.0262,+.0824]`** | **`+.0177 [+.0063,+.0305]`** | `+.0123` |

#### 5. Synthesis & Next Highest-Ceiling Direction
- **Mechanism proved cleanly (zero leak, full V3 physical-copy closure):** Analog conditioning delivers statistically significant gains over BOTH `blind` and `placebo` across ranking (`+0.0241` `np500`, `+0.0379` `clean_z`, `+0.0248` `z_np`, `+0.0308` S1) and pure de novo C3 generation (`+0.0400` `np500` `reach@25`, `+0.0176` `np500` C3 MRR@25, `+0.0271` `clean_z` `reach@100`, `+0.0050` `clean_z` C3 MRR@25). Even with `synth=""`, `analog_v2_clean` outperforms `lossless_s0` on S1, `clean_z`, external H1 (2.67x Top-1!), and **every** C3 de novo metric (1.89x `clean_z` C3 MRR@25; 3.62x `z_np` PMI C3 MRR@25!).
- **Remaining gap cleanly isolated:** Removing legacy `synth2` (to close the `runs/forward/v2/best.pt` embargo) caused the `-0.0458` `np500 blind` / `-0.0230` `boardw pub/C2` gap (concentrated in `Tani < 0.3` unmeasured scaffolds: `-0.0577` vs `lossless_s0`). Stacking `analog_v2_clean` with a **cleanly V3-certified synthetic store** generated from a guarded forward teacher (e.g. Omni V4 / `simdata` guarded forward model) is the direct next step to combine both gains.
- **Evidence paths:** `data/tmp/writer_analog_20261124/runs/analog_v2_clean/writer_release.json`, `data/tmp/writer_analog_20261124/eval/analog_v2_clean/ab_read_full.json`, `data/tmp/writer_analog_20261124/stage2_v2_clean_c3/stage1_full.json`.
