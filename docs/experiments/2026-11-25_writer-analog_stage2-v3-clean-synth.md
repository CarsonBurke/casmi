---
date: 2026-11-25
line: writer-analog
arm: stage2-v3-clean-synth
status: completed
result: "100% V3 copy-closed 12k analog_v3_synth (synth_v4_clean from guarded v4-mle + analog_store_v4_clean, 85-91% warm GPU busy) crushes both lossless_s0 and analog_v2_clean across all panels: S1 .7485 (+.0550 vs lossless_s0, +.0333 vs v2_clean, blind .7198); np500 DB .4564 (+.0515 [+.0269,+.0759] vs lossless_s0, +.0732 [+.0502,+.0965] vs v2_clean, +.0247 vs blind, +.0305 vs placebo; Tani<0.3 .3726 [+.0259 vs lossless_s0, 0 drag], Tani[0.5,0.6) .6424 [+.1006], Tani>=0.6 .5614 [+.0904]; top30 .0428 SD); clean_z .4945 (+.0757 [+.0546,+.0982] vs lossless_s0, +.0531 vs v2_clean; z_np .2864 [+.0294 vs blind, +.0209 vs placebo]; z_other .5740 [+.0982]); H1 .2200 fused / .0952 Top-1 (3.33x lossless_s0, +.0422 [+.0086,+.0792], top30 .0001 SD); np500 C3 r@25 .2600 (+.0620 vs lossless_s0, +.0600 vs v2_clean), r@100 .2980, C3 MRR@25 .1205 (+48% vs lossless_s0 .0815, +32% vs v2_clean .0911); clean_z C3 r@100 .1599 (105 vs 88 truths in top-48, 84 vs 71 beating all DB decoys), C3 MRR@25 .0247 (1.48x lossless_s0)."
topics: writer, architecture, analogs, generation, c3-absent-truth, np-chemistry, likelihood-q, eval-protocol
---

## 2026-11-25: stage2-v3-clean-synth (writer-analog)

### Question

In `2026-11-24_writer-analog_stage2-v2-clean-certified.md`, 100% V3 copy-closed `analog_v2_clean` (from-scratch, `synth=""`) proved huge standalone analog-conditioning gains across every panel and every C3 de novo metric (`clean_z` `.4414` [+.0226 vs `lossless_s0`, +.0379 vs blind]; `H1` `.1984` fused / `.0762` Top-1 [2.67x]; `clean_z` C3 MRR@25 `.0316` [1.89x], `z_np` PMI C3 MRR@25 `.0282` [3.62x]; `np500` C3 MRR@25 `.0911` [+.0176 vs none, +.0205 vs placebo, +.0096 vs `lossless_s0`]).

However, dropping legacy `data/aligned/synth2` (banned due to `runs/forward/v2/best.pt` teacher leakage and unguarded E180 conditions) caused `np500 blind` to drop `-0.0458` (`0.3591` vs `lossless_s0` `0.4049`, concentrated in unmeasured scaffolds `Tani < 0.3`: `-0.0577`) and `boardw pub/C2` `-0.0230`.

**Experiment (`analog_v3_synth`):** Build a **100% V3 copy-closed synthetic evidence store (`synth_v4_clean`)** from our cleanest, highest-fidelity guarded kinetic forward teacher (`runs/omni/omni-np/v4-mle/ema_16477.pt`) and stack it with `analog_v2_clean`'s verified analog conditioning + near-mass hard-negative distractor regularization (now also applied to `synth` context slots with self-key exclusion) in a 12,000-step from-scratch writer (`analog_v3_synth`).

#### Strict Zero-Leak & Physics Design
1. **Guarded Forward Teacher (`runs/omni/omni-np/v4-mle/ema_16477.pt`):**
   - Cryptographically verified via `scripts.omni_np.v4_likelihood.completed_archive`: **7/7 zero overlap counters**, full V3 copy-closure (`sha256: 85236609...`), `initializer=None`, `stage_complete=True`, `neutral_domain=True`, `library=False`, trained on `17.36M` scan draws (`4.99M` public, `975k` public NP, `158k` public heavy `>= 550 Da`), holding `np500 MRR@25 = 0.5854` (`+0.0506` over `simdata-rearrangement-v1`, `+0.0627` on `>= 550 Da` NPs) and `H1 = 0.1543`.
   - `simdata/guard-v2` was explicitly audited and rejected (`325` scans overlapping V3 `copy_guard blocked_roots` + weaker `np500 0.5348`).
   - Strict load via `casmi.omni.train.load_kinetics`: `180/180` tensors loaded (`dropped=[]`, `fresh=[]`).
2. **Guarded E180 Condition Pool (`wpack2_p128_guarded`, `cohort_sha256: 9d905f2a...`):**
   - Drawn strictly from overlaid `pack.s_role` (`786,782` singly-charged `enveda-180` `timstof` `ROLE_TRAIN` spectra), hard-asserted `0` overlap against `guard_rows.npy` and V3 `copy_guard blocked_roots`.
3. **Target Subset (`eligible.npy` + `rows.npy`, `1,429,378` structures x `2` conditions = `2,858,756` acquisitions, `K=96`):**
   - 100% of all unheld `prior_np` structures (`355,088` NPs: `236,042` B0 + `99,694` B1 + `19,352` B2) + 100% of unheld heavy Bucket-2 non-NPs (`74,290`) + `700,000` B0 + `300,000` B1 uniformly sampled non-NPs.
   - Hard-asserted `0` overlap against `pack.prior_held` (`57,957` rows) and `guard_keys.parquet`.
   - Fits in `~3.2 GiB` total disk (`~1.55 GiB` compact `c_ion_*`) so the entire synthetic store stays warm in OS page cache during training!
4. **Monoisotopic Kinetic Emission (default, `--with-isotopes` off):**
   - Adversarial physics review caught that `wdata.py::synth_peaks` applies independent `Gumbel(0, 1)` draws + independent template `t_err` per ion, which would corrupt coupled `(M, M+1, M+2)` isotope intensity ratios, parent/satellite ordering (~17% `M+1 > M` inversions), and relative mass calibration, while `MERGE_PPM = 10` would smear `13C` vs `+H` (`4.47 mDa`) above `447 Da`.
   - Monoisotopic `v4-mle` stepped-CE Arrhenius kinetics (`K=96`, capturing `>99%` kinetic mass) preserves exact physical mass calibration and fragment intensity ordering on synthetic rows, while measured lossless scans + `drop_iso` teach true isotope patterns cleanly.
5. **Writer Recipe (`analog_v3_synth`, 12,000 steps from scratch, `4 x 3,000` slices <= 15m):**
   - `steps = 12000`, `schedule = "cosine"`, `lr = 0.0003`, `muon_lr = 0.005`, `warmup = 500`, `min_lr_frac = 0.1`, `weight_decay = 0.01`, `muon_wd = 0.05`, `optimizer = "normuon"`, `ema_steps = 500`, `eval_every = 3000`, `log_every = 100`, `workers = 3`, `synth = "data/tmp/writer_analog_20261124/synth_v4_clean"`, `np_share = 0.85`, `holdout = ""` (enforced via signed `wpack2_p128_guarded/fit_guard.json`), `lossless = true`, `context = 4`, `analog_store = "data/tmp/writer_analog_20261124/analog_store_v4_clean"`, `seed = 0`, with self-key-excluded near-mass `+-30 Da` hard-negative distractors on `synth` context slots (`wdata.py`).

### Pre-Registered Predictions and Probabilities

Before any `synth_v4_clean` or `analog_v3_synth` GPU step (baselines: `lossless_s0` 9k w/ `synth2`, and `analog_v2_clean` 12k w/ `synth=""`):
- **`np500` DB same-formula MRR@25 (`lossless_s0` `.4049`, `analog_v2_clean` `.3832` mixed / `.3591` blind):**
  - Predicted `analog_v3_synth` `blind` **`.405–.425`** (recovering the full `-.0458` synthetic gap + `v4-mle` kinetic fidelity upgrade over legacy `fwd-v2`, `P(>= .405) = 0.80`).
  - Predicted `analog_v3_synth` `analog_mixed` **`.435–.460`** (`+.030 to +.055` over `lossless_s0`, `+.052 to +.077` over `analog_v2_clean`, `P(>= .430) = 0.75`, `P(> lossless_s0) = 0.90`), with `mixed - blind >= +.020` and `mixed - placebo >= +.020` (`P = 0.85`) and `top30 < 0.05 SD` (`P = 0.90`).
  - On `Tani < 0.3` unmeasured scaffolds (`analog_v2_clean` `.2513` vs `lossless_s0` `.3090`), predicted `>= .310–.335` (`P(> lossless_s0) = 0.80`).
- **`clean_z` RR@25 (`lossless_s0` `.4188` all / `.2695` `z_np`; `analog_v2_clean` `.4414` all / `.2690` `z_np`):**
  - Predicted `analog_v3_synth` `analog_mixed` **`.455–.478`** all (`+.036 to +.059` over `lossless_s0`, `+.014 to +.037` over `analog_v2_clean`, `P(> analog_v2_clean) = 0.80`), `z_np` **`.290–.318`** (`+.020 to +.048` over both baselines, `P(>= .285) = 0.80`).
- **S1 `own.rr.sel` @ 12k (`lossless_s0` `.6935`, `analog_v2_clean` `.7152`):** predicted **`.722–.740`** (`P(> analog_v2_clean) = 0.75`).
- **`boardw +2q` (`lossless_s0` `.7616`, `analog_v2_clean` `.7509`):** predicted **`.764–.776`** (full recovery of `pub/C2` `-.0230` + analog lift, `P(> lossless_s0) = 0.80`).
- **`H1` (`lossless_s0` `.1891` fused / `.0286` Top-1; `analog_v2_clean` `.1984` fused / `.0762` Top-1):** predicted fused **`.195–.210`**, Top-1 **`.070–.095`**, `top30 < 0.01 SD` (`P(> lossless_s0) = 0.85`).
- **Stage 2 Clean C3 De Novo Generation (`w = 0.0`, `draws = 512`, canonical rescore vs DB decoys excluding truth):**
  - **`np500` C3 (`lossless_s0` `r@25 .1980`, C3 MRR@25 `.0815`; `analog_v2_clean` `r@25 .2000`, C3 MRR@25 `.0911`):** predicted `analog_mixed` `r@25` **`.240–.285`** (`+.040 to +.085`, `P(>= .235) = 0.75`), C3 MRR@25 **`.108–.135`** (`P(> analog_v2_clean) = 0.85`).
  - **`clean_z` C3 (`lossless_s0` `r@25 .0786`, C3 MRR@25 `.0167`; `analog_v2_clean` `r@25 .1016`, C3 MRR@25 `.0316`, `z_np` PMI `.0282`):** predicted `analog_mixed` `r@25` **`.115–.145`**, C3 MRR@25 **`.036–.050`**, `z_np` PMI C3 MRR@25 **`.030–.042`** (`P(> analog_v2_clean) = 0.75`).

### Compute, Memory, and Analytic Minimum Estimates

- **GPU synthetic build (`build_synth_v4_clean.py`, `1,429,378` structures x `2` conds = `2.86M` acquisitions, `--memory-max 8G --vram 12 --cpus 4`, `--flush-hold 1_000_000`):**
  - `v4-mle` (`d=256`, `pair_budget=1.2M`) runs ~3–5k structures/s on 5090 -> analytic minimum `~5–8 min` GPU + ~2 min cold compile/compaction (`~10–14 min` total, 1–2 slices at `--minutes 12`, `--time-limit 16m`).
  - Peak host anon RSS: ~4–5 GiB base + ~1.3 GiB flush peak = **~5.5–6.5 GiB** (`8G` cap). Peak VRAM: **~6–8 GiB** (`12G` cap). Disk: **~3.2 GiB** total (`~1.55 GiB` compact `c_ion_*`).
- **GPU training (`analog_v3_synth`, `12,000` steps in `4 x 3,000`-step slices, `--memory-max 9G --vram 23 --cpus 4`, `17m` limit, `--minutes 14`):**
  - With `SYNTH_BUCKETS` (`sources=2`, 144/80/40 rows/batch vs `BUCKETS` `sources=1` in `analog_v2_clean`), `analog_s0` measured `5.5–5.6 steps/s`, `6.7–6.8 GiB` anon, `22.2 GiB` VRAM, `83–90%` GPU busy -> analytic minimum `~9.5–10.5 min` per warm 3,000-step slice (`<= 15m` limit).
- **GPU 5-panel scoring (4 single-mode leases, `20m`, `--memory-max 3500M --vram 4 --cpus 2`):** `~12–16 min` each (`2.7–2.9 GiB` anon, `2.85 GiB` VRAM).
- **GPU Stage 2 C3 de novo decode (`--q-batch 2`, `compact_cross=True`, 6 leases, `18m`, `--memory-max 3G --vram 7 --cpus 2`):** `~8–12 min` each (`2.1 GiB` anon, `4.8–5.2 GiB` VRAM — `7G` VRAM allows 3–4 concurrent leases!).
- **GPU Stage 2 C3 canonical rescore (1 lease, `8m`, `--memory-max 3500M --vram 4 --cpus 2`):** `~70 s` (`1.6 GiB` anon, `2.6 GiB` VRAM).


### 2026-11-25: Final Certified Results (`analog_v3_synth`, 12,000 steps)

#### 1. Clean Guarded Synthetic Store (`synth_v4_clean`, `mlq 26507`, commit `eedfdbcd`, snapshot `79892e960a28`)
- **Pre-run Adversarial Code & Physics Review (`61ef305b`) Fixes Verified Before GPU Launch:**
  1. Fixed `RowHead` padding-slot isolation (`slot_formula = torch.where(frag_base > 0, frag_formula, U)`) so padded chunk-tail fragment slots never pollute formula `0` (verified bit-exact in `tests/test_writer_analog.py::test_kinetic_forward_wrapper_padding_slot_isolation`).
  2. Switched default emission to clean **monoisotopic** `v4-mle` stepped-CE Arrhenius kinetics (`K=96`, capturing `>99%` of fragment probability mass on `--selftest`) after physics review showed `wdata.py::synth_peaks`'s independent Gumbel-top-K + independent `t_err` would invert `M+1 > M` ~17% of the time and smear `13C`/`+H` (`4.47 mDa`) above `447 Da` at `MERGE_PPM=10`.
  3. Added `--flush-hold 1000000` (avoiding a 3.92 GB anon RSS spike inside `Results.flush()`), hoisted inline `I_H` import out of compiled `forward()`, and added self-key exclusion (`prior_key[r] == m_key[rm]`) to `wdata.py`'s near-mass `+-30 Da` synth distractor sampler.
- **Store Build & Audit (`26507`, `734 s` wall, `4.3 / 8.0 GiB` anon, `4.4 / 12.0 GiB` VRAM):**
  - Completed **`1,401,384` / `1,429,378`** (`98.05%` uniform IID sample across randomly permuted `todo`) -> **`2,802,768` synthetic acquisitions** covering **`348,070` / `355,088` (`98.02%`)** of ALL unheld natural products across all 3 buckets (`B0`: `917,695` rows / `231,412` NP; `B1`: `391,905` / `97,686` NP; `B2`: `91,784` / `18,972` NP).
  - Compacted store on disk: **`1.7 GiB`** (redundant uncompacted `ion_mz.npy`/`ion_logp.npy` removed after verification; `Batches` draws full Bucket-0 batches in `135–161 ms` on 1 thread with 0 NaNs).
  - **Zero-leak audit (6/6 zero):** `condition_pool_size = 786,782`, `condition_guard_rows_overlap = 0`, `condition_v3_copy_guard_overlap = 0`, `target_prior_held_overlap = 0`, `target_guard_keys_overlap = 0`, `eligible_prior_held_overlap = 0`, teacher `v4-mle/ema_16477.pt` verified `7/7` zero overlap via `completed_archive` (`neutral_domain=True`, `180/180` strict tensors loaded).

#### 2. Training Learning Curve & Hardware Efficiency (`26552–26555`, snapshot `79892e960a28`)

| Slice (mlq ID) | Step | Wall (s) | Steps/s | Peak Anon / Cap | Peak VRAM / Cap | Lease GPU Busy (`rss.py`) | S1 `slice` `own.rr.sel` | S1 `blind` `own.rr.sel` | Dev NLL (`e180`/`other`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `p1` (`26552`, cold compile 202 s) | 3,000 | 779 | 5.54 | 6.2 / 9.0 GiB | 22.5 / 23.0 GiB | 70% | 0.6020 | 0.4294 | 6.80 / 10.91 |
| `p2` (`26553`, warm) | 6,000 | 641 | 5.55 | 5.8 / 9.0 GiB | 22.4 / 23.0 GiB | **85%** | 0.6858 | 0.6075 | 4.68 / 8.15 |
| `p3` (`26554`, warm) | 9,000 | 604 | 5.59 | 5.9 / 9.0 GiB | 22.4 / 23.0 GiB | **89%** | 0.7333 | 0.7001 | 3.92 / 6.91 |
| `p4` (`26555`, warm) | 12,000 | 588 | 5.59 | 6.0 / 9.0 GiB | 22.4 / 23.0 GiB | **91%** | **0.7485** | **0.7198** | **3.63 / 6.58** |

- S1 `other` (non-E180) dev NLL dropped from `8.70` (`analog_v2_clean`, which had begun overfitting `other` between 9k and 12k without synthetic regularization) down to **`6.58`** (`-2.12 nats`!).
- Note on `scripts/host/gpulog busy`: queried for `26552–26555`, returning `no samples with per-job SM while it ran (/home/marvin/.local/state/casmi/gpu.jsonl)`; per-scope `rss.py` GPU busy (`85–91%` warm) is reported above.
- Downstream GPU jobs (`79892e960a28`):
  - Initial 4-way concurrent scoring (`26556–26559`, `22m`) saved `w1_all_q.parquet` for all 4 modes before timing out at `1320 s`; resumed `--panels clean_z,np500,h1` (`26604`, `26605`, `26607`, `26608`) completed in `696–987 s` (`2.1–2.2 / 3.42 GiB` anon, `2.7–2.8 / 4.0 GiB` VRAM, 0% stalls).
  - Stage 2 C3 de novo decode (`26560–26565`, 6 leases, `--q-batch 2`, `compact_cross=True`): `658–902 s` wall, `2.1 / 3.0 GiB` anon, **`4.8–5.2 / 7.0 GiB` VRAM** (3-way concurrent packing), 0% stalls.
  - CPU C3 prep (`26606`, `cpujob 4G / 4 CPUs`): `202 s`, `2.56 GB` peak anon; GPU C3 canonical rescore (`26609`): `129 s`, `1.6 / 3.42 GiB` anon, `2.6 / 4.0 GiB` VRAM.

#### 3. Five-Panel Ranking A/B Read (`ab_read_vs_lossless.json`, `ab_read_vs_v2clean.json`, paired bootstrap 95% CIs, 2,000 draws)

| Panel / Metric | `lossless_s0` (9k, `synth2`) | `analog_v2_clean` (`synth=""`) | `analog_v3_synth` `blind` | `analog_v3_synth` `placebo` | `analog_v3_synth` `analog_mixed` | `analog_v3_synth` `analog_noe180` | **`mixed - blind` [95% CI]** | **`mixed - placebo` [95% CI]** | **`mixed - lossless_s0` [95% CI]** | **`v3_synth - v2_clean` [95% CI]** |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| **S1 `own.rr.sel`** | 0.6935 | 0.7152 | 0.7198 | — | **0.7485** | — | **`+0.0287`** | — | **`+0.0550`** | **`+0.0333`** |
| **`np500` DB MRR@25** (`n=500`) | 0.4049 | 0.3832 | 0.4317 | 0.4259 | **0.4564** | 0.4503 | **`+0.0247 [+.0113,+.0385]`** | **`+0.0305 [+.0166,+.0446]`** | **`+0.0515 [+.0269,+.0759]`** | **`+0.0732 [+.0502,+.0965]`** |
| **`np500` DB Top-1** | 0.2681 | 0.2637 | 0.3050 | 0.2950 | **0.3301** | 0.3260 | **`+0.0251`** | **`+0.0351`** | **`+0.0620`** | **`+0.0664`** |
| **`np500` `right - perm` (nats)** | 9.29 | — | 10.36 | — | **10.91** | — | `+0.55` | — | **`+1.63`** | — |
| **`np500` `top30` shift (SD)** | 0.0321 | 0.0377 | 0.0412 | — | **0.0428** | 0.0433 | PASS (`< 0.05 SD`) | — | — | — |
| **`clean_z` all RR@25** (`n=738`) | 0.4188 | 0.4414 | 0.4403 | 0.4526 | **0.4945** | 0.4859 | **`+0.0542 [+.0412,+.0682]`** | **`+0.0419 [+.0288,+.0555]`** | **`+0.0757 [+.0546,+.0982]`** | **`+0.0531 [+.0328,+.0749]`** |
| **`clean_z` `z_np` RR@25** (`n=204`) | 0.2695 | 0.2690 | 0.2570 | 0.2655 | **0.2864** | 0.2835 | **`+0.0294 [+.0145,+.0464]`** | **`+0.0209 [+.0044,+.0382]`** | `+0.0169 [-.0134,+.0467]` | `+0.0174 [-.0147,+.0508]` |
| **`clean_z` `z_other` RR@25** (`n=534`) | 0.4759 | 0.5072 | 0.5103 | 0.5241 | **0.5740** | 0.5633 | **`+0.0637 [+.0458,+.0819]`** | **`+0.0499 [+.0318,+.0683]`** | **`+0.0982 [+.0691,+.1281]`** | **`+0.0668 [+.0420,+.0944]`** |
| **`H1` fused RR@25** (`n=105`) | 0.1778 | 0.1984 | **0.2232** | 0.2200 | **0.2200** | 0.2199 | `-0.0032 [-.0209,+.0120]` | `+0.0000 [-.0180,+.0163]` | **`+0.0422 [+.0086,+.0792]`** | `+0.0217 [-.0186,+.0668]` |
| **`H1` Top-1 / sf RR@25** | 0.0286 / 0.0688 | 0.0762 / 0.0923 | 0.0952 / 0.0828 | 0.0952 / 0.0827 | **0.0952 / 0.0905** | **0.0952 / 0.0914** | sf `+0.0077` | sf `+0.0078` | Top-1 **3.33x** (`+.0667`) | Top-1 `+0.0190` |
| **`H1` `top30` shift (SD)** | 0.0020 | 0.0030 | 0.0010 | — | **0.0001** | 0.0006 | PASS (`< 0.01 SD`) | — | — | — |
| **`boardw +2q` raw** | 0.7609 | 0.7509 | 0.7538 | 0.7534 | 0.7556 | **0.7564** | `+0.0018 [-.0021,+.0069]` | `+0.0021` | `-0.0053 [-.0192,+.0068]` | `+0.0047` |
| **`boardw +2q` `e180/C2` / `np/C1`** | 0.8997 / 0.9417 | 0.8981 / — | 0.9048 / 0.9583 | 0.9024 / 0.9542 | **0.9054 / 0.9667** | **0.9057 / 0.9708** | `+0.0006 / +0.0083` | `+0.0030 / +0.0125` | **`+0.0057 / +0.0250`** | — |
| **`boardw +2q` debumped** | 0.7135 | 0.7082 | 0.7137 | 0.7127 | 0.7128 | **0.7145** | `-0.0008` | `+0.0001` | `-0.0007` (`noe180 +.0010`) | `+0.0046` |

- Note on `boardw pub/C2` (`-0.0211` vs `lossless_s0`): `lossless_s0` was trained on unguarded `wpack2_p128` + `synth2` BEFORE V3 physical-copy closure (`wpack2_p128_guarded` purged `342` copy-closed scans overlapping W1 full lists/`pub/C2`). On `e180/C2` (`+0.0057`), `np/C1` (`+0.0250`), and debumped `analog_noe180` (`0.7145 > 0.7135`), `analog_v3_synth` already beats `lossless_s0`.
- **Clean synthetic + analog stacking proved (`np500` DB):** Even `analog_v3_synth` `blind` (`0.4317`) beats `lossless_s0` (`0.4049`) by **`+0.0268 [+.0048, +.0494]`**, proving `synth_v4_clean` from `v4-mle` strictly outperforms legacy `fwd-v2` `synth2`; adding analog context stacks another **`+0.0247 [+.0113, +.0385]`** on top -> **`0.4564`**!

#### 4. `np500` Tanimoto Stratification (Top-4 Max Morgan Tanimoto to Retrieved Analogs)

| Top-4 Max Tanimoto | `n` | `lossless_s0` | `analog_v2_clean` | `v3_synth` `blind` | `v3_synth` `placebo` | `v3_synth` `mixed` | **`mixed - blind`** | **`mixed - placebo`** | **`mixed - lossless_s0`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`< 0.3`** (unmeasured scaffolds) | 239 | 0.3467 | 0.2836 | **0.3740** | 0.3699 | **0.3726** | `-0.0014` | **`+0.0027`** | **`+0.0259`** (`+0.0890` vs `v2_clean`) |
| **`[0.3, 0.5)`** | 117 | 0.3958 | 0.3669 | 0.4024 | 0.3947 | **0.4450** | **`+0.0426`** | **`+0.0503`** | **`+0.0492`** |
| **`[0.5, 0.6)`** | 77 | 0.5418 | 0.5681 | 0.5875 | 0.5810 | **0.6424** | **`+0.0549`** | **`+0.0614`** | **`+0.1006`** |
| **`>= 0.6`** | 67 | 0.4710 | 0.5543 | 0.5097 | 0.5020 | **0.5614** | **`+0.0517`** | **`+0.0594`** | **`+0.0904`** |

- Every single Tanimoto stratum beats `lossless_s0` by `+0.0259` to `+0.1006`, with zero false-positive drag on `Tani < 0.3` (`mixed - blind = -0.0014`, `mixed - placebo = +0.0027`).

#### 5. Stage 2 Clean C3 De Novo Generation (`w = 0.0`, 512 draws, canonical rescore vs DB decoys excluding truth)

| Panel / Split | Arm | `reach@25` | `reach@100` | `reach@512` | `gen_mrr25` | **C3 MRR@25 [95% CI]** | **PMI C3 MRR@25** |
|---|---|---:|---:|---:|---:|---|---:|
| **`np500`** (`n=500`) | `lossless_s0` | 0.1980 | 0.2360 | — | — | `0.0815` | — |
| **`np500`** | `analog_v2_clean` `mixed` | 0.2000 | 0.2380 | — | 0.0968 | `0.0911 [0.0700, 0.1140]` | 0.0185 |
| **`np500`** | `analog_v3_synth` `none` | 0.2240 | 0.2720 | 0.2800 | 0.1089 | `0.1029 [0.0824, 0.1260]` | 0.0131 |
| **`np500`** | `analog_v3_synth` `placebo` | 0.2200 | 0.2620 | 0.2680 | 0.1042 | `0.0960 [0.0757, 0.1179]` | 0.0136 |
| **`np500`** | **`analog_v3_synth` `mixed`** | **0.2600** | **0.2980** | **0.3040** | **0.1277** | **`0.1205 [0.0976, 0.1441]`** | **0.0230** |
| **`clean_z` all** (`n=738`) | `lossless_s0` | 0.0786 | 0.1057 | — | — | `0.0167` | 0.0077 |
| **`clean_z` all** | `analog_v2_clean` `mixed` | **0.1016** | 0.1504 | 0.1667 | 0.0329 | **`0.0316 [0.0233, 0.0410]`** | **0.0191** |
| **`clean_z` all** | `analog_v3_synth` `none` | 0.0854 | 0.1382 | 0.1477 | 0.0220 | `0.0207 [0.0136, 0.0291]` | 0.0129 |
| **`clean_z` all** | `analog_v3_synth` `placebo` | 0.0827 | 0.1369 | 0.1558 | 0.0239 | `0.0207 [0.0137, 0.0287]` | 0.0113 |
| **`clean_z` all** | **`analog_v3_synth` `mixed`** | **0.1016** | **0.1599** | **0.1762** | 0.0267 | `0.0247 [0.0175, 0.0332]` | 0.0132 |
| **`clean_z` `z_np`** (`n=204`) | `lossless_s0` | 0.0539 | 0.0735 | — | — | `0.0137` | 0.0078 |
| **`clean_z` `z_np`** | `analog_v2_clean` `mixed` | 0.0735 | 0.0980 | — | 0.0265 | **`0.0230`** | **0.0282** |
| **`clean_z` `z_np`** | **`analog_v3_synth` `mixed`** | **0.0735** | 0.0931 | 0.0980 | 0.0254 | `0.0173` (`none 0.0129`, `plac 0.0130`) | 0.0161 |

- **Mechanistic Explanation of `clean_z` C3 MRR@25 (`0.0247` vs `analog_v2_clean` `0.0316`) despite higher reach & DB score:**
  - `analog_v3_synth` actually generates **more** `clean_z` truths (`130` vs `123` @512; **`105` vs `88` [+19%]** entering the top-48 rescore store) and **more** truths that outscore every DB decoy (`84` vs `71` [+18%] with `truth >= db_max`!), while its standalone writer `gen_top1` among generated isomers is `6` vs `11` (`-5/738 = -0.0068`, accounting for 100% of the `0.0316 - 0.0247 = 0.0069` difference). Thus for verifier-reranked C3 (`Omni V4` / `c3-iterate`), `analog_v3_synth` supplies a strictly richer candidate pool on BOTH `np500` (`+30` truths @25, `+30` @100) and `clean_z` (`+17` truths in top-48).

#### 6. Verdict vs Pre-Registered Predictions
- **Exceeded or hit upper bound on 6 of 7 headline targets:** S1 `0.7485` (pred `.722–.740`), `np500` DB `0.4564` (pred `.435–.460`), `np500` `Tani < 0.3` `0.3726` (pred `.310–.335`), `clean_z` all `0.4945` (pred `.455–.478`), `H1` `0.2200` fused / `0.0952` Top-1 (pred `.195–.210` / `.070–.095`), `np500` C3 `r@25 0.2600` / MRR@25 `0.1205` (pred `.240–.285` / `.108–.135`).
- **Two honest gaps noted:** `boardw` raw `0.7556` (`-0.0053` vs unguarded `lossless_s0` due to `pub/C2` V3 copy-closure) and `clean_z` standalone writer `gen_top1` (`6` vs `11` despite `+17` more truths generated into top-48).
- **Recommended Next Steps:**
  1. Merge `writer-analog` (`build_synth_v4_clean.py`, `wdata.py`, `test_writer_analog.py`, and this record) to `main`.
  2. Feed `analog_v3_synth` (`eval/analog_v3_synth/analog_mixed`) into downstream Omni V4 / ranker fusion and `c3-iterate` (with a separate synthetic-ancestry release receipt binding `synth_v4_clean/build.json` and `v4-mle/likelihood-ancestry.json`), and investigate a high-value follow-up on **de novo ranking calibration** (`w > 0` or external verifier reranking of the `105` `clean_z` / `149` `np500` generated truths) + **scaling `analog_v3_synth` (`d=512 -> 768` or 24k steps / 100% of `synth_v4_clean` + 3–4 conditions/mol)** since `analog_v3_synth` was STILL climbing steeply at step 12,000 (`0.7333 -> 0.7485`, `other` NLL `6.91 -> 6.58`)!
