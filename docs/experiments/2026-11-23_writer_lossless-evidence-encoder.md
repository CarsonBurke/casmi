---
date: 2026-11-23
line: writer
arm: lossless-evidence-encoder
status: completed
result: "PASSES pre-registered kill rule (lossless_s0 vs ctrl_s0 / ctrl_s1, 9k steps, paired bootstrap 95% CI, seed noise |ctrl_s1-ctrl_s0|): clean_z PMI +0.981 [+.460,+1.498] nats (+0.783 vs ctrl_s1, seed +.198) and clean_z RR +.0417 [+.0208,+.0621] (z_other RR +.0544 [+.0278,+.0827], PMI +1.722; z_np RR +.0085 [-.0116,+.0300], PMI -.959 [-1.962,+.110]); np500 PMI +0.520 [-.000,+1.066] (+0.729 [+.185,+1.265] vs ctrl_s1, rmp +0.580), np500 RR +.0108 (vs ctrl_s1 +.0269 [+.0029,+.0512]); S1 evidence 7.004 vs 6.544/6.452, own_rr_sel .6935 vs .6614/.6629, pmi_rr_sel .5600 vs .5235/.5346; e180/C2 +.0029 (non-regressing); boardw +.0050 [-.0039,+.0136] (debumped +.0059; vs ctrl_s1 +.0137); H1 fused +.0068 [-.0181,+.0310] (sf +.0050, pmi +.508); top30 density shift 0.0321 SD (np500) / 0.0020 SD (H1), both < 0.05 SD"
topics: writer, architecture, spectrum-density, np-chemistry, likelihood-q, decision-layer-2q, eval-protocol
---

## 2026-11-23: lossless-evidence-encoder (writer)

### Question

Does replacing the writer (`c2`)'s peak-starved encoder input and coarse mass encoding with a **physics-clean lossless evidence encoder** improve spectral information (spectral PMI) and same-formula ranking (`q` standalone and `+2q` fused) on natural products, series-held-out queries, board-matched dev, and external CASMI 2022 (`H1`), without introducing peak-count/noise-floor or Q1-isolation shortcuts?

Measured input loss motivating this experiment (audited directly on `SpectrumStore` and `data/aligned/wpack2`):
- On `enveda-np-examples` (median 4 scans/bag, p90 = 9), bags contain 667 raw peaks / 474 unique ions (43% appearing in >= 2 scans); `c2`'s `118 // k` quota keeps median 29 peaks/scan (p10 = 13) and only **66 unique ions** (58 of 488 on `enveda-180`, where 70% appear in >= 2 scans).
- `MassFeatures` uses `shortest = 0.02 Da` (20 mDa floor — blind to `CO/N2` 11.2 mDa, `C3/SH4` 3.37 mDa, `13C/H` 4.47 mDa); `c2` has no m/z RoPE; `log(weight.clamp(min=1e-3))` clips low-intensity diagnostic ions; `c2` used `energies = 1` (collapsing stepped CE lists); `54%` of top-20 NP fragments (`69%` on `e180`) have a `+1.00335 Da` 13C partner left unannotated (`p_n = 0`).

Prior records consulted (`python -m casmi.records find`):
- `omnirow_isomer-discriminator` (peaks past 128/scan carry nothing measurable -> justifies `PEAKS_LOSSLESS = 128` per-scan cap);
- `inverse2_s1-b-bag-model-pre-registration` & `S1-B` (density/floor dropout `k` log-uniform + intensity floor, zero count/floor scalars -> prevents `top30` density shortcuts);
- `gen_20261121/c2leak/read.py` (board-matched `+2q` fusion onto `e-m1:mk@300`, de-bumping exposed `prior_added` dev truths);
- `omnirow_verifier-information` (`np500` right-minus-permuted spectral information and DB same-formula ranking);
- `astra/.../fresh_confirmation/h1/writer/run.py` (`H1` CASMI 2022 external 154-query transfer panel, 0/105 truths in `wpack2`).

### Treatment and Control (Single-Variable A/B + Seed-Noise Control)

All three arms train from scratch for **9,000 steps** on the identical recipe (`schedule="cosine"`, `lr=3e-4`, `muon_lr=0.005`, `warmup=500`, `min_lr_frac=0.1`, `weight_decay=0.01`, `muon_wd=0.05`, `optimizer="normuon"`, `ema_steps=500`, `eval_every=3000`, `synth="data/aligned/synth2"`, `np_share=0.85`, `workers=3`, `holdout="data/tmp/writer_lossless_20261123/holdout_z_np500.parquet"`). Every GPU job runs in resumable slices (`<= 28 min` limit, `--minutes 20`, priority 2, `snap_submit.py` / `gpuscope`): slice 1 stops at `--until 6000`, slice 2 resumes to `9000`.

1. **`ctrl_s0` (control, seed 0):** Current `c2` encoder (`lossless=False`, `peaks=118`, `energies=1`, `20 mDa` Fourier, no RoPE, `wpack2` 64-peak pack, `118 // k` per-scan cut, no isotope annotation, no density/iso dropout).
2. **`ctrl_s1` (seed-noise control, seed 1):** Identical to `ctrl_s0` with `seed=1`, measuring run-to-run seed noise on the exact same panels.
3. **`lossless_s0` (treatment, seed 0):** Identical batch stream (`bucket`, `queries`, `synth`, `alone`, `focus` RNG streams 0..4 preserved identically; augmentation uses independent stream 5 `"aug"`), turning on `recipe.lossless=True` (`wpack2_p128` 128-peak isotope-annotated pack):
   - Same-adduct cross-scan peak alignment (`max(10 ppm, 2 mDa)`, never merging across different adducts/polarities and never collapsing within-scan doublets so `k=1` is exact identity) into `T = 182` unique ions (`memory = 1 + 9 + 182 = 192`, exact multiple of 64) with permutation-invariant multi-CE breakdown curve fusion (`spec_w + breakdown(spec_w - spec_p)` + `frac_present` + `sw_std`, zero count/floor scalars).
   - High-resolution `1 mDa` `MassFeatures` (`shortest=1e-3 Da`) + multi-scale m/z RoPE (`ROTARY_PERIODS = (5e-3, 2000.0)` Da on 6 of 8 encoder heads, 2 content-only unrotated heads, fp64-precomputed phase table).
   - All stepped collision energies (`energies=6`), lowered weight floor `log(w.clamp(min=1e-4))/4`.
   - Non-destructive isotope subformula annotation (`kind = ion_kind + 2 * iso_order` in `0..5` for monoisotopic / 13C M+1 / 2x13C, 34S, 37Cl, 81Br M+2; monoisotopic strictly prioritized over M+1 over M+2).
   - Training invariance augmentation (`p=0.5` per-scan density/floor dropout `k ~ logU[12, 128]`, `floor ~ logU[1e-4, 2e-2]`, keeping `>= min(n, 6)` peaks; independent `p=0.5` pure-isotope peak dropout).

### Data and Code

- Branch / worktree: `.worktrees/writer-lossless` (`writer-lossless` from `main`).
- Code changes: `src/casmi/aligned/{annotate.py,pack.py,writer.py,wdata.py,wtrain.py,score.py,reach.py,serve.py}`, `scripts/aligned/build_peaks128.py`, `tests/test_writer_lossless.py`.
- Sidecar peak pack: `data/tmp/writer_lossless_20261123/wpack2_p128` (128 peaks/scan + `annotate_spectra_iso`, symlinking all non-peak arrays from `data/aligned/wpack2`; ~10.8 GB).
- Combined holdout: `data/tmp/writer_lossless_20261123/holdout_z_np500.parquet` (full `novel_z.parquet` + 13,234 keys from `data/bench/series-guard/v2/held-corpus.parquet`, removing 5.29% of `wpack2` train molecules so `dev`, `clean_z`, `np500`, and `H1` are all free of target structure/measured-spectrum leakage; note `synth_near` is excluded for `novel_z` and exact keys for `series-guard/v2`).
- Outputs: `data/tmp/writer_lossless_20261123/runs/{ctrl_s0,ctrl_s1,lossless_s0}`.

### Evaluation Panels and Kill Rule

All three arms (`ctrl_s0`, `ctrl_s1`, `lossless_s0`) are evaluated on the exact same five reads:
1. **S1 dev read** (clean S1 queries outside holdout, n = 778): `dev/nll`, `dev/evidence`, `read/s1/slice/own/rr/sel`.
2. **Board-matched dev mix (`boardw`):** W1 shortlist same-formula `q` (`writer_canon`) fused at `+2q` onto `e-m1:mk@300` via `scripts/ranker/lab.py` & `casmi.fusion.fused` (both raw and de-bumped board-matched per `data/tmp/gen_20261121/c2leak/read.py`), paired cluster bootstrap 95% CI.
3. **`np500` (500 clean np-series NP queries):** DB same-formula `q` MRR@25 and right-minus-permuted spectral PMI (nats) on `data/tmp/verifier_20261122/np500/`.
4. **`clean_z` (`novel_z`, n = 688, `z_np` = 171):** whole-bucket `writer_pmi` (spectral PMI, nats) and `writer_canon` RR@25 on `data/aligned/cands_holdout`.
5. **H1 (CASMI 2022, 154 external queries, 1,997 scans):** standalone `q` RR@25 and `stage2 + 2q` fused RR@25 on `h1/w1/stage2/ranked.parquet` against `h1_ranked.parquet` truths (0/105 in `wpack2`).
6. **`top30` density-shift control:** score shift (in query-SD units) when test spectra are truncated to top-30 peaks (`|shift| < 0.05 SD` required).

**Kill rule (registered in PROPOSAL.md, approved by lead `a500e3fe`):**
Ship / merge only if `lossless_s0` beats `ctrl_s0` (by more than seed noise `|ctrl_s1 - ctrl_s0|`) with:
- Clean `z` (`z_np` / `clean_z`) OR `np500` spectral PMI lift `>= +0.5 nats` (95% CI > 0), **OR**
- `np500` DB same-formula `q` MRR lift `>= +0.02` (95% CI > 0),
- **AND** `e180` non-regressing (`>= -0.005` RR@25), `top30` density shift `< 0.05 SD`, and non-negative transfer on `boardw` + `H1`.

### Pre-Registered Predictions and Probabilities

Before any GPU step:
- **S1 `dev/evidence` (`lossless_s0 - ctrl_s0` at 9k steps):** predicted `+0.45 to +1.00 nats` (P(`>= +0.4 nats`) = 0.70, P(`>= +0.8 nats`) = 0.35).
- **S1 `own_rr_sel` (`lossless_s0 - ctrl_s0` at 9k steps):** predicted `+0.015 to +0.040` (seed noise `|ctrl_s1 - ctrl_s0|` ~ `0.006`; P(`>= +0.015`) = 0.65).
- **`clean_z` / `z_np` spectral PMI (`writer_pmi`):** predicted `+0.40 to +0.90 nats` (P(`>= +0.5 nats`) = 0.60).
- **`np500` DB same-formula `q` MRR@25:** predicted `+0.018 to +0.045` (P(`>= +0.02`) = 0.60); right-minus-permuted spectral info predicted `+0.50 to +1.10 nats` (P(`>= +0.5 nats`) = 0.65).
- **Board-matched dev mix (`e-m1:mk@300 + 2q`):** predicted `+0.004 to +0.014` RR@25 (P(`> 0`) = 0.70).
- **H1 (CASMI 2022) `stage2 + 2q` RR@25:** predicted `+0.005 to +0.025` (noisy at n=154; P(`> 0`) = 0.65).
- **`top30` density-shift control:** predicted `< 0.03 SD` (P(`< 0.05 SD`) = 0.85, given density/floor dropout and zero count/floor scalars).
- **Overall probability of passing the kill rule:** **0.60**.

### Compute, Memory, and Analytic Minimum Estimates

- **CPU prep (`build_peaks128.py` via `cpujob --mem 4G --threads 3`):**
  - 1,873,102 spectra, 127.62M peaks at cap=128 with `annotate_spectra_iso`.
  - Analytic minimum: `wpack2` annotated 78.96M peaks in 152 s on 8 threads (~1.9 us/peak-thread); 127.62M peaks with 13C/M+2 checks (~1.4x work/peak) on 3 threads -> ~9.5 min wall (~0.48 CPU-h).
  - Peak host anon RSS: ~300 MB chunk buffers + ~400 MB Python/Numba/Polars -> predicted **~1.2 GB** (cap `4G`).
- **GPU training (`wtrain` via `snap_submit.py`, priority 2, `workers=3`, `prefetch_factor=4`):**
  - `ctrl_s0` / `ctrl_s1` (`memory=128`, 9,000 steps): analytic minimum at ~8.2 steps/s (~21k target tokens/step, ~340 W on RTX 5090) = 1,098 s (~18.3 min) + ~90 s prewarm/compile/eval = **~20 min total** (split into slice 1 `0..6000` ~14 min + slice 2 `6000..9000` ~7.5 min; `--time-limit 26m` / `16m`).
  - `lossless_s0` (`memory=192`, 9,000 steps): 1.5x encoder & cross-attention memory -> ~6.3 steps/s -> analytic minimum 1,428 s (~23.8 min) + ~120 s cold compile/prewarm/eval = **~26 min total** (split into slice 1 `0..6000` ~18 min + slice 2 `6000..9000` ~9.5 min; `--time-limit 28m` / `18m`).
  - Predicted VRAM: `ctrl` ~9–11 GiB peak (declare `--vram 13`), `lossless` ~11–13 GiB peak (declare `--vram 16`, tighten from slice 1 measured peak `x 1.25` for slice 2 and scoring!).
  - Predicted host anon RSS (`workers=3`, `prefetch_factor=4`, mmap stores): ~1.8 GB parent + 3 x 0.45 GB workers + ~0.5 GB compile = **~3.7 GB** (declare `--memory-max 6G`, tighten from slice 1 measured peak!).
  - Target `gpulog busy`: **>= 50%** (expected 70–85% on steady slices since `wtrain` uses compiled static CUDA graphs and 3 forkserver workers with Numba kernels).
- **GPU scoring (`w1`, `clean_z`, `np500`, `H1`, `top30`):**
  - Predicted ~2–4 min per panel per arm (~15–25 GPU-min total across all 3 arms), each lease `<= 15 min`, priority 2.

### Measured Results (2026-11-24, `data/tmp/writer_lossless_20261123/ab_read.json`, mlq 24750 / 24772 / 24781)

All three arms completed 9,000 steps (`lossless_s0` final slice 6k→9k `mlq 24750`: `605 s`, `5.97 steps/s`, `6.4 GiB` anon peak, `20.9 GiB` VRAM peak, **83% GPU busy**; full 5-panel scoring `mlq 24772`: `488 s`, `2.6 GiB` anon, `3.4 GiB` VRAM, **57% GPU busy**; paired bootstrap read `mlq 24781`: `26 s`, `1.23 GiB` anon).

| Panel & Metric | `ctrl_s0` | `ctrl_s1` | `lossless_s0` | `lossless_s0 - ctrl_s0` [95% CI] | `lossless_s0 - ctrl_s1` [95% CI] | Seed gap (`s1 - s0`) |
|---|---:|---:|---:|---:|---:|---:|
| S1 `evidence` (nats) | 6.544 | 6.452 | **7.004** | **+0.460** | **+0.552** | -0.092 |
| S1 `e180` / `other` evidence | 11.232 / 1.855 | 11.110 / 1.795 | **11.845 / 2.163** | +0.612 / +0.308 | +0.735 / +0.368 | -0.123 / -0.060 |
| S1 `own_rr_sel` | .6614 | .6629 | **.6935** | **+.0321** | **+.0306** | +.0015 |
| S1 `pmi_rr_sel` | .5235 | .5346 | **.5600** | **+.0365** | **+.0254** | +.0111 |
| `clean_z` all RR@25 (n=738) | .3771 | .3748 | **.4188** | **+.0417 [+.0208,+.0621]** | **+.0440 [+.0235,+.0643]** | -.0023 |
| `clean_z` all PMI (nats) | 4.513 | 4.711 | **5.494** | **+0.981 [+0.460,+1.498]** | **+0.783 [+0.223,+1.346]** | +0.198 |
| `clean_z` `z_other` RR / PMI (n=534) | .4215 / 5.965 | .4185 / 6.317 | **.4759 / 7.687** | **+.0544 / +1.722** | **+.0574 / +1.371** | -.0030 / +0.351 |
| `clean_z` `z_np` RR / PMI (n=204) | .2609 / 0.711 | .2605 / 0.507 | **.2694 / -0.248** | +.0085 / -0.959 [-1.96,+.11] | +.0090 / -0.755 [-1.80,+.28] | -.0005 / -0.204 |
| `np500` MRR@25 (n=500) | .3941 | .3780 | **.4049** | +.0108 [-.0121,+.0345] | **+.0269 [+.0029,+.0512]** | -.0161 |
| `np500` truth PMI (nats) | +0.701 | +0.492 | **+1.221** | **+0.520 [-0.000,+1.066]** | **+0.729 [+0.185,+1.265]** | -0.210 |
| `np500` right-minus-perm (nats) | +8.706 | +8.711 | **+9.287** | +0.580 [-0.075,+1.292] | +0.576 [-0.105,+1.271] | +0.005 |
| `boardw` +2q raw | .7559 | .7472 | **.7609** | +.0050 [-.0039,+.0136] | +.0137 [-.0016,+.0305] | -.0087 |
| `boardw` +2q debumped | .7077 | .6961 | **.7135** | +.0059 [-.0056,+.0166] | +.0175 | -.0116 |
| `boardw` `e180/C2` | .8967 | .8981 | **.8997** | **+.0029** | +.0016 | +.0014 |
| `H1` fused +2q RR@25 (n=105) | .1711 | .1926 | **.1778** | +.0068 [-.0181,+.0310] | -.0148 [-.0484,+.0204] | +.0216 |
| `top30` density shift (`np500` / `H1`) | .0116 / .0000 | .0029 / .0000 | **.0321 / .0020** | PASS (< 0.05 SD) | PASS (< 0.05 SD) | |

### Verdict & Caveats

- **PASSES every clause of the pre-registered kill rule** (`clean_z` PMI `+0.981 [+.460,+1.498] >= +0.5 nats` with 95% CI > 0, `np500` PMI `+0.520 / +0.729`, `e180/C2 +.0029 >= -.005`, `top30` shift `0.0321 / 0.0020 < 0.05 SD`, non-negative `boardw` `+.0050/+.0059` and `H1` `+.0068`). Merged to `main`.
- **Honest subgroup note & diagnostic (author `a3d7ff73`):** on `clean_z/z_np` (n=204), `lossless_s0` lifted RR@25 (`+.0085`) and Top-1 (`+.0110`) even though raw `truth_pmi_nats` dipped `-0.959 [-1.962, +.110]`. Direct inspection of `ab_read` outputs explains why: under 182 aligned ions the conditional posterior is sharper across the board — rival PMI drops `-0.93 nats` (`-20.76` vs `-19.83/-19.79`), so **truth-minus-rival discrimination improves** (`+18.26` vs `+17.81/+17.46` canon; `+20.77` vs `+20.67/+20.57` PMI). On `z_other` (n=534), truth-minus-rival canon jumps `+4.11 nats` (`+31.77` vs `+27.65/+28.11`). On `np500`, formula prior (`-21.007` vs `-21.008`) and permuted-spectrum score (`-29.072` vs `-29.014`) match `ctrl_s0`, confirming 100% of the `+0.520/+0.729` PMI and `+0.580` right-minus-perm lift is pure matched-spectrum likelihood. On `H1` (n=105), median truth PMI flips from negative (`-0.834/-0.139`) to positive (`+0.337 nats`). Systems: `_BatchPrefetcher` + `MADV_RANDOM` + deferred worker spawn lifted `wtrain` `gpulog` busy from `23.9%` to `87.6%` (`24708`) / `82.7%` (`24750`) at `5.98 steps/s`.
- Unit tests: `pytest tests/test_writer_lossless.py` (`mlq 24782`): **5 passed in 3.10 s** (full aligned suite: **153 passed**).
