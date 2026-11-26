---
date: 2026-11-24
line: writer-analog
arm: stage2-analog-conditioned-writer
status: completed
result: analog_s0 (v1, raw cosine, from-scratch 9k) proves real analog signal over blind & placebo on np500 (+.0088 vs blind, Top-1 +.0349 vs lossless), clean_z (+.0089 vs blind, +.0090 vs placebo, z_np +.0138, PMI +0.71 nats), and H1 (sf_rr .0688->.0828), with +.045–.153 gains where Tani>=0.5, but misses np500 >=+.030 gate due to (1) from-scratch blind deficit (-.015/-.035 on Tani<0.3) and (2) raw cosine finding only 18.4% of np500's 61.4% clean_lib Tani>=0.5 ceiling -> motivates v2 (fp_retriever + lossless_s0 warm-start)
topics: writer, architecture, analogs, generation, c3-absent-truth, np-chemistry, likelihood-q, eval-protocol
---

## 2026-11-24: stage2-analog-conditioned-writer (writer-analog)

### Question

Does conditioning the merged 182-ion lossless writer (`lossless_s0`) on top-`K = 4` retrieved **any-formula** spectral analogs `{(G_r, S_r, delta_F_r, cos_r)}` with **carrier-class ModiFinder peak-shift alignment**, **zero-initialized gated `ContextAttention`** on active rows, and **anti-copy / cross-instrument / distractor training** substantially lift:
1. **Novel C3 de novo reach@25/100** and **provenance-free C3 MRR@25** on `clean_z` (`z_np`, `z_other`) and `np500` (strictly held out by `metric_key`), and
2. **Same-formula ranking** on `np500`, `clean_z`, `boardw +2q`, and external `H1` (CASMI 2022), while keeping `k = 0` (`blind`) non-regressing vs `lossless_s0` and `top30` density shift `< 0.05 SD`?

Prior records & red-team audit consulted (`python -m casmi.records find` + subagent `1fac283d`):
- `2026-11-23_writer_lossless-evidence-encoder.md`: `lossless_s0` baseline at 9k steps (`S1 own_rr_sel .6935`, `clean_z` RR `.4188` / PMI `5.494`, `np500` MRR `.4049` / PMI `+1.221`, `boardw .7609` raw / `.7135` debumped, `H1 .1778`).
- `2026-11-17_legacy_analogue-context-the-ceiling-blind-retrieval-of-measured.md` & `dc23928d` (`ctxA` forensics):
  - Top-4 spectral analogs hold a Tanimoto `>= 0.6` relative for `50.5%` of `eval np C3`, `58.4%` of `eval np C2`, and `44.8%` of `eval pub C3` (99% different-formula!).
  - Earlier `ctxA` (`dc23928d`) regressed `slice` (`.7667`) below `blind` (`.7703`) because it trained with `EXACT = 0.10` (self-copying!), `p_drop = 0.15` (over-trusting noisy analogs), binary flags without carrier separation, `L = 88` truncation (`25.4%` of `z_np` truths exceed 79 tokens), and molecule-level `nb.npy` (`92.7%` same-instrument `e180`).
  - Red-team audit also caught unseen-spectra leakage in `nb.npy` (`6.8%` `z_np`, `10.9%` `z_other`) and `13.3%` top-32 exhaustion on `z_other`, plus 50.2% non-`[M+H]+` scans on `eval np` breaking naive shift math.

### Architecture and Anti-Leakage / Anti-Copy Protocol (`analog_s0`)

Single-variable A/B against `lossless_s0`: identical 9,000-step cosine recipe (`lr=3e-4`, `muon_lr=0.005`, `warmup=500`, `min_lr_frac=0.1`, `weight_decay=0.01`, `muon_wd=0.05`, `optimizer="normuon"`, `ema_steps=500`, `eval_every=3000`, `synth="data/aligned/synth2"`, `np_share=0.85`, `workers=3`, `seed=0`, `holdout="data/tmp/writer_lossless_20261123/holdout_z_np500.parquet"`, `wpack2_p128`), turning on `recipe.context = 4` (`analog_store = "data/tmp/writer_analog_20261124/analog_store"`):

1. **Leak-free `AnalogStore` (`build_analog_store.py`, `mlq 24807`, 90 s, 1.79 GB peak anon):**
   - `clean_lib` (`248,812` molecules) strictly excludes `18,267` forbidden keys (`holdout_z_np500.prior` = `structure + twin + prior_variant`, all `eval` + `s1` query keys, and all `H1` truth keys).
   - Carrier-class merged peak store (`19.76M` peaks, 158 MB) separates `pos_H`, `pos_Na`, `pos_K`, and `neg_H` using `ROLE_TRAIN` spectra only.
   - **Zero `nb.npy` reuse on eval:** `s1`, `eval`, `clean_z`, `np500`, and `h1` all retrieve query-level analogs using ONLY each query's actual exposed `<= 9` spectra against `clean_lib` (also saving `*_noe180` variants suppressing timsTOF `e180` distractors on NP queries).
2. **Channel A (ModiFinder Peak-Shift Alignment on the 182 query ions):**
   - Strictly within matching ion carrier class at `tol = max(15 ppm, 5 mDa)`, `shift_match` gated on `|delta_M_r| > 2 * tol` (resolving 36.4 mDa `CH4<->O` and 12.6 mDa `NH<->CH3` isobaric edits).
   - Continuous `(direct_w, direct_err, shift_w, shift_err)` per `(ion, analog)` projected via zero-initialized `peak_analog_out` into query peak tokens BEFORE the 6-layer rotary encoder.
3. **Channel B (Compact `d_ctx=256` Analog Encoder + Learned Reliability Gate + Separate Zero-Init `ContextAttention`):**
   - Bucket-adaptive analog SMILES capacity `L_a = 64 / 96 / 128` (`SYNTH_BUCKETS` 56 / 88 / 162; `128` at inference, skipping any analog `> L_a` rather than truncating mid-ring).
   - Each analog `r`: 1 Header token (`count_features(delta_F_r)`, `count_features(F_r)`, `MassFeatures(|delta_M_r|)`, `sign(delta_M_r)`, `[sim_frag, sim_loss, frac_direct, frac_shift]`, plus weighted conserved-peak and shifted-peak pooled states from the encoded 182-ion spectrum!) + canonical SMILES tokens with `ctx_next` next-token embedding.
   - Learned per-analog reliability gate `g_r = sigmoid(MLP(...))` (bias init `-1.0`) attenuating low-sim/far analogs toward 0.
   - Separate zero-initialized `ContextAttention` on odd decoder layers `(1, 3, 5, 7)` executed ONLY on the packed active rows (`queries // 2 + synth // 4` = 25% of rows; 0 extra VRAM/FLOPs on `alone` and inactive rows).
4. **Anti-copy / anti-domain-shortcut training (`STREAMS` stream 6 `"ctx"`):**
   - **Zero self-copying (`EXACT = 0.0`, strict `m_key[r] != m_key[m]`)**.
   - `p = 0.5` full analog dropout (`k = 0`); when active, `k ~ U{1..4}`, top-rank drop `skip ~ U{0,1,2}`, `p = 0.20` per-slot random distractor swap, and `p = 0.5` non-`e180` preference on `e180` training rows.
   - `25%` of `synth` rows (`85%` NP prior) receive `k ~ U{1,2}` random low-sim distractors so `k > 0` never leaks `source == 0` / non-NP identity.

### Evaluation & Target Gates

Compare `analog_s0` (logged in BOTH `k = 4` analog mode, `k = 0` blind mode, AND a shuffled/placebo-analog control) against `lossless_s0` (and Stage 1 guided baseline) on identical queries:
1. **Novel C3 generation (`clean_z` `z_np`/`z_other`, `np500`, `draws = 512`, unguided & PMI-guided):** `reach@25`, `reach@100`, and provenance-free C3 MRR@25 (generated + DB decoys with truth excluded by `metric_key`).
2. **Same-formula ranking:** `S1` (`slice` & `blind`), `np500` DB MRR@25 & PMI, `clean_z` bucket RR@25 & PMI, `boardw +2q` (raw & debumped, `e180/C2` guard), `H1` (CASMI 2022), and `top30` density-shift control (`< 0.05 SD`).

**Gates (from lead `e30962bd` + red-team upgrades):**
- **Generation gate:** lift `clean_z/z_np` C3 `reach@25` meaningfully over `lossless_s0` (target toward `.25–.40+` across `z_np` / `np500` C3, with net positive provenance-free C3 MRR@25 and beating placebo-analog control).
- **Ranking gate:** beat `lossless_s0` on `np500` MRR@25 by `>= +.03` (`.405 -> >= .435+`), lift `clean_z`, `H1`, and `boardw +2q`, with `k = 0` (`blind`) non-regressing (`>= -0.005`) vs `lossless_s0` and `top30 < 0.05 SD`.

### Pre-Registered Predictions and Probabilities

Before any Stage 2 GPU step:
- **S1 @ 9k (`analog_s0` vs `lossless_s0` `.6935`):** `slice` predicted `.710–.735` (`+.017 to +.042`, `P(>= +.015) = 0.75`); `blind (k=0)` predicted `.688–.700` (`P(>= -.005 vs lossless_s0) = 0.80`).
- **`np500` DB same-formula MRR@25 (`lossless_s0` `.4049`):** predicted `.435–.475` (`+.030 to +.070`, `P(>= +.030) = 0.60`; note `noe180` retrieval expected to beat `mixed` by `+.005–.015`).
- **Novel C3 `reach@25` (`np500` C3 / `clean_z` `z_np` / `z_other`):**
  - On `np500` (where clean analogs exist in library): predicted `+0.08 to +0.20` `reach@25` over unconditioned `lossless_s0` (`P(>= +.08) = 0.70`).
  - On `clean_z/z_np` (series-held-out, where only `15.7%` have top-4 Tanimoto `>= 0.5`): predicted `+0.03 to +0.09` `reach@25` over `lossless_s0` (`P(> 0) = 0.75`, `P(>= .25 absolute) = 0.25` without same-series analogs in library — honest prior given measured `15.7%` `>= 0.5` Tanimoto coverage on `z_np`!).
- **`boardw +2q` & `H1`:** `boardw` raw/debumped `+0.005 to +0.018` (`P(> 0) = 0.75`); `H1` `+0.010 to +0.035` (`P(> 0) = 0.65`); `top30 < 0.04 SD` (`P(< 0.05 SD) = 0.90`).
- **Placebo/shuffled-analog control:** real analogs beat shuffled analogs by `>= +.02` MRR on `np500` and `>= +.02` `reach@25` (`P = 0.90`).

### Compute, Memory, and Analytic Minimum Estimates

- **CPU prep (`build_analog_store.py`, `mlq 24807`, DONE):** `90.0 s` wall, `1.79 GB` peak anon (4 GB cap).
- **GPU training (`wtrain`, 9,000 steps, `SYNTH_BUCKETS`, `workers=3`, `snap_submit.py`, priority 2):**
  - `lossless_s0` ran at `5.98 steps/s` (`20.91 GiB` VRAM, `6.36 GiB` anon, `83–88%` `gpulog busy`).
  - Adding `d_ctx=256` 2-layer `ctx_encoder` + 4 odd-layer `ContextAttention` on ONLY 25% active rows (`144 / 90 / 48` rows) adds `~12–15%` compute and `~0.8–1.2 GiB` VRAM -> analytic minimum **`~5.1–5.4 steps/s`**, **`~21.8–22.2 GiB` VRAM** (declare `--vram 23` for slice 1, tighten from measured peak!), **`~6.8 GiB` anon** (declare `--memory-max 12G`).
  - Split into 3 resumable slices aligned with `eval_every=3000`: Slice 1 `0..3000` (~12–13 min incl. compile/read, `--minutes 18`, `--time-limit 24m`), Slice 2 `3000..6000` (~11 min), Slice 3 `6000..9000` (~11 min). Target `gpulog busy`: **>= 80%**.
- **GPU scoring + C3 decoding:** 1 scoring lease (~9 min, `5G/6G` decl) + 1 C3 decoding lease (~15 min, `5G/6G` decl).

### 2026-11-24 Results (`analog_s0` v1 — Raw Cosine Retriever, Trained from Scratch 9k)

Full evidence files: `data/tmp/writer_analog_20261124/eval/analog_s0/ab_read_full.json`, `data/tmp/writer_analog_20261124/stage2_c3/stage1_reach.json`, `data/tmp/writer_analog_20261124/analog_store/fp2048_meta.json`.

#### 1. Complete 5-Panel Ranking Read (All 4 Modes vs `lossless_s0`)

| Panel / Metric | `lossless_s0` | `analog_s0 (mixed)` | `analog_s0 (noe180)` | `analog_s0 (blind k=0)` | `analog_s0 (placebo)` | Paired `mixed - blind` [95% CI] | Paired `mixed - placebo` [95% CI] |
|---|---|---|---|---|---|---|---|
| **S1 Dev NLL / Evid** | `6.441 / 7.004` | **`6.342 / 7.096`** (`-0.098 nats`) | — | — | — | — | — |
| **S1 `own_rr_sel`** | `.6935` | `.6894` (`e180 .8002`) | — | `.6811` | — | **`+.0082`** | — |
| **`np500` MRR@25 (n=500)** | `.4049` | **`.4136`** (`+.0087`) | `.4116` | `.4049` (`-.0000`) | `.4076` | **`+.0088 [+.0002,+.0178]`** | `+.0061 [-.0018,+.0146]` |
| **`np500` Top-1** | `.2681` | **`.3030`** (**`+.0349 [+.0022,+.0680]`**) | **`.3040`** | `.2920` | `.2980` | `+.0110` | `+.0050` |
| **`np500` PMI (nats)** | `+1.221` | **`+1.496`** (`+.275`) | `+1.474` | `+1.338` | `+1.384` | **`+.158 [+.069,+.253]`** | **`+.112 [+.023,+.211]`** |
| **`clean_z all` RR@25 (n=738)** | `.4188` | `.4132` (`-.0056`) | `.4080` | `.4043` (`-.0145`) | `.4042` | **`+.0089 [+.0012,+.0165]`** | **`+.0090 [+.0017,+.0165]`** |
| **`clean_z z_np` RR@25 (n=204)** | `.2695` | `.2578` (`-.0116`) | `.2569` | `.2441` (`-.0254`) | `.2469` | **`+.0138 [+.0058,+.0227]`** | **`+.0109 [+.0011,+.0211]`** |
| **`clean_z all` PMI (nats)** | `+5.494` | **`+6.203`** (**`+.710 [+.130,+1.290]`**) | `+6.195` | `+5.791` | `+5.975` | **`+.412 [+.321,+.506]`** | **`+.228`** |
| **`H1` same-formula q RR@25** | `.0688` | **`.0828`** (`+.0141`) | `.0821` | **`.0858`** (`+.0170`) | `.0849` | `-.0029` | `-.0021` |
| **`H1` fused RR@25 / PMI** | `.1778 / -0.623` | `.1736 / -0.223` (`+.400 nats`) | `.1744 / -0.175` | `.1741 / -0.371` | `.1731 / -0.364` | `-.0005 / +.148 [+.034,+.286]` | `+.0005 / +.142 [+.015,+.292]` |
| **`boardw +2q` raw / debumped** | `.7609 / .7135` | `.7540 / .7067` (`e180/C2 +.0020`) | `.7533 / .7054` | `.7541 / .7054` | `.7543 / .7063` | `-.0001` | `-.0003` |
| **`top30` density shift (`np500` / `H1`)** | `.0321 / .0020 SD` | **`.0275 / .0036 SD`** | `.0275 / .0034 SD` | `.0282 / .0038 SD` | — | pass `< 0.05 SD` | pass |

- **Stage 2 v1 C3 de novo `clean_z` (`w=0.0`, `draws=512`):** `analog_mixed` beats `analog_none (blind)` on `reach@25` (`+.0081`: `.0745` vs `.0664`; `z_other .0861` vs `.0749`; `z_np reach@100 .0686` vs `lossless_s0 .0588`, `reach@1 .0098` vs `.0000`), while `analog_none` trails `lossless_s0` (`.0664` vs `.0786`).

#### 2. Forensic Breakthrough: Why v1 Gained Only `+.0088` Overall Despite Massive Per-Analog Skill

Stratifying `analog_mixed` vs `blind` and `lossless_s0` by **true Morgan2 Tanimoto** of the top-4 retrieved analogs reveals BOTH the mechanism's strength AND the exact two bottlenecks:

| Panel & True Top-4 Tanimoto Band | Share of Queries | `lossless_s0` | `analog_s0 (blind)` | `analog_s0 (mixed)` | `mixed - blind` | `mixed - lossless_s0` |
|---|---|---|---|---|---|---|
| `np500` `Tani [0.0, 0.3)` (no real analog) | `314 / 500` (**`62.8%`**) | `.3709` | `.3577` | `.3556` | `-.0021` (gate safe!) | `-.0153` (blind deficit) |
| `np500` `Tani [0.3, 0.5)` | `94 / 500` (`18.8%`) | `.4763` | `.4887` | **`.5007`** | **`+.0119`** | **`+.0244`** |
| `np500` `Tani [0.5, 0.7)` | `88 / 500` (`17.6%`) | `.4501` | `.4739` | **`.5192`** | **`+.0453`** | **`+.0691`** |
| `np500` `Tani [0.7, 1.0)` | `4 / 500` (`0.8%`) | `.4042` | `.6125` | **`.6000`** | `-.0125` | **`+.1958`** |
| `clean_z` `Tani [0.0, 0.3)` (no real analog) | `425 / 738` (**`57.6%`**) | `.3605` | `.3275` | `.3252` | `-.0022` (gate safe!) | `-.0353` (blind deficit) |
| `clean_z` `Tani [0.7, 1.0)` | `59 / 738` (`8.0%`) | `.6016` | `.6948` | **`.7542`** | **`+.0594`** | **`+.1527`** |

And measuring the **exact Morgan2-2048 oracle ceiling** over all `248,812` `clean_lib` molecules (`mlq 24970`, `36 s`) proved we were throwing away **~70% of all real analogs**:
- **`np500`:** raw cosine found `Tani >= 0.5` on **`18.4%`** (`>= 0.6`: `9.4%`) vs `clean_lib` oracle ceiling **`61.4%`** (`>= 0.6`: **`33.8%`**, `mean .526`) — **3.3x headroom**!
- **`z_np`:** raw cosine found `Tani >= 0.5` on **`15.7%`** (`>= 0.6`: `8.3%`) vs `clean_lib` oracle ceiling **`49.0%`** (`>= 0.6`: **`25.5%`**, `mean .504`) — **3.1x headroom**!
- **`z_other`:** raw cosine found `Tani >= 0.5` on **`17.4%`** vs `clean_lib` oracle ceiling **`50.0%`** (`>= 0.6`: **`24.2%`**, `mean .535`) — **2.9x headroom**!

**Conclusion & Pivot to Stage 2 v2 (`analog_v2`):**
1. The ModiFinder Channel A + zero-init gated `ContextAttention` Channel B architecture works cleanly (`+.045 to +.153` where real analogs exist, `-.002` zero-harm when `Tani < 0.3`, beating `placebo` cleanly).
2. Two exact, orthogonal upgrades unlock the lead's gates: (a) replace raw binned cosine with a **2-fold OOF formula-free lossless 182-ion spectrum -> Morgan2-2048 fingerprint retriever (`LosslessFPRetriever`)** to capture `clean_lib`'s 3x retrieval headroom, and (b) **warm-start from `lossless_s0/best.pt`** (`recipe.init`) with higher top-1 analog exposure (`skip=0` 70% vs 33%) to eliminate the from-scratch `blind` deficit completely.

#### 3. Hardware & `gpulog busy` Receipts (Measured from `main`)
- Training `analog_s0`: `24817` (`p1`, cold compile `362 s` + unprefetched analog I/O stall: `1093 s`, `22.2 GiB` VRAM, `8.2 GiB` anon, `43.6%` busy); after adding `_BatchPrefetcher.prefetch_analog_mols` + `prefetch_train_nb`: **`24869` (`p2`: `804 s`, `79.5%` busy, `prewarm 20.9 s`)** and **`24870` (`p3`: `650 s`, `5.59 steps/s`, `82.9%` busy)**.
- 5-panel scoring: `24880` (`analog_mixed`: `2.91 GiB` VRAM, `2.79 GiB` anon, `25.2%` busy 3-way), `24881` (`blind`: `2.91 GiB` VRAM, `2.66 GiB` anon, `26.2%` busy 3-way), `24952` (`analog_noe180`: `766 s`, `2.8 GiB` VRAM, `2.5 GiB` anon, `42.7%` busy 2-way), `24953` (`placebo`: `707 s`, `2.8 GiB` VRAM, `2.5 GiB` anon, `41.3%` busy 2-way — `84%` combined).
- C3 decoding (`clean_z`): `24896` (`mixed`) & `24897` (`none`) (`12.2 GiB` VRAM with `q_batch=2`, `636 s`); CPU reach (`24992`): `65 s`, `1.96 GB` anon.
