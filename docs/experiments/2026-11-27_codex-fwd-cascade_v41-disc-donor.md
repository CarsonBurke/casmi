---
date: 2026-11-27
line: codex-fwd-cascade
arm: v41-disc-donor
status: completed
result: "Falsified standalone vs v4-cascade (W1 clean 65.86% vs 67.93%, W1 NP 60.14% vs 63.64%, W1 disj .2926 vs .3154, NP500 .5881 vs .5965, H1 .1942 vs .2162), though donor-centring lowered NP500 perm .0959->.0884 and lifted refit 4-engine NP500 OOF to .6650 (+.0255 vs v3.1, passing perm .0987 & rho .239); diagnosed to +41% logit over-sharpening without R/Q + 73.8% E180 / acquire_broad=0.35 / domain=3 mismatch in steps-0. Keep Forward-v4-cascade as flagship."
topics: forward-model, architecture, training-recipe, shortcut-leakage, eval-protocol, speed
code: scripts/fwd_cascade/train_disc.py, scripts/fwd_cascade/eval_run.py, scripts/fwd_cascade/frontier.py
scratch: data/tmp/codex_fwd_v41_disc_20261127
---

## 2026-11-27 · Stage 2B Forward-v4.1-disc: Corpus-Wide Donor-Centered Same-Formula Contrast + Full NLL Anchor

### Motivation & Prior Evidence

`Forward-v4-cascade` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`, commit `96a851d7`) recovered `61.6%` of the W1 clean pair gap (`64.24% → 67.93%`) and `82.6%` of the W1 NP gap (`50.35% → 63.64%`), reached `.5965` NP500 K128 (tying leaked Kin2 `.6002` with zero discriminative loss while passing `perm=.0959`, `rho=.2014`), lifted `H1` to `.2162` (`v7+fwd .2319`), and improved 4-engine OOF on W1 (`+.0051`), H1 (`+.0311`), and NP500 (`+.0059`).

Remaining headroom: `Forward-v4-cascade` trained purely on positive generative peak NLL with zero corpus-wide same-formula discriminative contrast. By contrast, `Omni Kin2` (`2026-11-25_omni-np_kin2-gap.md`) gained `+.0495` NP500 MRR from corpus-wide donor-centered matching (`casmi.omni.objective.matching`), while `codex-shared-yield` (`2026-11-26_codex-shared-yield_quartet-fit.md`) failed because it froze the entire graph trunk and fine-tuned only 10 output tensors on tiny 8,699 quartets without the full positive corpus.

### Treatment (`Forward-v4.1-disc`, Strictly Zero-Exposure)

- **Warm-start parent:** `runs/forward/v4-cascade-normuon/ema_fixed.pt` (`7,608,720` params, `frag_layers=2, frag_heads=4, frag_cascade=True, noise_gate="peak", library=False`).
- **Sealed zero-exposure V4 corpus-wide donor stream:** `data/tmp/omni_np_v4_20261125/joint-startup/d3059f2411c7be1c589e4e5086aff67bf0a2b4980738c6032a10aea31e5d81e9/steps-0` (`5,176` pre-packed steps across 3 static `OmniShape`s, `50,118` same-formula donor units = `41,922` ordinary up-to-64 lists + `8,196` matched pairs, `181,954` rank members, `12,860,495` candidate-scan cells, `638,639` interleaved NLL scans; `zero_exposure=true`, `copy_scans=0`, `positive_keys=0`, `negative_keys=0`, identical V4 corpus manifest `88ffe07beee56...`).
- **Full-corpus positive NLL anchor:** Interleave 1 full-corpus positive epoch step (`data/tmp/path_ion_full_20261126/epoch`, `812` steps, `1,601,698` scans, `240,400` owners) every 6 joint steps so 100% of all heavy/Na/Cl/minor-adduct positive spectra anchor generative likelihood alongside all `5,176` joint donor steps (`5,988` total updates).
- **Exact shortcut-immune objective:**
  - Joint donor steps: `L = NLL / NLL_AVG + 0.5 * (donor_centred_CE + 1.0 * query_QCE) / UNITS_AVG` via `casmi.omni.objective.matching(Scores(ll, w, r=None), u)` (every structure-only term `f(c)` and every query-only scale `a(i)` cancels identically).
  - Candidate-blind `PeakNoise` computed once per distinct spectrum slot (`uspectra=256`, `upeaks=16,384` via GPU `peak_features`, verified within `1.2e-7` of `PeakFeatureSidecar` and bit-exact with `ForwardModel.noise_logits`) and gathered to instance peaks (20× faster and leaner).
  - `ce_missing=0.35` on both streams to protect and improve zero-CE `H1` / `H1 heavy`.
- **Warm-start optimizer (matching Kin2's 0.2× loaded LR discipline):** `NorMuon` (`muon_lr=1e-3, muon_wd=0.05`) + `AdamW` (`lr=8e-5, wd=0.05, betas=(0.9, 0.98)`), 5% warmup (`300` steps), cosine decay to `0.05×`, EMA `0.996`.

### Predictions & Promotion Gates

- W1 clean fixed pairs (`n=1,548`): target `70%+` (vs `67.93%` v4-cascade, `70.22%` Fwd-v2).
- W1 NP clean pairs (`n=143`): target `66%+` (vs `63.64%` v4-cascade, `66.43%` Fwd-v2).
- NP500 K128 standalone: target `.62–.65+` (vs `.5965` v4-cascade, `.6002` Kin2); **strict shortcut gates `table_perm <= .100` (pure & frozen-tail) and `median Spearman <= .25`**.
- H1 K128: preserve/beat `.216–.23+` overall and lift `H1 heavy` back `>= .10` (vs `.0800` v4-cascade, `.0997` v3.1), Na `>= .12`.
- W1 `disjoint_1713`: standalone `.33–.36+` (vs `.3154`) and positive 4-engine OOF gain.

### Compute Forecast & Analytic Minimum

- Joint shapes peak at `pairs=2.47M, frags=524k` (~2× positive epoch shapes). All 5 shapes (3 joint + 2 pos) share one CUDA graph memory pool.
- 39-step GPU profile (all 5 shapes warmed + captured): forecast `120–300 s` wall incl. compile, `4–6 GiB` host anon, `18–25 GiB` VRAM (declare `7.5G` host, `25G` VRAM, `8m` until measured).
- Full `5,988`-step fit (`5,176` joint + `812` positive): analytic minimum `~600–750 GPU-s` (`~110–140 ms/joint step`, `~65 ms/pos step`); forecast `12–20 min` wall (reprice caps from measured profile before launching full fit).
- 5-panel held scoring + report + 4-engine frontier: known `~510 s` GPU (`4.93 GiB` VRAM) + `~45 s` CPU.

---

## 2026-11-27 · Measured Results & Root-Cause Analysis (Falsified Standalone; Keep `Forward-v4-cascade`)

### Compute & Job Receipts (Snapshot `2e5f76763e11`, Zero-Exposure V4 Copy-Closed)

- **Profile (`mlq 27521`, 46 steps across 3 joint + 2 pos shapes):** `wall=140.7 s`, `joint_cuda_p50=104.8 ms`, `pos_cuda_p50=63.3 ms`, `allocated=18.53 GiB`, `vram_peak=30.4 GiB`, `anon_peak=4.30 GB`, zero overflows/NaNs. (Also tested manual pair-MLP activation checkpointing in `mlq 27523`, snapshot `393cc5b96eb7`: slower at `122.3 ms` and higher allocated `19.45 GiB` because Inductor already fuses pointwise pair ops; reverted.)
- **Full Fit (`mlq 27524`, 5,988 updates = 5,176 joint + 812 pos):** `wall=668.2 s` (`11.1 min`), `joint_cuda_p50=106.9 ms`, `pos_cuda_p50=64.1 ms`, `gpu_busy_share=0.911`, `vram_peak=29.56 GiB` (declared `30 G`), `anon_peak=3.71 GB` (declared `8 G`), `loader_wait=8.3 s` (`1.4 ms/step`), `181,954` rank members, `429,960` joint NLL draws, `1,601,698` full-corpus positive draws. Checkpoint: `runs/forward/v41-disc-donor/ema_fixed.pt` (SHA256 `ff442c12c7b335ce253a3175b484bb6e8b0c4d6bcaa9471a14237f87d1591ea7`).
- **Held Score (`mlq 27525`):** `wall=334.4 s`, `vram_peak=4.73 GiB`, `anon_peak=3.52 GB`.
- **Held Report (`mlq 27526`):** `wall=11.0 s`, `anon_peak=1.35 GB` (`data/tmp/codex_fwd_v41_disc_20261127/held-report/report.json`).
- **4-Engine Frontier (`mlq 27527`):** `wall=22.3 s`, `anon_peak=1.50 GB` (`data/tmp/codex_fwd_v41_disc_20261127/frontier-report/report.json`).

### Held Gate Table (`Forward-v3.1` vs `Forward-v4-cascade` vs `Forward-v4.1-disc` vs Legacy `Fwd-v2`)

| Metric (Panel) | `v3.1` | `v4-cascade` | `v4.1-disc` | `v4.1 - v4` | Legacy `Fwd-v2` |
|---|---:|---:|---:|---:|---:|
| **W1 clean pairs (`n=1,548`)** | `64.24%` | **`67.93%`** | `65.86%` | `-2.07 pp` | `70.22%` |
| **W1 NP clean pairs (`n=143`)** | `50.35%` | **`63.64%`** | `60.14%` | `-3.50 pp` | `66.43%` |
| **W1 Pub clean pairs (`n=851`)** | `59.64%` | **`63.34%`** | `60.46%` | `-2.88 pp` | `65.45%` |
| **W1 E180 clean pairs (`n=554`)** | `74.91%` | **`76.08%`** | `75.63%` | `-0.45 pp` | `78.52%` |
| **W1 `disjoint_1713` MRR@25** | `.28339` | **`.31537`** | `.29264` | `-.02273` | — |
| **NP500 K128 MRR@25** | `.57800` | **`.59651`** | `.58815` | `-.00836` | `.60023` (Kin2) |
| **NP500 table MRR@25** | `.57976` | **`.59727`** | `.59013` | `-.00714` | — |
| **NP500 `table_perm` / median `rho`** | `.0944 / .207` | `.0959 / .201` | **`.0884 / .214`** | `-.0075` perm | — |
| **H1 K128 all (`n=154`)** | `.20295` | **`.21624`** | `.19423` | `-.02201` | `.16695` |
| **H1 heavy (`n=49`)** | `.09971` | `.07999` | `.07645` | `-.00354` | — |
| **H1 sodium (`n=21`)** | `.12205` | `.12942` | **`.14730`** | `+.01788` | — |
| **H1 chloride (`n=10`)** | `.06000` | `.04048` | `.02955` | `-.01093` | — |
| **4-engine W1 OOF (refit / frozen)** | `.44617` | **`.45122`** / `.45014` | `.44875` / `.45039` | `-.00247` / `+.00025` | — |
| **4-engine H1 OOF (refit / frozen)** | `.22750` | **`.25859`** / `.25072` | `.24479` / `.24741` | `-.01380` / `-.00332` | — |
| **4-engine NP500 OOF (refit)** | `.63954` | `.64336` (perm `.1118`) | **`.66500` (perm `.0987`, `rho .239`, PASS)** | **`+.02164`** | — |
| **H1 `stage2_score+four` (frozen)** | `.51453` | `.51722` | **`.51927` (`+.00474` sig)** | `+.00205` | — |

### Verified Root Cause of Standalone Regression (Not an Implementation Bug)

1. **Zero feature/implementation bug:** `gpu_peak_features` matched `PeakFeatureSidecar` to `0.000000` max abs diff across all 14 columns on `path_ion_full/epoch` step 0; measurement parameters (`offset_ppm`, `log_sigma_ppm`, `log_sigma_abs`) drifted only 1–5%.
2. **Direct emission logit over-sharpening without a Readout head (`R`) or Query weighting (`Q`):** Training `centred_top1` rose `+16.6 pp` (`66.88% -> 83.46%`) and `joint_ce` fell `1.531 -> 0.968`, but without `Omni`'s separate `R`/`Q` heads to absorb discriminative contrast, `alpha=0.5` donor-centred CE pushed directly into `ForwardModel`'s raw emission logits: W1 mean `|margin|` inflated `+41%` (`0.508 -> 0.718`), hidden modules drifted `12–18%` (`film 18.1%`, `frag_set 17.0%`, `cut_mlp 16.3%`, `peak_noise 15.9%`), and real-corpus `pos_nll` degraded `3.5x` mid-training (`0.104 -> 0.385`).
3. **Severe distribution & acquisition mismatch in `Omni`'s `steps-0` archive:** `steps-0` was packed for `Omni v4-joint` (`neutral_domain=true`, `kinetics` + `Q` + `R`):
   - `73.8%` of rank scans (`166,168 / 225,071`) are Enveda-180, matching the exact held-pool drop pattern: W1 E180 barely moved (`-0.45 pp`), while W1 Pub (`-2.88 pp`), W1 NP (`-3.50 pp`), and H1 (100% public, `-.0220`) dropped sharply.
   - `steps-0` applies `acquire_broad=0.35` synthetic peak truncation (`s_peaks` median `35` vs `94` in `path_ion_full/epoch`) and includes `s_domain=3` (unknown domain, absent from `path_ion_full/epoch`'s `[0, 1, 2]`).
4. **Why `NP500` 4-engine OOF jumped `+.0255` (`+.0216` over v4):** Donor-centring stripped candidate-only structure bias (`np500_table_perm` dropped `.0959 -> .0884`), expanding the ranker's `train_perm <= .100` feasible grid from `1` (`forward: 0.125`) to `4` (`forward: 0.625`) and passing both held `perm=.0987` and `rho=.239`.

### Verdict & Next Hypotheses

- **Do NOT promote `v4.1-disc` as flagship.** Keep **`Forward-v4-cascade`** (`runs/forward/v4-cascade-normuon/ema_fixed.pt`, commit `96a851d7`) as the standalone flagship Forward engine.
- **What stays open (Stage 2C candidates):**
  1. **Train `Forward-v4-cascade` to full compute parity with legacy `Fwd-v2` (24 passes vs 12 passes, + multi-CE / higher capacity):** `v4-cascade` only saw `4.38B` pairs (`11.7 GPU-min`), less than half of legacy `Fwd-v2`'s `9.84B` pairs, and its training NLL (`0.1106`) was still dropping steeply at pass 12.
  2. **Clean public-balanced, uncorrupted donor debiasing (or gentle `alpha=0.10`, 1:1 pos:joint, low LR `2e-5`):** Test whether stripping `steps-0`'s `acquire_broad=0.35` / `domain=3` / 74% E180 skew (or adding a detached/separate discriminative readout head `R` on top of frozen/gentle `v4-cascade`) captures the `perm .088` / `NP500` `.665+` complementarity *without* degrading standalone W1/H1 generative calibration.
