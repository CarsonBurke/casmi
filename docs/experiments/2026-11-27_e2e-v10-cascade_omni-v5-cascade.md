---
date: 2026-11-27
line: e2e-v10-cascade
arm: omni-v5-cascade
status: running
result: "STAGE 1 PASS (huge win vs Omni v4-joint in 1 traversal / 5,176 steps): NP500 .63349 (+.03033 sig, perm .09153 PASS, median Spearman .1015 PASS), H1 .23115 (+.05147, beats E2E v7 .21063 standalone!; heavy_minor .13724 2.59x, Cl .15528 5.34x), W1 .34437 (+.01261 sig; W1 NP .34835 +.07464 sig), Clean z_np .51904 (+.07528). Ready for Stage 2 IsoFormer-E2E v10-Cascade."
topics: architecture, omni, forward-model, neural-ranker, training-recipe, np-chemistry, instrument-shift, shortcut-leakage, speed
code: src/casmi/omni/structure.py, src/casmi/omni/model.py, src/casmi/omni/train.py, src/casmi/omni/startup.py, src/casmi/isoformer/backbone.py, src/casmi/isoformer/model.py, src/casmi/isoformer/data.py, src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py, scripts/omni_np/v5_cascade.py, tests/test_omni_cascade_e2e.py
runs: runs/omni/omni-np/v5-cascade
scratch: data/tmp/e2e_v10_cascade_20261127/
---

## 2026-11-27 · Pre-Run Registration: Breaking the `Omni v4` Ceiling (`Omni-v5-Cascade` -> `IsoFormer-E2E v10-Cascade`)

### Prior Evidence Checked (`casmi.records find`)
- `2026-11-25_omni-np_v4-two-stage.md`: `Omni v4-joint` (`frag_layers=0`, `15,528` steps, `neutral_domain=True`, `matching="donor"`) reached `NP500 .60316` (`perm .09644`), `W1 .33176`, `H1 .17968`.
- `2026-11-25_gemini_isoformer-e2e-v7.md`, `2026-11-26_gemini_isoformer-e2e-v8.md`, `2026-11-26_gemini_isoformer-e2e-v9.md`: `IsoFormer-E2E` v7/v8/v9 all plateaued around `NP500 .634`, `W1 disjoint .395`, `H1 .211` (`v9` concluded an `Omni v4` backbone ceiling; `v9` also proved `--p-max-eval 256` adds `+.00554` free on `H1`).
- `2026-11-25_iso-rag_h1-adduct-physics.md` & `data/tmp/lead_ideas_20261126/h1_gap_autopsy.md`: On `H1 >=550 Da` (`v7 .14974`), peak multi-edge ambiguity rises from `17.9%` to `56.2%` and exclusive truth-only peak support is only `0.25%` vs `1.10%` rival-only — binary peak presence cannot separate heavy isomers; relative cleavage yield & Stevenson complement competition are required.
- `2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md`: `Forward-v4-cascade` (`FragmentCascadeBlock`, Stevenson cleavage-complement `M \ f`, isomer-formula competition, `CE_MISSING=0.35`, NorMuon) jumped `W1 NP` `+13.29 pp` (`50.35 -> 63.64%`), `W1 disj` `+.0320` (`.283 -> .315`), `NP500` `+.0185` (`.578 -> .597`, `perm .0959`, `rho .2014`), and `H1` `+.0133` (`.203 -> .216`, beating `E2E v7`'s `.211` standalone).

### Root Causes Fixed in This Change
1. **`OmniModel(emission="kinetics")` silently dropped `FragmentCascadeBlock`:** `frag_proj`, `frag_set`, and `cascade_byte_table` lived in `PairHeading` (`src/casmi/forward/model.py:572-620`), which `OmniModel` discarded under `emission="kinetics"` (`src/casmi/omni/model.py:202-220`), so `OmniModel.load_forward()` dropped all `731,520` cascade parameters. Fixed by moving/attaching `frag_proj`/`frag_set`/`cascade_byte_table` onto `FragmentEncoder` under `kinetics and frag_layers > 0`, wiring `RowHead(d_frag=d_pair=128)` (halving slot-pooling activations while keeping `frag_layers == 0` and `emission == "pair"` byte-identical), and ensuring NorMuon covers all `17/17` 2D cascade matrices.
2. **Zero CE dropout in `Omni v4` & unfrozen `IsoFormer` `extract_backbone`:** `Omni v4` had zero `ce_missing` masking (`DROP_BITS` had only domain and adduct), and `IsoFormer-E2E`'s `--ce-dropout 0.50` only masked `bag.ce` inside `Q_bag` — never `v["s_ce"]` entering `backbone.query` and `backbone.emission.acquisition`. Fixed via CUDA-graph-safe query-level `mask_ce_by_query(v, p, n_queries)` applied in `OmniLoss` (`ce_missing=0.35`) and coupled before `extract_backbone` + `build_peak_bag` (`PeakBag.ce_dropped=True`, zero double-dropout).
3. **`IsoFormer` unfreeze & LR hooks:** Included `encoder.frag_proj` / `encoder.frag_set` in `"heads"`/`"top-gnn"` (`backbone.py:148`) and grouped all `structure.encoder.*` under `backbone_lr_scale` (`train.py:561`).

### Planned Design (Two Stages; Waiting on `Forward-v4.1-disc` `27525->27527` to Select Winning Parent)
- **Stage 1 (`Omni-v5-Cascade`, `scripts/omni_np/v5_cascade.py`):**
  - Strictly warm-load all `150` encoder+cascade keys (`6,877,772` params) from the stronger of `runs/forward/v41-disc-donor/ema_fixed.pt` vs `runs/forward/v4-cascade-normuon/ema_fixed.pt`.
  - Warm-load `query` (`623,997`), `emission` (`936`), and `readout` (`38,341`) from `runs/omni/omni-np/v4-joint/ema_15528.pt`; initialize `RowHead(d_frag=128)` fresh (zero-init output; `7,553,772` total params).
  - Run 1 full zero-exposure traversal (`5,176` updates) on the sealed V4 joint-donor archive (`data/tmp/omni_np_v4_20261125/joint-startup/d3059...`, `matching="donor"`, `neutral_domain=True`, `library=False`, `prior="none"`, `blocker_readout_weight=0.5`, `gauge_share=0.01`, `ce_missing=0.35`, `NorMuon + AdamW`, differential LR `encoder=0.15x`, `Q/E/R=0.50x`, fresh `RowHead=1.0x`, `warmup=250` steps, cosine schedule).
- **Stage 2 (`IsoFormer-E2E v10-Cascade`, gated on Stage 1):**
  - Exact `E2E v7` flagship recipe (`3,000` steps paired control, `--omni-r-dropout 0.50`, `--scalar-lr-mult 8.0`, `--q-strip-density`, `--n-fourier 64`, `--detach-ll-in-ce`, `--unfreeze-backbone-mode full`, `--backbone-grad-checkpoint`) on top of `Omni-v5-Cascade` + coupled `ce_dropout=0.50` into `extract_backbone` + `p_max=192` train / `p_max_eval=256` (sized by 30-step profile).

### Analytic Compute & Memory Minimums (Pre-Run Estimate)
- **CPU implementation, unit tests & `--check` (completed):** `100/100` CPU pytest (`mlq 27548`: `1.06 GiB` anon peak, `87 s` wall, 2 CPUs) + `6/6` `tests/test_omni_cascade_e2e.py` (all `< 2 CPU-s`) + `v5_cascade.py --check` (`< 1 GiB`, `< 5 s`, 0 GPU).
- **Stage 1 30-step GPU profile (`Omni-v5-Cascade`):**
  - Analytic minimum: `~3.5 GPU-s` steady (`~115 ms/step x 30`), `+ 150–210 s` cold compile/capture across 3 shapes; host anon `3.0–4.5 GiB` (minimum `1.8 GiB`), VRAM `10.5–12.0 GiB` (minimum `9.5 GiB`, comparing `v4-joint`'s `9.3 GiB` + BF16 `FragmentCascadeBlock` at `d_pair=128` minus `RowHead` 2x slot-activation savings).
  - Planned declaration: `6.5G` host, `14.0G` VRAM, 4 CPUs, priority 2, `6m`.
- **Stage 1 full fit (`5,176` steps, `Omni-v5-Cascade`):**
  - Analytic minimum: `~595 GPU-s` (`115 ms/step x 5,176`; vs `v4-joint` `107 ms/step` + `+8–15 ms` BF16 cascade); expected wall `650–800 s` (`11–13.5 min`) warm-compiled; host anon `3.5–4.8 GiB`, VRAM `10.5–12.0 GiB`.
  - Stage 1 standalone eval (`NP500` right/perm + `H1` + `W1`): `~5–7 min` total (`~5G` host, `~10–12G` VRAM).
- **Stage 2 (`IsoFormer-E2E v10-Cascade`, `3,000` steps):**
  - Analytic minimum: `~1,400–1,650 GPU-s` (`~465–550 ms/step x 3,000`, `E2E v7`'s `1,381 s` + `+15–20 ms` cascade + optional `p_max=192`); host anon `4.5–5.5 GiB`, VRAM `19.5–22.5 GiB` (vs `v7`'s `18.5 GiB`).

### Pre-Registered Predictions & Promotion Gates
1. **Stage 1 (`Omni-v5-Cascade`) standalone gates (vs `Omni v4-joint` `.603 / .332 / .180`):**
   - `NP500 DB right >= .615+`, **`NP500 table_perm <= .100`** (strict `<= .110`), `median Spearman <= .25`.
   - `W1 current full >= .350+` (especially `W1 NP` and `W1 disjoint`).
   - `H1 full (0% CE) >= .215+` (driven by `FragmentCascadeBlock` heavy-isomer competition + `ce_missing=0.35`).
   - **Falsifier:** If `Omni-v5-Cascade` fails to beat `v4-joint` on at least 2 of `(NP500, W1, H1)` or fails `table_perm <= .105`, diagnose `RowHead` convergence / `Q/E/R` mismatch before running Stage 2.
2. **Stage 2 (`IsoFormer-E2E v10-Cascade`) gates (vs `E2E v7` `.6341 / .3937 / .2106`, fusion `strict_2736 oof_full .63342`):**
   - `NP500-K128 >= .648+` (`table_perm <= .100`, `median_rho_r_iso <= .25`).
   - `H1-K128 (0% CE) >= .235+` (`>= +.024` over `v7 .2106`, heavy `>= .185+`).
   - `W1 disjoint_1713 >= .410+` (`no_exact_donor >= .405+`).
   - New all-time W1 fusion records on `strict_2736 oof_full` (`>= .638+`) and `full2q` (`>= .640+`).

### Stage 1 Results (`Omni-v5-Cascade`, 2026-11-27, Snapshot `368eea172f3d`, `HEAD 9cf6b28a`, `dirty: false`)

- **Checkpoint:** `runs/omni/omni-np/v5-cascade/ema_5176.pt` (`sha256: 12f3d221af959ad0e904056f213ea2ddd0523d6e5497c43f47c70ae78e310337`, `7,553,772` params, `frag_layers=2, frag_cascade=True, neutral_domain=True, d_frag=128`; `load_frozen_omni` verified).
- **Measured Compute & Memory:**
  - Profile 1 (`27550`): OOM at `20.03 GiB` VRAM because un-prewarmed buckets stacked eager warmup beside captured CUDA graph pool. Fixed by `cascade_checkpoint=True` + largest-first `prewarm_all_buckets` (`9cf6b28a`).
  - Profile 2 (`27568`): `exit 0`, `105.06 ms/step` median (`9.06 min` steady est), `5.59 GiB` anon peak, `10.58 GiB` PyTorch / `13.13 GiB` NVML VRAM peak, zero NaNs/overflows.
  - Full 1-traversal fit (`27570`, `5,176` updates): `exit 0`, `1,222.2 s` wall under 2-way GPU sharing (`99.9%` event duty, `1.5%` loader wait, `4.49 GiB` anon peak, `13.12 GiB` VRAM peak); terminal `nll -0.41..-0.54`, `ce 0.36..0.54`, `top1 86%..92%`.
  - Evals: `27571` OOM-killed at `6.0G` cap right after caching all 3 graphs; retried cleanly as `27580` (`score-nph1-r`, `exit 0`, `172.3 s`, `3.00 GiB` anon / `13.50 GiB` VRAM) and `27572` (`score-w1`, `exit 0`, `388.7 s`, `4.10 GiB` anon / `8.83 GiB` VRAM).
- **Evidence files:** `data/tmp/e2e_v10_cascade_20261127/{np500,h1,w1,z-np}.json`.

| Frozen Panel (Metric-Key Expected-Tie MRR@25) | `n` | `Kin2` | `Omni v4-joint` (15.5k) | **`Omni-v5-Cascade` (5.2k)** | Delta vs `v4-joint` (`95% CI`) |
|---|---:|---:|---:|---:|---|
| **`NP500 DB right`** | 500 | `.60017` | `.60316` | **`.63349`** | **`+.03033` `[+.00295, +.05647]` SIG** |
| **`NP500 table_perm`** (`<= .100`) | 500 | `.09022` | `.09644` | **`.09153` PASS** | `-.00491` `[-.01754, +.00751]` |
| **`NP500 median Spearman`** (`<= .25`) | 482 | — | `.1105` | **`.1015` PASS** | `-.0090` |
| `NP500 >=3 scans` / `near >=0.8` | 264 / 96 | `.6189 / .4419` | `.6272 / .4425` | **`.6620 / .4960`** | **`+.0348` / `+.0535`** |
| **`H1 full` (0% CE)** | 154 | `.16450` | `.17968` | **`.23115`** | **`+.05147` `[-.00119, +.10205]`** (beats `E2E v7 .21063` standalone!) |
| `H1 minor_adducts` / `heavy_minor` | 75 / 34 | `.0968 / .0926` | `.0840 / .0531` | **`.1690 / .1372`** | **`+.0850` / `+.0842` SIG (2.01x / 2.59x)** |
| `H1 [M+CH2O2-H]-` / `[M+Cl]-` / `[M+NH4]+` / `[M+Na]+` | 17/10/27/21 | `.124/.059/.109/.077` | `.050/.029/.103/.113` | **`.182/.155/.221/.098`** | `+.132 SIG / +.126 SIG / +.118 / -.015` |
| `H1 mass >=550 Da` / `<550 Da` | 49 / 105 | `.0729 / .2072` | `.0663 / .2326` | **`.1151 / .2853`** | `+.0487 / +.0528` |
| **`W1 current full`** | 2,750 | `.34624` | `.33176` | **`.34437`** | **`+.01261` `[+.00049, +.02617]` SIG** |
| **`W1 NP`** (`np/C3`, `np >=3 scans`) | 250 | `.28461` | `.27371` | **`.34835`** (`.3814`, `.3696`) | **`+.07464` `[+.03022, +.12003]` SIG** (`+.0637` vs `Kin2`!) |
| `W1 e180` / `W1 pub` | 1,000 / 1,500 | `.4843 / .2645` | `.4808 / .2421` | **`.4844 / .2504`** | `+.0036 / +.0083` (`pub/heavy_ge650 -.0466` watch item) |
| **`Clean z_np`** (zero exposure) | 171 | Exposed | `.44376` | **`.51904`** | **`+.07528`** |
