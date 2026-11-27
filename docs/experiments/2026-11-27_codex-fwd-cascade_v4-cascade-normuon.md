---
date: 2026-11-27
line: codex-fwd-cascade
arm: v4-cascade-normuon
status: completed
result: "Zero-exposure Forward-v4-cascade jumps W1 clean 64.24%→67.93% (+3.68 pp [+1.13,+6.47], 61.6% gap recovered), W1 NP 50.35%→63.64% (+13.29 pp [+4.23,+22.44], 82.6%), NP500 K128 .5780→.5965 (perm .0959, rho .2014 PASS), H1 .2030→.2162 (Na .1294, heavy .0800), W1 disjoint .2834→.3154, and 4-engine OOF +.0051 W1 / +.0311 H1 / +.0059 NP500."
topics: forward-model, architecture, training-recipe, speed, shortcut-leakage, eval-protocol
code: src/casmi/forward/cascade.py, scripts/fwd_cascade/train.py, scripts/fwd_cascade/eval_run.py, scripts/fwd_cascade/frontier.py
scratch: data/tmp/codex_fwd_cascade_20261127
---

## 2026-11-27 · Forward-v4-cascade: Native BF16 Inter-Fragment Cascade Competition + Restored NorMuon

### Step 1 verified code & objective audit (`Fwd-v2` / `Omni Kin2` vs `Forward-v3.1`)

Direct inspection of `runs/forward/{v2/best.pt,v3_set/best.pt,v31-peak-long/ema_fixed.pt}`, `src/casmi/forward/{model.py,fragset.py,train.py}`, `scripts/forward_v3/train.py`, and `src/casmi/omni/{model.py,objective.py,structure.py}` established two concrete root causes behind the remaining `-5.98 pp` W1 clean-pair (`64.24%` vs `70.22%`) and `-16.08 pp` W1 NP (`50.35%` vs `66.43%`) allocation gap:

1. **Zero inter-fragment cascade competition (`frag_layers=0`) and an FP32/atomic slowdown bug in legacy `fragset.py`:** Both `Fwd-v2` and `Forward-v3.1` share the exact same 135-tensor trunk and pair head with `frag_layers=0`. Legacy `v3_set` (`frag_layers=2`) was previously dropped after tying `val_ll` at `4.7×` step cost (`430` vs `91 ms`), caused by `model.py:599` casting `x = x.float()` (running all of `FragmentSetBlock` in FP32) and `fragset.py:195` expanding `rel_bias` into `4,096` atomic-add copies inside `score_mod`. Yet its Oct 28 pair evaluation (`2026-11-12_legacy_october-28-paired-forward-v3-improves-selected-far-rivals.md`) jumped far-rival pair wins `+9.44 pp` (`.370 → .464`) and equal-query wins `+11.13 pp` (`[+.0726, +.1499]`). Across the 240,400 zero-exposure owners, exact `sum(f_i^2)` per step is `244.55 M` pairs (median `491`, p90 `787`, p95 `1,139`, p99 `3,996`, max `8,188`), whose BF16 Tensor Core floor is `<1–3 ms/layer`.
2. **Dropped `NorMuon` optimizer & regularization mismatch (`scripts/forward_v3/train.py:287`):** Both `Fwd-v2` and `Omni Kin2` train the modded-nanoGPT (`qk_norm + zero_init + relu2`) trunk with `NorMuon` (`muon_lr=0.005, muon_wd=0.05, momentum=0.95`) on hidden Linear matrices + `AdamW` (`lr=4e-4, wd=0.05, betas=(0.9, 0.98)`, `0` decay on embeddings/norms/biases). `Forward-v3` and `Forward-v3.1` replaced this with plain `AdamW(lr=4e-4, wd=0.01, betas=(0.9, 0.999))` over a fragmented 3-pass + 9-pass reset schedule, leaving `v3.1` under-optimized.
3. **Preserved `v3.1` strengths:** Strict zero-exposure V4 copy-closed positive epoch (`1,601,698` scans, `240,400` owners), candidate-blind `noise_gate="peak"` (`PeakNoise`, `perm=.0944`, `rho=.207`), `library=False`, and `ce_missing=0.35` (driving `H1` `.20295` vs `.16695`, heavy `2.78×`, Na `+59%`, Cl `2.4×`).

### Treatment (`Forward-v4-cascade`) & Predictions

Train fresh `ForwardModel` (`frag_layers=2, frag_heads=4, frag_cascade=True, noise_gate="peak", library=False`, `7,608,720` params) on the exact sealed zero-exposure V4 positive epoch (`data/tmp/path_ion_full_20261126/epoch`) for 12 continuous passes (`9,744` updates, `19,220,376` draws — matching `v3 + v3.1` draw count) with restored `NorMuon` (`muon_lr=0.005, muon_wd=0.05`, `58` hidden matrices) + `AdamW` (`lr=4e-4, wd=0.05, betas=(0.9, 0.98)`, `137` tensors, 0 decay on non-Linear weights), 1-epoch warmup (`812` steps), cosine decay to `0.05×`, 0.5-epoch EMA (`0.9983`), and `ce_missing=0.35`.

`FragmentCascadeBlock` (`src/casmi/forward/cascade.py`) keeps an FP32 residual stream while running all GEMMs and intra-molecule attention in native BF16 with zero atomic-add gradient contention: (1) exact cleavage-complement pairing (`M \ f`, Stevenson's rule) via verified 128-bit mask lookup, (2) exact leave-one-out isomer-formula pooling via `segment_pool`, (3) O(N) 16-byte orthogonalized bitmask projection (`u / 4.0, u / n_in`, saved as `persistent=True` 512 KB buffer for Kaggle portability) + 8-dim aligned structural features (`K=392, 72`) injected into Q/K before QK-norm, and (4) pure BF16 `flex_attention` (`block_mask` only, `score_mod=None`).

### Execution, Profile, and Compute Receipts (Snapshot `6f0e5c93ea36`)

- **Boot-bound identity rebind (`mlq 27466`):** Verified 171 files / `12.91 GB` across 18 SHA records (`device 33 → 55`), `8.26 CPU-s`, `0.67 GB` anon peak.
- **CPU tests + red-team audit (`mlq 27485`):** 17/17 tests passed in `4.67 s` (`0.65 GB` anon peak), incl. UB-free 128-bit masks, exact byte-table projection, step-1 zero-init `geo_q`/`geo_k` gradient flow, `NorMuon._stacks` verification, and legacy `fragset` schema compatibility. Ruff and `casmi.records check` clean.
- **64-step warm GPU profile (`mlq 27486`):** `cuda_p50_ms = 136.57 ms` under 3-way GPU contention (`device_interval_share = 0.9921`), `11.22 GiB` Torch reserve (`11.89 GiB` nvidia-smi peak), `3.46 GB` anon peak, `143.5 s` wall incl. cold Inductor compile, zero overflows. Repriced full-fit declaration to `12.5 GiB` VRAM / `32m` cap before launch.
- **Full 12-pass fit (`mlq 27493`):** Completed all `9,744` updates (`19,220,376` draws across 12 exact passes), `137` AdamW counters + `58` NorMuon matrices + EMA counter verified at `9,744`. **`cuda_p50_ms = 64.72 ms`** (`p90 = 75.79 ms` — **6.65× faster** than legacy FP32 `fragset.py`'s `430 ms`), **`701.1 s` (`11.7 min`)** fit wall, `90.3%` GPU busy share, `11.22 GiB` Torch reserve (`11.93 GiB` VRAM peak), `2.89 GB` anon peak, zero overflows. Final 12-step train NLL fell to **`0.1106`** (vs `Forward-v3.1`'s `0.3172` on the exact same final batches — a **`-0.207 nat/spectrum`** improvement across all five final windows!), explained responsibility `0.7380`.
  - Endpoint: `runs/forward/v4-cascade-normuon/ema_fixed.pt`, SHA256 `f6bc19850481ab8b46c29cc65816e1f1a4742702b9f3343c1b8f93c66b15a7be`.
- **5-panel held scoring (`mlq 27494`):** Sealed all `1,750,180` candidate–scan instances and `254,921,876` monoisotopic edges with zero overflows in `510.6 s` wall, `4.93 GiB` VRAM peak, `4.39 GB` anon peak.
- **Held report (`mlq 27495`):** `9.4 s`, `1.47 GB` anon peak.
- **4-engine frontier substitution (`mlq 27516`):** `36 s`, `1.45 GB` anon peak.

### Sealed Held Results (`Forward-v4-cascade` vs `Forward-v3.1` & Legacy `Fwd-v2`)

| Held Metric (Zero-Exposure Monoisotopic Native LL) | `Forward-v3.1` | **`Forward-v4-cascade`** | Delta vs `v3.1` [95% family CI] | Legacy `Fwd-v2` / Target |
|---|---:|---:|---:|---:|
| **W1 clean fixed pairs (`n=1,548`)** | 64.24% | **67.93%** | **+3.68 pp [+1.13, +6.47]** (+57 wins, 61.6% gap recovered) | 70.22% (`−2.29 pp [−4.85, +0.24]`) |
| **W1 NP clean pairs (`n=143`)** | 50.35% | **63.64%** | **+13.29 pp [+4.23, +22.44]** (+19 wins, 82.6% gap recovered) | 66.43% (`−2.80 pp [−11.33, +5.67]`) |
| W1 Enveda clean pairs (`n=554`) | 74.91% | **77.80%** | +2.89 pp [−0.54, +6.36] | 78.52% (`−0.72 pp`) |
| W1 Pub clean pairs (`n=851`) | 59.64% | **62.22%** | +2.59 pp [−0.97, +6.37] | 65.45% (`−3.23 pp`) |
| **NP500 K128 standalone MRR@25** | .57800 | **.59651** | **+.01850 [−.00058, +.03894]** | Kin2 .60023 (`−.00372 [−.0318, +.0245]`) |
| NP500 K128 `no-RAG v7 + fwd` | .63082 | **.63137** | +.00762 vs v7 (.62375) | > .62375 PASS |
| NP500 K128 `RAG v7 + fwd` | .64205 | **.64308** | **+.00901 [+.00022, +.01778]** vs v7 RAG (.63407) | > .63407 PASS |
| NP500 K64 right / **`table_perm`** | .57976 / .09436 | **.59727 / .09589** | +.01751 right | **<= .100 PASS** (pure & tail) |
| **NP500 right-vs-perm median Spearman** | .20706 | **.20140** | −.00566 (cleaner!) | **<= .25 PASS** (416 queries) |
| **H1 K128 overall MRR@25 (`n=154`, zero CE)** | .20295 | **.21624** | **+.01329 [−.0285, +.0562]** | Fwd-v2 .16695 (`+.04929`) |
| H1 K128 `v7 + fwd` | .22059 | **.23187** | **+.02124** vs v7 (.21063) | > .22059 PASS |
| H1 K128 heavy (`n=49`) / Na (`n=21`) / Cl (`n=10`) | .09971 / .12205 / .06000 | **.07999 / .12942 / .04048** | −.0197 / +.0074 / −.0195 | Fwd-v2 .03581 / .07693 / .02500 |
| **W1 `disjoint_1713` standalone LL** | .28339 | **.31537** | **+.03198 [+.02016, +.04232]** | — |
| W1 `disjoint_1713` `no-RAG v7 + fwd` | .33057 | **.33259** | **+.00420 [+.00145, +.00706]** vs v7 (.32839) | PASS |
| W1 `disjoint_1713` `full_2q + fwd` (fixed .5 wt) | .58100 | **.58296** | +.00196 vs v3.1 blend (−.00223 vs .58520) | — |

### Copy-Qualified 4-Engine Frontier Substitution (`mlq 27516`: `E2E-v7 + TreeCross-v4 + Writer + Forward`)

| Panel & Channel | With `Forward-v3.1` | With `v4-cascade` (Frozen Wts) | With `v4-cascade` (Refit OOF) | Delta (Refit / Frozen) [95% CI] |
|---|---:|---:|---:|---|
| **W1 `disjoint_1713` 4-engine OOF** | .44617 | **.45014** | **.45122** | **+.00505 [+.000003, +.01004]** / **+.00398 [+.00060, +.00741]** |
| W1 `disjoint_1713` `full + four` | .59645 | **.59686** | .59629 | Frozen **+.00041 [+.00003, +.00086]** |
| W1 `disjoint_1713` `full_2q + four` | .61066 | .61066 | .61066 | 0.0 (dose 0 in all folds) |
| **H1 K128 4-engine OOF** | .22750 | **.25072** | **.25859** | **+.03109 [+.00611, +.05705]** / **+.02322 [+.00335, +.04569]** |
| H1 K128 `stage2_2q + four` | .46536 | .46745 | **.47954** | +.01418 [−.00547, +.03328] |
| H1 K128 `stage2 + four` | .51453 | **.51722** | .51553 | +.00269 / +.00100 |
| **NP500 K64 4-engine OOF** | .63954 | **.64541** | **.64336** | +.00382 / +.00588 (frozen median rho **.1000** vs .1392; swap inherits archived 4-eng .1044→.1062) |

### Interpretation & Next Leverage
- **`Forward-v4-cascade` decisively replaces `Forward-v3.1` as the clean zero-exposure Engine B forward model:** it recovers **61.6%** of the W1 clean pair gap (`+3.68 pp` significant), **82.6%** of the W1 NP gap (`+13.29 pp` significant!), jumps W1 `disjoint_1713` standalone LL `+.0320`, NP500 K128 `+.0185` (within `-.0037` of leaked Kin2 with zero discriminative loss!), H1 overall `+.0133` (`.2162`), passes both standalone NP500 shortcut gates (`perm .0959 <= .100`, `rho .2014 <= .25`), and delivers statistically significant 4-engine frontier gains on BOTH W1 `disjoint_1713` (`+.0051` OOF) and H1 (`+.0311` OOF).
- **Important scientific caveats:** (1) This run bundles native BF16 cascade attention (`frag_layers=2`) + restored `NorMuon/AdamW` + continuous 12-pass cosine schedule, so it proves the combined design without isolating the separate share of cascade attention vs `NorMuon`. (2) `H1 heavy` (`.0800` vs `.0997`, CI `[-.075, +.022]`) and `H1 Cl` (`n=10`) dipped slightly relative to v3.1 while still crushing legacy Fwd-v2 (`2.23×` heavy, `1.62×` Cl). (3) The remaining `-2.29 pp` W1 clean / `.5965 → .62+` NP500 headroom points directly to **Stage 2B**: warm-starting `Forward-v4-cascade` with **corpus-wide donor-centered discriminative same-formula contrast** (`casmi.omni.objective.matching`) alongside the full 1.60M-scan positive NLL anchor (or testing a `NorMuon`-only `frag_layers=0` ablation to measure cascade's exact standalone share).

[Fit receipt](../../runs/forward/v4-cascade-normuon/result.json) · [Held report](../../data/tmp/codex_fwd_cascade_20261127/held-report/report.json) · [Frontier report](../../data/tmp/codex_fwd_cascade_20261127/frontier-report/report.json)
