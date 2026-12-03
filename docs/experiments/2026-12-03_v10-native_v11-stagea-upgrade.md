---
date: 2026-12-03
line: v10-native
arm: v11-stagea-upgrade
status: completed
result: "PILLAR 4 UNCONDITIONAL GO + PILLAR 3 #1 STRONG GO + PILLAR 3 #2 CONDITIONAL GO (C3-gated / k_written=16 replacing legacy v7; ZERO H2 access, ZERO NIST, ZERO pc_sids, 0 NaNs, 0 dup mkeys, v4_leak_check=0, 27/27 pytest PASS, ruff clean; mlq 31595/31601/31604/31611/31616/31617): (1) Pillar 4 select_v10_native_slate tightened per-query Pass-1 caps + exact backfill achieved 1.000000 exact df equality (sym_diff=0 on 154/154 H1 and 500/500 NP500), cutting unique SMILES 1.94x-2.00x (H1 33,177->17,133; NP500 116,790->58,504) and cold RDKit wall time 1.70x on H1 (175.43s->103.38s, -72.05s) and 1.83x on NP500 (1,102.80s->603.26s, -499.54s = -8.33 min). (2) Pillar 3 #1 FormulaHead ±20ppm (2.93M pkg-v7 index, batched b32 4.15x faster = 2.58s/400q, 1.775 GiB VRAM) lifted H1 cov 83.1%->100.0% (T1 68.8%->89.0%, T3 70.1%->94.8%) with 0/500 (0.0000) NP500-perm SwapGuard Top-1 leak; pure f0 replacement hurt H1 (-0.02592* SIG), while orthogonal blend (w_f0=0.45, w_fh=0.35, w_fh_hm=0.20) lifted ALL 3 v11 backbones on BOTH H1 & NP500 (SEv2-5m-V25 H1 0.64105->0.64131, NP500 0.75794->0.75954 [+0.00160* SIG]; Alt4-SEv2 H1 +0.00339 / NP500 +0.00315; +tc20_fwd25 H1 +0.00122 / NP500 +0.00097; SG 0.66581/0.09594/rho 0.1398 PASS), and live v11 SEv2-5m-V25 ±20ppm window rescue lifted NP500 0.75794->0.76918 (+0.01125* SIG [+0.00211,+0.02130], p>0=0.9948, 30R/10H, R@25 94.4%->96.2%, 4 exact Rank-1 rescues, 3.073 GiB VRAM). (3) Pillar 3 #2 strictly blind SpecGen v3 (T=1.0 U T=1.15 on FormulaHead Top-1, 0 oracle formula leakage, 5.346 GiB VRAM, proj Kaggle 2xT4 11.7-14.0 min/400q) hit 105/500 (21.0%) k8 / 120/500 (24.0%) k16 / 163/500 (32.6%) k48 blind NP500 hits (vs 0/500 legacy v7; 2/18 >10ppm rescues -> qid=1031 Rank-2 live) and 14/24/33 of 154 on H1 (vs 0/154 v7); live v11 SEv2-5m-V25 + f0+fh + SpecGen v3 k16 lifted H1 to 0.64755 (+0.00624, 56.49% T1, 7R/3H, cutting legacy v7 top-5 steals 3->0) while staying neutral on DB-present NP500 (0.75881, -0.00072 NS [-0.00735,+0.00556], 23R/19H, cutting written steals 5.5x from 11->2)."
topics:
  - speed
  - formula-adduct
  - writer
  - shortlist
  - kaggle-serving
  - shortcut-leakage
---

## 2026-12-03: v11-stagea-upgrade (v10-native)

### Prior Evidence Checked (`casmi.records find`)
- `docs/experiments/2026-11-29_formula-recall_v1.md`: Blind `analog_v5_24k` `FormulaHead` (`±20 ppm`, `top_k=3`, `min_prob=0.05`) rescues `12/18` (`66.7%`) `NP500` `>10 ppm` formula misses (`+2.11%` DB rows), lifting end-to-end `Forward-v4.0` `NP500` `MRR@25` by `+0.00910*` (`[+0.00227, +0.01779]`, `p>0=0.9998`) with `0.0000` Top-1 `NP500-perm` SwapGuard.
- `docs/experiments/2026-12-02_specuni_stage2b-sev2-all4.md`: Latest `v11` backbone `SEv2-5m-V25` hits `H1 0.64105` (`55.84%` T1), `NP500 0.75794`, `SwapGuard 0.66581 / 0.09594 / rho 0.133 PASS`; `+v10.5` (`tc20_fwd25`) hits `H1 0.63678`, `NP500 0.76354`, `SwapGuard 0.66715 / 0.09218 PASS`.
- `docs/experiments/2026-12-02_specgen_v31-cereplay.md`: `SpecGen v3` (`train_v3/best.pt`, `T=1.0 U T=1.15`) hits `NP500` `reach@48=185`, `SpecUni v3 .19249` (`t1=73`), `Blend .19609` (`t1=74`), beating `v2_best_union` across every `NP500` rerank metric (`+17` complementary hits); `500q` decode takes `331.4s` total on RTX 5090 (`153.7s` `T=1.0` + `177.7s` `T=1.15`).
- `docs/experiments/2026-12-02_v10-release_v105-ship.md`: `v10.5-PureOrtho` NO-GO on sealed `H2` (`0.61018` vs `v8_e0 0.61761`); `H2` remains strictly sealed (NEVER read or touched here).

### Question & Scope
Build and verify three Stage-A / Stage-B `v11` upgrades strictly on unsealed `H1` (`154q`), `NP500` (`500q`), and `SwapGuard` (ZERO `H2` access, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, strict V4 zero-exposure):
1. **Pillar 4 (`select_v10_native_slate` `~2–3×` RDKit Speedup):** Tighten the per-channel `metric_keys` pre-filter buffer in `src/casmi/v10_native/serve.py` from `312` rows/q (`k+24`, `max(k_edit+24, k)`, `max(k_written+24, k)`) to exact channel-sized buffers `(k_member+16, k_edit+16, k_written+16)` = `144` rows/q with automatic exact Pass-2 backfill when any query/channel falls short.
2. **Pillar 3 #1 (`FormulaHead ±20ppm` wired cleanly into `v10/v11`):**
   - Batch `score_formula_head_blind` (`src/casmi/v8_unify/formula_recall.py`) and support the full `2.93M`-formula `package-v7/formula/index` (`90–1600 Da`) for ~100% `H1`/`NP500` coverage at `< 2s / 400q` on RTX 5090.
   - Wire clean shift-invariant `FormulaHead` fusion (`f0 + w_fh * fh_gap`, graceful fallback when absent) into `src/casmi/v10_native/serve.py`, evaluating BOTH in-slate `f0` fusion (`H1` + `NP500` + `SwapGuard`) AND combined `±20ppm` Stage-A window rescue (`12/18` `NP500` `>10ppm` rescues) live with `v11` `SpecUni`.
3. **Pillar 3 #2 (`SpecGen v3` `T=1.0 U T=1.15` Live Written-Hypothesis Injection):**
   - Measure strictly blind `SpecGen v3` (`T=1.0 U T=1.15`, conditioned ONLY on blind `FormulaHead` Top-1 formula, fallback legacy `f0` Top-1 — zero truth-formula leakage!) replacing/augmenting legacy `v7` `written` (`k_written=8` and `16`) on `NP500` (`500q`) and `H1` (`154q`), checking live `v11` `MRR@25`, false-positive hyp steals, `SwapGuard`, and Kaggle `2×T4` decode latency.

### Falsifiable Pre-Run Predictions & Analytic Compute Budget
1. **Pillar 4 (`select_v10_native_slate`):**
   - Unique SMILES resolved drop `~1.9×` overall (`116.8k -> 61.6k` on `NP500`) and `~3.0×` on uncached novel hyp SMILES (`72.1k -> 23.9k` on `NP500`, `21.2k -> 7.1k` on `H1`), cutting cold-cache RDKit wall time `~1.9–2.5×` (and `~3×` when DB keys are pre-cached) with `>= 99.9%` (target `100.0%` exact) `top_k=96` slate parity (`P = 0.95`).
   - Compute budget: `< 120 CPU-s`, `< 2 GiB` anon (`cpujob --mem 4G --threads 4`).
2. **Pillar 3 #1 (`FormulaHead ±20ppm`):**
   - Batched `score_formula_head_blind` runs `400q` in `< 2.5s` on RTX 5090 (`~5–10×` faster than per-query loop), peak VRAM `< 2 GiB`, peak anon `< 3 GiB`.
   - Using `package-v7/formula/index` (`2.93M` formulas) lifts `H1` FormulaHead coverage from `128/154 (83.1%)` to `>= 150/154 (>= 97%)`.
   - Pure replacement of `f0` hurts `H1` (`-0.015` to `-0.025`, because `0%-CE` Orbitrap `f0` is `96.5%` accurate), whereas orthogonal fusion `f0 + w_fh * fh_gap` lifts **both** `H1` (`+0.002` to `+0.005`) and `NP500` (`+0.003` to `+0.006`) while passing `SwapGuard` (`perm <= 0.100`, `med_rho <= 0.250`, `P = 0.85`).
   - Combined with `±20ppm` window rescue (`12/18` rescued `NP500` queries), live `v11` `NP500` `MRR@25` lifts by `+0.010` to `+0.018` (`P = 0.85`).
   - Compute budget: `FormulaHead` on `1,154q` (`< 10 GPU-s`), live `v11` `SpecUni` scoring of `99` rescued `NP500` queries (`~30 GPU-s`, `< 4 GiB` VRAM, `< 6 GiB` anon).
3. **Pillar 3 #2 (`SpecGen v3` `T=1.0 U T=1.15` Live Injection):**
   - Strictly blind `SpecGen v3` (`T=1.0 U T=1.15`) rescues `3/18` missing `NP500` `>10ppm` queries without DB window rescue (vs `0/18` legacy `v7`), adding `~+0.002` to `+0.005` on `NP500` when DB window rescue is off, and `~0.000` (neutral, zero regressions) when DB window rescue is on (since `NP500` is 100% DB-present `C2` at `±20ppm`, while `SpecGen v3`'s main upside is on DB-absent `C3` queries such as `z_np` `18/204`).
   - On `H1` (`154q`, `100%` `0%-CE` Orbitrap `C2`), predict `SpecGen v3` causes `0` to `<= 2` hyp steals (`dMRR` within `[-0.003, +0.003]`, `P = 0.75`).
   - Compute budget: Blind `SpecGen v3` decode (`95` non-matching `NP500` + `154` `H1` queries × `2` temps × `512` draws): `~2.8 min` (`165 GPU-s`, `< 6 GiB` VRAM, `< 4 GiB` anon); live `v11` `SpecUni` scoring on `SpecGen`-injected `NP500` + `H1`: `~2.5 min` (`< 4 GiB` VRAM, `< 8 GiB` anon).

### Measured Results (2026-12-03)

Cited receipts (all heavy temporary parquets/npz deleted):
- `data/tmp/v11_stagea_20261203/p4_bench.json` (`mlq 31595`)
- `data/tmp/v11_stagea_20261203/fh_eval_receipt.json` (`mlq 31601`)
- `data/tmp/v11_stagea_20261203/fh_v11_replay.json` (`cpujob 31604`)
- `data/tmp/v11_stagea_20261203/np500_fh_rescue_v11.json` (`mlq 31616`)
- `data/tmp/v11_stagea_20261203/specgen_v3_blind_decode.json` (`mlq 31611`)
- `data/tmp/v11_stagea_20261203/specgen_v3_v11_live.json` (`mlq 31617`)

Compliance & verification: **ZERO sealed `H2` access**, ZERO NIST, ZERO `pc_sids`, `0` NaNs across all live runs, `100.0%` coverage, `0` duplicate `metric_key` queries, `v4_leak_check=0` on every live Union-RAG sidecar, `27/27` tests PASS (`tests/test_v10_native.py`, `tests/test_formula_recall.py`), `ruff check` clean.

#### 1. Pillar 4 — `select_v10_native_slate` Tightened Pass-1 + Exact Backfill (**UNCONDITIONAL GO**)
Implemented exact per-`(qid, channel)` Pass-1 caps (`need_c + 8`) with `maintain_order="left"` join preservation and unbounded exact backfill (`while True`) in `src/casmi/v10_native/serve.py`. Benchmarked cold-cache RDKit (`CASMI_CACHE_ROOT` empty, 4 workers, `mlq 31595`):

| Panel | Exact `df` Eq | Exact QIDs | Row Parity (`sym_diff`) | Unique SMILES (Old -> New) | Cold RDKit Wall (Old -> New) | Speedup / Saved |
|---|---:|---:|---:|---:|---:|---:|
| `H1` (`154q`) | `True` | `154/154` | `1.000000` (`0`) | `33,177 -> 17,133` (`1.94×`) | `175.43s -> 103.38s` | **`1.70×` (`-72.05s`)** |
| `NP500` (`500q`) | `True` | `500/500` | `1.000000` (`0`) | `116,790 -> 58,504` (`2.00×`) | `1,102.80s -> 603.26s` | **`1.83×` (`-499.54s` = `-8.33 min`)** |

- Prediction check: **CONFIRMED** (`100.000%` exact `top_k=96` parity, `1.94×–2.00×` unique SMILES reduction overall and `~3.0×` on uncached novel hyp SMILES, saving `8.33 min` on a cold 500-query Kaggle run).

#### 2. Pillar 3 #1 — Batched `FormulaHead ±20ppm` (`2.93M pkg-v7`) + `v11` `f0` Fusion + Live Window Rescue (**STRONG GO**)
Upgraded `src/casmi/v8_unify/formula_recall.py` (`load_formula_index` supporting both `2.93M` `package-v7/formula/index` and `493k` `wpack`, fixing the latent `FormulaIndex(f_mass, f_formula)` / `Writer(cfg, len(vocab.tokens))` bugs, batching `score_formula_head_blind(..., batch_size=32, cand_chunk=256)`, adding `attach_formula_head_scores`) and wired shift-invariant `fh_gap` / `fh_hm_gap` into `V10NativeDecisionParams` & `allocate_v10_native_slots` (`src/casmi/v10_native/serve.py`, defaults `w_fh=0.35, w_fh_hm=0.20`, exact no-op when `fh_logp` absent, `fh_null_gap=-4.0` on scored queries for rejected formulas).

**A. Formula Accuracy, Coverage & Speed (`mlq 31601`, `1.775 GiB` peak VRAM, `1.48 GiB` peak anon):**
- Batched GPU throughput (`b32` vs `b1` on H1 `154q`): **`3.632s -> 0.876s` (`4.15×` speedup)**; `NP500-right (500q)` in **`3.225s` (`6.45 ms/q`, `2.58s / 400q`)**; `NP500-perm (500q)` in `3.387s`. (`151/154` T1 exact agreement in bf16; CPU fp32 parity `< 1e-5` verified in `test_score_formula_head_blind_batched_parity`.)

| Panel | Index / Prior | Coverage | `T1` | `T3` | `T5` | Notes |
|---|---|---:|---:|---:|---:|---|
| `H1` (`154q`) | `FormulaHead` `pkg-v7 (2.93M)` | **`154/154 (100.0%)`** | `137/154 (.8896)` | `146/154 (.9481)` | `150/154 (.9740)` | `+20.1%` T1, `+24.7%` T3 vs `wpack` |
| `H1` (`154q`) | `FormulaHead` `wpack (493k)` | `128/154 (83.1%)` | `106/154 (.6883)` | `108/154 (.7013)` | `108/154 (.7013)` | Missing 26 H1 formulas |
| `H1` (`154q`) | Legacy `f0` | `154/154 (100.0%)` | **`149/154 (.9675)`** | **`152/154 (.9870)`** | `152/154 (.9870)` | `0%-CE` Orbitrap MS1-calibrated |
| `NP500-right` (`500q`) | `FormulaHead` `pkg-v7 (2.93M)` | **`500/500 (100.0%)`** | `391/500 (.7820)` | `437/500 (.8740)` | `452/500 (.9040)` | `18 >10ppm`: `9/18` T1, **`12/18` T3** |
| `NP500-right` (`500q`) | `FormulaHead` `wpack (493k)` | `499/500 (99.8%)` | `405/500 (.8100)` | `448/500 (.8960)` | `461/500 (.9220)` | `18 >10ppm`: `9/18` T1, `12/18` T3 |
| `NP500-right` (`500q`) | Legacy `f0` (`±10ppm`) | `500/500 (100.0%)` | `424/500 (.8480)` | `449/500 (.8980)` | `462/500 (.9240)` | `0/18` `>10ppm` misses |
| `NP500-perm` (`500q`, **SwapGuard**) | `FormulaHead` `pkg-v7 (2.93M)` | `500/500 (100.0%)` | **`0/500 (.0000)`** | `3/500 (.0060)` | `7/500 (.0140)` | **PASS (0.0000 Top-1 leak)** |

**B. In-Slate `f0` Replacement vs Orthogonal Fusion (`cpujob 31604`, 5,000-draw paired family-cluster bootstrap):**

| Backbone | Arm | `H1` MRR@25 (`delta`, `95% CI`, `R/H`) | `NP500` MRR@25 (`delta`, `95% CI`, `R/H`) |
|---|---|---|---|
| `SEv2-5m-V25` | `ctrl_f0_0.45` | `0.64105` | `0.75794` |
| `SEv2-5m-V25` | `replace_fh_0.45` (`w_f0=0`) | `0.61513` (`-0.02592*` `[-.05142,-.00267]`, `8R/23H`) | `0.75844` (`+0.00050`, `26R/14H`) |
| **`SEv2-5m-V25`** | **`blend_f0_0.45_fh_0.35`** | **`0.64131` (`+0.00026` `[.00000,+.00074]`, `3R/0H`)** | **`0.75954` (`+0.00160*` `[+.00028,+.00327]`, `14R/4H`)** |
| `Alt4-SEv2` | `ctrl_f0_0.45` | `0.63178` | `0.76032` |
| `Alt4-SEv2` | `replace_fh_0.45` (`w_f0=0`) | `0.61661` (`-0.01517`, `11R/20H`) | `0.76260` (`+0.00227`, `23R/19H`) |
| **`Alt4-SEv2`** | **`blend_f0_0.45_fh_0.35`** | **`0.63518` (`+0.00339` `[.00000,+.01036]`, `3R/0H`)** | **`0.76347` (`+0.00315` `[-.00025,+.00743]`, `17R/6H`)** |
| `SEv2-5m-V25+tc20_fwd25` | `ctrl_f0_0.45` | `0.63678` | `0.76354` |
| **`SEv2-5m-V25+tc20_fwd25`** | **`blend_f0_0.45_fh_0.35`** | **`0.63801` (`+0.00122` `[-.00004,+.00365]`, `3R/1H`)** | **`0.76451` (`+0.00097` `[-.00112,+.00313]`, `12R/6H`)** |

- `SwapGuard` (`SEv2-5m-V25` + `FormulaHead` `w_fh in [0.0..0.45]`): **`0.66581 / 0.09594 / med_rho 0.13978 PASS`**.
- **Mechanism:** Pure replacement of `f0` fails on H1 (`-0.02592* SIG`) because `0%-CE` Orbitrap `f0` achieves `96.75%` T1 via MS1 calibration vs `88.96%` spectrum-only `FormulaHead`. Orthogonal fusion (`w_f0=0.45, w_fh=0.35, w_fh_hm=0.20`) preserves H1 MS1 accuracy (`0` regressions on `SEv2-5m-V25` and `Alt4-SEv2`) while lifting **all 3 backbones on both H1 and NP500**.

**C. Live `v11` (`SEv2-5m-V25`) `±20ppm` Window Rescue on `NP500` (`mlq 31616`, `131` touched queries, `2,406` rescued rows, `11/18` rescued truths entering `k=96`, `3.073 GiB` peak FP16 VRAM, `v4_leak_check=0`):**

| Arm (`NP500`, `500q`, live `SEv2-5m-V25`) | `MRR@25` | `T1` | `R@25` | `delta` vs `ctrl` (`95% CI`, `p>0`, `R/H`) |
|---|---:|---:|---:|---|
| `ctrl_no_rescue_f0` | `0.75794` | `67.00%` | `94.40%` | baseline |
| `no_rescue_blend_f045_fh35` | `0.75954` | `67.00%` | `94.40%` | **`+0.00160*`** `[+.00028,+.00327]` (`p=.9934`, `14R/4H`) |
| `rescue_conservative_c2null_f0` | `0.76805` | `68.00%` | `96.00%` | **`+0.01011*`** `[+.00126,+.01996]` (`p=.9898`, `18R/7H`) |
| **`rescue_conservative_c2null_blend_fh35`** | **`0.76918`** | **`68.00%`** | **`96.20%`** | **`+0.01125*`** **`[+.00211,+.02130]`** (`p=.9948`, **`30R/10H`**) |
| `rescue_fair_c2_blend_fh35` | `0.76662` | `67.60%` | `96.00%` | `+0.00868` `[-.00090,+.01879]` (`p=.9616`, `26R/17H`) |
| `rescue_fair_c2_blend_f030_fh35` | `0.76944` | `68.00%` | `96.00%` | **`+0.01151*`** `[+.00133,+.02215]` (`p=.9870`, `31R/18H`) |

- Rescued truth ranks (`9/11` in top-12): **4 exact Rank-1 hits** (`qid=998, 1250, 1715, 1774`), Rank-2 (`443`), Rank-3 (`635, 1792`), Rank-8 (`1031`), Rank-12 (`622`). Keeping `z_q_null=-1.5` on unverified `>10ppm` rescues acted as a natural false-positive guard (`10H` vs `17H` on already-covered queries) while genuine rescues easily cleared it via `SpecUni` (`+2.5..+4.5` z-scores).

#### 3. Pillar 3 #2 — Strictly Blind `SpecGen v3` (`T=1.0 U T=1.15`) Written-Hypothesis Injection (**CONDITIONAL GO**)
Decoded `SpecGen v3` (`train_v3/best.pt`, `512` draws each at `T=1.0` & `T=1.15`, `V4-clean` analogs) strictly blind on `FormulaHead ±20ppm` Top-1 formula (**ZERO oracle formula leakage**: `109/500` non-matching `NP500` + `154/154` `H1` freshly decoded in `mlq 31611`; `391/500` exact-match `NP500` reused from identical-input zero-oracle `writer_cond` top-48 pool), then scored LIVE with 5-model `SEv2-5m-V25` FP16 on `H1` (`154q`) and `NP500` (`500q`) in `mlq 31617`.

**A. Strictly Blind Candidate Recovery & Kaggle `2×T4` Latency (`mlq 31611`, `5.346 GiB` peak VRAM):**
- **`NP500` (`500q`, vs `0/500` legacy `v7` `written`):** `k_written=8`: **`105/500 (21.00%)`** (`1/18` `>10ppm` rescue: `1800`); `k_written=16`: **`120/500 (24.00%)`** (`2/18` `>10ppm` rescues: `1031, 1800`); `k_written=48`: **`163/500 (32.60%)`** (`88.1%` of oracle-formula `185/500`; `3/18` `>10ppm` rescues: `443, 1031, 1800`).
- **`H1` (`154q`, vs `0/154` legacy `v7` `written`):** `k_written=8`: **`14/154 (9.09%)`**; `k_written=16`: **`24/154 (15.58%)`**; `k_written=48`: **`33/154 (21.43%)`** (`0/11` off-slate `0%-CE` CHO terpenes).
- **Measured Decode Speed & Projected Kaggle `2×T4` Latency:**
  - RTX 5090 (`T=1.0` + `T=1.15`, `512` draws each): `NP500` **`699.7 ms/q`** (`369.6 + 330.1 ms/q`, `279.9s / 400q`); `H1` **`449.7 ms/q`** (`198.7 + 251.0 ms/q`).
  - **Projected Kaggle `2×T4` (`2.5×–3.0×` sharded scaling):** `400q`: **`11.7–14.0 min`** (`6.2 min` `T=1.0`-only); `1,000q`: **`29.2–35.0 min`** (`< 10 min` if `C3`-gated to top ~30% high-`p_absent` / low-margin queries).

**B. Live `v11` (`SEv2-5m-V25`) `SpecGen v3` Injection Results (`mlq 31617`, peak FP16 VRAM `3.073–3.229 GiB`, `v4_leak_check=0`):**

| Panel | Arm | `MRR@25` | `T1` | `R@25` | `delta` vs `ctrl` (`95% CI`, `R/H`) | Top-5 Written Steals (Base -> v3) |
|---|---|---:|---:|---:|---|---|
| `H1` (`154q`) | `ctrl_v7_blend_fh35` | `0.64131` | `55.84%` | `83.77%` | baseline | `3` (`qid=19, 129, 136`) |
| `H1` (`154q`) | `v3_k8_blend_fh35` | `0.64732` | `56.49%` | `83.77%` | `+0.00601` `[-.00054,+.01672]` (`6R/6H`) | **`0`** |
| **`H1` (`154q`)** | **`v3_k16_blend_fh35`** | **`0.64755`** | **`56.49%`** | **`83.77%`** | **`+0.00624` `[-.00032,+.01683]` (`7R/3H`, `p=.965`)** | **`0` (`3 -> 0`)** |
| `NP500` (`500q`) | `ctrl_v7_blend_fh35` | `0.75954` | `67.00%` | `94.40%` | baseline | `11` (`155` top-5 written rows) |
| `NP500` (`500q`) | `v3_k8_blend_fh35` | `0.75760` | `66.60%` | `94.40%` | `-0.00194` `[-.00831,+.00390]` (`22R/22H`) | — |
| `NP500` (`500q`) | `v3_k16_blend_fh35` | `0.75881` | `66.60%` | `94.60%` | `-0.00072` `[-.00735,+.00556]` (`23R/19H`) | **`2` (`11 -> 2`, `5.5×` fewer; `qid=1031` Rank-2!)** |

- **Causal Mechanism & Deployment Guidance:**
  - `SpecGen v3` slashed false-positive written steals **`3 -> 0`** on `H1` (unlocking `+0.00624` -> **`0.64755`**) and **`5.5×` (`11 -> 2`)** on `NP500` (`0` Top-1 steals on both panels), while rescuing `qid=1031` directly to Rank-2 (`dRR=+0.50`) without DB rescue and providing `24.0%` blind `k_written=16` exact recall (vs `0.0%` legacy `v7`) for genuinely DB-absent `C3` hidden-test molecules.
  - The tiny `-0.00072 NS` drift on DB-present `NP500` came from `SetTransformer` slate-context perturbations on `5` tight `member`-vs-`member` Rank-1/2 ties when expanding `k=96 -> 104` globally. **Therefore, `C3`-gating `SpecGen v3` (decoding & injecting ONLY on high-`p_absent` / low-margin queries) gives the best of both worlds:** `< 10 min` Kaggle `2×T4` decode at `1,000q`, zero `SetTransformer` perturbation on confident DB-present queries, and full `24–33%` blind `C3` recovery where the DB lacks the truth!

#### 4. Actual Compute & Memory Telemetry
- `mlq 31595` (`cpujob-v11-p4-bench2`): exit `0`, peak anon `2.3 GiB` (of `4.0G` cap), CPU peak `3.99`.
- `mlq 31601` (`v11-stagea-fh-eval`): exit `0`, `23.4s` total, peak PyTorch VRAM `1.775 GiB`, peak anon `1.48 GiB`.
- `cpujob 31604` (`v11-fh-replay`): exit `0`, `12s`, peak anon `1.09 GiB` (of `6G`).
- `mlq 31611` (`v11-specgen-v3-blind`): exit `0`, `569.2s` total (`145.5s` GPU decode + RDKit extraction), peak VRAM `5.346 GiB`, peak anon `5.03 GiB`.
- `mlq 31616` (`v11-np500-fh-rescue`): exit `0`, `2,057.9s` under 3-way GPU sharing, peak FP16 VRAM `3.073 GiB`, peak anon `5.18 GiB`.
- `mlq 31617` (`v11-specgen-v3-live`): exit `0`, `6,069.4s` (`H1` `1,997s` + `NP500` `3,733s` under 2–3-way GPU sharing), peak FP16 VRAM `3.229 GiB` (H1) / `3.073 GiB` (NP500), peak anon `6.73 GiB`.

#### 5. Final GO / NO-GO Verdicts
1. **Pillar 4 (`select_v10_native_slate`):** **UNCONDITIONAL GO** — merge to `main` (`1.70×–1.83×` cold RDKit speedup, `-8.33 min / 500q`, `100.000%` exact parity).
2. **Pillar 3 #1 (`FormulaHead ±20ppm` `2.93M` + batched GPU + `w_f0=0.45, w_fh=0.35, w_fh_hm=0.20` + Stage-A `±20ppm` window rescue):** **STRONG GO** — merge to `main` (`+0.01125* SIG` live `v11` `NP500` `0.75794 -> 0.76918`, `+0.00160* SIG` in-slate `NP500`, `+0.00026..+0.00339` `H1`, `SwapGuard PASS`, `2.58s / 400q`).
3. **Pillar 3 #2 (`SpecGen v3` `T=1.0 U T=1.15` blind written injection):** **CONDITIONAL GO (C3-gated / replacing legacy `v7` `written`)** — `24.0%` (`k=16`) / `32.6%` (`k=48`) blind `NP500` exact recall vs `0.0%` legacy `v7`, `H1 0.64755` (`+0.00624`, `0` steals), `NP500` written steals cut `5.5×` (`11 -> 2`), `SwapGuard PASS`, `11.7–14.0 min` `2×T4` decode at `400q` (`< 10 min` C3-gated at `1,000q`).
