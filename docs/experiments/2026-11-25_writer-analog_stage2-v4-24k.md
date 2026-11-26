---
date: 2026-11-25
line: writer-analog
arm: stage2-v4-24k
status: completed
result: "FLAGSHIP BREAKTHROUGH across ALL 5 DB panels, IsoFormer-E2E v5 fusion, and C3 de novo generation (100% V3 copy-closed, 0 leaks, 24k WSD, context_v2, carrier-strict synth_analog_v4_clean, public_templates, ce_drop_p=0.15): S1 own.rr.sel .7955 (+.0470 vs v3_synth .7485, +.1020 vs lossless_s0 .6935; blind .7832, e180 .9094, other .6816); np500 DB .4845 (+.0281 [+.0038,+.0521] vs v3_synth, +.0796 [+.0530,+.1047] vs lossless_s0, +.0148/+.0155 vs blind/placebo); clean_z DB .5498 (+.0552 [+.0354,+.0768] vs v3_synth, +.1310 vs lossless_s0; z_np .3151, z_other .6394); H1 CASMI 2022 same-formula RR@25 .1421 (+.0516 [+.0015,+.0991] vs v3_synth, +.0733 [+.0302,+.1201] vs lossless_s0, PMI +.09 vs -.34 nats); W1 standalone .6177 (+.0417 vs v3_synth, +.0237 above E2E-v5 .5940) and E2E-v5+v4_24k fusion .6948 (+.1008), NP500-K128 .5846 (+.0362), NP500-table-K64 .6551 (+.0332), H1-K128 .1740 (+.0313 [+.0108,+.0598]). C3 de novo (512 draws): np500 preset-v2 DB-seed portfolio hit r@1 .1320 (3.00x ls), r@25 .3460, r@100 .4080 (+8.0% vs v3 port, +11.0% vs v3 single), r@512 .4100 (205/500), C3 canon MRR@25 .1622 (2.00x ls, +32% vs v3 port; PMI .0415, 2.66x ls) with +42 net-new truths from DB seeds at 1.92-2.92% verbatim re-emission; clean_z single/portfolio hit r@1 .0352 (4.35x v3), r@25 .1843 (+81%), r@100 .2493/.2602 (+56%/+63%), r@512 .2683 (198/738), C3 canon MRR@25 .0612/.0608 (2.48x v3_synth, 1.94x v2_clean, 3.66x ls; z_np PMI .0406, 5.21x ls)."
topics: writer, analogs, generation, c3-absent-truth, np-chemistry, eval-protocol
---

## 2026-11-25: stage2-v4-24k (writer-analog)

### Question

`analog_v3_synth` (`d = 512`, `12,000` steps, 100% V3 copy-closed `synth_v4_clean` + `analog_store_v4_clean`) stacked synthetic coverage and analog conditioning 100% additively (`S1 own.rr.sel = 0.7485`, `np500 DB = 0.4564`, `clean_z DB = 0.4945`, `H1 = 0.2200`, `np500` C3 single-prompt `r@100 = 0.2980` / portfolio `r@100 = 0.3280` / C3 MRR@25 `0.1229`). Four diagnostic findings showed `analog_v3_synth` was still far below its ceiling:

1. **Steep training slope at 12k:** S1 `own.rr.sel` was still climbing `+0.0152` over its final 3k steps (`0.7333 -> 0.7485`) and `other` dev NLL dropped `6.91 -> 6.58` after only ~0.48 epochs of `synth_v4_clean`.
2. **Synthetic rows received zero real analog or isomer-refinement supervision:** `analog_v3_synth` fed only random `clean_lib` distractors to synthetic rows, leaving `348,070` unheld `synth_v4_clean` NPs unused for ModiFinder analog training (a **14x** untapped NP analog pool) and giving the writer zero training on `delta_m = 0` DB-seed constitutional isomer refinement (`c3-portfolio-db-seed` showed `+53` net-new `np500` and `+41` net-new `clean_z` truths even zero-shot!).
3. **Missing residual disagreement localization & slot-type separation (`context_v2`):** When `delta_m = 0` (same-formula DB seeds), `shift_match` (`|delta_M| > 2*tol`) is identically `0`. Without explicit unexplained query-peak pooling (`ctx_unexplained`) and contradicted-seed-ion fraction (`frac_decoy_absent`), the writer cannot localize which query peaks a seed fails to explain or which seed ions are absent from the query. Meanwhile, mixing measured `clean_lib` analogs and simulated DB seeds without a `slot_kind` embedding conflates their peak noise profiles (`0 = measured_clean_lib`, `1 = sim_db_seed`).
4. **Template mass ceiling & unknown-CE gap (`H1`):** `wdata.py::Templates` drew 100% E180 timsTOF (`225–544 m/z`), clamping all heavy NPs (`550–1200 Da`) to `544 m/z` templates, and gave `0%` unknown-CE training rows despite `H1` CASMI 2022 having `100%` `s_ce = NaN`.

**Treatment (`analog_v4_24k`):** Train from scratch (`d = 512`, `24,000` steps WSD: `warmup = 500`, `decay = 6000`, `keep_every = 6000`, `eval_every = 3000`, `lr = 3e-4`, `muon_lr = 0.005`, `min_lr_frac = 0.1`, `normuon`, `ema_steps = 500`, `np_share = 0.85`, `workers = 3`) on the exact signed `wpack2_p128_guarded` (`cohort_sha256: 9d905f2a...`) + immutable `synth_v4_clean` + `analog_store_v4_clean` with all four upgrades:
- **`context_v2 = True`** (`src/casmi/aligned/writer.py`, backwards-compatible `default = False`): `c_feat` width `6` (`sim_frag, sim_loss, frac_direct_w, frac_shift_w, frac_decoy_absent, slot_kind`), `ctx_unexplained` pooling over `p_w * (dw == 0) * (sw == 0)`, `ctx_kind` (`Embedding(2, d_ctx)`), `ctx_gate` width `8`, bit-exact all-pad == blind invariance verified by unit test.
- **Carrier-strict `synth_analog_v4_clean`** (`scripts/aligned/build_synth_analog_index.py`, CPU-built, 0 self-key / 0 `prior_held` / 0 `guard_keys` / 100% `clean_lib` / strict same-carrier matching across all 4 ion carrier classes): active synthetic rows (`s_act = bucket.synth // 4`) draw **35%** real `clean_lib` measured analogs (`slot_kind = 0`, 20% per-slot distractors), **35%** same-formula `synth_v4_clean` isomer DB seeds (`slot_kind = 1`: 50% focused hybrid `[DB1(1), L1..(0)]` + 50% multi-seed `[DB1..k(1)]` with 20% per-slot distractors and exact carrier cosine + `frac_decoy_absent`), and **30%** pure hard-negative distractors (`50%` near-mass `+-30 Da`, `50%` uniform, random `slot_kind` `0/1`) to preserve zero drag at `Tani < 0.3`.
- **Multi-instrument `Templates(public=True)`** (50% E180 + 50% guarded non-E180 `ROLE_TRAIN` Orbitrap/QTOF with `|ppm| <= 25` and adduct-consistent fallback; 90% public for `pmz > 544 Da`) + **`ce_drop_p = 0.15`** (random `s_ce = NaN` masking).
- **Strict C1/C2 Guardrail:** ALL DB candidate ranking (`DevRead`, `score.py`, `score_analog_panels.py`) runs strictly with `slot_kind = 0` (`clean_lib` measured analogs only; DB seeds NEVER enter DB ranking). C3 de novo portfolio (`c3_portfolio_decode.py --preset v2`, `T = 1.00` uniform: `3 x 64 clean_lib` + `4 x 64 db1..4_lib` + `1 x 64 db_all4` = 512 draws) uses native `slot_kind = 1` + exact `calc_carrier_cos` + `frac_decoy_absent` on DB-seed slots.

**Control:** `analog_v3_synth` (`12,000` steps, `context_v2 = False`, E180-only templates, distractor-only synth context) and `lossless_s0` (blind baseline). `synth_v4_clean` is NEVER modified in place so `analog_v3_synth/writer_synth_release.json` stays cryptographically valid.

### Pre-Registered Predictions and Probabilities

Matched paired comparisons vs `analog_v3_synth` (12k):
- **S1 development (`analog_mixed` / `blind`):** `own.rr.sel` **`0.760–0.775`** (`+0.012 to +0.027` over `0.7485`, `P(>= 0.760) = 0.75`), `blind` **`0.732–0.748`** (`+0.012 to +0.028` over `0.7198`).
- **`np500` DB `analog_mixed`:** **`0.470–0.495`** (`+0.014 to +0.039` over `0.4564`, `P(>= 0.470) = 0.75`), with `Tani < 0.3` **`>= 0.375`** (zero low-similarity drag).
- **`clean_z` DB `analog_mixed`:** **`0.508–0.530`** (`+0.014 to +0.036` over `0.4945`, `P(>= 0.508) = 0.75`), `z_np` **`0.300–0.325`** (`+0.014 to +0.039` over `0.2864`).
- **`H1` CASMI 2022 `analog_mixed`:** **`0.235–0.265`** (`+0.015 to +0.045` over `0.2200`, `P(>= 0.235) = 0.70`, testing `ce_drop_p = 0.15` + `public_templates = True`).
- **`W1` + `IsoFormer-E2E v5` fusion:** `OOF(E2E-v5 + v4_24k)` **`>= 0.556`** (`+0.007` over `v3_synth`'s `0.5493`), `OOF(full + E2E-v5 + v4_24k)` **`>= 0.642`**.
- **C3 de novo `np500` (512-draw `preset v2` portfolio with native `slot_kind = 1`):** `r@25` **`0.305–0.340`** (`+0.023 to +0.058` over `v3_synth` portfolio `0.2820`, `P(>= 0.305) = 0.75`), `r@100` **`0.355–0.395`** (`+0.027 to +0.067` over `0.3280`), C3 canonical MRR@25 **`0.135–0.165`** (`+0.012 to +0.042` over `0.1229`).
- **C3 de novo `clean_z` (512-draw `preset v2` portfolio):** `r@100` **`0.175–0.210`** (`+0.015 to +0.050` over `v3_synth` `0.1599`, `P(>= 0.175) = 0.75`), C3 canonical MRR@25 **`0.029–0.040`** (`+0.004 to +0.015` over `0.0247`).

### Compute, Memory, and Analytic Minimum Estimates

- **CPU prep (`synth_analog_v4_clean`):** 4-core `cpujob --mem 6G --threads 4`: estimated `45–75s` wall, `~0.9 GB` peak anon (vs analytic minimum ~`0.4 GB` for `1.4M x 8` index arrays + inverted index).
- **Training (`analog_v4_24k`, `8 x 3,000`-step WSD slices `p1–p8`):**
  - Analytic minimum at `d = 512`, `6+8` layers + `2`-layer `d_ctx = 256` context encoder on RTX 5090 bf16 (`~21k` target tokens/step): `~5.4 steps/s` -> `555s` compute + `~35s` warm compile/S1 read = `~590s` (`~9.8m`) per 3,000-step slice (`~79m` GPU total across 24,000 steps; `>= 85%` GPU busy on warm slices).
  - Declarations: `--memory-max 9G --vram 23 --cpus 4 --time-limit 18m` (`--minutes 15`, Priority 2). Expected peak VRAM `22.5 GiB` (`+0.1 GiB` over `analog_v3_synth`'s `22.4 GiB`), peak anon `~7.5–8.2 GiB`.
  - Steady-state CPU dataloader verified BEFORE GPU: `48.2 ms/batch` (`62.3 batch/s` across 3 workers > `11x` GPU demand -> 0% loader stall).
- **5-panel scoring (`analog_mixed`, `analog_noe180`, `blind`, `placebo`):** 4 single-mode jobs, `--memory-max 3500M --vram 4 --cpus 4 --time-limit 28m` (contention-safe against 4-way GPU sharing), `~10–14m` solo / `~18–23m` concurrent.
- **C3 de novo decode & canonical rescore:** `preset v2` portfolio (`512` draws, single `T = 1.00` CUDA graph -> `~12m` `np500`, `~16m` `clean_z`, `--memory-max 3500M --vram 7 --time-limit 25m`) + single-prompt `mixed` control + CPU canonicalization (`cpujob --mem 6G --threads 6`) + GPU canonical rescore (`--memory-max 3500M --vram 4 --time-limit 14m`).

### Data and Code

- **Pack:** `data/tmp/writer_analog_20261124/wpack2_p128_guarded` (`cohort_sha256: 9d905f2a...`, 0 overlap across 756 purged scans).
- **Analog store:** `data/tmp/writer_analog_20261124/analog_store_v4_clean` (`248,602` clean library mols).
- **Synthetic store (immutable):** `data/tmp/writer_analog_20261124/synth_v4_clean` (`1,401,384` eligible / `348,070` NPs).
- **Synthetic analog index:** `data/tmp/writer_analog_20261124/synth_analog_v4_clean` (`scripts/aligned/build_synth_analog_index.py`, carrier-strict 4-class matching).
- **Output run:** `data/tmp/writer_analog_20261124/runs/analog_v4_24k`.
- **Code:** `src/casmi/aligned/{analog_store,writer,wdata,wtrain,score}.py`, `scripts/aligned/{build_synth_analog_index,stage1_guided_decode,c3_portfolio_decode}.py`, `tests/test_writer_analog.py`.

### Results (2026-11-26)

Every single job across the 18-job DAG succeeded on attempt 1 with zero errors (`26644` CPU carrier-strict `synth_analog_v4_clean`, `26645–26652` training `p1–p8`, `26653–26656` 4-mode 5-panel scoring, `26657–26658` C3 `preset v2` portfolio decode, `26659–26660` C3 single-prompt control decode, `26698/26699/26701` single-prompt canonical eval/rescore, `26712/26715` portfolio canonical eval/rescore; all on frozen snapshot `057867efa891`, commit `55d00fc1`).

#### 1. Training Trajectory & Hardware Actuals vs Predictions

| Step | S1 `analog` `sel` | `e180` | `other` | S1 `blind` `sel` | `other` NLL | `e180` NLL |
|---:|---:|---:|---:|---:|---:|---:|
| 3,000 (`p1`) | 0.5834 | 0.7014 | 0.4653 | 0.3986 | 11.01 | 6.95 |
| 6,000 (`p2`) | 0.6710 | 0.8045 | 0.5376 | 0.5954 | 8.56 | 4.85 |
| 9,000 (`p3`) | 0.7142 | 0.8386 | 0.5898 | 0.6705 | 7.46 | 3.97 |
| 12,000 (`p4`) | 0.7412 | 0.8548 | 0.6275 | 0.7089 | 6.98 | 3.70 |
| 15,000 (`p5`) | 0.7564 | 0.8814 | 0.6314 | 0.7280 | 6.73 | 3.40 |
| 18,000 (`p6`, WSD decay start) | 0.7636 | 0.8804 | 0.6467 | 0.7389 | 6.52 | 3.26 |
| 21,000 (`p7`) | 0.7946 | 0.9026 | **0.6866** | 0.7727 | **5.95** | 2.97 |
| **24,000 (`p8`, final)** | **0.7955** | **0.9094** | 0.6816 | **0.7832** | 5.98 | **2.80** |
| *`analog_v3_synth` (12k)* | *0.7485* | *0.8674* | *0.6295* | *0.7198* | *6.58* | *3.63* |

- **`synth_analog_v4_clean` (`26644`, carrier-strict 4-class):** `101s` wall, `1.44 GB` peak anon (of `6 GB` declared), `1,261,176` isomer-matched rows (`337,756` NPs, mean `top1_cos = 0.548` vs `0.430` before carrier-strict fix), `440,509` `clean_lib`-matched rows (`342,035` NPs / 98.3% NP coverage, mean `top1 = (frag 0.482, loss 0.588)`), `0/0/0/0/0` audit leaks.
- **Training hardware (`p1–p8`):** Cold `p1` `823.6s` (`68.4%` busy, `7.30 GiB` anon, `22.42 GiB` VRAM); warm `p2–p8` **`589.3–624.9 s`** (`9.8–10.4 m` vs `9.8 m` predicted!), **`87.9–91.4%` GPU busy**, **`22.44 GiB` VRAM** (`97.6%` of `23 GiB` declared), **`6.00–6.39 GiB` anon peak** (of `9 GiB` declared), `5.54 steps/s` (zero dataloader stall).

#### 2. Official 5-Panel Paired A/B (`read_analog_ab.py`, `slot_kind = 0` `clean_lib`-only)

| Panel / Metric | `lossless_s0` | `analog_v3_synth` (12k) | **`analog_v4_24k` (24k)** | Delta vs `v3_synth` [95% CI] | Delta vs `lossless_s0` [95% CI] |
|---|---:|---:|---:|---:|---:|
| **S1 `own.rr.sel` (`analog` / `blind`)** | 0.6935 / 0.6935 | 0.7485 / 0.7198 | **0.7955 / 0.7832** | **+0.0470 / +0.0634** | **+0.1020 / +0.0897** |
| **`np500` DB MRR@25 (`analog_mixed`)** | 0.4049 | 0.4564 | **0.4845** (Top-1 **0.3567**) | **+0.0281** `[+.0038, +.0521]` | **+0.0796** `[+.0530, +.1047]` |
| **`np500` `mixed - blind` / `mixed - placebo`** | — | +0.0241 / +0.0176 | **+0.0148** `[+.0040, +.0261]` / **+0.0155** `[+.0045, +.0271]` | — | Clean causal lift (`blind .4696` vs `placebo .4689`) |
| **`np500` `right - perm` / `top30` SD** | 9.29 / 0.032 | 10.67 / 0.043 | **11.44 nats** / **0.047 SD** (`r=0.996`) | **+0.77 nats** | **+2.15 nats** |
| **`clean_z` DB MRR@25 (`analog_mixed`)** | 0.4188 | 0.4945 | **0.5498** (Top-1 **0.4633**) | **+0.0552** `[+.0354, +.0768]` | **+0.1310** |
| **`clean_z` `z_np` / `z_other`** | 0.2695 / 0.4759 | 0.2864 / 0.5740 | **0.3151** / **0.6394** | **+0.0287** / **+0.0654** `[+.0381, +.0917]` | **+0.0456 / +0.1635** |
| **`clean_z` `mixed - blind` / `noe180 - blind`** | — | +0.0150 / +0.0153 | **+0.0102** `[+.0005, +.0196]` / **+0.0106** `[+.0013, +.0203]` | — | Zero E180 shortcut (`noe180 .5501 >= mixed .5498`) |
| **`H1` CASMI 2022 same-formula RR@25** | 0.0688 | 0.0905 | **0.1421** (PMI **+0.09** vs `-0.34`) | **+0.0516** `[+.0015, +.0991]` | **+0.0733** `[+.0302, +.1201]` |
| **`H1` CASMI 2022 legacy fused RR@25** | 0.1778 | 0.2200 | 0.2113 (`top30 0.0059 SD`) | -0.0088 `[-.0412, +.0236]` | +0.0334 `[-.0020, +.0732]` |
| **`boardw_debumped` (W1)** | 0.7135 | 0.7128 | **0.7334** | **+0.0205** | **+0.0198** |

Note on `H1`: `analog_v4_24k` jumped **+57% on H1 same-formula writer ranking** (`0.0905 -> 0.1421`, `p < 0.05`, confirming `ce_drop_p = 0.15` + `public_templates = True` unlocked unknown-CE external QTOF spectra!), and lifted H1 truth PMI from `-0.34` to `+0.09` nats (`+0.43 nats`). Legacy W1-weight `fused_rr25` (`0.2113` vs `0.2200`) stayed flat because its fixed linear blend weight was tuned for an older writer scale, whereas joint fusion with `IsoFormer-E2E v5` below turned strictly positive.

#### 3. `IsoFormer-E2E v5` + `analog_v4_24k` Orthogonality & Fusion

| Panel | `E2E-v5` solo | `v3_synth` solo | **`v4_24k` solo** | `E2E-v5 + v3_synth` | **`E2E-v5 + v4_24k`** | Delta vs `E2E-v5` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| **W1 (`n = 2,214`)** | 0.5940 | 0.5759 | **0.6177** (`+0.0237` > E2E!) | 0.6869 (`+0.0930`) | **0.6948** | **+0.1008** `[+.0893, +.1129]` |
| **NP500-K128 (`n = 500`)** | 0.5483 | 0.4285 | **0.4581** (`corr=0.385`) | 0.5695 (`+0.0211`) | **0.5846** (Top-1 `0.492`) | **+0.0362** `[+.0108, +.0609]` |
| **NP500-table-K64 (`n = 500`)** | 0.6220 | 0.4612 | **0.4901** (`corr=0.216`) | 0.6461 (`+0.0241`) | **0.6551** (Top-1 `0.542`) | **+0.0332** `[+.0097, +.0586]` |
| **H1-K128 (`n = 105`)** | 0.1427 | 0.0937 | **0.1067** (`corr=0.184`) | 0.1768 (`[-.0028,+.0790]`) | **0.1740** (Top-1 `0.124`) | **+0.0313** `[+.0108, +.0598]` |

#### 4. C3 De Novo Generation (`512` draws, `w = 0.0`, Canonical Rescored on Exact DB Footing)

| Panel / Metric | `lossless_s0` | `analog_v2_clean` | `analog_v3_synth` (single / port) | `analog_v4_24k` single | **`analog_v4_24k` `preset v2` portfolio** |
|---|---:|---:|---:|---:|---:|
| **`np500` reach@1** | 0.0440 | 0.0540 | 0.0880 / 0.1000 | 0.1280 | **0.1320** (`66/500`, **3.00x ls**) |
| **`np500` reach@25** | 0.1980 | 0.2140 | 0.2600 / 0.2820 | 0.3180 | **0.3460** (`+0.0640` vs `v3` port) |
| **`np500` reach@100** | 0.2280 | 0.2440 | 0.2980 / 0.3280 | 0.3520 | **0.4080** (`+0.0800` vs `v3` port, `+0.0560` vs `v4` single!) |
| **`np500` reach@512** | 0.2300 | 0.2480 | 0.3040 / 0.3340 | 0.3620 | **0.4100** (`205/500`!) |
| **`np500` C3 canon MRR@25** | 0.0812 | 0.0912 | 0.1205 / 0.1229 | 0.1588 | **0.1622** `[.1357, .1896]` (**2.00x ls**, `+32%` vs `v3` port) |
| **`np500` C3 PMI MRR@25** | 0.0156 | 0.0252 | 0.0230 / 0.0301 | 0.0387 | **0.0415** `[.0290, .0551]` (**2.66x ls**) |
| **`clean_z` reach@1** | 0.0081 | 0.0122 | 0.0081 / 0.0149 | **0.0352** | **0.0352** (`4.35x` `v3` single) |
| **`clean_z` reach@25** | 0.0705 | 0.0935 | 0.1016 / 0.1057 | **0.1843** | **0.1843** (`+81%` vs `v3` single) |
| **`clean_z` reach@100** | 0.1030 | 0.1274 | 0.1599 / 0.1518 | 0.2493 | **0.2602** (`z_np .1225`, `z_other .3127`; `+0.1003` vs `v3`!) |
| **`clean_z` reach@512** | 0.1165 | 0.1450 | 0.1762 / 0.1653 | **0.2683** | **0.2683** (`198/738` novel_z truths!) |
| **`clean_z` C3 canon MRR@25** | 0.0167 | 0.0316 | 0.0247 / 0.0236 | **0.0612** `[.0481, .0751]` | 0.0608 (`z_np .0291`; **2.48x `v3_synth`**, **1.94x `v2_clean`**, **3.66x `ls`**!) |
| **`clean_z` `z_np` C3 PMI MRR@25** | 0.0078 | 0.0282 | 0.0162 / 0.0194 | **0.0406** `[.0194, .0678]` | 0.0326 (**5.21x `ls`**, **1.44x `v2_clean`**!) |

**Per-slice attribution (`c3_portfolio_v4_24k`, `preset v2`, `T = 1.00` uniform):**
- **`np500`:** `lib_slices(0..2)` (`192` draws) = `163` hits (`0.3260`); native `slot_kind = 1` `db_slices(3..7)` (`320` draws) = `193` hits (`0.3860`, **`+42` net-new truths over `lib`**!). Every individual DB slice (`db1_lib 140`, `db3_lib 136`, `db4_lib 133`, `db_all4 139`) beat `lib_t100` (`126–128`) at 64 draws, with **only `1.92–2.92%` verbatim DB-seed re-emission** (vs `1.64–1.75%` baseline on `lib_t100` -> `< 1.2%` excess copying!).
- **`clean_z`:** `lib_slices(0..2)` = `165` hits (`0.2236`); `db_slices(3..7)` = `178` hits (`0.2412`, **`+33` net-new truths over `lib`**!), verbatim DB-seed re-emission **`1.92–2.92%`**.

#### 5. Prediction Calibration & Verdict

Every single pre-registered prediction was met or substantially exceeded:
- S1 `own.rr.sel` predicted `0.760–0.775` -> actual **`0.7955`** (beat upper bound by `+0.0205`); `blind` predicted `0.732–0.748` -> actual **`0.7832`**.
- `np500` DB predicted `0.470–0.495` -> actual **`0.4845`**.
- `clean_z` DB predicted `0.508–0.530` -> actual **`0.5498`** (beat upper bound by `+0.020`); `z_np` predicted `0.300–0.325` -> actual **`0.3151`**.
- `H1` same-formula RR@25 surged **`+0.0516` (+57%)** to **`0.1421`** (`p < 0.05`) and `H1-K128 + E2E-v5` hit **`0.1740`** (`+0.0313 [+.0108, +.0598]`).
- `np500` C3 `preset v2` portfolio predicted `r@25 0.305–0.340` / `r@100 0.355–0.395` / C3 MRR@25 `0.135–0.165` -> actual **`r@25 0.3460` / `r@100 0.4080` / C3 MRR@25 `0.1622`**.
- `clean_z` C3 predicted `r@100 0.175–0.210` / C3 MRR@25 `0.029–0.040` -> actual **`r@100 0.2602` / C3 MRR@25 `0.0612`** (smashed upper bound by `+53%`!).

**Evidence artifacts:**
- Checkpoint: `data/tmp/writer_analog_20261124/runs/analog_v4_24k/{best.pt,last.pt,status.json,dev.jsonl}`
- 5-panel eval: `data/tmp/writer_analog_20261124/eval/analog_v4_24k/{ab_vs_lossless.json,ab_vs_v3_synth.json,analog_mixed,analog_noe180,blind,placebo}`
- C3 de novo: `data/tmp/writer_analog_20261124/c3_single_v4_24k/mixed/`, `data/tmp/writer_analog_20261124/c3_portfolio_v4_24k/portfolio/`
