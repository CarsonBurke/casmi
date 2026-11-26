---
date: 2026-11-25
line: writer-analog
arm: stage2-v4-24k
status: planned
result: unknown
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
