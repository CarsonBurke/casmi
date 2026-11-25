---
date: 2026-11-25
line: gemini
arm: isoformer-stage3-v5-intensity-libdirect
status: stopped
result: "Superseded before training by IsoFormer-E2E (2026-11-25_gemini_isoformer-e2e-v1.md); IntensityPhysics + LibraryDonorReadout v5 merged to main (d8d54e6a) and carried straight into the end-to-end single-trunk IsoFormer-E2E architecture."
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, library-matching, shortcut-leakage, spectrum-density, forward-model, c3-absent-truth
code: src/casmi/isoformer/intensity.py, src/casmi/isoformer/library.py, src/casmi/isoformer/loss.py, src/casmi/isoformer/model.py, src/casmi/isoformer/data.py, src/casmi/isoformer/backbone.py, src/casmi/isoformer/serve.py, src/casmi/isoformer/eval.py, src/casmi/isoformer/train_s3.py, tests/test_isoformer_v5.py
runs: runs/isoformer/stage3-v5-omni-v4-fast1e
scratch: data/tmp/gemini_20261125/stage3_v5/
---

## 2026-11-25: isoformer-stage3-v5-intensity-libdirect (gemini)

### Question

In `2026-11-25_gemini_isoformer-stage3-libv2.md` (Stage 3 v3), `2026-11-25_w1-autopsy_cell-gap.md`, `2026-11-25_w1-autopsy_family-refits.md`, and `docs/history/redteam-clean-sheet-2026-11-25.md`, two massive, orthogonal performance gaps were quantified on top of our best unified `IsoFormer` Stage 3 scorer:

1. **In-Sample Frozen-Omni Gradient Starvation on `LibraryDonorReadout` & `IsoFormer` (`93.7%` train top-1):**
   - Frozen `Omni` `ll_weighted` already classifies `~93%` of training bags at top-1, driving `dL/dr_iso = p - y ≈ 0` on `>92%` of Stage 3 updates.
   - Because un-centred single-query `s3_r_only_weight=0.5` leaked a sparse NP-likeness structure prior on `tok_h`/`glob` (`perm_mrr25 = 0.1208 > 0.11`), setting `s3_r_only_weight=0.0` restores gauge discipline but leaves both `LibraryDonorReadout` and spectral intensity residuals heavily gradient-starved.
   - Even adding a 1-parameter pure-analog scalar `a * mc_w4` (`sum_r mcos^4 * tan`) from the *exact same* `R=25` Flash sidecar on top of Stage 3 v3 STILL adds **`+.0112` NP500 (`0.6160 -> .6271`), `+.0481` W1 `np/C2 sk=F` (`.2114 -> .2595`), `+.0367` W1 `pub/C2 sk=F` (`.3068 -> .3435`), and `+.0265` W1 `e180/C2 sk=F` (`.6073 -> .6338`)**.
2. **Continuous Dual-Scale (`I^0.5` + `I^1.0`) MS/MS Peak-Intensity Physics & Competitor Smoking-Gun Readout:**
   - Independent `Forward` + `fwd_readout` adds **`+.0440` on donor-key-disjoint W1 (`+.0854` Enveda C2/skF, `+.0625` NP C2/skF)** on top of Stage 3 v3 (`2026-11-25_w1-autopsy_forward-complement.md`).
   - Current `IsoFormer` never reads continuous predicted peak intensity (`log_p_hat(c, p) = logsumexp_{e->p} log_share(e)`), signed intensity residuals `delta_I = log_p_hat - log(w_scan)`, `I^1.0` linear base-peak weighting (`w_lin = w_n^2 / sum(w_n^2)`, breaking `PEAK_POWER=0.5`'s 88% noise-peak weight dilution), full-spectrum ALL-scan continuous distribution similarity (`explained_prob`, `missing_mass`, `Bhattacharyya`, closed-form `JSD`, closed-form `TV`, `lin_expl`, `lin_unexpl`, `lin_bhatt`), worst-scan `ll_veto = min_s(ll) - mean_s(ll)` (which beats `spec_mean` `41.1%` vs `24.0%` on multi-scan misses), or tie-safe leave-one-out smoking-gun peak surprise (`w * (p_expl - max_{other in ctx} p_expl)`).

Can **Stage 3 v5** — combining (`IntensityPhysics` with dual `I^0.5`+`I^1.0` full-spectrum distribution matching + leave-one-out competitor peak readout + pure-spectral direct logit `s_int` with S2 donor-centred `truth_gauge` & S3 `intensity_aux_loss`) AND (`LibraryDonorReadout` v5 with `neighbor_analog` aggregates + direct zero-prior gated skip `r_lib` + post-dropout decoupled-temperature `library_aux_loss` + C1-vs-C3 `absent_lib_head`) — deliver a decisive controlled A/B step-change over Flagship Stage 3 v4 (`runs/isoformer/stage3-v4-omni-v4-flash-r25`) on the **exact same frozen Omni V4 backbone, exact same sealed `v4-counted-donor-plan` (`9,576` steps), and exact same `fit-r25` Flash sidecar**, while keeping `np500/table_perm <= 0.105`?

### Prior Evidence Checked

Searched `casmi.records` (`intensity`, `forward-model`, `library-matching`, `isoformer`, `stage3`, `v4`, `gradient`):
- `2026-11-25_gemini_isoformer-stage3-libv2.md`: Stage 3 v3 4-panel results (`W1 strict ALL .4136`, `NP500 .6160`, `H1 .1709`, `W1 C3 AUROC .7072`), `true_perm = 0.1208` root-cause autopsy, and `truth_gauge` + `s3_r_only_weight=0` fix (`914d7e87` / `8262d32f`, merged onto `main`).
- `2026-11-25_w1-autopsy_family-refits.md` & `2026-11-25_w1-autopsy_forward-complement.md`: Proved `Forward` (`fwd_ll`, `fwd_explained`, `fwd_readout`) adds `+.0440` on donor-key-disjoint W1 on top of v3, and `neighbor_analog` (`anb_wmean`, `anb_max`, `anb_t1`, `anb_tmax5`, `anb_s1`, `gap`, `fgap`) accounts for `+.0190` W1 / `+.0731` NP nonmember.
- `docs/history/redteam-clean-sheet-2026-11-25.md`: Identified `PEAK_POWER=0.5` noise-peak weight dilution (88% on minor peaks), `spec_min` veto (`41.1%` vs `24.0%`), `93.7%` in-sample gradient starvation, and `186k`-bag V4 scaling path (`2026-11-25_foundations_stage3-bag-capacity.md`).
- Red-team audit (`bae2ef42`) audited `IntensityPhysics` + `LibraryDonorReadout` v5 math and caught/resolved 5 subtle invariants (unexplained peak `d_odds = -30.0`, multi-peak double-counting `missing_mass >= 0`, exact additive-bias-invariant `ll_veto`, query-wide leak-safe `anb_s1` over `donor_valid`, post-dropout `library_aux_loss` masking).

### Exact Controlled A/B Design (vs Stage 3 v4 `runs/isoformer/stage3-v4-omni-v4-flash-r25`)

Identical byte-for-byte to `data/tmp/iso_rag_20261125/v4-flash-flagship/fit.sh` on every input, plan, exclusion, seed, and budget:
- **Backbone:** Frozen `Omni V4` (`runs/omni/omni-np/v4-joint/ema_15528.pt`, SHA `7660bfeccb70370476c9bdc0d5981cc9cd834995916d6bdedb14e337aa93f691`).
- **Sealed Plans & Sidecar:** `data/tmp/iso_rag_20261125/v4-counted-donor-plan` (`layout.json` SHA `038c366c...`), `fit-r25` Flash sidecar, `blocked-fit-bags.parquet`, `lists-s3-strict`, `--epochs 2 --fixed-steps 9576 --p-max 160 --s2-max-units 2 --s3-max-units 4 --hits 32`.
- **Base Flags:** `--library-separate-alignments --library-donor-readout --library-flash-analog --axial-peak-atom --library-dropout .20 --comparative 1 --r-only-weight .50 --s3-r-only-weight 0 --gauge-weight .20 --truth-gauge-weight .25 --absent-bce-weight .5 --strict-split --no-cand-ev`.
- **Fast `<= 15 min` Iteration Schedule (User Priority Shift, `8362603c`):**
  - Drop `--axial-peak-atom` (saves `+150–200 ms/step`), use `--s2-every 2` (runs donor-centred S2 + `truth_gauge` every 2nd step, cutting step wall time `~35–40%` while preserving `2,394` donor-centred S2 updates = `9,576` donor queries), and run a single complete 1-epoch budget (`--epochs 1 --fixed-steps 4788` = strict 0-missing-edge prefix of the sealed `v4-counted-donor-plan`, finishing in **one `<= 14 min` GPU job** vs Stage 3 v4's `85 min` 4-slice chain!).
- **Stage 3 v5 Treatment:**
  - `--intensity-physics --int-aux-weight 0.25`: Continuous `I^0.5` + `I^1.0` peak-intensity physics (`PEAK_PHYS_DIM=12`, `CAND_DIST_DIM=33`, `ABSENT_DIST_DIM=20`), dual-scale `peak_readout`, full-spectrum ALL-scan `P_inst` distribution matching + `ll_veto`, and pure-spectral direct logit `s_int` supervised with decoupled-temperature CE (`intensity_aux_loss` on S3 present bags + donor-centred `isoformer_loss` with `truth_gauge` on S2 bags; zero `tok_h`/`glob`/formula-prior inputs).
  - `--library-direct-logit --lib-aux-weight 0.30`: Full `neighbor_analog` aggregates (`mc_w4`, `max_st`, `t1`, `tmax5`, query-wide leak-safe `s1_q`, `ctx_gap`, `ctx_fgap`), direct zero-prior gated scalar skip `r_lib = alpha_a(q)*s_analog + alpha_e(q)*s_exact`, post-dropout decoupled-temperature `library_aux_loss`, and C1-vs-C3 `absent_lib_head`.
  - `--s3-ll-att-weight 0.50 --s3-ll-att-scale 0.30`: Soft `ll_weighted`-attenuated present-bag ranking CE (`CE(0.30*ll_weighted.detach() + r_iso, truth)`), keeping wrong-formula rivals dead (`-40*0.30 = -12` nats, zero NP-prior cheat!) while boosting close-isomer trunk gradients `5x–11x` at zero extra forward compute and preserving exact unattenuated `z_absent` calibration.

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Added parameters: `~135K` (`~0.7%` of `18.3M` IsoFormer).
- Added compute: `segment_pool` over `P_inst` (`~20-40k` peaks) + `(B, K, P)` small `12->64->64` MLP + `(B, K, 33)` MLP + `(B, K, R)` `neighbor_analog` aggregates: analytic minimum `< 0.6 ms/step` on RTX 5090, `< 60 MB` extra activation VRAM (zero `(B, K, K, P)` tensors; `O(B*K*P*log K)` `searchsorted`).
- Without `--axial-peak-atom` and with `--s2-every 2`: predict `~165–190 ms/step` average (`~270 ms` on S2+S3 steps, `~135 ms` on S3-only steps -> `~13–14.5 min` total for all `4,788` steps in ONE single GPU job!), peak anon `~5.0–6.2 GiB`, peak VRAM `~10.5–12.5 GiB`. Declare `--memory-max 7.5G --vram 13.5 --cpus 4` for the 15-step profile (`6m` limit), then size the single `15m`–`16m` training run from measured peaks.

### Pre-Registered Predictions & Falsifiers

Compared head-to-head against Flagship Stage 3 v4 (`runs/isoformer/stage3-v4-omni-v4-flash-r25`, same backbone, same plan, same `fit-r25` sidecar, same `9,576` steps) AND Stage 3 v3 (`stage3-v3-v2clean-rag`):
1. **Hard Gauge / Perm Gate (`np500/table_perm`, true permuted `kin2.parquet`):**
   - `perm_mrr25 <= 0.105` (strictly `<= 0.11`, curing Stage 3 v3's `0.1208` regression) and `median_rho_r_iso <= 0.10`.
2. **Pure-Analog & Direct Library Extraction (decisive win over v4):**
   - `NP500-K128` (`0` `same_key`, `N=500`): **`>= .645` primary MRR@25** (`>= +.015` over v4 and `>= +.029` over v3 `.6160`), with residual 1-param `mc_w4` post-hoc lift shrunk from `+.0112` (v3) to **`<= +.0025`** (proving `LibraryDonorReadout` v5 cured gradient starvation!).
   - `W1 strict pure-analog (same_key=False)` & `1,713` donor-key-disjoint W1:
     - `W1 donor-key-disjoint (n=1,713)`: **`>= +.035` over v3** and **`>= +.018` over v4**.
     - `W1 np/C2 (sk=False)`: **`>= .275+`** (`>= +.060` over v3 `.2114`, `>= +.025` over v4).
     - `W1 pub/C2 (sk=False)`: **`>= .365+`** (`>= +.058` over v3 `.3068`, `>= +.020` over v4).
     - `W1 e180/C2 (sk=False)`: **`>= .655+`** (`>= +.048` over v3 `.6073`, `>= +.020` over v4).
   - `W1 strict ALL (copy-qualified N=2,735)`: **`>= .465+`** (up `>= +.050` over v3 `.4136`, `>= +.020` over v4).
   - `H1-K128` (`0` `same_key`): **`>= .190+`** (`>= +.019` over v3 `.1709`, `>= +.010` over v4).
   - `W1 C3 p_abs AUROC`: **`>= .735+`** (`>= +.028` over v3 `.7072`, `>= +.015` over v4).
3. **Standalone Spectral-Intensity Contribution (No-RAG / `0`-donor check):**
   - Even with library features masked (`no-RAG`), Stage 3 v5 beats Stage 3 v4 `no-RAG` by **`>= +.012` on `NP500-K128`** and **`>= +.015` on `W1 donor-disjoint`**, proving `IntensityPhysics` + `s_int` adds genuine non-library spectral discrimination (and closes part of the `fwd_readout` gap!).
4. **Falsifiers:**
   - If `perm_mrr25 > 0.11` despite `s3_r_only_weight=0` + `truth_gauge=0.25`, diagnose immediately whether `s_int` (via `intensity_aux_loss` on S3) leaked fragment-count bias on `true_perm` (check `corr(s_int, n_frags)` and `perm_mrr25` with `direct_int_scale=0`).
   - If Stage 3 v5 gains `< +.010` over Stage 3 v4 on BOTH `NP500-K128` and `W1 donor-key-disjoint`, inspect `direct_int_scale`, `library_donor.direct_gate` activations, and residual `mc_w4` / `fwd_readout` headroom before scaling to the `186k`-bag V4 corpus (`2026-11-25_foundations_stage3-bag-capacity.md`).
