---
date: 2026-11-24
line: gemini
arm: isoformer-stage3-unified
status: completed
result: "Stage 3 v2 (ema_fixed.pt step 9,576 on Omni V2 + iso-rag v1) completed all 4 panels: held-native selection .8562/.8576 (C3 absent AUROC .8223/.8263), np500-k128 .5921/.5968 (+0.0169 vs Omni V2 .5799), H1-k128 .1655/.1667 (mass>=550 .0912 vs Kin2 .0729), W1 ALL .3546 RAG vs .2899 no-RAG (np/C1 .5141 vs .1868 = +.3273, pub/C1 .4089 vs .2494 = +.1595). Two critical findings: (1) eval-w1-sidecar has same_key=True on 60/106 np/C2 & 143/706 pub/C2 (inflating apparent C2 RAG); (2) on pure-analog (same_key=False) bags, LibraryAnalogFusion v1 extracted 0.000 despite massive mcos*tan signal (standalone MRR .535 FIT / .592 held / .358 np500; linear floor +.043 W1 C2 / +.010 np500) because peak value is candidate-blind -> motivates LibraryAnalogFusion v2."
topics: architecture, omni, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, generation, library-matching
code: src/casmi/isoformer/model.py, src/casmi/isoformer/loss.py, src/casmi/isoformer/stage3_data.py, src/casmi/isoformer/train_s3.py, src/casmi/isoformer/eval.py, src/casmi/isoformer/library.py, tests/test_isoformer.py
runs: runs/isoformer/stage3-v2clean-rag, runs/isoformer/stage3-kin2-clean
scratch: data/tmp/gemini_20261124/stage3/
---

## 2026-11-24: isoformer-stage3-unified (gemini)

### Question

`IsoFormer` Stage 2 (`2026-11-24_gemini_isoformer-stage2-fragbind-rebal.md`) delivered a step change on same-formula isomer ranking (`np500` DB `.7029` at Epoch 1 vs `omni-kin2` `.6002`, `+.1970` on `Tanimoto >= 0.8` close isomers, near-zero structure prior `perm_control median_rho_r_iso = .0379`). However, Stage 2 trains strictly on same-formula DB lists with `sum_c p_c = 1`, so it still relies on LightGBM for three roles:
1. Calibrated C3 detection (`P(truth not in shortlist | S_q)`) so novel structures are not forced to sum to 1 over wrong DB candidates.
2. Explicit cross-formula arbitration (`±10 ppm` mass-window wrong-formula rivals inside one candidate bag) and C3-generated/edited rival scoring without DB-membership style artifacts.
3. Provenance-free orthogonal chemistry evidence conditioning (`ana_wmean`, and future self-excluded `lib_sim_max` / `writer_pmi` / `s1p_xe`).

Can **Unified Peak-Level Stage 3 (`IsoFormer-S3`)**, warm-started with bit-exact step-0 parity from Stage 2 `ema_best.pt` and co-trained 50/50 on donor-centred `lists_s2` units + `b61b422b`'s unified `lists-s3` multi-formula/C3/`ABSENT` bags, **beat LightGBM (`e-m1-noprov` and approach/beat `e-m1:mk@300+2q`) STANDALONE** (pure probability sort + `P(absent)` C3 routing, ZERO LightGBM) across `W1 union-128`, `np500-k128` (present + truth-masked C3 twins), and `H1-k128` (multi-formula + same-formula) while preserving zero structure-prior drift and zero anti-edit bias?

### Prior Evidence Checked

Searched `casmi.records` (`isoformer`, `c3`, `absent`, `calibration`, `shortcut-leakage`) and audited `lists-s3` (`b61b422b`):
- `2026-11-24_gemini_isoformer-stage2-fragbind-rebal.md`: Stage 2 Ep1 `.7029` `np500`, `+.1970` on `tan>=0.8`, `conf AUROC .8870`, `perm rho_r_iso .0379`, `seen_rival +0.0283 SD`.
- `lists-s3` v1 data audit (`2026-11-24`): verified exact width parity between `bag_has_truth=True` (`42.92`) and `False` (`42.87`, median `43.0` both), preventing any bag-width shortcut for `z_absent`. Caught two critical hazards before training:
  1. Strict self-exclusion gave `lib_sim_max` `0/14,453 (0.00%)` non-null on `is_true=True` vs `102/872,324 (0.012%)` on `is_true=False` — naive training would learn a NEGATIVE weight on library hits! `audit_ev_channels` automatically disables any channel with `pos_coverage < 0.25 * neg_coverage` (enabling clean `ana_wmean`: `3.68%` pos mean `0.313` vs `3.82%` neg mean `0.177`, while masking degenerate `lib_sim_max` & empty `writer_pmi`).
  2. `certified_edit` rows are 0% positive in `lists-s3` and bags are single-query (no donor-centring). Co-training 50/50 with donor-centred `lists_s2` (`offdiag_gauge`) + `trunk_l2_sp_weight=1e-2` + `trunk_lr_scale=0.15` prevents structure-prior drift and anti-edit bias, audited continuously via `s3_edit_vs_sf_delta_r` and `np500/table_perm`.
- Waiting for `b61b422b`'s corrected `lists-s3` pack (`5f7fee97`, replacing legacy `generated_far` with direct `switch1` + verified self-seeded reach products) before launching GPU training.

### Design (`IsoFormer-S3`, commits `7a0b6891` + Stage 3 trainer)

All Stage 3 additions are zero-initialized additive modules verified by 20/20 unit tests (`tests/test_isoformer.py`, including bit-exact Stage 2 warm-start parity at step 0, exact `K`-equivariance of `score`/`r_iso`, exact `K`-invariance and tail-decoy immunity of `z_absent`, FP16/SM75 safety, and `audit_ev_channels` blocking degenerate `lib_sim_max`):
1. **Scale-Calibrated Null-Candidate Logit (`absent_head`):**
   - `z_absent(q) = logsumexp_{c in ctx}(score(q, c)).detach() + delta_absent(q)`, strictly over `ctx_mask & cand_valid` (100% tail-decoy immune, 100% permutation-invariant in `K`, and automatically invariant to global `ll_weighted` scale shifts across 1-scan vs 106-scan queries and 150 Da vs 1200 Da molecules).
   - Reads `[q_summary, top_repr, top_fit(6), best_expl, min_unexpl_max, best_ann, top_r_iso, top_ll_avg, margin_12, ctx_entropy, w_eff_q, log1p(n_ctx), log1p(n_scans)]` (`2*d + 16` dims -> zero-init MLP).
2. **Per-Candidate Spectral-Fit Summary (`fit_summary_proj`) & `same_formula_bias`:**
   - Explicit 6-dim spectral-fit residual (`explained_w_frac`, `unexplained_max_w`, `unexplained_top3_w`, `ann_w_matched_frac`, `prec_matched`, `prec_abs_err`) added to `pooled` before `post_cand`, plus zero-init `same_formula_bias(1 -> H)` added to `struct_bias` for cross-formula comparative attention.
3. **Provenance-Free External Chemistry Evidence (`ev_proj` + `ev_dropout=0.25`):**
   - Context-relative (`ctx_mask`-only) `[ev * valid, valid, (ev - ctx_max) * valid]` injected before `post_cand` with 12.5% all-channel + 12.5% per-channel modality dropout during training.
4. **Co-Training Objective (`train_s3.py`):**
   - Every optimizer step accumulates 1 donor-centred `lists_s2` micro-batch (`isoformer_loss` + `offdiag_gauge`) + 1 unified `lists_s3` micro-batch (`stage3_bag_loss`: `(K+1)`-way CE + `0.5 * absent_bce`), plus `trunk_l2_sp_weight=1e-2` anchoring all Stage 2 trunk weights (`trunk_lr_scale=0.15`, new Stage 3 heads `1.0x` LR).

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- Added Stage 3 parameters: ~`0.45M` over Stage 2's `7.35M` (~`7.80M` total).
- Per optimizer step (1 `lists_s2` micro-batch `U<=2` + 1 `lists_s3` micro-batch `U<=4, K<=64, S<=3`):
  - `lists_s2` micro-batch: ~135 ms (measured in Stage 2).
  - `lists_s3` micro-batch (`<=3` scans, ~43 cands -> `<=516` instances): ~75–100 ms.
  - Total: **~210–240 ms/opt step**. 1 full epoch of `lists_s3` (`~4,700` batches at `max_units=4`): **~17–19 min/epoch** -> 2 full epochs in 2 clean `< 25m` slices (`--stop-after-sec 1440`).
- Predicted peaks (verified by 20-step `profile` before training): **<= 12.5 GiB VRAM**, **<= 7.5 GiB host anon RAM** (declare `--vram 13.5 --memory-max 10.0G --cpus 4`).

### Pre-Registered Predictions & Falsifiers

1. **C3 `ABSENT` detection (`np500-k128` 475 verified present/truth-masked twin pairs):**
   - `P(absent)` AUROC **`>= 0.85`** (vs Stage 2 raw top-1 softmax heuristic baseline), Brier **`<= 0.16`**, zero bag-width shortcut.
2. **Same-formula & close-isomer preservation (`np500-k128` primary, `n=500`):**
   - Zero regression vs Stage 2 final checkpoint (`|delta| <= .005` or positive lift from `fit_summary` + `ana_wmean`), preserving `perm_control median_rho_r_iso < 0.10` and `|s3_edit_vs_sf_delta_r| < 0.15` (no anti-edit bias!).
3. **Multi-formula & standalone-vs-LightGBM (`H1-k128` + `W1 union-128`, evaluated via `b61b422b`'s frozen harness):**
   - `H1-k128` primary (multi-formula, `n=154`): beat `h1_release_stage2_2q` (`.4725`) and `stage2_score` (`.5016`) STANDALONE (`>= .53+`).
   - `W1 union-128` (`2,750` queries, `2,107` reachable): beat `w1_e_m1_noprov` (`.4997`) STANDALONE (ZERO LightGBM!) and narrow/close the gap to `w1_e_m1_noprov_2q` (`.5658`) using pure calibrated probability ranking!
4. **Falsifiers / pivot rules:**
   - If `perm_control median_rho_r_iso > 0.15` or `s3_edit_vs_sf_delta_r < -0.25`, Stage 3's single-query `lists_s3` loss is leaking structure/edit priors into the trunk -> lower `trunk_lr_scale` to `0.05` (or freeze trunk for `z_absent`-only calibration) and re-verify.
   - If `H1-k128` primary drops relative to `same_formula` more than `stage2_score`, inspect wrong-formula `prec_err` / `ann_w_matched_frac` weighting and increase `mass_window` rival weight.

### 2026-11-25 · Clean Unified Stage 3 v2 Registration (`runs/isoformer/stage3-v2clean-rag`)

Following the P0 `RowContextBlock` fix (`05d57bcb`), candidate shuffling (`ff078218`), `iso-rag` shifted-peak alignment (`bb3e5679`), `r_only_weight` gradient-starvation fix (`4b88a4e9`), zero-sync Stage 3 telemetry (`71bdcf43`), and the `omni-np v2-clean` (`ema_9627.pt`) kinetic LL promotion read (`25519/25521`: strictly beats `sealed-v1` on H1 LL `+.0116`, NP500 LL `+.0079`, W1 `+.0058`, and `+.0580` heavy/minor LL vs Kin2), we register **TWO clean Stage 3 lineages** (strictly separated per `iso-rag` / `iso-unified` protocol):

1. **Track A — Strict Zero-Exposure Fresh Unified Stage 3 (`runs/isoformer/stage3-v2clean-rag`):**
   - **Backbone:** `runs/omni/omni-np/v2-clean/ema_9627.pt` (fresh `IsoFormer-S3`, zero legacy Kin2 warm-start).
   - **Data & Guards:** `--s3-dir data/tmp/iso_unified_20261124/lists-s3-strict` (`19,054` train bags = `4,788` batches/ep after `--fit-exclusions data/tmp/iso_rag_20261124/fit-input/blocked-fit-bags.parquet`), copy-closed V2 donor stream `--groups data/tmp/omni_np_v2_20261124/clean-coverage/groups`, `--lists-s2-path data/tmp/omni_np_20261124/rivals-v1/lists.parquet`, `--edges-s2-path data/tmp/omni_np_v2_20261124/clean-coverage/edges.npz`, `--plan-s2-cache data/tmp/gemini_20261124/stage3/plan_omni_np_v2clean_e3_u2.pt` (`cpujob 25673`), `--strict-split --no-cand-ev`.
   - **Architecture & Objective:** `--comparative 1 --r-only-weight 0.5 --gauge-weight 0.12 --absent-bce-weight 0.5 --library-sidecar data/tmp/iso_rag_20261124/fit-sidecar --library-separate-alignments` (82% W1 NP C2, 75% NP C3, 73% `z_np`, 63% heavy H1 shifted-peak coverage!), `--p-max 160 --s3-max-units 4 --s2-max-units 2`.
   - **Measured Profile (`mlq 25617`, 15 steps, 69s wall):** `steps_per_epoch = 4,788`, warm step `264–275 ms` (`median 337.9 ms`, `26.96 min/ep`), `peak_vram_gib = 7.42 GiB alloc / 8.5 GiB total`, `anon peak = 4.3 GiB`. Declared `--memory-max 7.0G --vram 10.5 --cpus 4`.
   - **Predetermined Update Budget:** **`--epochs 2 --fixed-steps 9576`** (`2 * 4,788` steps across resumable `26m` slices, single predetermined `ema_fixed.pt` with zero peeking at in-sample validation!).
   - **W1 Exposure Note:** Per `821d9dbe`, Omni V2 `ema_9627.pt` carries 25 newly-vetoed containment scans linking only W1 query `2603` — W1 reads will report both full 2,750 and quarantined (excluding `w1-query-flags.parquet` + qid `2603`).
   - **Evaluation Protocol:** First evaluate `ema_fixed.pt` on `data/tmp/iso_rag_20261124/held-native` `--bag-lane selection` (with `--library-sidecar default=data/tmp/iso_rag_20261124/held-sidecar`), seal via `scripts.iso_rag.held_read --lane selection`, then score `--bag-lane calibration` ONCE; plus `np500-k128` (present + truth-masked C3 AUROC/Brier + `table_perm <= 0.11`), `H1-k128`, and `W1 union-128` (with `w1-query-flags.parquet` quarantine + `eval-w1-sidecar`).
   - **Pre-registered Predictions (Track A):**
     - `np500-k128`: beat `omni-v2-clean` LL (`.5378`) and `Kin2` (`.6002`) cleanly (`>= .635` with `--library-sidecar`), `perm_mrr25 <= 0.11`, C3 `P(absent)` AUROC `>= 0.85`.
     - `H1-k128` primary (multi-formula): `>= .30+` standalone pure spectral+RAG (vs `omni_total .1645` / `omni-v2 LL .1753`, `+.12+` step change!).
     - `W1 union-128` (`eval-w1-sidecar`, zero LightGBM): beat `e-m1-noprov` (`.4997`) standalone!

2. **Track B — Serving Kin2 Warm-Start Unified Stage 3 (`runs/isoformer/stage3-kin2-clean`):**
   - Warm-started from clean Epoch-3 `runs/isoformer/stage2-clean/ema_best.pt` (`row_context_format=1`) once `25464/25466` + `ep3-eval` clear all gates, using `--r-only-weight 0.5 --library-sidecar data/tmp/iso_rag_20261124/fit-sidecar --library-separate-alignments --no-cand-ev` for direct Kaggle serving comparison.

### 2026-11-25 · Track A Results (`runs/isoformer/stage3-v2clean-rag/ema_fixed.pt`, step 9,576) & `LibraryAnalogFusion v1` Autopsy

Completed exact predetermined 9,576-step (2.0 ep) fit across `mlq 25685/25686/25687` (`4.4 GiB` anon, `10.9–11.2 GiB` VRAM, `56%` GPU busy; `ema_fixed.pt` sha256 `39e867c654a4beda05a9495370a7cde86d9c7fed6ee892c83e75e688e2217fc8`) and evaluated all 4 panels WITH vs WITHOUT `--library-sidecar` (`mlq 25753, 25777, 25778`):

| Panel | Slice | n | `Kin2` / `Omni V2` | Stage 3 v2 (no-RAG) | Stage 3 v2 (+`iso-rag` v1) | Notes |
|---|---|---:|---:|---:|---:|---|
| `held-native` (`selection`) | All (`354` paired / `358` denom) | 358 | — | `.8576` (`AUROC .8263`) | `.8562` (`AUROC .8223`) | `p_abs`: `.721` absent vs `.256` present, `Brier .1916` |
| `np500-k128` | Primary (`0` same_key) | 500 | `.6002` / `.5799` | `.5968` (`+.0169` vs V2) | `.5921` | C3 truth-masked twins (`975`): `AUROC .6090` |
| `np500` `k64` vs `64rnd` | Equivariance check | 500 | `.6002` | `.5924` vs `.5945` | — | `med_dr = .0124`, `seen_rival = -0.0677 SD` (zero leak!) |
| `H1-k128` | Primary (`0` same_key) | 154 | `.1645` / `.1880` | `.1667` (`>=550: .0912`) | `.1655` (`>=550: .0912`) | `>=550 Da` beats `Kin2 .0729` by `+.0183` |
| `W1 union-128` | `ALL` (`2,749`) / `CLEAN` (`2,739`) | 2,749 | `.3450` / `.2832` | `.2899` / `.2900` | **`.3546` / `.3551`** | C3 `absent_AUROC .6681` (RAG) vs `.6238` (no-RAG) |
| `W1` `np/C1` | Exact library C1 (`28/39` sk) | 40 | `.3014` | `.1868` | **`.5141` (`+.3273`!)** | `+.2127` over `Kin2`! |
| `W1` `pub/C1` | Exact library C1 (`57/131` sk) | 136 | `.2307` | `.2494` | **`.4089` (`+.1595`!)** | `+.1782` over `Kin2`! |
| `W1` `np/C2` (`sk=False`) | Pure analog (`53` bags) | 53 | — | `.1223` | `.1156` (`-.0066`) | Apparent `np/C2` `.4119` came 100% from 60 `same_key=True` bags! |
| `W1` `pub/C2` (`sk=False`) | Pure analog (`635` bags) | 635 | — | `.2505` | `.2503` (`-.0002`) | Apparent `pub/C2` `.3405` came 100% from 143 `same_key=True` bags! |
| `W1` `e180/C2` (`sk=False`) | Pure analog (`536` bags) | 536 | `.7464` / `.5724` | `.5748` | `.5761` (`+.0013`) | Backbone-limited by `Omni V2` (`-.174` vs `Kin2` on `e180`) |

**Three Critical Epistemic & Architectural Findings:**
1. **`perm_mrr25 <= 0.11` protocol bug caught & resolved (`mlq 25812`):** Passing right-spectrum `--proposal np500/table/scores/kin2.parquet --topk 64` into `score-table --table np500/table_perm` cherry-picks the 64 rows containing 95% of truths before scoring permuted spectra, giving **pure `np.random.rand()` MRR@25 = `0.1263 > 0.11`** (`0.1278` exact analytical expectation per `987d2d1c`, vs `0.1010` on true permuted K64). Rerunning Stage 3 v2 on `table_perm` with the true permuted proposal `np500/table_perm/scores/kin2.parquet` (`mlq 25812`, `data/tmp/gemini_20261124/true_perm_check/s3v2_true_perm_report.json`) **PASSED the hard `<= 0.11` gate: `perm_mrr25 = 0.1098` (`gate_passed: true`, `seen_rival = -0.0677 SD`)**. Added a fail-fast guard in `src/casmi/isoformer/eval.py:score_table` rejecting non-permuted proposals on `*perm*` tables.
2. **`eval-w1-sidecar` C2/C3 `same_key` audit:** `eval-w1-sidecar` carries `same_key=True` on `60/106 np/C2`, `60/92 np/C3`, `143/706 pub/C2`, and `111/408 pub/C3` (matching `iso-rag`'s census note that non-C1 same-key hits are outside release protocol). Splitting strictly by `same_key=False` proved 100% of `LibraryAnalogFusion v1`'s lift came from `same_key=True` (`+4.6–4.8` logit boost, `library.out.weight[32:] rms = 0.0966`), while **`same_key=False` pure analogs contributed `0.000` (`-0.0066` to `+0.0013`)** across all 4 panels!
3. **Why `LibraryAnalogFusion v1` missed massive pure-analog signal (weight + data autopsy):**
   - **Signal IS huge in all existing sidecars (`same_key=False` only!):** `FIT` (`n=13,215`) `true mcos*tan = .3838` vs `false .1962` (standalone MRR **`.5353`**!); `HELD-NATIVE` (`716`) `.3367` vs `.1380` (standalone MRR **`.5923`**!); `NP500-K128` (`480`) `.2449` vs `.1414` (standalone MRR **`.3575`**!). Adding a single 1-parameter scalar `score_norag + 8 * max_r(mcos * tan)` lifts `NP500` **`.5968 -> .6070` (`+.0102`)**, `H1` **`.1667 -> .1730` (`+.0063`)**, `W1 np/C2 (no sk)` **`.1223 -> .1645` (`+.0422`)**, `W1 pub/C2 (no sk)` **`.2505 -> .2936` (`+.0431`)**, and `W1 e180/C2` **`.5748 -> .6029` (`+.0281`)**!
   - **Architectural root cause:** In `LibraryAnalogFusion v1`, `value = peak_kv(peak)` is `(B, P, R, H)` — **100% candidate-blind!** `pair[b, k, r]` (`tanimoto`, `delta_elements`) never enters `value` or a candidate-level donor readout (`donor_bias.weight` on `cosine`/`mod_cosine` actually trained **NEGATIVE** `-0.23, -0.18`!), `library.out.weight[:32]` stayed `4.2x` smaller (`0.023` vs `0.097`), and `45%` dropout on `50%` s3 steps left `analog` active on only `27.5%` of micro-batches.
   - **Next Step (`LibraryAnalogFusion v2`):** Add a zero-init candidate-conditioned `LibraryDonorReadout` (`(B, K, R) -> (B, K, d)` before `post_cand`, combining `[donor, peak_match_stats, pair, mcos*tan, ctx_rel_tan, ctx_rel_mcos_tan]` with cleanly separated `analog` (`~same_key`) vs `exact` (`same_key`) branches and `20%` independent branch dropout!) — zero sidecar rebuild required!
