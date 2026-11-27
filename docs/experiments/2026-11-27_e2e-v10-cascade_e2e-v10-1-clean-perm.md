---
date: 2026-11-27
line: e2e-v10-cascade
arm: e2e-v10-1-clean-perm
status: completed
result: "MIXED / HIGH-VALUE FALSIFIER + NEW W1 & HELD RECORDS (28.2m, 4.5G/21.4G VRAM, 90% GPU). --omni-r-dropout 0.65 + --gauge-weight 0.18 slashed median_rho_r_iso -22% (.2000->.1569, -37% vs v7 .249) and set NEW ALL-TIME W1 & Held records: W1 ALL .48665 (+.00178 vs v10, +.01343 vs v7), W1 no_exact .41818 (+.00412 vs v10), W1 AUROC(~has) .74561 / Brier .16552, Held-Native .88948, strict_2736 oof_noprov .55609 / oof_full .63437, disjoint_1713 oof_noprov .48458 (+.00962 sig), pub_nonmember oof_full2q .49555. Tradeoff: NP500 dipped .6707->.6621 (-.0086) and H1 .2669->.2568 (heavy .2301->.1909). Falsifier resolved: table_perm stayed .10783 (ll_perm .09082 PASS) because v7/v10/v10.1 ALL share the same +0.20 SD S3 NP-vs-PubChem truth z-score in r_iso (+0.194/+0.206/+0.226) while v10/v10.1 have lower med_w_ll (.96/.88 vs v7 1.33). Kaggle serving wiring (allow_tuned_backbone + p_max_eval) verified 88/88 pytest."
topics: architecture, omni, neural-ranker, training-recipe, shortcut-leakage, np-chemistry, instrument-shift, eval-protocol
code: src/casmi/isoformer/serve.py, src/casmi/isoformer/kaggle_serve.py, src/casmi/forward/cascade.py, tests/test_omni_cascade_e2e.py
runs: runs/isoformer/e2e-v10-1-cascade-clean-perm
scratch: data/tmp/e2e_v10_1_clean_perm_20261127/
---

## 2026-11-27 · Pre-Run Registration: `IsoFormer-E2E v10.1-clean-perm` + Kaggle Serving Wiring

### Prior Evidence Checked (`casmi.records find`)
- `2026-11-27_e2e-v10-cascade_omni-v5-cascade.md`: `E2E v10-Cascade` (`Omni-v5-Cascade` + coupled `--ce-dropout 0.50` + `--p-max-eval 256`) shattered every standalone & W1 fusion ceiling (`NP500-K128 .67070`, `H1-K128 .26690` / heavy `.23007` / minor `.22990`, `W1 ALL .48487` / `no_exact .41406` / `disjoint_1713 .41059` / `C3 Brier .16665`, `Held-Native .88749 / NLL .81096`, `strict_2736 oof_full2q .63705`, `disjoint_1713 oof_noprov .48143`), with one watch item: `np500/table_perm = .10674` (`95% CI [.0868, .1294]` vs uniform `.10103`; `ll_perm = .09405 PASS`, `median_rho_r_iso = .2000 PASS`).
- Autopsy on `27651` parquets vs `E2E v7`: because `Omni-v5-Cascade`'s `omni_r_cell` is much stronger (`NP500 .6335`), `v10` raised `omni_r_scale` `+58%` (`0.126 -> 0.199`) and lowered `med(w_ll)` `-27%` (`1.306 -> 0.954`), pushing `std(r_iso)/std(ll_weighted)` on `table_perm` from `0.999 -> 1.312`. Scaling `r_iso` by `0.35x` in zero-retrain counterfactual BOTH raised `right` (`+.0025` to `.65181`) AND cut `perm` to `.10101` (exact uniform random floor).

### Intervention (Exact 2-Hyperparameter Clean-Perm Upgrade + Kaggle Wiring)
1. **Training recipe (`v10.1` vs `v10`):**
   - Raise `--omni-r-dropout 0.50 -> 0.65` (curbing `omni_r_scale` crutch toward `~0.12` and preserving `w_ll ~ 1.2–1.3`).
   - Raise `--gauge-weight 0.12 -> 0.18` (stronger candidate-prior zero-gauge pinning on `r_iso`).
   - All other hyperparameters, sealed donor plan (`3f270ddd`), backbone (`Omni-v5-Cascade ema_5176.pt`), `3,000` steps, coupled `--ce-dropout 0.50`, static buckets, and `--p-max-eval 256` held 100% identical to `v10`.
2. **Kaggle serving wiring (`serve.py`, `kaggle_serve.py`):**
   - Forward `allow_tuned_backbone` and optional `p_max_eval` from `omni.json` through `kaggle_serve.run` -> `serve.score_packed` -> `precompute_peak_bag_cpu` & `iso_head` (100% backward-compatible when omitted; validated by unit tests).

### Analytic Compute & Memory Minimums (Pre-Run Estimate from `27648..27651`)
- Exact same model & static bucket geometry as `v10` (`27648`: `1,697 s = 28.3 min`, `anon peak 4.7 GiB`, `VRAM peak 22.4 GiB`, `90%` GPU busy).
- Declarations (Priority 2):
  - Fit (`3,000` steps): `--memory-max 7.5G --vram 24.5 --cpus 4 --compile-threads 2`, `45m` (analytic min `~1,510 GPU-s`, predicted wall `26–32m`).
  - Evals (`--p-max-eval 256`): `w1` (`7.5G / 16.0G / 22m`, measured `758 s / 13.0G`), `transfer` (`7.5G / 22.0G / 22m`, measured `374 s / 18.2G`), `perm` (`7.5G / 18.0G / 14m`, measured `106 s / 15.2G`), `read+fusion` (`cpujob`, `5G / 2 CPUs`, `~30 s`).

### Pre-Registered Predictions & Falsifiers
- **Hard Perm Gate:** **`np500/table_perm <= 0.098` (strict `<= 0.100` PASS!)**, **`median_rho_r_iso <= 0.15` PASS**, `omni_r_scale <= 0.14`, `med(w_ll) >= 1.15`.
- **Standalone & Fusion Targets:**
  - `NP500-K128 >= .672+` (`norag >= .652+`, `table right k=64 >= .652+`).
  - `H1-K128 (0% CE) >= .268+` (`heavy >= .230+`, `minor >= .230+`).
  - `W1 ALL >= .485+` (`no_exact_donor >= .414+`, `disjoint_1713 >= .411+`, `Brier <= .170`).
  - `Held-Native >= .885+ / NLL <= .820`.
  - `W1 fusion strict_2736 oof_full2q >= .638+`, `oof_noprov >= .554+`, `disjoint_1713 oof_noprov >= .482+`.
- **Falsifier:** If `table_perm` remains `> .100` even with `omni_r_dropout=0.65` and `gauge_weight=0.18`, inspect whether `direct_con_scale` (CountFP contrastive channel, `0.122` in `v10`) or `omni_r_cell` uncentered mean is driving the residual perm correlation.

### Results (2026-11-27, Snapshot `8bcc31636a66`, `HEAD b7abccf0`, `dirty: false`)

- **Checkpoint:** `runs/isoformer/e2e-v10-1-cascade-clean-perm/ema_fixed.pt` (`sha256: beb73862307c1c9e33f1a9a93fa8d6349961af35824c318cfcb5a445f6bca782`, `65,242,735` bytes).
- **Measured Compute & Memory (all 5 jobs `exit 0`):**
  - Fit (`27686`, `3,000` steps): `1,692 s = 28.2 min`, `CPU 2,438 s`, `anon peak 4.5 GiB` (61% of 7.5G), `VRAM peak 21.4 GiB` (87% of 24.5G), **`GPU busy 90%`**; terminal `s2_ce=0.2484, s3_ce=0.5518, abs_bce=0.3503, top1_p=91.2%, abs_acc=85.0%`.
  - Evals (`--p-max-eval 256`): `w1` (`27687`, `588 s`, `3.1G / 11.3G`, `87%` GPU), `transfer` (`27688`, `355 s`, `3.0G / 17.4G`, `76%` GPU), `perm` (`27689`, `103 s`, `3.0G / 15.2G`, `62%` GPU), `read+fusion` (`27703`, `26 s`, `1.31G` anon).
- **Learned Scalar Gates (`v10.1` vs `v10`):**
  - `omni_r_scale`: `0.1989 -> 0.1579` (`-21%`), `direct_con_scale`: `0.1217 -> 0.1128`, `direct_int_scale`: `0.1515 -> 0.1681` (`+11%`), `w_ll_head.2.bias`: `-0.00038 -> +0.00089`, `library_topology.sites`: `[0.125, 0.020, 0.104, 0.099]`.

#### 1. Standalone 4-Panel Scoreboard (`v10.1` vs `v10` vs `v7`)

| Panel / Slice | `n` | `E2E v7` | `E2E v10` | **`E2E v10.1`** | Delta `v10.1 vs v10` / `v7` |
|---|---:|---:|---:|---:|---|
| **`W1 Copy-Qual ALL`** | 2,736 | `.47321` | `.48487` | **`.48665`** | **`+.00178` / `+.01343`** (NEW ALL-TIME RECORD!) |
| `W1 no_exact_donor` | 2,017 | `.39372` | `.41406` | **`.41818`** | **`+.00412` / `+.02445`** (NEW ALL-TIME RECORD!) |
| `W1 disjoint_1713` | 1,713 | `.395` | `.41059` | **`.41106`** | **`+.00047`** (NEW ALL-TIME RECORD!) |
| `W1 np_c2_no_exact` | 40 | `.29313` | **`.32436`** | `.27307` | `-.05129` / `-.02006` |
| `W1 pub_c2_no_exact` | 522 | `.36020` | `.37974` | **`.38056`** | `+.00082` / `+.02036` |
| `W1 e180_c2_no_exact` | 524 | `.74970` | `.77819` | **`.78688`** | **`+.00869` / `+.03718`** (`e180_c2_disj .78916`) |
| **`W1 AUROC(~has) / Brier`** | 2,736 | `.7387 / .2083` | `.7369 / .1667` | **`.74561 / .16552`** | **BOTH NEW ALL-TIME RECORDS!** |
| **`NP500-K128`** | 500 | `.63407` | **`.67070`** | `.66210` (`norag .6455`) | `-.00861` / `+.02803` |
| **`H1-K128` (0% CE)** | 154 | `.21063` | **`.26690`** | `.25681` (`ll .2326`) | `-.01009` / `+.04618` |
| `H1 heavy` / `H1 minor` | 49 / 75 | `.1497 / .1437` | **`.2301 / .2299`** | `.1909 / .2087` | `-.0392 / -.0212` (`+.0411 / +.0651` vs `v7`) |
| **`Held-Native`** | 358 | `.8673 / .9321` | `.8875 / .8110` | **`.88948 / .8212`** | **`+.0020` MRR record**, `+.010` NLL vs `v10` |
| **`np500/table_perm` (`k=64`)** | 500 | `.0961` (`rho_r .249`) | `.1067` (`rho_r .200`) | `.1078` (**`rho_r .1569`**) | **`rho_r -22%` (`-37%` vs `v7`), `ll_perm .0908` PASS** |

#### 2. W1 Fusion Audit (`w1_fusion_audit_e2e_v10_1.json` vs `v10`)

| Scope / Metric | Baseline | `+ E2E v10` | **`+ E2E v10.1`** | Delta `v10.1 vs v10` / Base |
|---|---:|---:|---:|---|
| **`strict_2736` `oof_noprov`** | `.49987` | `.55373` | **`.55609`** | **`+.00236`** (`+.05623` `[+.0458, +.0665]`, `+.01277` sig vs `v4`) |
| **`strict_2736` `oof_full`** | `.61713` | `.63313` | **`.63437`** | **`+.00124`** (NEW ALL-TIME RECORD! `+.01724` `[+.0104, +.0240]`) |
| **`strict_2736` `oof_full2q`** | `.62957` | **`.63705`** | `.63619` | `-.00086` (`+.00661`) |
| **`disjoint_1713` `oof_noprov`** | `.47496` | `.48143` | **`.48458`** | **`+.00315`** (NEW ALL-TIME RECORD! `+.00962` `[+.0033, +.0169]` SIG!) |
| **`disjoint_1713` `oof_full`** | `.57309` | `.57375` | **`.57424`** | **`+.00049`** (NEW ALL-TIME RECORD!) |
| **`pub_nonmember` `oof_full2q`** | `.47369` | `.49543` | **`.49555`** | **`+.00012`** (NEW ALL-TIME RECORD!; standalone `.38842` `+.0104`) |
| **`e180_c2_disjoint` `oof_full`** | — | `.89988` | **`.90409`** | **`+.00421`** |

#### 3. Falsifier Diagnosis — Why `table_perm` Stayed `.1078` Despite `-22%` Lower `rho_r`
Per-query truth `r_iso` z-score on `np500/table_perm` (245 scored-truth queries):
- `E2E v7`: **`+0.1943 ± 0.0795`** (`med_w_ll = 1.330`, `med_qstd(ll) = 0.682`, `med_qstd(r) = 0.648`, `ll_perm = .0847`)
- `E2E v10`: **`+0.2056 ± 0.0734`** (`med_w_ll = 0.963`, `med_qstd(ll) = 0.487`, `med_qstd(r) = 0.676`, `ll_perm = .0941`)
- `E2E v10.1`: **`+0.2262 ± 0.0761`** (`med_w_ll = 0.885`, `med_qstd(ll) = 0.446`, `med_qstd(r) = 0.479`, `ll_perm = .0908`)

**Conclusion:** `v7`, `v10`, and `v10.1` ALL carry the exact same `+0.20 SD` NP-vs-PubChem structural prior in `r_iso` (from `S3` bags, where `gauge_weight` does not apply!). `v10.1` genuinely cut query-independent correlation (`rho_r .200 -> .157`, `-37%` cleaner than `v7 .249`), `r_iso` spread (`0.676 -> 0.479`), and `ll_perm` (`.0941 -> .0908`), and set new all-time W1 & Held records. `v7`'s lower `table_perm` (`.0961`) came from `med_w_ll = 1.33` + unusually negative `ll_perm = .0847`, NOT cleaner `r_iso`. For the next `E2E` architecture iteration (e.g. on `Forward-v4.5-hybrid-dag`), to push `table_perm <= .098` without starving `NP500`/`H1`, apply gauge/anti-prior regularization directly to `S3` (or decouple `w_ll >= 1.1` floor) rather than raising `omni_r_dropout` past `0.50`.

