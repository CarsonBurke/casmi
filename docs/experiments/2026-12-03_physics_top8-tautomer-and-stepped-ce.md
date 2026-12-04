---
date: 2026-12-03
line: physics
arm: top8-tautomer-and-stepped-ce
status: completed
result: "PART 1 NO-GO (Top-8 tautomer marginalization on frozen Forward-v5 & SpecUni v29); PART 2 GO FOR E2E-v2 ONLY (opt-in fast_v2_step_e3_nan / fast_v2_step_e3 in casmi.isoformer.tta, 5/5 pytest PASS, 0.0 ULP default parity): (1) Top-8 finalists are 74.9-78.8% multistate (90.0-90.9% of queries, mean 2.78-2.91 exact-mkey tautomers) with large score spreads (Fwd-v5 med 0.39-1.99 nats, v29 med 0.85-1.52), yet fixed marginalization hurts both standalone Forward-v5 (EnvNP -0.004..-0.022, H1 -0.006..-0.025* SIG, NP500 -0.005..+0.002) and SpecUni v29 (EnvNP -0.008..-0.019, H1 -0.006..-0.018, NP500 -0.001..+0.006 NS; Head-3 PeakDuel loses all 3 panels) because frozen canonical-trained models give rivals higher alt>orig rates than truths (v29 EnvNP 66.8% vs 41.0%; Fwd-v5 H1 53.4% vs 43.8%); v11-Unify Top-8 delta injection is noise/negative. (2) Stepped-CE [20,40,60] eV readout: SpecUni v29 already captures stepped-CE via Head-1 peak-level superposition (scalar_40 crashes -0.0319 K128 / -0.0417* Top-8; Head-2-only {20,40,60} avg moves Top-8 by 0.00000; full-model {20,40,60} avg loses -0.0162 Top-8 -> NO-GO). Conversely, E2E-v2-10xData-ZeroCE collapses stepped scans inside IsoFormer (scalar_40 == stock 0.36958 vs 0.36926), so shared-structure uniform multi-energy readout wins across BOTH EnvNP stepped (158q: e012_nan25 K128 0.38331 +0.01405 vs stock / +0.01591 vs fast_v1, Top-8 0.54418 +0.01979* SIG / +0.01546* SIG; mean_e012 Top-8 0.54809 +0.02369* SIG / +0.01936* SIG) AND W1 pub stepped (191q: e012_nan25 +0.00997 vs stock / +0.00666 vs fast_v1; pooled 349q stepped NP +0.01182 vs stock / +0.01085* SIG [+0.00038,+0.02167] vs fast_v1), strictly PASSES 500q SwapGuard (right 0.64578, perm 0.09941<=0.100, rho 0.13257<=0.250), and adds ~0.15-0.6m / 400q on 2xT4."
code: src/casmi/isoformer/tta.py, src/casmi/isoformer/serve.py, tests/test_e2e_stepped_ce_readout.py, scripts/physics/prep_top8_tautomers.py, scripts/physics/eval_top8_tautomers.py, scripts/physics/eval_stepped_ce_neural.py, scripts/physics/eval_e2ev2_stepped_gate.py
scratch: data/tmp/top8_tautomer_stepped_ce_20261203
topics: forward-model, metric-key, instrument-shift, shortcut-leakage, kaggle-serving
---

## 2026-12-03: top8-tautomer-and-stepped-ce (physics)

### Prior Work Cited (`casmi.records find`)

1. **`docs/ideas/forward-tautomer-marginalization.md` & `docs/experiments/2026-11-28_ideate-chem_forward-tautomer-aggregation.md`:**
   Frozen `Forward-v4.0` scored up to 8 exact-key tautomers across all 132,312 W1 candidates (`106,586` multistate across `1,166 / 1,181` bags). Family-held selection chose `max` in 5/5 folds and moved locked W1 MRR@25 `.45740 -> .45510` (`-0.00229 [-0.00994, +0.00547]`); `log-mean-exp` lost `-0.02794`, arithmetic `mean` lost `-0.03951`, and raw `logsumexp` lost `-0.13573`, while NP500 K64 SwapGuard passed (`perm .09190`, `rho .20000`). Failure locus: fixed aggregation over up to 8 neutral tautomers (including high-energy RDKit forms) without a physical state prior.
2. **`docs/ideas/physical-form-ensemble.md` & `docs/experiments/2026-11-28_ideate-order_metric-key-order-statistic.md`:**
   Pooling archived W1 duplicate drawings by log-mean-exp lost `-0.00658 [-0.00912, -0.00232]` vs issuer max.
3. **`docs/experiments/2026-12-03_forward_latent-ce-zeroce.md`:**
   On `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`), native peak-level stepped-CE superposition beat scalar `40 eV` collapse by `+0.00871` on `EnvNP stepped (158q)` and `+0.01316` on `W1 timsTOF stepped (362q)`, and anchored query-shared latent-CE (`anch_50_20_b8`) lifted `EnvNP` all-250 by `+0.01469*` (`0.20302 -> 0.21771`).
4. **`docs/experiments/2026-11-29_e2e-tta_v1.md`:**
   `E2E-TTA` (`src/casmi/isoformer/tta.py`) on `E2E v10.2` tested stepped-CE views (`step_low_pi`, `step_nan`, `step_e0/e1/e2`) and achieved `+0.00420*` on `EnvNP stepped` as part of `prod_v1`.
5. **Code audit of `SpecUni v29` & `E2E-v2` CE paths before running:**
   - `SpecUni v29` (`runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt`): Head 1 (`forward_v5`) preserves the full stepped energy vector `[20, 40, 60]` with `learned_stepped_weights=True`, whereas Head 2 (`MultiScanBagEncoder` in `src/casmi/treecross/model.py:532-549`) collapses `[20, 40, 60]` to `(ce_mean=40, ce_span=40, is_stepped=1)` in `scan_cond`.
   - `E2E-v2` (`runs/isoformer/e2e_v2_10x_zeroce/best.pt`): Its Omni `v5-cascade` emission preserves stepped `[20, 40, 60]`, whereas `IsoFormer` (`_ce_features` in `src/casmi/isoformer/model.py:306-331`) feeds `(has, mean=40, lo=20, hi=60, n=3, stepped=1)` with Fourier features evaluated only at `mean=40`.

### Questions, Treatments & Pre-Run Falsifiable Predictions

#### Part 1 — Top-8 Protomer / Tautomer Physical-Form Marginalization (`Forward-v5` & `SpecUni v29`)
- **Finalist slate:** Exact Top-8 distinct-`ik14` finalists from `v11-Unify` (`bundle_cf_e2ev2_v28_hyb_d90.json`) on `W1 EnvNP_250` (`pool == 'np'`, `250q`), `H1` (`154q`), `NP500` (`500q`), and `SwapGuard` (`NP500-K64` right + perm `500q`, scored via `v11-Unify` `pure_physics` plus Top-8 union for exact perturbed-row Spearman `rho`).
- **Tautomer enumeration:** Deterministic RDKit `tautomer_enumerator(16)` sorted by `(-ScoreTautomer, can_smiles)`, keeping original drawing + up to 3 top-scoring alternates (`max_tautomers=4`), strictly filtering by exact `casmi.chem.metric_keys` equality, exact molecular formula, and exact formal charge.
- **Scoring:** Frozen `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`, `bilateral_ll`) and frozen `SpecUni v29` (`runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt`, lane-isolated `K=8` bags for `t in {0,1,2,3}` so candidate-bag multiplicity cannot leak into comparative normalization!).
- **Aggregators:** `canonical_only` (control, `t=0`), `mean_tautomer`, `lse_norm(tau)` = `tau * (logsumexp(s_t / tau) - log(N_t))` for `tau in {0.5, 1.0, 2.0}` (count-normalized generalized mean, zero multiplicity bonus), `rdkit_prior_lse` (softmax over RDKit `ScoreTautomer`), and `max_t` (diagnostic only, checked for SwapGuard leakage).
- **Predictions:**
  - **P1.1 (Prevalence):** `>= 50%` of Top-8 finalists and `>= 90%` of queries across `EnvNP_250`, `H1`, `NP500` have `>= 2` distinct exact-`metric_key` tautomers (consistent with the 2026-11-28 W1 rate `106,586 / 132,312` = 80.6%).
  - **P1.2 (Spread & Mechanism):** Equivalent tautomers show nontrivial score spread (`median(max_t - min_t) >= 0.3` nats on `Forward-v5`, `>= 0.15` on `SpecUni v29`). However, given the 2026-11-28 `Forward-v4` negative result (`mean -0.0395`, `lse_norm -0.0279`, `max -0.0023`), uniform averaging over top-4 RDKit tautomers may still penalize strong canonical drawings (`P = 0.25` for `>= +0.004` MRR lift on `Forward-v5`; `P = 0.30` for `SpecUni v29`, where `max_tautomer=4` sorted by `ScoreTautomer` + `lse_norm(tau=0.5)` has the highest chance of avoiding high-energy tautomer drag while preserving SwapGuard cleanliness).

#### Part 2 — Stepped-CE Multi-Energy Readout (`SpecUni v29` & `E2E-v2` on `W1 EnvNP_250`)
- **Treatment:** On `W1 EnvNP_250` stepped scans ONLY (`158q` with `>= 2` CE slots; single-CE scans untouched!), evaluate both `SpecUni v29` (`K=96` and Top-8) and `E2E-v2` (`runs/isoformer/e2e_v2_10x_zeroce/best.pt`, `K=96` and Top-8, shared structure cache!) across:
  - `native` (control: full `[20, 40, 60]` metadata),
  - `scalar_40` (stepped CE collapsed to scalar `[40.0, NaN, NaN]`, diagnostic),
  - `step_e0 / step_e1 / step_e2` (each scan's individual stepped energies `{20, 40, 60}` eV),
  - `step_nan` (stepped CE masked to `NaN`),
  - Aggregates: `mean({20,40,60})`, `mean({native,20,40,60})`, `lse_norm(tau)` over `{20,40,60}` and `{native,20,40,60}`, and candidate-permutation-invariant query-shared energy posterior `q_s(e)` (`beta=8`) over `{native, 20, 40, 60}`.
  - For `SpecUni v29`, also test **Head-2-only** stepped-energy averaging (keeping Head 1 on native peak-level `[20, 40, 60]` superposition while averaging Head 2/3 across `{20, 40, 60}` — avoiding degrading Head 1's already-proved peak-level stepped superposition!).
- **Predictions:**
  - **P2.1:** Collapsing stepped `[20, 40, 60]` to `scalar_40` hurts `SpecUni v29` Head 1 and `E2E-v2` Omni LL, matching `2026-12-03_forward_latent-ce-zeroce.md`.
  - **P2.2:** Simple `{20, 40, 60}` averaging of the full model has `P = 0.35` of beating `native` by `>= +0.004` on `EnvNP stepped (158q)` because replacing peak-level stepped superposition with single-CE passes may trade off Head 1 accuracy; `{native, 20, 40, 60}` (or Head-2-only `{20, 40, 60}` + native Head 1, or query-shared posterior) has higher upside (`P = 0.45` for `>= +0.004` on `EnvNP stepped` with `SwapGuard` PASS).

### Kill Gates & Compliance

- **GO gate:** Either Part 1 or Part 2 delivers **`>= +0.004` paired MRR** on `W1 EnvNP` / `H1` / `NP500` (standalone engine AND/OR `v11-Unify` Top-8 rerank) with **SwapGuard STRICT PASS** (`perm <= 0.100`, `med_rho <= 0.250`) and **`<= 1.5 min / 400q` on `2xT4`** -> wire cleanly as an opt-in Top-8 serving module with unit tests (`pytest`).
- **NO-GO gate:** `< +0.003` paired MRR or SwapGuard FAIL -> stop cleanly, record full diagnostics, append attempt to `docs/ideas/forward-tautomer-marginalization.md`, run `casmi.records index && check`, and commit.
- **Compliance:** Strictly ZERO sealed H2 access (`data/splits/h2_frozen_20261127/` untouched), ZERO NIST, ZERO `pc_sids`, strict V4 zero-exposure.

### Analytic Compute & Memory Budget

1. **Part 1 Step 1 (CPU `cpujob`, `--mem 6G --threads 4`):**
   - Extract Top-8 `v11-Unify` finalists (~`15k` rows across 4 panels, ~`8k–10k` unique SMILES), enumerate `<= 4` tautomers (~`20k–35k` candidate SMILES), verify exact `metric_key` via `casmi.chem.metric_keys` (4 workers, ~`400 keys/s` -> `~50–90 s`, `< 0.15 CPU-h`), pack Top-8 graphs (`pack_v10_native_candidates`, `~20 s`). Predicted peak anon RSS `<= 2.5 GiB`.
2. **Part 1 Step 2 (GPU `mlq --priority 2` + `gpuscope --mem 8G --vram 10`, `--time-limit 15m`):**
   - `Forward-v5` on `~30k–50k` Top-8 tautomer candidate-query rows (`~150k` scan-cand pairs) -> analytic minimum `~30–60 s` on RTX 5090, peak VRAM `<= 4 GiB`.
   - `SpecUni v29` on `4` lanes × `1,904` queries × `K=8` (`~61k` rows) -> analytic minimum `~45–90 s` on RTX 5090, peak VRAM `<= 4 GiB`.
3. **Part 2 (GPU `mlq --priority 2` + `gpuscope --mem 10G --vram 12`, `--time-limit 15m`):**
   - `SpecUni v29` on `W1 EnvNP_250` (`158` stepped queries × `K=96`, 6 CE views = `90k` rows) -> `~60–90 s` on RTX 5090, peak VRAM `<= 4 GiB`.
   - `E2E-v2` on `W1 EnvNP_250` (`158` stepped queries × `K=96`, shared `E2EStructureCache` × 6 CE views) -> `~60–120 s` on RTX 5090, peak VRAM `<= 6 GiB`.
   - Total GPU budget: `~0.10–0.15 GPU-h` (well inside the `<= 0.5 GPU-h` cap).

---

### Results (2026-12-03)

**Verdict:**
- **Part 1 (Top-8 Protomer / Tautomer Marginalization on `Forward-v5` & `SpecUni v29`): NO-GO.**
- **Part 2 (`SpecUni v29` Stepped-CE Multi-Energy Readout): NO-GO** (already solved by Head-1 peak-level superposition).
- **Part 2 (`E2E-v2-10xData-ZeroCE` Stepped-CE Multi-Energy Readout): GO** — wired cleanly as opt-in `mode="fast_v2_step_e3_nan"` (`0.25 * (step_e0 + step_e1 + step_e2 + step_nan)`) and `mode="fast_v2_step_e3"` (`(step_e0 + step_e1 + step_e2) / 3`) in `src/casmi/isoformer/tta.py` & `src/casmi/isoformer/serve.py`, with `5/5` unit tests PASS (`tests/test_e2e_stepped_ce_readout.py`) and `0.0` ULP default parity for `fast_v1`/`prod_v1`.

#### 1. Compute, Timing & Memory Receipts (`0.360 GPU-h` total <= `0.50 GPU-h` cap)

| Job (`mlq`) | Purpose | Predicted | Measured Wall | Peak VRAM | Peak Anon / RSS | Status |
|---|---|---|---:|---:|---:|---|
| `32033` | Part 1 CPU prep: `v11-Unify` Top-8 + `41,735` exact-mkey verify + pack `36,118` graphs | `~2m`, `<=2.5G` | `650 s` (`verify 597s`) | CPU | `4.94G / 4.99G` | Artifacts written (fixed `scope.report()` after) |
| `32052` | Part 1 GPU: `Forward-v5` (`5` panels + SG union) + `SpecUni v29` (`5` panels × 4 lanes) | `~3-6m`, `<=4G` | `902.9 s` (`0.251 GPU-h`) | `4.622 GiB` | `2.93G / 6.65G` | PASS (`exit 0`) |
| `32061` (att 2) | Part 2 GPU: `SpecUni v29` stepped-CE (`158q` × `K=128`, 9 views) | `~2m`, `<=4.5G` | `98.9 s` (`0.027 GPU-h`) | `16.8 GiB`* | `2.6G / 2.7G` | `v29` cached (`E2E` path fixed next) |
| `32101` | Part 2 GPU: `E2E-v2` stepped-CE (`158q` × `K=128`, 8 views, shared structure) | `~2m`, `<=7G` | `100.5 s` (`0.028 GPU-h`) | `5.246 GiB` | `~2.4G` | PASS (`exit 0`) |
| `32116` | Part 2 Gate GPU: `E2E-v2` `NP500` SwapGuard (`67/71` stepped q) + `W1 pub` stepped (`191q`) | `~3m`, `<=7G` | `193.6 s` (`0.054 GPU-h`) | `5.964 GiB` | `~2.6G` | PASS (`exit 0`) |

*(\*Note: `32061` spiked to `16.8 GiB` VRAM while caching `fwd_native` + `frag_native` across `batch_queries=2, K=128` for Head-2-only diagnostic views; `32101` and `32116` stayed strictly under `6.0 GiB` VRAM.)*

#### 2. Part 1 — Top-8 Tautomer Prevalence, Spread & Ranking (`Forward-v5` & `SpecUni v29`)

- **Prevalence (confirms P1.1):** Across `12,885` unique Top-8 `v11-Unify` finalist SMILES (`41,735` RDKit alternates checked, `325` [`0.78%`] rejected by exact `casmi.chem.metric_keys` equality -> `36,167` verified rows / `36,118` unique 2D graphs):
  - `W1 EnvNP_250` (`250q`, `v11` MRR@25 `0.87698`, Top-8 recall `97.2%`): **`78.8%`** finalists `>= 2` tautomers, **`90.0%`** queries, mean `2.91` (`dist={1:423, 2:394, 3:122, 4:1061}`), truth `>= 2`: `77.4%`.
  - `H1` (`154q`, `v11` MRR@25 `0.56779`, Top-8 recall `76.0%`): **`74.9%`** finalists `>= 2`, **`90.9%`** queries, mean `2.78`, truth `>= 2`: `76.1%`.
  - `NP500` (`500q`, `v11` MRR@25 `0.83406`, Top-8 recall `93.4%`): **`77.1%`** finalists `>= 2`, **`90.8%`** queries, mean `2.90`, truth `>= 2`: `77.3%`.
  - `SwapGuard` (`sg_right` / `sg_perm`): `75.4%` / `71.3%` finalists `>= 2` (`95.4%` / `97.8%` queries).

| Engine / Panel | Spread med / p90 | `alt > orig` (Truth vs Rival) | SA Canon MRR@8 | `mean` Δ | `lse_norm(0.5)` Δ | `lse_norm(1.0)` Δ | `rdkit_prior` Δ | `max` Δ | `v11` Top-8 inj (`lse0.5_a15`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Forward-v5` `W1 EnvNP`** | `0.453 / 1.445` | `44.7%` vs **`48.9%`** | `0.43794` | `-0.02241` | `-0.01703` | `-0.01953` | `-0.00430` | `-0.01483` | `+0.00157` (W/L 2/2) |
| **`Forward-v5` `H1`** | `1.985 / 8.331` | `43.8%` vs **`53.4%`** | `0.41256` | `-0.01959` | **`-0.02474*`** | `-0.01488` | `-0.00643` | **`-0.02101*`** | `+0.00022` (W/L 1/0) |
| **`Forward-v5` `NP500`** | `0.390 / 3.244` | `49.6%` vs **`57.4%`** | `0.42087` | `-0.00535` | `-0.00082` | `-0.00243` | `+0.00159` | `-0.00250` | `+0.00057` (W/L 1/3) |
| **`SpecUni v29` `W1 EnvNP`** | `1.524 / 4.997` | `41.0%` vs **`66.8%`** | `0.67720` | `-0.01710` | `-0.01851` | `-0.01608` | `-0.01106` | `-0.01869` | `+0.00434` (W/L 4/2 NS) |
| **`SpecUni v29` `H1`** | `1.119 / 4.402` | `58.4%` vs **`65.7%`** | `0.41043` | `-0.00583` | `-0.01752` | `-0.01573` | `-0.00687` | `-0.01400` | `-0.00427` (W/L 1/3) |
| **`SpecUni v29` `NP500`** | `0.849 / 3.576` | `60.9%` vs **`66.6%`** | `0.53828` | `-0.00106` | `+0.00164` | `+0.00196` | `+0.00153` | `+0.00582` NS (53/60) | `-0.00110` (W/L 1/3) |
| `v29 Head-2 (r_cross)` `EnvNP/H1/NP500` | `1.25/0.84/0.63` | `44/60/61%` vs **`68/69/69%`** | `.656/.410/.515` | `-.020/-.004/-.000` | — | `-.026/-.011/+.002` | — | `-.020/-.026/+.003` | — |
| `v29 Head-3 (s_duel)` `EnvNP/H1/NP500` | `0.19/0.14/0.11` | `52/71/60%` vs **`72/69/73%`** | `.725/.429/.587` | `-.019/-.004/-.007` | — | `-.019/-.004/-.010` | — | `-.026/-.006/-.015` | — |
| `v29 Head-1 (ll_fwd)` `EnvNP/H1/NP500` | `0.20/0.19/0.15` | `37/49/54%` vs `46/53/53%` | `.473/.368/.396` | `-.013/-.005/-.004` | `-.003/-.006/+.003` | `-.006/-.005/+.001` | `-.002/+.003/+.003` | `+.009/+.009/+.005` NS | `+.000/+.001/-.000` |

- **Mechanistic diagnosis (why Part 1 is NO-GO):** Even when restricted to Top-8 finalists and sorted by RDKit `ScoreTautomer`, **rivals beat their original drawing via an alternate tautomer MORE OFTEN than truths** across every single panel on both `Forward-v5` (`48.9–57.4%` rival vs `43.8–49.6%` truth) and `SpecUni v29` (`65.7–66.8%` rival vs `41.0–60.9%` truth; Head-3 PeakDuel loses on all 3 panels). Because both models were trained exclusively on single canonical catalogue drawings (`t=0`), a true molecule's canonical graph already sits on the trained bond-order manifold, while perturbing to OOD RDKit alternates degrades real fragmentation/graph features and grants poorly-fitting rivals extra bond-order lottery tickets. [Part 1 JSON](../../data/tmp/top8_tautomer_stepped_ce_20261203/part1_tautomer_report.json)

#### 3. Part 2 — Stepped-CE Multi-Energy Readout (`SpecUni v29` & `E2E-v2-10xData-ZeroCE`)

##### A. `SpecUni v29` on `W1 EnvNP` Stepped (`158q`, `K=128` & Top-8) — **NO-GO**

| `SpecUni v29` Variant (`n=158` stepped EnvNP) | Full `K=128` MRR@25 (Δ vs native) | Full `Top-8` MRR@8 (Δ vs native) | Head-1 `K=128` Δ | Head-2 `K=128` Δ |
|---|---:|---:|---:|---:|
| `native` (`[20, 40, 60]` peak-level Head-1) | `0.46088` | `0.62264` | `0.26796` | `0.43924` |
| `scalar_40` (`step_e1=40` full collapse) | `0.42899 (-0.03190)` | **`0.58097 (-0.04167* SIG)`** | `-0.02599` | `-0.03835` |
| `ce_20` / `ce_60` | `-0.03196*` / `-0.05005*` | — | `-0.02931*` / `-0.02017` | `-0.02069` / `-0.05346*` |
| `mean_20_40_60` (full 3-pass avg) | `0.46093 (+0.00004, W/L 33/42)` | `0.60640 (-0.01624)` | `-0.00467` | `-0.01898` |
| `mean_nat_20_40_60` (4-pass avg) | `0.46544 (+0.00456 NS, W/L 28/36)` | `0.61589 (-0.00675)` | `-0.00975` | `-0.00873` |
| `qsh_nat_20_40_60_b8` (query-shared post.) | `0.46156 (+0.00068, W/L 22/22)` | `0.60893 (-0.01371)` | `+0.00495` (`+0.0111*` T8) | `+0.00683` |
| `step_nan` | `0.45676 (-0.00412)` | **`0.59511 (-0.02753* SIG)`** | `-0.01577` | `-0.00838` |
| **`h2_mean_20_40_60`** (native Head-1 + 3-E Head-2) | `0.46080 (-0.00008, W/L 1/2)` | **`0.62264 (+0.00000)`** | `0.00000` | `-0.00023` |

- **Causal proof for `SpecUni v29`:** Collapsing `[20, 40, 60]` to `scalar_40` crashes `SpecUni v29` by `-0.0319 / -0.0417*`, yet changing ONLY `MultiScanBagEncoder`'s CE conditioning (`h2_mean_20_40_60`) changes Top-8 by **`0.00000`** (`K=128 -0.00008`). Thus `SpecUni v29` ALREADY exploits stepped-CE via Head-1 peak-level superposition feeding `phys_res_peak` into Head 2/3, and replacing Head-1 peak-level superposition with single-CE passes hurts Top-8 (`-0.01624`). [Part 2 JSON](../../data/tmp/top8_tautomer_stepped_ce_20261203/part2_stepped_ce_report.json)

##### B. `E2E-v2-10xData-ZeroCE` on `W1 EnvNP` Stepped (`158q`), `W1 pub` Stepped (`191q`), Pooled (`349q`), & `500q SwapGuard` — **GO**

| `E2E-v2` Stepped Policy | `EnvNP` `158q` `K=128` | `EnvNP` `158q` `Top-8` | `W1 pub` `191q` `K=128` | Pooled `349q` `K=128` (vs `stock` / vs `fast_v1`) | `500q SwapGuard` (`r / p / rho`) |
|---|---:|---:|---:|---:|---|
| `stock` (native `[20,40,60]`) | `0.36926` | `0.52440` | `0.31602` | `0.34012` | `.64578 / .09935 / .13257` PASS |
| `scalar_40` (`step_e1`) | `0.36958 (+0.00031)` | `0.52899 (+0.00460)` | `0.32524 (+0.00922)` | — | `.64578 / .09941 / .13171` PASS |
| `fast_v1` (incumbent TTA) | `0.36740 (-0.00186)` | `0.52872 (+0.00432)` | `0.31933 (+0.00331)` | `0.34109` (`+0.00097`) | `.64578 / .09938 / .13136` PASS |
| `step_nan` | `0.36924 (-0.00002)` | `0.53663 (+0.01223)` | **`0.32981 (+0.01379* SIG)`** | — | `.64578 / .09941 / .12949` PASS |
| **`fast_v2_step_e3`** (`mean_e012`) | `0.38077 (+0.01151)` | **`0.54809 (+0.02369* / +0.01936* vs fv1)`** | `0.32322 (+0.00720)` | `0.34927` (`+0.00915` / `+0.00818`, W/L `57/48`) | **`.64578 / .09943 / .13257` PASS** |
| **`fast_v2_step_e3_nan`** (`e012_nan25`) | **`0.38331 (+0.01405 / +0.01591 vs fv1)`** | **`0.54418 (+0.01979* / +0.01546* vs fv1)`** | **`0.32599 (+0.00997 / +0.00666 vs fv1)`** | **`0.35194` (`+0.01182` / `+0.01085* SIG [+0.00038,+0.02167]`, W/L `53/43`)** | **`.64578 / .09941 / .13257` PASS** |

- **Why `E2E-v2` wins where `SpecUni v29` does not:** Unlike `SpecUni v29`, `E2E-v2`'s `IsoFormer` head (`_ce_features`) collapses stepped scans to `mean=40` Fourier features (`scalar_40` `0.36958` == `stock` `0.36926`, and incumbent `fast_v1`'s `step_low_pi` hurts `-0.00439` on `E2E-v2-10xData-ZeroCE`). Evaluating `E2E-v2` across its stepped energy components `{E_0, E_1, E_2}` (+ `step_nan` hedge) with a single shared `E2EStructureCache` recovers **`+0.01405`..`+0.02369*`** on `EnvNP` stepped (`158q`), **`+0.00997`** on `W1 pub` stepped (`191q`), **`+0.01085* SIG`** vs `fast_v1` across pooled `349q` stepped NPs (`+0.00316` W/L `1/0` Top-8 `v11-Unify` delta on `EnvNP` stepped), `0` regressions on `NP500` stepped (`67q`, `55/67` already Rank 1, `0.89677`), and **STRICT SwapGuard PASS** (`perm 0.09941 <= 0.100`, `med_rho 0.13257 <= 0.250`). [E2E-v2 Gate JSON](../../data/tmp/top8_tautomer_stepped_ce_20261203/part2_e2ev2_gate_report.json)
- **Serving cost (`2xT4`):** Shared `E2EStructureCache` runs the molecule trunk ONCE per batch; `fast_v2_step_e3` (`3` stepped views replacing `fast_v1`'s `2` full + `1` LL-only) adds **`~0.15–0.3 min / 400q`** (`< 0.03 min` on Top-8), and `fast_v2_step_e3_nan` (`4` stepped views) adds **`~0.3–0.6 min / 400q`** (`< 0.06 min` on Top-8) — well inside the `<= 1.5 min` gate.
- **Production wiring & verification:** Wired opt-in `E2E_TTA_MODES = ("prod_v1", "fast_v1", "fast_v2_step_e3", "fast_v2_step_e3_nan")` in `src/casmi/isoformer/tta.py` and `src/casmi/isoformer/serve.py`. `5/5` unit tests PASS (`tests/test_e2e_stepped_ce_readout.py`, verifying `0.0` ULP non-stepped parity with `fast_v1`, exact stepped algebra, skipped unused LL-only passes on stepped-only batches, candidate-permutation invariance, and `ValueError` on unknown mode).

