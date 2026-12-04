---
date: 2026-12-04
line: v13
arm: tc42-and-isorefine-wire
status: completed
result: "MIXED (Track 1 NO-GO for promoting TC-v4.2c over v13_hyb_ep1 [retain configs/v13_hyb_ep1_bundle.json BMG 0.77762 / H1 0.60198 / SG PASS 0.0950/0.1429]; Track 2 GO: live Pass-2 IsoRefine v2 + Modular NP v2 C3 writer wiring complete, 75/75 pytest PASS, 0 AST missing imports, ruff clean). Track 1 strict 5-fold OOF on exact W1 K=96 + H1 + NP500 + SwapGuard (mlq 32324/32341, 0 NaNs, 0 V4 leaks): although TC-v4.2c beat TC-v3 solo on W1 (+0.0230 all, +0.0490 C1) and PurePhysics (+0.00699 all, +0.01392 C1) and lifted H1 (0.60353 +0.00343 vs v12; zerosu 0.60690) and NP500 (0.83355 +0.00193 vs v12), ALL pure TC-v4.2c arms LOST significantly on BMG vs v13_hyb_ep1 (best v13_tc42_hyb_ep1_w15: BMG 0.77470 [-0.00292* (-0.00599,-0.00009)], W1 C1 0.82205 [-0.01065], C3_np 0.76855 [-0.01161], EnvNP 0.86867 [-0.00640]) AND FAILED live bq=4 SwapGuard (0.1004-0.1014 > 0.100; 0.10012 even after zeroing sd<1e-4 rounding noise) due to higher correlation w/ 10x-zeroce engines (rho vs E2E/Fwd5 0.508/0.475 vs TC-v3 0.444/0.391), wider formula spread compressing W1 C1 c1_z (6.664->6.009) & novelty weight (0.129->0.091), and doubling h1_vs_m1_tc absence weight (0.057->0.124). A 50/50 TC-v3+TC-v4.2c blend restored SG PASS (0.0962/0.1399) and lifted H1/NP500 (0.60228/0.83231) but still trailed v13_hyb_ep1 on BMG (0.77536, -0.00226* [-0.00455,-0.00044]), so no new bundle was promoted over configs/v13_hyb_ep1_bundle.json. Track 2 wired opt-in --isorefine-v2-ckpt (<=32 unique keys, Pass-1 same-formula DB + SpecEmbed seeding, FP16 0 NaNs, 0 seed repeats) and --modular-np-retriever-ckpt + --modular-np-donor-bank (<=16 unique keys, FH +-20ppm filtered) into Pass-1-anchored C3-gated Pass-2 serving (default OFF, exact Pass-1 fwd5_ce_posteriors.npz reuse, 0.0 ULP Pass-1 non-written preservation), staging/release_gate/commit_stub verified (DEFAULT_COMMIT_STUB_ONLY=True & _parse_rerun_flag intact)."
topics:
  - decision-layer-2q
  - neural-ranker
  - kaggle-serving
  - c3-absent-truth
  - release
---

## 2026-12-04: tc42-and-isorefine-wire (v13) — `TreeCross-v4.2c` W1-K96/SwapGuard Scoring, 5-Fold OOF `v13` CommonKey Bundle, & Live Pass-2 `IsoRefine v2` + `Modular NP v2` C3 Writer Wiring

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-04_treecross_v4p2-zerobias.md`: Promoted `TreeCross-v4.2c` (`runs/treecross/v4p2_zerobias_rag/ema_best.pt`) cuts NP500 singleton bias 63–74%, jumps live NP500 solo (`NoRAG 0.52693 +0.02590 vs v3`, `RAG 0.59935 +0.02370 vs v3`, `WF RAG 0.70617 +0.03134 vs v3`), lifts zero-shot `v12-CommonKey` on `H1` (`0.62510`, `+0.00440* SIG` vs `v3`) and `NP500` (`0.84548`), and passes SwapGuard at `bq=16` (`0.09589` w/ adducts, `0.09569` w/o adducts, `med_rho = -0.0066 / -0.0119`). Live `H1` and `NP500` caches already exist in `data/tmp/treecross_v4p2_zerobias_20261204/eval_live_v42c_c180/`.
- `docs/experiments/2026-12-04_v13_c1-isodiff-gating.md`: `v13-hyb_ep1` (`configs/v13_hyb_ep1_bundle.json`) achieved `BMG 0.77762` (`+0.00130* SIG` vs `v12-Grand` `0.77632`, `+0.01013* SIG` vs `v8-release` `0.76749`), `H1 0.60198` (`+0.00188* SIG`), `W1 C1 0.83270`, `W1 C3 0.58647`, `NP500 0.83134`, `SwapGuard PASS (0.0950/0.1429)`.
- `docs/experiments/2026-12-04_distill_isorefine-v2-cotrain.md` & `docs/experiments/2026-12-04_modular-np_v2-clean-and-donor-retriever.md`: `IsoRefine v2` (`runs/isorefine/v2_cotrain_ls0/best.pt`) + `Modular NP v2` (`runs/modular_np/donor_retriever_v1/best.pt`) reach `90.8%` on `envnp_250` (`87.0%` heavy) and `91.8%` on `W1 C3/np` (`93.3%` heavy) vs `0.4%` legacy `written`, in `~1 min / 400q` on `2xT4` with FP16 `0` NaNs.

### Question & Hypotheses
1. **Track 1 (`TreeCross-v4.2c` W1 K=96 + SwapGuard & 5-Fold OOF `v13` Assembly):**
   - Does replacing `TreeCross-v3` with `TreeCross-v4.2c` (refit strictly 5-fold family-grouped OOF on exact `W1 K=96`, 100% RAG-free novelty, `require_fwd5_latent_ce: true`) improve `BMG`, `H1`, `NP500`, and `W1 EnvNP`/`C3_np` over both `v12-Grand` (`0.77632 / 0.60011 / 0.83162`) and `v13-hyb_ep1` (`0.77762 / 0.60198 / 0.83134`), while passing SwapGuard?
   - Does slightly raising TreeCross physics weight (`0.25/0.22/0.15/0.38` vs `0.25/0.25/0.10/0.40`) further benefit `NP500`/`H1`/`BMG` given `TC-v4.2c`'s `+0.031` WF / `+0.026` solo gain on `NP500`?
   - How strong is strictly Zero-`SpecUni` (`E2E-v2 + TC-v4.2c + Fwd5-LCE + Fwd4.5` + optional `hyb_ep1`)?
2. **Track 2 (Live Pass-2 `IsoRefine v2` + `Modular NP v2` C3 Writer Wiring):**
   - Wire opt-in `--isorefine-v2-ckpt` and `--modular-np-retriever-ckpt` into the Pass-1-anchored C3-gated Pass-2 serving pipeline (`specgen_serve.py`, `run_v10_stage.py`, `build_kaggle_v10.py`, `release_gate.py`, `casmi_arm_v10_release.py`), default OFF for 100% backward compatibility, guaranteeing `0.0 ULP` preservation of Pass-1 non-written rows, exact Pass-1 frozen `fwd5_ce_posteriors.npz` reuse, `0` duplicate `metric_key`s, `0` seed repeats, and `0` V4 leaks.

### Predictions & Analytic Compute/Memory Budget (Pre-Run)
- **Track 1 predictions:**
  - `v13_tc42_base` (`0.25/0.25/0.10/0.40` and `0.25/0.22/0.15/0.38`): `BMG 0.7768–0.7785`, `H1 0.601–0.606` (`+0.001..+0.006` vs `v12-Grand`), `NP500 0.8325–0.8365` (`+0.001..+0.005` vs `v12-Grand`), `SwapGuard PASS (perm <= 0.100)`.
  - `v13_tc42_hyb_ep1`: `BMG 0.7780–0.7798` (`+0.0005..+0.0022` over `v13-hyb_ep1`), `H1 0.603–0.608`, `NP500 0.832–0.836`, `W1 C3 >= 0.585`, `SwapGuard PASS`.
  - `v13_tc42_zerosu`: `BMG 0.7760–0.7785`, `NP500 0.835–0.840`, `H1 0.605–0.615`.
- **Analytic compute & memory budgets (strictly `--priority 2`, ZERO H2/NIST/`pc_sids`):**
  1. `W1 K=96` pack `prep` + `pack_lib` (`cpujob --mem 10G --threads 4`): ~120–180 s wall, ~0.18 CPU-h, peak anon RSS ~4.0–6.0 GB (analytic min ~3.0 GB for W1 slots + RDKit packing + donor sidecar).
  2. `W1 K=96` `union_ann` (`mlq --priority 2`, `gpuscope --mem 6G --vram 4`): ~30–45 s wall, peak VRAM ~2.7 GiB, peak anon ~3.5 GB.
  3. `TreeCross-v4.2c` scoring on `W1 K=96` (`262,473` rows) + `SwapGuard` (`sg_right` + `sg_perm`, `49,574` rows) (`mlq --priority 2`, `gpuscope --mem 6G --vram 4`, `--time-limit 28m`): analytic min ~650 s (calibrated from `tcv3` `756 s` W1 + `~140 s` SG at `bq=4, cc=24`), predicted wall ~900 s (~15 min), peak VRAM ~2.5–3.2 GiB, peak anon ~3.8–4.5 GB.
  4. 5-fold OOF `v13` assembly + 5,000-draw paired bootstraps (`cpujob --mem 12G --threads 4`): predicted wall ~180–260 s (~0.25 CPU-h), peak anon ~6.5–7.5 GB (analytic min ~3.5 GB for W1/H1/NP500/SG slot tables).
  5. Track 2 unit tests (`pytest` via `cpujob --mem 6G --threads 4`): < 90 s wall, < 3.0 GB anon.

### Compliance
- ZERO sealed `H2` access (`check_unsealed` on all paths), ZERO NIST, ZERO `pc_sids`, strict V4 zero-exposure (`quarantine=True`, `exclude_keys = v4_blocked | w1_truth`), strict 5-fold family-grouped OOF CV on W1.

---

## 2026-12-04: Measured Results & Mechanistic Autopsy (`mlq 32316/32319/32323/32324/32330/32340/32341`, ZERO sealed H2, ZERO NIST, ZERO `pc_sids`)

### 1. Compute, Memory & Scratch Hygiene Accounting
| Job | MLQ | Wall (s) | Peak Anon / Cap | Peak VRAM / Cap | Notes |
|---|---|---:|---|---|---|
| `v13-w1k96-prep` | 32316 | 104.6 | 3.48 GB / 10 GB | — | `262,473` exact W1 K=96 rows, `flash_v4_leak_check=0` |
| `v13-w1k96-union-ann` | 32319 | 4.1 | 1.66 GB / 6 GB | 2.65 GiB / 4 GiB | `86,721` union hits, `v4_leak_check=0` |
| `v13-w1k96-pack-lib` | 32323 | ~160 | 10.0 GB / 16 GB | — | `iso-rag-sidecar-v3` (`32320` cap-cancelled at 10 GB -> raised to 16 GB) |
| `v13-tc42c-w1-sg` | 32324 | 936.2 | 2.71 GB / 6 GB | 2.46 GiB / 4 GiB | `W1 K=96` (`262,473` rows, `835.7s`, `0` NaNs) + `SG right/perm` (`49,574` rows, `100.5s`, `0` NaNs) |
| `v13-wire-pytest` | 32330 | 98.7 | 2.96 GB / 6 GB | — | 7-file Track 2 regression suite: **75/75 PASSED** (`test_v13_isorefine_modular_wire.py`: `0.15 CPU-s`, `40 MB`) |
| `v13-tc42-autopsy` | 32340 | 70.0 | 6.06 GB / 8 GB | — | Stage-by-stage `PurePhysics` -> `Arm1` -> `ConformalNovelty` -> `CommonKey` autopsy |
| `v13-tc42-oof-fit-v2` | 32341 | 704.2 | 7.75 GB / 12 GB | — | Full 13-arm strict 5-fold OOF CV + 5,000-draw paired family-cluster bootstraps |

- Reclaimed `9.3 GB` heavy scratch (`data/tmp/v13_tc42_isorefine_20261204/w1_k96_pack`); retained only `6.7 MB` cited receipts (`tcv42c_{w1_k96,sg_right,sg_perm}.parquet`, `tcv42c_w1_sg_telemetry.json`, `v13_tc42_oof_report.json`, `v13_tc_blend50_hyb_ep1_w14_ref_bundle.json`).

---

### 2. Track 1 — Strict 5-Fold Family-Grouped OOF `v13` CommonKey Results (`TC-v4.2c` vs `TC-v3` & `50/50` Blend)
Source: `data/tmp/v13_tc42_isorefine_20261204/v13_tc42_oof_report.json` (`mlq 32341`, 5,000-draw paired family-cluster bootstraps, strictly 100% RAG-free novelty, `require_fwd5_latent_ce: true`):

| Arm (OOF fold `alpha`) | BMG | vs `v13_hyb_ep1` BMG [95% CI] | vs `v12-Grand` BMG [95% CI] | vs `v8` BMG [95% CI] | W1 C1 | W1 C2 | W1 C3 | W1 C3_np | W1 EnvNP | H1 (`hyp@1`) | NP500 | SG (`perm / rho`) |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v12_grand_base` (`TC-v3`) | 0.77632 | — | +0.00000 | +0.00884* [+0.00067,+0.01716] | 0.83012 | **0.85666** | 0.57826 | 0.77930 | 0.87473 | 0.60011 (7.8%) | 0.83162 | **PASS (0.0950 / 0.1429)** |
| **`v13_hyb_ep1` (`TC-v3`, RETAINED CHAMPION; 5x 0.4)** | **0.77762** | +0.00000 | **+0.00130* [+0.00018,+0.00257]** | **+0.01013* [+0.00202,+0.01856]** | **0.83270** | 0.85540 | **0.58647** | **0.78016** | **0.87507** | 0.60198 (7.8%) | 0.83134 | **PASS (0.0950 / 0.1429)** |
| `v13_tc42_base_w10` (`0.25/0.25/0.10/0.40`) | 0.77388 | -0.00374* [-0.00657,-0.00110] | -0.00245* [-0.00502,-0.00008] | +0.00639 [-0.00196,+0.01504] | 0.82269 | 0.85533 | 0.57771 | 0.77292 | 0.87036 | 0.60066 (8.4%) | 0.83022 | FAIL (0.1014 / 0.1353) |
| `v13_tc42_hyb_ep1_w10` (`[.08,.22,.22,.22,.30]`) | 0.77449 | -0.00313* [-0.00589,-0.00058] | -0.00183 [-0.00436,+0.00053] | +0.00701 [-0.00134,+0.01563] | 0.82269 | 0.85454 | 0.58117 | 0.77378 | 0.87069 | 0.60222 (8.4%) | 0.83125 | FAIL (0.1014 / 0.1299) |
| `v13_tc42_base_w15` (`0.25/0.22/0.15/0.38`) | 0.77387 | -0.00375* [-0.00683,-0.00085] | -0.00246 [-0.00528,+0.00020] | +0.00638 [-0.00185,+0.01498] | 0.82157 | 0.85451 | 0.57891 | 0.76770 | 0.86833 | 0.60230 (8.4%) | 0.83238 | FAIL (0.1008 / 0.1069) |
| `v13_tc42_hyb_ep1_w15` (`5x 0.22`) | 0.77470 | -0.00292* [-0.00599,-0.00009] | -0.00162 [-0.00447,+0.00112] | +0.00722 [-0.00099,+0.01574] | 0.82205 | 0.85475 | 0.58212 | 0.76855 | 0.86867 | **0.60353 (8.4%)** | **0.83355** | FAIL (0.1008 / 0.1071) |
| `v13_tc42_zerosu_w15` (`0.35/0.15/0.50`, 0 SU) | 0.77130 | -0.00632* [-0.01122,-0.00161] | -0.00502* [-0.00980,-0.00052] | +0.00381 [-0.00481,+0.01250] | **0.83430** | 0.85244 | 0.55263 | 0.75302 | 0.86470 | **0.60690 (7.8%)** | 0.83124 | FAIL (0.1004 / 0.1529) |
| `v13_tc42_zerosu_w22` (`0.32/0.22/0.46`, 0 SU) | 0.77152 | -0.00610* [-0.01110,-0.00142] | -0.00480* [-0.00962,-0.00019] | +0.00404 [-0.00464,+0.01279] | 0.83254 | 0.85279 | 0.55142 | 0.75520 | 0.86555 | **0.60690 (8.4%)** | 0.83262 | FAIL (0.1013 / 0.1413) |
| `v13_tc42_zerosu_w22_hyb_ep1` (`[.14,.22,.14,.14,.14]`) | 0.77191 | -0.00571* [-0.01059,-0.00105] | -0.00441 [-0.00919,+0.00021] | +0.00442 [-0.00423,+0.01322] | 0.83254 | 0.85250 | 0.55643 | 0.75520 | 0.86555 | **0.60690 (8.4%)** | 0.83245 | FAIL (0.1013 / 0.1396) |
| `v13_tc_blend50_base_w10` (`50/50 v3+v4.2c`) | 0.77497 | -0.00265* [-0.00489,-0.00071] | -0.00136 [-0.00321,+0.00018] | +0.00748 [-0.00055,+0.01612] | 0.82312 | 0.85569 | 0.57950 | 0.77430 | 0.87279 | 0.60059 (8.4%) | 0.83209 | **PASS (0.0953 / 0.1428)** |
| `v13_tc_blend50_hyb_ep1_w10` (`[.22,.22,.22,.30,.40]`) | 0.77527 | -0.00235* [-0.00452,-0.00055] | -0.00106 [-0.00299,+0.00065] | +0.00778 [-0.00032,+0.01630] | 0.82312 | 0.85415 | 0.58414 | 0.77501 | 0.87307 | 0.60194 (7.8%) | 0.83119 | **PASS (0.0953 / 0.1423)** |
| `v13_tc_blend50_base_w14` (`50/50, w_tc=0.14`) | 0.77485 | -0.00277* [-0.00511,-0.00079] | -0.00147 [-0.00336,+0.00011] | +0.00737 [-0.00074,+0.01573] | 0.82364 | 0.85484 | 0.57853 | 0.77437 | 0.87282 | 0.60060 (7.8%) | 0.83314 | **PASS (0.0963 / 0.1414)** |
| `v13_tc_blend50_hyb_ep1_w14` (`[.22,.22,.22,.22,.40]`) | 0.77536 | -0.00226* [-0.00455,-0.00044] | -0.00097 [-0.00299,+0.00075] | +0.00787 [-0.00009,+0.01633] | 0.82364 | 0.85399 | 0.58343 | 0.77523 | 0.87315 | 0.60228 (7.8%) | 0.83231 | **PASS (0.0962 / 0.1399)** |

#### Mechanistic Autopsy: Why `TreeCross-v4.2c` Beat `TC-v3` Solo & in `PurePhysics` Yet Lost Inside Full `CommonKey` (`cpujob 32340`)
- **Solo & `PurePhysics` standalone on exact deduped `W1 K=96`:** `TC-v4.2c` crushed `TC-v3` solo (`RAG 0.36889` vs `0.34588`, `+0.02301`; `C1 0.39846` vs `0.34942`, `+0.04904`) AND lifted standalone `PurePhysicsModel` (`0.56908 -> 0.57239 [w10] -> 0.57607 [w15]`, `C1 +0.01392`, `C2 +0.00783`, `C3 +0.00488`), AND lifted zero-shot `H1` (`0.60198 -> 0.60353`, `zerosu 0.60690`) and `NP500` (`0.83134 -> 0.83355`).
- **Three verified root causes of the full-stack `BMG` regression (`-0.00292*`) and live SwapGuard fail (`0.1008–0.1014`):**
  1. **Lower orthogonality to `10x-zeroce` engines inside `Arm1` `ut_m`:** `TC-v4.2c` shares the `10x-zeroce` corpus with `E2E-v2` and `Fwd5-LCE` (`rho(TC-v4.2c, E2E-v2) = 0.5079` vs `TC-v3` `0.4437`; `rho(TC-v4.2c, Fwd5) = 0.4747` vs `TC-v3` `0.3908`) and suffers an `e180` dip from `perm_pair=0.95/perm_cov=0.65`, dropping within-channel `Mem C1` (`ut_m`) from `0.83461 -> 0.83090 (w10) -> 0.82900 (w15)` (`-0.00561`) even while `Hyp C3` (`ut_h`) rose (`0.72663 -> 0.72844`).
  2. **Cross-channel `C1` & novelty compression:** `TC-v4.2c`'s wider inter-formula logit spread (`sd = 1.97` vs `TC-v3` `1.32`) compressed `W1 C1` `c1_z` (`6.664 -> 6.009`) and `truth_z` (`2.354 -> 2.287`), reducing `conf_best_tc_norag` novelty weight (`0.129 -> 0.091`) and doubling `h1_vs_m1_tc` absence weight (`0.057 -> 0.124`), adding another `-0.00335` cross-channel drop on `W1 C1`.
  3. **Live `batch_queries=4` SwapGuard boundary:** At live `bq=4` (`score_treecross_tta_live`), `tcv42c_sg_perm` has `med_sd = 1.786e-6` (`420/500` queries near-constant) and `p90_sd = 0.0804` (`75/500` queries with `rr = 0.10825`), pushing ensemble `perm_mrr` from `0.0950` to `0.1008–0.1014` (`0.10012` even after zeroing `sd < 1e-4` rounding noise; `median_rho` improved `0.1429 -> 0.1069`). Blending `50/50` with `TC-v3` restored `SwapGuard PASS` (`0.0962 / 0.1399`) and lifted `H1`/`NP500` (`0.60228 / 0.83231`), but still trailed `v13_hyb_ep1` on `BMG` (`0.77536`, `-0.00226*`).
- **Decision (Honest NO-GO for pure replacement):** Retain **`configs/v13_hyb_ep1_bundle.json`** (`BMG 0.77762`, `H1 0.60198`, `NP500 0.83134`, `SG PASS 0.0950/0.1429`) as the active `v13` champion; do NOT promote a SwapGuard-failing or BMG-regressing `configs/v13_grand_tc42_bundle.json`. Reference blend bundle archived in `data/tmp/v13_tc42_isorefine_20261204/v13_tc_blend50_hyb_ep1_w14_ref_bundle.json`.

---

### 3. Track 2 — Live Pass-2 `IsoRefine v2` + `Modular NP v2` C3 Writer Wiring (`GO`)
Wired opt-in live serving, staging, release-gate, and `--commit-stub` preflight support (default OFF -> 100% backward compatible with `v12-Grand`, `v13-hyb_ep1`, and `SpecGen v4`):
1. **`src/casmi/v10_native/specgen_serve.py`:**
   - Added `IsoRefineServeConfig`, `load_isorefine_v2_bundle`, `extract_isorefine_pass1_seeds` (same-formula Pass-1 DB candidates + optional SpecEmbed donor fallback, stereo-free canonicalized, `0` V4 leaks), and `decode_isorefine_v2_blind` (pure FP16, `0` NaNs, `<= 32` unique `metric_key`s, `0` seed repeats).
   - Added `ModularNPServeConfig`, `build_query_scans_from_store`, and `assemble_modular_np_v2_blind` (`donor_retriever_v1` conjugate-MS2 -> free-donor assembly, `<= 16` unique `metric_key`s, FormulaHead `±20ppm` filtered, `0` V4 leaks).
   - Added `union_pass2_written_candidates` (tautomer-canonical union across `IsoRefine v2` + `Modular NP v2` + `SpecGen v4`, `0` dup `metric_key`s, `0` seed repeats, `0` V4 leaks) and `pi_col` (`pi_slate`) support in `select_c3_gate_queries`.
2. **`src/casmi/generate/modular_np.py`:** Added explicit localized path overrides (`donor_store_dir`, `library_structures_path`, `db_structures_path`, `hydrolysis_dir`, `donor_bank_dir`) to `ModularNPIndex.load_default` for Kaggle live serving without hardcoded repo paths.
3. **`scripts/v10_release/run_v10_stage.py`:** Wired opt-in `--isorefine-v2-*` and `--modular-np-*` flags into the Pass-1-anchored C3-gated Pass-2 pipeline with fail-closed CLI validation, exact Pass-1 frozen `fwd5_ce_posteriors.npz` reuse, and `merge_c3_pass2_scores(..., anchor_pass1_nonwritten=True)` (`0.0 ULP` preservation of Pass-1 non-written DB members/edits).
4. **`scripts/v10_release/build_kaggle_v10.py`, `src/casmi/v10_native/release_gate.py`, `kaggle/v10_release/casmi_arm_v10_release.py`:** Wired staging + SHA-256 manifest/header bindings + all 4 `MODULAR_NP_DONOR_BANK_FILES` checks + `--commit-stub` preflight validation while preserving `DEFAULT_COMMIT_STUB_ONLY = True` and `_parse_rerun_flag()`.
5. **Verification:**
   - `tests/test_v13_isorefine_modular_wire.py` (`5/5` passed in `0.15 CPU-s`, `40 MB`) + 7-file regression suite (`mlq 32330`, **`75/75 PASSED`**).
   - `audit_transitive_casmi_imports([run_v10_stage.py], src/)` = **`[]` (0 missing imports)**.
   - `ruff check` = **All checks passed**.

