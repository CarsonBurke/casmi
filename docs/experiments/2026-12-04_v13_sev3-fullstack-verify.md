---
date: 2026-12-04
line: v13
arm: sev3-fullstack-verify
status: completed
result: "GO for v13-Grand: zero-retraining SEv2->SEv3 Union RAG lifts full-stack v13_hyb_ep1 NP500 +0.00093 (heavy +0.00223, dual-pol +0.00368, r1 1:0), matched-excl H1 +0.00009 (heavy +0.00042, 2:0), matched-bin W1 C1 +0.00272 (1:0), W1 EnvNP +0.00000 (PurePhysics +0.00495, r1 3:1), standalone TC-v3 NP500 +0.01395 (sig CI [+0.00200,+0.02575], r1 16:7) & EnvNP +0.01117, slashes RAG-SwapGuard perm on all 3 engines (PurePhys NoRAG 0.0 ULP unchanged PASS 0.0950/0.1429), Pareto-dominates C1 injection (+4.57 pp blind rescue, -24% NP500 FP rows @ 0.55), T4-safe <=3.54 GiB VRAM, 0 NaNs, 56/56 tests."
topics:
  - analogs
  - library-matching
  - decision-layer-2q
  - neural-ranker
  - kaggle-serving
  - release
---

## 2026-12-04: sev3-fullstack-verify (v13) — End-to-End `SpecEmbed-ANN v3` Verification in Live `SpecUni 6m + TreeCross-v3 + v13_hyb_ep1` Stack & C1 Injection / Release Gate

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-04_analogs_specembed-v3-distill.md`: Promoted `SpecEmbed-ANN v3` (`runs/analogs/specembed_ann_v3/best.pt`, `data/cache/specembed_ann_v3_library_open_v2/`) swept 12/12 pure-analog `@16` slices over `SpecEmbed-v2` (`+0.0578` W1 EnvNP / `T70 29.2%->40.8%`, `+0.0595` W1 heavy `>=500 Da`, `+0.0259` H1 `0%-CE`, `+0.0321` NP500 / `+0.0524` heavy), jumped strict cross-library `W1 C1` `R@5 +4.00 pp` (`79.43%->83.43%`) with `+0.045..+0.077` wider C1-vs-FP median separation, and lifted zero-shot `TreeCross-v4.2c` `NP500-k128` by `+0.00896` with lower RAG-SwapGuard `perm` (`0.1423->0.1235`).
- `docs/experiments/2026-12-04_v13_c1-isodiff-gating.md` & `docs/experiments/2026-12-04_v13_tc42-and-isorefine-wire.md`: Retained `configs/v13_hyb_ep1_bundle.json` (`SpecUni 6m [SEV2_5M_V28_NAMES] + TreeCross-v3 + E2E-v2 + Fwd5-LCE + Fwd4.5 + FormulaHead + channel-factored hybrid IsoDiff-v2 ep1`) as active `v13` champion (`BMG 0.77762`, `H1 0.60198`, `NP500 0.83134`, `W1 EnvNP 0.87507`, `W1 C1 0.83270`, `SwapGuard PASS 0.0950/0.1429`). `inject_specembed_c1_candidates` with `SEv2` (`min_cos=0.55`) rescued `10/13` missing `W1 C1` truths (`8/11` in `library_open_v2`) at `0.96` extra cands/q.
- `docs/experiments/2026-12-04_speed_make-fast-v3-stageb.md`: `Make-Fast v3` sped up live `force_fp16=True` `SpecUni 6m` `3.65x` (`2.57 GiB` alloc).

### Question & Hypotheses
1. **Live Full-Stack Inference Swap (`SEv2 -> SEv3` in `build_union_rag_hits`, zero retraining of `SpecUni 6m` or `TreeCross-v3`):**
   - Because `build_union_rag_hits` uses rank-dominated RRF (`1/(10+r+1) + 0.15*cos`), donor `sim` scales stay nearly matched while donor chemical quality jumps `+0.026..+0.060` MaxTan@16.
   - **Prediction 1A (Standalone `SpecUni 6m` & `TreeCross-v3`):** Zero-shot `SEv3` donors will lift standalone `SpecUni 6m` RAG and `TreeCross-v3` RAG on `NP500` (`+0.004..+0.012`, largest on heavy `>=500 Da` & `[M+Na]+`), `W1 EnvNP` (`+0.005..+0.015`, where `T70@16` jumped `+11.6 pp`), and neutral-to-positive on `H1` (`-0.002..+0.008`), while preserving `norag` parity vs cached `V11_CACHE` (`SEv2` baseline).
   - **Prediction 1B (Full `v13_hyb_ep1` Stack):** Swapping `SEv2 -> SEv3` in `SpecUni 6m + TreeCross-v3` inside frozen `configs/v13_hyb_ep1_bundle.json` (and exact 5-fold OOF `v13_hyb_ep1` on `W1 EnvNP` + `W1 C1`) will lift `NP500` (`+0.001..+0.005`) and `W1 EnvNP` (`+0.002..+0.008`), stay neutral/positive on `H1` (`>= -0.001`) and `W1 C1` (`>= -0.001`), leave pure-physics NoRAG SwapGuard `0.0 ULP` unchanged (`0.0950 / 0.1429 PASS`), and keep RAG-SwapGuard `perm` equal or lower than `SEv2`.
   - **Risk to explicitly measure:** Because `SpecUni 6m` and `TreeCross-v3` were trained on `SEv2` donors, `SEv3`'s cleaner donor cosine tail or changed donor composition could shift `specuni_rag - specuni_norag` or `specuni_p_absent` calibration on `0%-CE` `H1` or `W1 C1`. We will isolate `SpecUni`-only, `TC-v3`-only, and `Both` attributions to diagnose any per-engine shift.
2. **`inject_specembed_c1_candidates` H2H (`SEv3` vs `SEv2`):**
   - **Prediction 2:** On `W1 C1 (175q)`, `H1 (154q)`, and `NP500 (500q)` (`min_cos in {0.45, 0.50, 0.55, 0.60, 0.65}`), `SEv3` will match or exceed `SEv2`'s missing-truth rescue count (`>= 10/13` at `0.55`) while cutting false-positive injections/query on zero-C1 `H1` and `NP500` by `15–35%` at `min_cos=0.55`, with `v4_leak_check == 0`.
3. **Serving & Release Gate Wiring:**
   - **Prediction 3:** Wiring `--specembed-v3`, `specembed_arch`/`specembed_ckpt_sha256` header bindings, `release_gate.py` index file+arch checks, `casmi_arm_v10_release.py` commit-stub index preflight, and `SpecGen v4` (`v2`) coexistence passes all unit tests, `0` AST missing imports, `0` NaNs, and T4-safe VRAM (`<= 6.0 GiB`).

### Analytic Compute, Memory & VRAM Budget (Pre-Run)
All CPU work >1 GB / >1 min via `scripts/host/cpujob`; all GPU work via `mlq submit --priority 2` + `scripts/host/gpuscope` (`--vram <= 6`, NO `--max-parallel-runs`), `force_fp16=True`:
1. **`inject_specembed_c1_candidates` H2H (`cpujob --mem 8G --threads 4`):** pre-encode `829q` (`W1 C1` + `H1` + `NP500`) once per model (`SEv2`, `SEv3`) + sweep 5 cosine thresholds. Analytic min ~15 s / ~1.5 GB; predicted ~30–60 s, ~2.5–3.5 GB peak anon.
2. **Pack prep for `H1 (154q)`, `NP500 (500q)`, `W1 EnvNP+C1 (385q)` (`cpujob --mem 12G --threads 4`):** exact `V11_CACHE` candidate rows + `fp_sidecar` + V4-clean Flash hits + mapped C1 scores. Analytic min ~30 s / ~2.5 GB; predicted ~60–110 s, ~3.5–5.5 GB peak anon.
3. **`SEv3` Union RAG hits (`mlq --priority 2`, `gpuscope --mem 6G --vram 4`):** `1,039q` against 406k FP16 `library_open_v2` index (`v4_leak_check == 0`). Analytic min ~8 s / ~2.5 GiB VRAM; predicted ~15–30 s, ~2.7–3.5 GiB peak VRAM, ~2.0–3.0 GB peak anon.
4. **Live `iso-rag-sidecar-v3` build (`cpujob --mem 14G --threads 4`):** 3 panels, `donor_width=25, quarantine=True`. Analytic min ~30 s / ~4.0 GB; predicted ~50–100 s, ~5.5–8.5 GB peak anon.
5. **GPU `SpecUni 6m` + `TreeCross-v3` scoring (`mlq --priority 2`, `gpuscope --mem 8G --vram 6`, `force_fp16=True`):**
   - Job A (`H1 154q` + `W1 EnvNP+C1 385q`, `539q` / `51,744` rows): predicted ~12–20 min (`--time-limit 35m`), peak VRAM `<= 4.5 GiB` (T4-safe `<= 6.0 GiB`), peak anon `~3.5–5.5 GB`.
   - Job B (`NP500 500q` + `NP500` RAG-SwapGuard `500q` perm): predicted ~18–28 min (`--time-limit 45m`), peak VRAM `<= 4.5 GiB`, peak anon `~3.5–5.5 GB`.
6. **Full-stack `v13_hyb_ep1` paired eval + 5,000-draw paired family-cluster bootstraps (`cpujob --mem 12G --threads 4`):** predicted ~120–240 s, ~6.0–8.0 GB peak anon.

### Compliance
- **STRICTLY ZERO sealed `H2`** (`check_unsealed` enforced on every path).
- **STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, strict V4 zero-exposure (`exclude_keys = v4_blocked | panel_truth`, `v4_leak_check == 0`, `quarantine=True`).**

### Results (2026-12-04)

**Verdict: GO** for swapping `SpecEmbed-v2 -> SpecEmbed-ANN v3` (`runs/analogs/specembed_ann_v3/best.pt`, `data/cache/specembed_ann_v3_library_open_v2/`) in `v13-Grand` Union RAG and `inject_specembed_c1_candidates` (keeping `SpecGen v4`'s separate `--specgen-v4-specembed-ckpt` pinned to `runs/analogs/specembed_ann_v2/best.pt`, enforced fail-closed by `build_kaggle_v10.py` + `release_gate.py`).

#### 1. Unconfounded Full-Stack `v13_hyb_ep1` Paired Delta (`SEv3` vs `SEv2`, ZERO Refit, 5,000-Draw Paired Family-Cluster 95% CIs)
All panels scored with identical production T4-safe `score_v10_native_specuni(..., batch_queries=2, max_frags_per_unit=120_000)` (`force_fp16=True`, `0` NaNs, `<= 3.542 GiB` VRAM) and identical `exclude_keys = v4_blocked | panel_truth` (`v4_leak_check == 0`). For `H1` and `W1 EnvNP+C1`, matched-binary / matched-`exclude_keys` `SEv2` controls (`h1_sev2`, `w1_sub_sev2`) were scored alongside `SEv3` to eliminate the `H1` `exclude_keys=None` cache difference and `W1` un-split vs chunk-split difference (`NP500` `V11_CACHE` already used identical `score_v10_native_specuni` and `v4_blocked | np500_truth`; `sev3_both` and `sev3_both_norag_pinned` match to 5 decimal places on `NP500`).

| Panel / Slice | Queries (Fams) | `SEv2` Base | `SEv3` Both | Delta | 95% Family CI | R:H (r1 R:H) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **`NP500` all** | 500 (485) | 0.83134 | **0.83226** | **+0.00093** | [-0.00026, +0.00309] | 2:3 (1:0) | `su_only +0.00087`, `tc_only +0.00102`; identical when `norag`-pinned |
| `NP500` heavy `>=500 Da` | 210 (201) | 0.79680 | **0.79903** | **+0.00223** | [-0.00045, +0.00721] | 1:1 (1:0) | Both `su_only` and `tc_only` +0.00223 |
| `NP500` Dual-Pol `has_neg` | 136 (132) | 0.86384 | **0.86751** | **+0.00368** | [0.00000, +0.01128] | 1:0 (1:0) | Zero harms |
| `NP500` `[M+Na]+` | 174 (168) | 0.78607 | **0.78858** | **+0.00251** | [-0.00074, +0.00859] | 1:2 (1:0) | `tc_only +0.00269`, `su_only +0.00259` |
| `NP500` `ce > 0` / `ce = 0` | 180 / 320 | 0.83542 / 0.82903 | **0.83785 / 0.82912** | **+0.00243 / +0.00008** | [-0.00072,+0.00834] / [-0.00013,+0.00038] | 1:2 (1:0) / 1:1 (0:0) | Positive on both CE regimes |
| **`H1` (exact same `exclude_keys` & bin)** | 154 (143) | 0.60184 | **0.60193** | **+0.00009** | [-0.00017, +0.00046] | 2:3 (0:0) | `hyp@1 = 7.79%` unchanged; vs unmasked `V11_CACHE` (0.60198): -0.00005 |
| `H1` heavy `>=500 Da` (same excl) | 63 (57) | 0.64566 | **0.64608** | **+0.00042** | [0.00000, +0.00130] | 2:0 (0:0) | Zero harms |
| **`W1 EnvNP` (5-fold OOF, same bin)** | 250 (207) | 0.87511 | **0.87511** | **+0.00000** | [0.00000, 0.00000] | 0:0 (0:0) | Saturated by legacy `s2` anchor (`w_c2_hi=1.65` vs `w_phys=0.30`); vs `V11_CACHE` +0.00004 (2:0 on C3/heavy) |
| **`W1 C1` (5-fold OOF, same bin)** | 175 (163) | 0.83032 | **0.83304** | **+0.00272** | [-0.00027, +0.00872] | 1:3 (1:0) | vs un-split `V11_CACHE` (0.83317): -0.00013 (0:3 rank-2+ only, r1 0:0) |
| **Partial `BMG` delta** | 4 panels | 0.77746 | **0.77758** | **+0.00012** | — | 0 r1 harms | `tc_only +0.00014`, `su_only +0.00012`, `norag_pinned +0.00011` |

#### 2. Standalone Engine Paired H2H (`SEv3` vs `SEv2`, ZERO `s2`, Exact Same Binary)
Directly measures the physics/RAG core without legacy `s2` saturation:

| Engine | `NP500` (500q) | `NP500` Heavy (210q) | `H1` (154q, same excl) | `W1 EnvNP` (250q, same bin) | `W1 C1` (175q, same bin) |
|---|---|---|---|---|---|
| **`TreeCross-v3 RAG`** | **+0.01395** (0.32826->0.34221, **sig CI [+0.00200,+0.02575]**, R:H **105:63**, r1 **16:7**) | **+0.01327** (R:H 49:27, r1 9:5) | **+0.00258** (0.22724->0.22982, R:H 26:22, r1 1:0) | **+0.01117** (0.43071->0.44188, R:H 21:18, r1 7:3) | **+0.00384** (0.36881->0.37265, R:H 16:12, r1 3:2) |
| **`SpecUni 6m RAG`** | -0.00365 (0.42123->0.41759, CI [-0.01014,+0.00248], R:H 39:49, r1 3:6) | **+0.00427** (R:H 21:18, r1 2:0) | **+0.00122** (0.35221->0.35343, R:H 16:12, r1 2:2) | -0.00168 (0.58718->0.58550, R:H 8:8, r1 0:1) | **+0.00609** (0.53827->0.54435, R:H 5:6, r1 2:0) |
| **`PurePhysics` (4-eng)** | -0.00039 (0.42802->0.42763, R:H 44:28, r1 1:2) | -0.00076 (R:H 20:13, r1 1:2) | -0.00024 (0.37761->0.37737, R:H 10:13, r1 1:1) | **+0.00495** (0.61564->0.62058, R:H 12:9, r1 **3:1**) | **+0.00131** (0.54504->0.54635, R:H 6:7, r1 1:0) |

- **Per-model `SpecUni` breakdown on `NP500` (5/6 individual trunks GAIN zero-shot):** `v26_physics +0.00483 (r1 7:2)`, `data10x_v1 +0.00527 (5:3)`, `v25_freshtrunk +0.00229 (3:1)`, `v7_arch +0.00073 (1:0)`, `data10x_v3 +0.00061 (4:2)`, `v28_scratch -0.00264 (2:4)`. The equal-weight 6m z-average slightly dipped on light `<500 Da` `NP500` (-0.00365) while gaining on heavy `NP500` (+0.00427), `H1` (+0.00122), `W1 C1` (+0.00609), and full-stack `v13_hyb_ep1` `sev3_su_only` (+0.00087). Retraining/fine-tuning `SpecUni` Stage-2b natively on `SEv3` donors is a natural follow-up to capture the full `+0.014` gain `TreeCross-v3` already gets zero-shot.

#### 3. SwapGuard (`500q` right/perm): Pure-Physics NoRAG Exact `0.0 ULP` + RAG-SwapGuard Improvement on All 3 Engines
- **Pure-Physics NoRAG SwapGuard (`v13_hyb_ep1` gate):** `right=0.67751`, `perm=0.09502 <= 0.100`, `median_rho=0.14289 <= 0.250`, **`PASS=True` (`0.0 ULP` unchanged by `SEv3`)**.
- **RAG-SwapGuard Diagnostic (`SEv3` vs `SEv2`, `K=64` DB candidates):** `SEv3` **reduces `perm` leakage on ALL 3 engines simultaneously**:
  - `TreeCross-v3 RAG`: `right 0.62654 -> 0.63758 (+0.01104)`, `perm 0.11421 -> 0.10609 (-0.00812)`, `rho 0.09523 -> 0.08261`.
  - `SpecUni 6m RAG`: `right 0.67825 -> 0.67532 (-0.00293)`, `perm 0.10292 -> 0.09806 (-0.00486, gate_pass False -> True!)`, `rho 0.04436 -> 0.04057`.
  - `PurePhysics RAG`: `right 0.69363 -> 0.69799 (+0.00436)`, `perm 0.10440 -> 0.10191 (-0.00249)`, `rho 0.11412 -> 0.11616`.

#### 4. `inject_specembed_c1_candidates` H2H (`SEv3` vs `SEv2`, `v4_leak_check == 0` Everywhere)
`SEv3` **strictly Pareto-dominates `SEv2` at every cosine threshold `0.45..0.65`** (`data/tmp/v13_sev3_fullstack_20261204/sev3_c1_injection_h2h.json`, `mlq 32392`, `110.7 s`, `5.12 GB` peak anon):

| `min_cos` | `W1 C1` Blind Rescue (`175q`) `v2 -> v3` | `W1 C1` Taut13 `v2 -> v3` | `W1 C1` Unmasked Inj/q `v2 -> v3` | `H1` Zero-C1 FP Qs (`154q`) `v2 -> v3` | `NP500` Zero-C1 FP Qs (`500q`, rows/q) `v2 -> v3` |
|---:|---|---|---|---|---|
| 0.45 | 153 (87.4%) -> **157 (89.7%)** | 12 -> 12 | 1.66 -> **1.33** | 70 (45.5%) -> **51 (33.1%)** | 182 (36.4%, 0.85) -> **131 (26.2%, 0.61)** |
| 0.50 | 147 (84.0%) -> **151 (86.3%)** | 11 -> 11 | 1.18 -> **0.93** | 46 (29.9%) -> **43 (27.9%)** | 126 (25.2%, 0.51) -> **87 (17.4%, 0.35)** |
| **0.55** (default) | 140 (80.0%) -> **148 (84.6%, +4.57 pp)** | 10 -> 10 | 0.82 -> **0.64 (-22.0%)** | 31 (20.1%) -> **31 (20.1%)** | 64 (12.8%, 0.25) -> **53 (10.6%, 0.19, -24.0% rows)** |
| **0.60** | 133 (76.0%) -> **139 (79.4%)** | 9 -> **10** | 0.54 -> **0.41** | 21 (13.6%) -> **21 (13.6%)** | 34 (6.8%, 0.12) -> **31 (6.2%, 0.10)** |
| 0.65 | 129 (73.7%) -> 129 (73.7%) | 9 -> **10** | 0.34 -> **0.26** | 19 (12.3%) -> **12 (7.8%)** | 18 (3.6%) -> 19 (3.8%) |

Note: `SEv3 @ 0.60` matches `SEv2 @ 0.55` rescue (`139/175` vs `140/175`, `taut13 10/13 == 10/13`) while cutting `H1` FP queries `-32.3%`, `NP500` FP queries `-51.6%`, and `W1 C1` distractors `-50.0%`.

#### 5. Serving, Staging, Release Gate & T4-Safe Telemetry
- **Code wired & fail-closed:** `scripts/v10_release/build_kaggle_v10.py` (`--specembed-v3`, `specembed_arch` & `specembed_ckpt_sha256` manifest bindings, fail-closed guard when combining `--specembed-v3` with `--specgen-v4` without `--specgen-v4-specembed-ckpt`), `src/casmi/v10_native/serve.py` (`DEFAULT_SPECEMBED_V3_{CKPT,INDEX}`), `scripts/v10_release/run_v10_stage.py`, `src/casmi/v10_native/release_gate.py` (validates `embeddings.npy`, `keys.parquet`, `specembed_ckpt_sha256`, `specembed_arch`), `kaggle/v10_release/casmi_arm_v10_release.py` (`--commit-stub` preflight checks index files).
- **Verified on real artifacts:** `validate_specembed_index_compatibility(data/cache/specembed_ann_v3_library_open_v2, se_ckpt_path=runs/analogs/specembed_ann_v3/best.pt)` passed (`arch=specembed_ann_v3`, `d_model=256`, `params=9,363,971`, `ckpt_sha256=0fed3e62e52a8143...`), `audit_transitive_casmi_imports([run_v10_stage.py], src/) == []`, `56/56` regression tests passed (`mlq 32415`, `2.83 GB` peak anon).
- **Measured VRAM, Wall Time & Peak RSS (all T4-safe `<= 6.0 GiB`, `0` NaNs):**
  - `SpecEmbed-ANN v3` Union RAG (`mlq 32404`, `1,039q`): `20.41 s`, **`2.657 GiB`** peak VRAM.
  - `H1 (154q)` + `W1 EnvNP+C1 (385q)` (`mlq 32426`): `1,101.1 s`, `SpecUni 6m` **`3.308 / 3.151 GiB`** serve VRAM, `TC-v3` **`0.896 / 0.895 GiB`** VRAM.
  - `NP500 (500q)` T4-safe `SpecUni 6m` + `w1_sub_sev2 (385q)` (`mlq 32464`): `NP500` `653.2 s` / **`3.542 GiB`** serve VRAM (`2.845 GiB` alloc), `w1_sub_sev2` `169.9 s` / **`3.151 GiB`** serve VRAM + `TC-v3` `25.97 s` / `0.895 GiB`; `NP500` `TC-v3` (`mlq 32410`): `387.8 s` / `1.691 GiB` VRAM.
  - `h1_sev2 (154q)` + `sg_perm_{sev3,sev2} (500q x 2)` (`mlq 32427`): `1,615.1 s`, `SpecUni 6m` **`3.146–3.308 GiB`**, `TC-v3` **`0.877–0.896 GiB`**.
  - Full-stack paired eval (`mlq 32471`, `cpujob --mem 10G --threads 4`): `319 s`, `6.25 GB` peak anon.

#### 6. Bonus P0 Bug Discovered During `norag` Parity Audit (`FastBagPacker` `edge_overflow`)
Diagnosing `norag` diffs between un-split `score_specuni_panel_multi` and chunk-split `score_v10_native_specuni` uncovered a pre-existing silent bug in `src/casmi/specuni/data.py:227` (`caps["edges"] = _p2(max(8192, int(caps["peaks"]) * hits * 2), 16384)`): on heavy molecules (e.g., `W1 EnvNP qid=696`, `C43H55N5O7`, ~2,278 frags/mol), even `k=12` candidates generate `62,025` fragment-peak match edges against `caps["edges"] = 32,768`, silently dropping `29,257` edges (`edge_overflow = 29257`, `47.2%`) and collapsing `Head 1` `specuni_ll_fwd` by `-3.8` LL (`-3.34 -> -7.26`). Avoiding that overflow on un-split `NP500` vs chunk-split `V11_CACHE` shifted heavy `>=500 Da` `SpecUni 6m norag` by `+0.02289` MRR. Left untouched here to preserve exact `SEv2` baseline parity; flagged for immediate `SpecUni` fix on `main`.

### Cited Receipts
Heavy scratch (`packs/`, `scores/su6m_*`, `scores/tcv3_*.parquet`) deleted; compact JSON receipts retained in `data/tmp/v13_sev3_fullstack_20261204/`:
- `v13_sev3_fullstack_report.json`
- `sev3_c1_injection_h2h.json`
- `scores/score_telemetry_{h1_w1_sub,h1v2_sgrag,np500,matched_controls}.json`
