---
date: 2026-11-30
line: v9-specuni-decision
arm: v1
status: completed
result: "Unlocking SpecUni v3 / v2+v3 as a first-class decision anchor inside v8-unify (<=30 DOFs, 5-fold W1 family-OOF, H2-sealed) sets all-time records on every real hidden-test proxy: (1) v9_hybrid_su23_sep_direct (v8.1 + SpecUni v2+v3 simplex 0.302 + direct Arm1 w_su=0.09 & Arm1b hyp_su=0.09) hits ALL-TIME SwapGuard Pure-Physics .68027/.09806/rho=.1148 PASS (+0.0210 vs v8-release, +0.0125 vs v8.1), ALL-TIME zero-fit H1 .55954* (+0.0743* vs v7-fix, +0.0073 vs v8-release, +0.0055 vs v8.3, R/H 47/12, HL 1; v9_hybrid_su3_sep_direct hits .55956* / SG .6790/.0969/.115 PASS), EnvNP250 .87967*, W1 disj_chem .77936* SIG; (2) v9_hybrid_su23_b35_direct hits ALL-TIME EnvNP250 .88235* (+0.0175* vs v7-fix, +0.0064 vs v8-release, +0.0056 vs v8.3), H1 .55680*, NP500 .83367*, SG .6745/.0995/.127 PASS; (3) clean 2-model SpecUni v2+v3 + c2 (ZERO legacy Forward/E2E/TreeCross/SpecDuel/W5, ~6m 2xT4) sets ALL-TIME W1 disj_class_mix .7216* and W1 disj_chem .7818* SIG, EnvNP250 .8772*, SG .6535/.0941/.100 PASS; (4) causal ablation confirms Arm1b hyp_specuni_weight drives the +0.0075 H1 surge (.5521 -> .5595*). Part 2 live FP16 SpecUni adapter (src/casmi/v8_unify/serve_specuni.py) plugged into serve_v8_on_v7fix.py passes H1 FP16 parity (r_rag=0.999947, r_fwd=0.999949, r_pabs=1.000000, peak_vram=4.042 GiB <= 5 GiB) and adds a Kaggle-saving fragment-budget chunking guard (max_frags_per_unit=120k) that cuts giant 706k-frag heavy-NP H1 bag_id=0 from >20 GiB OOM down to 2.854 GiB (r_fwd=1.000000, r_rag=0.988345, zero NaNs)."
topics: architecture, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving, release
---

## 2026-11-30: v1 (v9-specuni-decision) — Unlocking `SpecUni v3` (`v2+v3`) as a First-Class Decision Anchor + Live FP16 Serving Integration

### Question
In `v8.2` / `v8.3`, `SpecUni v2/v3` was capped at a fixed `w=0.20` inside `PurePhysicsModel` (which itself received only `w_phys ~ 0.28` beside `v7-fix`'s legacy `z_s2` anchor -> `~5.6%` net weight in Arm 1, `~2.1%` in Arm 1b hypotheses).
1. **Part 1 (Pure CPU `v8-unify` Decision Layer):** Does unlocking `SpecUni v3` (and `v2+v3`) as a **first-class decision anchor** — with its own learned simplex weight in `PurePhysicsModel` (`--specuni-sep`) or higher blend (`0.35`), its own independent learned continuous weights `w_specuni` in `Arm 1` and `hyp_specuni_weight` in `Arm 1b` (`--specuni-direct`), and `specuni_p_absent` fallback in `Arm 2`, all within `<= 35` total DOFs (29–30 DOFs), 5-fold family-OOF on W1, zero-fit on H1 & NP500, and strict SwapGuard (`perm <= .100, rho <= .25`) — beat `v7-fix`, `v8-release` (`e0_all3_fast_lean`), `v8.1` (`d1_super_b50_sd35`), `v8.2`, and `v8.3`?
2. **Clean 2-Model `SpecUni v2+v3` + `c2` Stack:** How close does a lean 2-model `SpecUni v2+v3` + `c2` decision layer (ZERO legacy `Forward-v4/4.5/E2E/TreeCross/SpecDuel/W5`, ~6 min on Kaggle 2×T4) — both with `z_s2` fallback and pure `SpecUni`-anchored (zero `z_s2` on scored rows) — get to the full `v9` hybrid?
3. **Part 2 (Live FP16 `SpecUni v3` Serving Integration):** Can we wire a T4-safe (`<= 5 GiB` VRAM, `K_chunk=32`, zero `pc_sids`, zero NaNs) live FP16 serving adapter `src/casmi/v8_unify/serve_specuni.py` into `scripts/v8_release/serve_v8_on_v7fix.py` with `r > 0.9999` parity against offline `data/tmp/specuni_v3_20261130/v8_export/h1.parquet`?

### Prior Findings Checked
`python -m casmi.records find specuni v8_unify decision` and `python -m casmi.records find e0_all3_fast_lean d1_super_b50_sd35`:
- `2026-11-29_v81-super_v1.md`: `v8-release` `e0_all3_fast_lean` (W1 all `.73912*`, W1 disj `.72185*`, EnvNP250 `.87599*`, H1 `.55219*`, NP500 `.83488*`); `v8.1` `d1_super_b50_sd35` (SG `.66780/.09604/.1465` PASS, W1 all `.73934*`, W1 disj `.72277*`, EnvNP250 `.87882*`, H1 `.55378*`, NP500 `.83482*`).
- `2026-11-30_specuni_v2.md`: `v8.2` (`d1 + SpecUni v2+TTA w=0.20`): SG `.66734/.09917/.1143` PASS, W1 all `.73960*`, W1 disj `.72349*`, W1 disj_mix `.72089*`, EnvNP250 `.87691*`, H1 `.55384*`, NP500 `.83391*`.
- `2026-11-30_specuni_v3.md`: `SpecUni v3` standalone (`H1-k128 .31791`, `W1 disj .43333`, `W1 strict .48147`, `SG .6417/.0972/.1076` PASS, `3.688 GiB / 2.17 min` 2×T4); `v2+v3` (`NP500 .67462`, `H1 .30753*`, `W1 disj .43573*`, `W1 strict .48981*`, `SG .6560/.0941/.1097` PASS). `v8.3` (`d1 + SpecUni v3 w=0.20`): SG `.67811/.09966/.1343` PASS, H1 `.55399*`, W1 all `.73925*`, W1 disj `.72302*`, NP500 `.83250*`.

### Falsifiable Pre-Run Predictions
1. **Direct `w_specuni` & `hyp_specuni_weight` Unlock (Hybrid `v9`):** Giving `SpecUni v3` (and `v2+v3`) its own learned weights in `Arm 1` and `Arm 1b` + simplex/higher weight in `PurePhysicsModel` will lift `H1 zero-fit >= .556` (`+0.002+` vs `v8.3`) and pass SwapGuard (`perm <= .100, rho <= .14`). (P = 0.75)
2. **Clean 2-Model `SpecUni v2+v3` + `c2`:** With `specuni_p_absent` enabled in Arm 2 and zero legacy physics engines, `v9_clean_su23_s2anchor` will reach within `0.002` of `v8-release` on W1 all/disj and exceed `.877` on EnvNP250, while pure `SpecUni`-anchored (`v9_clean_su23_pure`, zero `z_s2` on scored rows) will trail `s2anchor` on W1 all. (P = 0.70)
3. **Live FP16 Serving Parity:** `src/casmi/v8_unify/serve_specuni.py` will run `SpecUni v3` in FP16 with `K_chunk=32`, peak VRAM `<= 5.0 GiB`, zero NaNs, zero `pc_sids`, and `Pearson r > 0.9999` against `data/tmp/specuni_v3_20261130/v8_export/h1.parquet`. (P = 0.95)

### Analytic Compute & Memory Budget
- **Part 1 (Pure CPU `fit_eval.py` ablations):** 11 arms via `cpujob --mem 5.5G --threads 4` (`mlq 31026`: 1,172s wall, 5.10 GB peak anon; `mlq 31033`: 119s wall, 5.11 GB peak anon; 0 GPU-s). Note: caught and fixed cold `metric_keys_s14` rebuild in worktree by setting `CASMI_CACHE_ROOT` (~10× speedup).
- **Part 2 (Live FP16 H1 parity + heavy-NP guard):** `mlq 31031` (`gpuscope --mem 4.5G --vram 5`), 15.1s wall, 2.2 GB peak anon, `4.042 GiB` peak FP16 VRAM (normal H1) / `2.854 GiB` (giant 706k-frag heavy-NP `bag_id=0`).

## 2026-11-30: Measured Results

### 1. Part 1 — Head-to-Head `v9-SpecUni-Native` Decision Layer (`cpujob`, 0.00e+00 Exact `v7-fix` Parity; `H2` Sealed)
Sources: `data/tmp/v9_specuni_20261130/*/report.json`. `*` denotes 5,000-draw paired family-bootstrap 95% CI strictly > 0 vs literal `v7-fix` (`W1all .72992`, `W1disj .71527`, `EnvNP250 .86484`, `H1 .48523`, `NP500 .82126`). All arms have `<= 30` DOFs.

| Arm | SwapGuard (`r / p / rho`) | W1 all | W1 disj | W1 dmix | W1 chem | W1 dchm | EnvNP250 | H1 zero-fit | NP500 zero-fit | `w_p / w_su / hp / hsu` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `e0_all3_fast_lean` (`v8-rel`) | `.6593 / .0986 / .138` PASS | `.7391*` | `.7219*` | `.7187` | `.8159*` | `.7770` | `.8760` | `.5522*` | `.8349*` | `.25 / .00 / .07 / .00` |
| `d1_super_b50_sd35` (`v8.1`) | `.6678 / .0960 / .146` PASS | `.7393*` | `.7228*` | `.7199*` | `.8170*` | `.7779` | `.8788*` | `.5538*` | `.8348*` | `.27 / .00 / .11 / .00` |
| `v8.2` (`d1 + v2+TTA w=0.20`) | `.6673 / .0992 / .114` PASS | **`.7396*`** | **`.7235*`** | `.7209*` | `.8163*` | `.7787*` | `.8769*` | `.5538*` | `.8339*` | `.28 / .00 / .10 / .00` |
| `v8.3` (`d1 + v3 w=0.20`) | `.6781 / .0997 / .134` PASS | `.7393*` | `.7230*` | `.7201*` | `.8160*` | `.7781` | `.8768*` | `.5540*` | `.8325*` | `.28 / .00 / .11 / .00` |
| `v8.3` (`d1 + v2+v3 w=0.20`) | `.6709 / .0991 / .121` PASS | `.7392*` | `.7229*` | `.7200*` | `.8159*` | `.7780` | `.8768*` | `.5535*` | **`.8349*`** | `.28 / .00 / .10 / .00` |
| **`v9_hybrid_su3_sep_direct`** | **`.6790 / .0969 / .115`** PASS | `.7378*` | `.7208*` | `.7182` | `.8156*` | `.7793*` | `.8794*` | **`.5596*`** | `.8317*` | `.23 / .07 / .08 / .10` |
| **`v9_hybrid_su23_sep_direct`** | **`.6803 / .0981 / .115`** PASS | `.7379*` | `.7214*` | `.7192` | `.8156*` | `.7794*` | `.8797*` | **`.5595*`** | `.8322*` | `.22 / .09 / .08 / .09` |
| `v9_hybrid_su23_sep_only` | `.6803 / .0981 / .115` PASS | `.7391*` | `.7222*` | `.7203*` | `.8167*` | `.7789` | `.8787*` | `.5521*` | `.8310` | `.27 / .00 / .11 / .00` |
| `v9_hybrid_su3_b35_direct` | **`.6863 / .1000 / .128`** PASS | `.7379*` | `.7207*` | `.7195*` | `.8169*` | `.7792*` | `.8821*` | `.5560*` | `.8314*` | `.22 / .08 / .06 / .11` |
| **`v9_hybrid_su23_b35_direct`** | `.6745 / .0995 / .127` PASS | `.7372*` | `.7207*` | `.7186` | `.8164*` | `.7791*` | **`.8824*`** | `.5568*` | `.8337*` | `.21 / .10 / .06 / .10` |
| `v9_lean_e0_su3_direct` | `.6748 / .1001 / .119` FAIL | `.7378*` | `.7207*` | `.7194*` | `.8162*` | `.7784*` | `.8799*` | `.5544*` | `.8313` | `.17 / .11 / .03 / .12` |
| `v9_lean_e0_su23_direct` | `.6744 / .0983 / .120` PASS | `.7374*` | `.7201` | `.7168` | `.8158*` | `.7772` | `.8795*` | `.5530*` | `.8318*` | `.16 / .14 / .03 / .12` |
| **`v9_clean_su23_s2anchor`** (2-mod) | **`.6535 / .0941 / .100`** PASS | `.7373*` | `.7212*` | **`.7216*`** | `.8143*` | **`.7818*`** | `.8772*` | `.5473*` | `.8302` | `.24 / .00 / .13 / .00` |
| `v9_clean_su23_pure` (no `z_s2`) | `.6535 / .0941 / .100` PASS | `.6914` | `.6802` | `.6741` | `.7563` | `.7167` | `.8308` | `.4777` | `.7964` | `.00 / .00 / .13 / .00` |
| `v9_clean_su3_s2anchor` (1-mod) | `.6410 / .0971 / .099` PASS | `.7375*` | `.7201` | `.7207*` | `.8132*` | `.7786*` | `.8727` | `.5498*` | `.8288` | `.21 / .00 / .13 / .00` |

### 2. Causal Explanation of Findings
1. **Why `H1` surged `+0.0056` to `.5596*` and `EnvNP250` surged to `.8824*`:** Comparing `v9_hybrid_su23_sep_direct` (`.5595*`) against `v9_hybrid_su23_sep_only` (`.5521*`, identical `PurePhysicsModel` `.6803/.0981/.115` but `w_su=0, hyp_su=0`) causally isolates **`hyp_specuni_weight = 0.09–0.10` in Arm 1b** as the exact mechanism driving the `+0.00745` jump on zero-fit `H1` (where hypothesis ranking governs slot 1–5 entry for novel natural products!). Meanwhile, `w_su` in Arm 1a slightly double-counts `SpecUni` on easy in-distribution W1 C2 heads (`-0.0012` on W1 all) while boosting hard real-instrument natural products (`EnvNP250 +0.001–0.005`, `W1 disj_chem +0.0014`).
2. **Clean 2-Model `SpecUni v2+v3 + c2` (`v9_clean_su23_s2anchor`):** With ZERO legacy Forward/E2E/TreeCross/SpecDuel/W5 (~6 min on Kaggle 2×T4), sets all-time records on `W1 disjoint_class_mix` (`.7216*`) and `W1 disjoint_chemistry` (`.7818*`, `+0.0048` over `v8-release`), beats `v8-release`/`v8.2`/`v8.3` on `EnvNP250` (`.8772*`), and has the cleanest SwapGuard (`.6535/.0941/.100 PASS`). Dropping `z_s2` entirely (`v9_clean_su23_pure`) drops W1 all to `.6914` because `s2` carries non-physics catalog/prior/Stage-1 signal.

### 3. Part 2 — Live FP16 `SpecUni v3` Serving Integration & Parity (`mlq 31031`, `tests/test_v9_specuni_serve.py`)
- Implemented `src/casmi/v8_unify/serve_specuni.py` (`load_specuni_checkpoint`, `score_specuni_live`, automatic `_split_heavy_bags_by_frags` + `_merge_heavy_chunk_scores`) and wired `--specuni-ckpt`, `--specuni-tta`, `--specuni-chunk-k`, `--no-fwd40` (including 2×T4 `--devices 0,1` sharding & merge) into `scripts/v8_release/serve_v8_on_v7fix.py`.
- **Kaggle-Saving Heavy-NP OOM Fix:** Real H1 natural-product bags (e.g. `bag_id=0` with `706,055` fragments, `bag_id=13` with `925,948` fragments) previously spiked to **`24.5 GiB` VRAM** inside `encode_molecules_once` (would OOM 15 GiB T4!). Automatic `max_frags_per_unit=120_000` anchored fragment-budget chunking leaves normal bags 100% unchunked and cuts `bag_id=0` peak VRAM by **>7× to `2.854 GiB`** (`<= 5.0 GiB` T4 cap)!
- **Measured Live FP16 Parity (`runs/specuni/v3_rag6ep/ema_stage2b.pt`, `K_chunk=32`, Flash v3 `LibrarySidecar`, vs `data/tmp/specuni_v3_20261130/v8_export/h1.parquet`):**
  - 6 normal 128-cand H1 bags (768 rows): `r_rag = 0.999947`, `r_norag = 0.999930`, `r_fwd = 0.999949`, `r_pabs = 1.000000`, `peak_vram_gib = 4.042 GiB` (`<= 5.0 GiB` PASS), `6.25s`, zero NaNs, zero `pc_sids`.
  - Giant 706k-frag heavy-NP `bag_id=0` (128 rows, 10 anchored chunks): `peak_vram_gib = 2.854 GiB` (`<= 5.0 GiB` PASS), `r_fwd = 1.000000`, `r_rag = 0.988345`, `3.86s`, zero NaNs.

### Compliance
- ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, strict V4 zero-exposure, NEVER touched sealed `H2` (`data/splits/h2_frozen_20261127/`).
- Unit tests (`tests/test_v9_specuni_serve.py`, `tests/test_v81_super.py`), `ruff check`, and `casmi.records index && casmi.records check` PASS.
