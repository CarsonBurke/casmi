---
date: 2026-11-27
line: codex-fwd-cascade
arm: v45-hybrid-dag
status: completed
result: "Mixed / do not replace flagship v4-cascade (96a851d7) standalone, but hits all-time best 4-engine W1 frontier (full+4 .60040, +0.00411 vs v4.0; 4e .45156), beats v4.0 on 4-engine NP500 (.64512) & frozen H1 (.25094 / s2+4 .51960), cleanest NP500 shortcuts ever (perm .09226, Spearman .1593), all-time best H1 Na+ (.17275, 2.25x Fwd-v2), and lifts W1 550-650 (+4.84 pp to 56.45%) & >=650 (+3.97 pp to 51.98%). Standalone trails v4.0 on W1 clean (66.63% vs 67.93%), W1 NP (60.14% vs 63.64%), H1 (.19731 vs .21624), NP500 (.58795 vs .59651), and W1 disj (.31272 vs .31537) because halving continuous-geo heads (4->2 at d_pair=128) starved <550 Da routing."
topics: forward-model, architecture, training-recipe, eval-protocol, speed
code: src/casmi/forward/cascade.py, src/casmi/forward/model.py, src/casmi/omni/structure.py, scripts/fwd_cascade/train.py, tests/test_forward_cascade.py
scratch: data/tmp/codex_fwd_v45_hybrid_dag_20261127
---

# Forward-v4.5-hybrid-dag: 2+2 Hybrid Exact 128-bit DAG + Continuous Geo Routing

## Prior Findings Cited

- `2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md` (`96a851d7`, flagship): Native BF16 `FragmentCascadeBlock` (`geo_q`/`geo_k` continuous overlap on all 4 heads, absolute `struct8`) + `NorMuon/AdamW`, strict zero-exposure V4 copy closure, 12 passes unweighted. W1 clean `67.93%`, W1 NP `63.64%`, NP500 K128 `.59651` (table `.59727`, `perm .0959`, `rho .2014`), H1 `.21624` (heavy `.08001`, Na `.12937`, Cl `.04050`), W1 `disjoint_1713` `.31537`, 4-eng OOF H1 `.25859` / W1 `.45122` / NP500 `.64336`.
- `2026-11-27_codex-fwd-cascade_heavy-audit.md` (`mlq 27622`): Proved V4 embargo removed `41.28%` of `>=650 Da` training owners; at equal nearest-train Morgan Tanimoto, `v4.0` already ties legacy `Fwd-v2` on `73%` of W1 clean (`70.99%` vs `71.74%`). Isolated the one genuine zero-exposure physics defect: `FragmentCascadeBlock`'s dense `geo_q`/`geo_k` degraded `>=550 Da` vs `v3.1`.
- `2026-11-27_codex-fwd-cascade_v44-exact-dag.md` (`8260e414`): Zero-atomic 4-head exact 128-bit DAG `mask_mod` (`score_mod=None`, `geo_q`/`geo_k` removed) broke the zero-exposure `W1 >=650 Da` wall (`52.78%`, `+4.76 pp` vs `v4.0`), hit best cascade `H1 heavy = .09439`, `H1 Na+ = .15476`, `H1 Cl- = .05435`, and ran in `708.5 s` (`68.2 ms/step`, `94%` GPU busy), while dropping `<550 Da` / `H1 <350` (`H1 .18029`). A 50/50 `v4.0 + v4.4` blend jumped `+.0185` on NP500 raw ik14 MRR@25 and `68.28%` on W1 clean.

## Treatment & Implementation (`aac0f025`, snapshot `9307eafd6dd0`, `dirty=false`)

- Merged `main` (`0bbef404`) cleanly into `codex-fwd-cascade`, inheriting `f55c1d93`'s `O(N)` SWAR popcount, chunked FFN, and Kaggle T4 SM75 `_packed_run_sdpa`.
- Implemented `frag_cascade_dag="hybrid"` in `src/casmi/forward/cascade.py`, `src/casmi/forward/model.py`, `src/casmi/omni/structure.py`, and `scripts/fwd_cascade/train.py` (`7,590,288` params, `58` NorMuon hidden matrices, `137` AdamW tensors):
  - **Heads 0 & 1:** exact 128-bit DAG `mask_mod` (`Head 0` = exact children `k <= q`, `Head 1` = exact parents `q <= k`, `score_mod=None`, zero `geo_q`/`geo_k`).
  - **Heads 2 & 3:** full-molecule `same_run` attention with continuous `v4.0` `geo_q`/`geo_k` (`Linear(72, 64, bias=False)` -> Heads 2 & 3 only, routed to NorMuon).
  - **Kaggle T4 SM75 / CPU fallback (`_packed_dag_sdpa`):** exact deterministic within-run DAG-masked SDPA packing `L <= 512` runs and looping `L > 512` runs individually (`<= ~225 MB` peak mask VRAM).
- Exact `v4.0` controls: absolute `struct8`, NO `SSMax`, `frag_cascade_modes=0`, 12 unweighted V4 positive passes (`1,601,698` scans/epoch, strict zero-exposure guard `d8a259944a26...`), `NorMuon + AdamW`, `PeakNoise`, `library=False`, `ce_missing=0.35`.
- Verified `strict=True` load compatibility across `v4.0`, `v4.2`, `v4.3`, `v4.4`, `11/11` `test_forward_cascade.py`, and `23/23` `cpujob` (`mlq 27690`) across `test_omni_cascade_e2e.py`, `test_forward_disc.py`, `test_forward_fragset_restore.py`, `test_forward_v3_train.py`.

## Compute & Telemetry Receipts (`2026-11-27`)

| Stage | mlq Job | Wall | Speed / Util | Peak VRAM (decl) | Peak Anon (decl) | Artifact / Receipt |
| --- | --- | --- | --- | --- | --- | --- |
| Profile (64 steps) | `27691` | `68 s` | `66.73 ms/step` p50 (`99.47%` warm busy) | `11.9 GiB` (`12.5`) | `3.03 GiB` (`6.5`) | `data/tmp/codex_fwd_v45_hybrid_dag_20261127/profile` |
| Fit (12 passes, 9,744 steps) | `27692` | `709 s` (`704.0 s` train) | **`67.38 ms/step` p50 (`94%` GPU busy)** | `11.9 GiB` (`12.5`) | `2.74 GiB` (`6.5`) | `runs/forward/v45-hybrid-dag/ema_fixed.pt` (`sha256: 080ef22fc6f1...`) |
| 5-panel Score | `27693` | `335 s` | `48%` GPU busy | `4.8 GiB` (`6.0`) | `3.8 GiB` (`6.5`) | `data/tmp/codex_fwd_v45_hybrid_dag_20261127/held-scores` |
| Held Report | `27694` | `8 s` | CPU `10 s` | `0.0 GiB` | `1.5 GiB` (`2.5`) | `data/tmp/codex_fwd_v45_hybrid_dag_20261127/held-report/report.json` |
| 4-Engine Frontier | `27695` | `18 s` | CPU `21 s` | `0.0 GiB` | `1.5 GiB` (`2.5`) | `data/tmp/codex_fwd_v45_hybrid_dag_20261127/frontier-report` |

## Held Gate Results Across All Forward Cascade Arms

| Metric | `v3.1` | `v4.0` (flagship) | `v4.2` | `v4.3` | `v4.4-dag` | **`v4.5-hybrid`** | Legacy `Fwd-v2` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| W1 clean (`1,548`) | `64.24%` | `67.93%` | `68.12%` | `67.28%` | `67.51%` | `66.63%` | `70.22%` |
| W1 NP (`143`) | `50.35%` | **`63.64%`** | `61.54%` | `60.84%` | `58.74%` | `60.14%` | `66.43%` |
| W1 Pub (`851`) | `59.64%` | **`62.16%`** | `61.81%` | `61.10%` | `58.99%` | `60.58%` | `65.45%` |
| W1 E180 (`554`) | `74.91%` | `77.80%` | `79.60%` | `78.43%` | `75.81%` | `77.62%` | `78.52%` |
| W1 `<350 Da` (`831`) | `67.51%` | `71.48%` | `72.44%` | `70.76%` | `71.84%` | `70.28%` | `71.36%` |
| W1 `350-550 Da` (`529`) | `63.14%` | **`69.00%`** | `67.49%` | `67.86%` | `66.45%` | `65.60%` | `71.46%` |
| W1 `550-650 Da` (`62`) | `61.29%` | `51.61%` | `54.84%` | `59.68%` | `48.39%` | **`56.45%`** (`+4.84 pp` vs v4.0) | `61.29%` |
| W1 `>=650 Da` (`126`) | `48.81%` | `48.02%` | `48.81%` | `45.63%` | **`52.78%`** | **`51.98%`** (`+3.97 pp` vs v4.0) | `61.90%` |
| W1 `[M+Cl]-` (`17`) | `64.71%` | `52.94%` | `52.94%` | `58.82%` | `52.94%` | **`64.71%`** (`+11.77 pp` vs v4.0) | `58.82%` |
| H1 all (`154`) | `.20295` | **`.21624`** | `.18133` | `.17933` | `.18029` | `.19731` | `.16695` |
| H1 `<350` (`55`) | `.28964` | **`.32824`** | — | — | `.23874` | `.26023` | — |
| H1 `350-550` (`50`) | `.20876` | `.22656` | — | — | `.20015` | **`.24157`** (`+.0150` vs v4.0) | — |
| H1 heavy `>=550` (`49`) | `.09971` | `.08001` | `.08839` | `.08650` | **`.09439`** | `.08151` | `.03581` |
| H1 `Na+` (`21`) | `.12205` | `.12942` | `.14075` | `.12174` | `.15476` | **`.17275`** (all-time best, `2.25x` v2) | `.07693` |
| H1 `Cl-` (`10`) | `.06000` | `.04048` | `.03200` | `.03571` | `.05435` | `.03750` | `.02500` |
| NP500 K128 (`500`) | `.57800` | `.59651` | `.59217` | **`.59726`** | `.59392` | `.58795` | — |
| NP500 table (`500`) | `.57976` | `.59727` | `.59472` | **`.60050`** | `.59348` | `.59064` | — |
| NP500 `table_perm` (`<=.100`) | `.0944` | `.0959` | `.0918` | `.0943` | `.0938` | **`.09226`** (PASS, lowest) | — |
| NP500 `Spearman` (`<=.25`) | `.207` | `.2014` | `.190` | `.1784` | `.195` | **`.1593`** (PASS, cleanest ever) | — |
| W1 `disjoint_1713` | `.28339` | `.31537` | `.31484` | **`.31743`** | `.30764` | `.31272` | — |
| **4-eng OOF NP500** | `.63954` | `.64336` | **`.65234`** | `.64018` | `.63791` | **`.64512`** (`+.00176` vs v4.0) | — |
| **4-eng OOF W1 disj** | `.44617` | `.45122` | `.45072` | `.45055` | `.45021` | **`.45156`** (all-time best) | — |
| **W1 `full+four` (refit / frz)** | `.59645` | `.59629` / `.59686` | `.59788` / `.59658` | `.59856` / `.59691` | `.59723` / `.59683` | **`.60040` / `.59769`** (all-time best!) | — |
| **4-eng OOF H1 (refit / frz)** | `.22750` | **`.25859`** / `.25072` | `.22720` / `.23933` | **`.26003`** / `.24168` | `.23585` / `.24259` | `.23112` / **`.25094`** (frz best) | — |
| **H1 `s2+four` (frz)** | `.51453` | `.51722` | `.51381` | `.52063` | `.51489` | **`.51960`** (`+.00238` vs v4.0, sig) | — |

## Complementarity Blends (Zero-Extra-Training Diagnostic)

- **W1 clean (`1,548`):** `v4.0 = 67.93%`, `v4.4 = 67.51%`, `v4.5 = 66.63%` -> `v4.0 + v4.4 = 68.28%`, `v4.0 + v4.5 = 67.93%`, `v4.0 + v4.4 + v4.5 = 68.15%` (and **`>=650 Da = 53.57%`**, `+5.55 pp` over `v4.0`).
- **NP500-k128 raw ik14 MRR@25:** `v4.0 = .52605`, `v4.4 = .52674`, `v4.5 = .51738` -> **`v4.0 + v4.4 = .54456` (`+.01851`)**, **`v4.0 + v4.5 = .53855` (`+.01250`)**, `v4.4 + v4.5 = .52727`, `v4.0 + v4.4 + v4.5 = .53782`.
- **H1-k128 raw ik14 MRR@25:** `v4.0 = .19081`, `v4.4 = .16486`, `v4.5 = .16991` -> `v4.0 + v4.4 = .18505`, `v4.0 + v4.5 = .18142`, `v4.0 + v4.4 + v4.5 = .19033`.

## Verdict & Mechanistic Explanation

1. **Verdict: Do NOT replace `Forward-v4-cascade` (`v4.0`, `96a851d7`) as the standalone flagship Forward model.** Keep `v4.0` as the single-model flagship, keep `aac0f025` (including the Kaggle T4 SM75 `_packed_dag_sdpa` fallback and `"hybrid"` mode) merged cleanly on `main`, and note `v4.5-hybrid-dag` (`runs/forward/v45-hybrid-dag/ema_fixed.pt`) + `v4.4-exact-dag` (`runs/forward/v44-exact-dag/ema_fixed.pt`) as genuinely orthogonal multi-engine/blend assets.
2. **Why `2+2` hard head-splitting underperformed `4+0` (`v4.0`) standalone:**
   - At `d_pair=128, frag_heads=4` (`hd=32`), halving continuous `geo_q`/`geo_k` capacity from 4 heads (128 dims) to 2 heads (64 dims) hurt `<550 Da` (`W1 350-550 -3.40 pp`, `W1 100-256 frags -5.26 pp`, `W1 NP -3.50 pp`, `H1 <350 -.0680`), proving small/medium fragmentation needs multi-head continuous partial-overlap routing.
   - Simultaneously, keeping `u * 0.25` active on Heads 2 & 3 prevented full heavy-molecule isolation (`NP500 >=650` dropped to `.58726` vs `v4.4 .61645`, `H1 heavy` stayed at `.08151` vs `v4.4 .09439`), though W1 `550-650` (`+4.84 pp`) and `>=650` (`+3.97 pp`) both jumped cleanly over `v4.0`.
3. **Why `v4.5-hybrid-dag` STILL wins 4-engine W1 (`full+4 = .60040`), NP500 (`.64512`), and frozen H1 (`.25094` / `s2+4 = .51960`):**
   - Its cleanest-ever NP500 right-vs-perm Spearman (`.1593` vs `v4.0 .2014`) and lowest `table_perm` (`.09226`) mean less shared shortcut correlation with the other three engines, delivering stronger marginal signal in ensemble fusion (and `H1 Na+ = .17275`, `2.25x` legacy `Fwd-v2`).
4. **Implication for future ceiling work:** Combining exact DAG ancestry with continuous partial-overlap routing inside a single model cannot simply cannibalize 2 of 4 heads at `d_pair=128`; either widen cascade heads (`frag_heads=8` at `d_pair=256`, giving 4 DAG + 4 continuous heads) OR keep `v4.0` + `v4.4`/`v4.5` as complementary multi-model forward features in Stage 2 (`v4.0 + v4.4` already gives `+.0185` on NP500 and `68.28%` on W1 clean).
