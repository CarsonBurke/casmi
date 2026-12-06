---
date: 2026-12-06
line: specworld
arm: znp-frag-partial-test
status: completed
result: "NO-GO for zero-training partial-graph completion on GC v4 (strict fixed-budget 4-arm z_np 204q test, 0 leaks, 0 NIST, 0 H2): DOUBLE BOTTLENECK — (1) Arm 1 Oracle (40-65% truth partial anchors) unlocks 4x-6x on strict v4clean <550 Da (raw 2->12 [+10, CI +4..+17, +11 gained], SU@24/32 2->8 [+6, CI +1..+12, +7 gained]) and +3 SU@24 (+7 raw) net-new on masked (union 38->41 SU@24, 38->45 raw), YET solves only 12-13/157 formula-covered queries and 0/80 heavy >=550 Da (vs Arm 0 17/80 masked, 1/80 v4clean; 2-frag disjoint hit only 1/378 jobs), proving GC v4 decoder completion fails on 40-65% heavy graphs; (2) Arm 2 Blind Multi-Donor Fragment-Posterior (mean 3.92 families/slot, SpecDelta conserved/NL + WL consensus) gets 0 net-new keys everywhere (masked raw=2 SU@24=2 [gained=[], -36 vs Arm 0, vs Arm 2-Wrong 0 SU@24 / 1 raw on matched 199]; v4clean 0/204 vs Arm 2-Wrong 0/204), proving blind zero-training fragment selection also fails."
topics: generation, writer, c3-absent-truth, eval-protocol
parent: 2026-12-06_specworld_gc-fh-posterior-top5.md
scratch: data/tmp/znp_frag_partial_test_20261206/
---

## 2026-12-06: Fast Zero-Training Deciding Test for Fragment-Posterior Partial-Graph Completion on `z_np` (`204q`)

### Prior findings cited (`casmi.records find`)
- `docs/ideas/fragment-posterior-graph-completion.md`: Claim to infer alternative overlapping subgraphs from observed product ions and complete a molecular graph jointly with its precursor formula. Five earlier `2026-11-28` local-rule probes had `Failure locus: inputs` (hard complementary cuts / weak-ion locality / mandatory exact measured-anchor had sparse coverage).
- `docs/experiments/2026-11-28_ideate-reach_far-loss-attribution.md`: On 109 certified-far `z_np` residuals, 9 lack formula prompt, 97 have correct prompt but zero exact samples, 3 sample exact keys lost at K48.
- `docs/experiments/2026-12-05_specworld_graph-completion-v4-wrong-core.md` & `docs/experiments/2026-12-06_specworld_gc-fh-posterior-top5.md`: Live-FP16 `GC v4` (`runs/specworld/gc_real_distill_v4/best.pt`) with blind `FH Top-2` hits `39/204` (`19H` `>=500 Da`, `0` `empty_only`) on `masked` `z_np` and `2/204` (`1H`, `0` `empty_only`) on `v4clean` `z_np`. Expanding to posterior-weighted `FH Top-5` added `+0` net hits because missing queries lack whole-donor cores or fail in fixed-budget single-donor completion.

### Question & Deciding-Test Design (Zero Training, Strictly Fixed Draw Budget)
Can overlapping partial graphs selected from multiple donor families' cached spectral/fragment evidence unlock net-new exact canonical keys on `z_np` (`204q`, `masked` and `v4clean`) at **strictly equal per-`(qid, fi)` draw budget** where single whole-donor starts (`GC v4`) fail (`0/204 empty_only`, `39/204` masked, `2/204` v4clean)?

All 4 arms share the frozen blind `FH Top-2` formula menu (`data/tmp/modular_np_v2_20261204/fh_blind_454q.parquet`), frozen live-FP16 `GC v4` (`runs/specworld/gc_real_distill_v4/best.pt`, `cfg_scales=(0.5, 0.0)`, `rounds=12`, seed `20261205`), identical per-`(qid, fi)` donor + empty draw budgets, and identical `SpecUni v29` equal-evidence rerank (`@24` and `@32`):
- **Arm 0 (`arm0_control`)**: Current `GC v4` whole-donor starts (`gc_serve.plan_gc_query_jobs`, `top_k=8`).
- **Arm 1 (`arm1_oracle`)**: Diagnostic Oracle Upper Bound — topology-correct partial graphs (1-fragment cores + 2-fragment disjoint pairs) strictly covering `40–65%` of the truth's heavy atoms with open attachments. *Deciding gate: if Arm 1 cannot add net-new exact keys over Arm 0 at fixed draw budget, the bottleneck is `GC v4`'s decoder completion, not donor selection.*
- **Arm 2 (`arm2_blind`)**: Strictly blind Multi-Donor Fragment-Posterior Partial Graphs — clusters `top_k=24` `SpecEmbed-v3` donors (`library_open_v2` + `DistillStore`, strictly V4+H2-clean / per-query truth-masked, 0 leaks) into up to 8 distinct structural families (Morgan2 Tanimoto `< 0.50`), computes `SpecDelta`-style conserved product-ion & neutral-loss peak support from cached donor spectra (`library_open_v2/spectra_store` real peaks + `distill_coconut_lotus_fwd5_v4clean` forward peaks), builds a cross-family WL-1/WL-2 atom-environment consensus map, and selects 2–4 competing overlapping partial graphs.
- **Arm 2-Wrong (`arm2_wrong`)**: Acquisition-matched wrong-spectrum control (`build_acquisition_matched_derangement`, `199/204` matched) applied end-to-end (retrieval, fragment-posterior selection, `GC v4` decode, and `SpecUni` rerank) to verify any blind gain is genuine spectral conditioning, not static scaffold prior.

### Pre-Run Predictions
1. **Arm 1 (`arm1_oracle`) vs Arm 0 (`arm0_control`)**: On `masked` `z_np`, Arm 1 adds `+8` to `+25` net-new exact keys at `SU@24` / `SU@32` (reaching `~47–64/204`, with `+4..+12` on `v4clean` over `2/204`), mostly on small/medium molecules (`<550 Da`) and 1-fragment cores, while heavy `>=550 Da` completion from 40–65% partial anchors remains much harder (`+1..+5` net hits).
2. **Arm 2 (`arm2_blind`) vs Arm 0 (`arm0_control`)**: On `masked` `z_np`, Arm 2 is lower standalone than Arm 0 on close single-donor analogs (where whole-donor `86%` pruning beats `40–75%` partial graphs), so standalone net delta is predicted `-12` to `-3`, while still recovering `+1` to `+4` net-new keys (`gained_qids`) on multi-family / wrong-core misses; on `v4clean` `z_np` (where single whole-donors fail at `2/204`), Arm 2 is predicted `0` to `+3` net hits.
3. **Arm 2 (`arm2_blind`) vs Arm 2-Wrong (`arm2_wrong`)**: On the `199` acquisition-matched queries, Arm 2 beats Arm 2-Wrong strongly (`>= 5x` hit ratio, `arm2_wrong <= 2/199`), confirming genuine spectral conditioning.

### Analytic Compute & Memory Budget
- **Phase 1 (`gpu_retrieve`, GPU `SpecEmbed-v3`)**: 204 `z_np` x 2 spectrum views (`Rret`/`Wret`) x 2 regimes. Analytic floor ~3 GPU-s; predicted wall 15–35 s, peak VRAM `<= 4 GiB`, anon `<= 4 GiB` (`--memory 6G --vram 6`, `--time-limit 120`).
- **Phase 2 (`cpu_plan`, `cpujob --threads 4 --mem 6G`)**: Cached donor spectrum load (`~3k` unique SMILES) + 4-arm job planning (`204q x 2` regimes). Analytic floor ~30 CPU-s; predicted wall 45–120 s, peak RSS `<= 2.5 GiB`.
- **Phase 3 (`gpu_decode`, GPU `GC v4` FP16)**:
  - Stage 1 (`arm0_control,arm1_oracle` x 2 regimes): `~100k` draws total. Analytic floor ~110 GPU-s on 5090; predicted wall 300–650 s, peak VRAM `<= 1.0 GiB`, anon `<= 4 GiB` (`--memory 6G --vram 4`, `--time-limit 900`).
  - Stage 2 (`arm2_blind,arm2_wrong` x 2 regimes, run if Stage 1 Oracle passes): `~100k` draws total, same budget (`--memory 6G --vram 4`, `--time-limit 900`).
- **Phase 4 (`cpu_render`, `cpujob --threads 4 --mem 6G`)**: ~`25k–45k` unique graphs/stage; predicted wall 150–350 s, peak RSS `<= 3.5 GiB`.
- **Phase 5 (`gpu_rerank`, GPU `SpecUni v29`)**: ~`25k–45k` unique `(qid, smi)` pairs/stage; predicted wall 90–180 s, peak VRAM `<= 4 GiB`, anon `<= 5 GiB` (`--memory 6G --vram 6`, `--time-limit 400`).

### 2026-12-06 · Measured Results & 3-Way Deciding Verdict

All 4 arms completed cleanly at **exact per-`(qid, fi)` draw-budget parity** (`25,593` draws/arm on `masked`, `24,685` draws/arm on `v4clean`, `99.77–99.78%` RDKit validity, `0` embargo/truth leaks in `arm0_control`, `arm2_blind`, `arm2_wrong`, `0` NIST, `0` H2).

#### 1. Paired 4-Arm Exact-Key Hit Table on `z_np` (`204q`, `157/204` truth formula in blind `FH Top-2`)

| Regime | Arm | Total Draws | Valid Rate | Raw Hits (`empty_only`) | `SU@24` (`H>=550` / `H>=500`) | `SU@32` (`H>=550`) | `Native@24` | Delta vs Arm 0 (`SU@24`, 95% CI) | Gained / Lost (`SU@24`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `masked` | `arm0_control` (`GC v4` whole-donor) | 25,593 | 0.99781 | 38 (0) | 38 (17 / 17) | 38 (17) | 35 | — | — |
| `masked` | `arm1_oracle` (`40–65%` truth partial) | 25,593 | 0.99781 | 13 (0) | 9 (0 / 1) | 9 (0) | 10 | `-29` `[-40.0, -18.0]` | `+3` / `-32` (union `41`; raw `+7`, union `45`) |
| `masked` | `arm2_blind` (multi-donor frag-post) | 25,593 | 0.99781 | 2 (0) | 2 (0 / 0) | 2 (0) | 1 | `-36` `[-47.0, -26.0]` | `+0` / `-36` (union `38`) |
| `masked` | `arm2_wrong` (closed-Kuhn acq-matched) | 25,593 | 0.99781 | 1 (0) | 0 (0 / 0) | 0 (0) | 0 | `-38` `[-49.0, -27.0]` | `+0` / `-38` |
| `v4clean` | `arm0_control` (`GC v4` whole-donor) | 24,685 | 0.99773 | 2 (0) | 2 (1 / 1) | 2 (1) | 2 | — | — |
| `v4clean` | `arm1_oracle` (`40–65%` truth partial) | 24,685 | 0.99773 | 12 (0) | 8 (0 / 1) | 8 (0) | 10 | `+6` `[+1.0, +12.0]` | `+7` / `-1` (union `9`; raw `+11`, union `13`) |
| `v4clean` | `arm2_blind` (multi-donor frag-post) | 24,685 | 0.99773 | 0 (0) | 0 (0 / 0) | 0 (0) | 0 | `-2` `[-5.0, 0.0]` | `+0` / `-2` (union `2`) |
| `v4clean` | `arm2_wrong` (closed-Kuhn acq-matched) | 24,685 | 0.99773 | 0 (0) | 0 (0 / 0) | 0 (0) | 0 | `-2` `[-5.0, 0.0]` | `+0` / `-2` |

- **Acquisition-matched wrong-spectrum control (`199/204` matched under `build_acquisition_matched_derangement`)**:
  - `masked`: `arm2_blind` vs `arm2_wrong` = `2 vs 0` at `SU@24`/`SU@32` (`+2`, 95% CI `[0.0, 5.0]`), `2 vs 1` raw (`+1`, CI `[-2.0, 5.0]`; the 1 wrong-spectrum raw hit `QID 267414` came from a fallback `fb_donor_partial_cross` slot and was eliminated by `SpecUni`).
  - `v4clean`: `0 vs 0` (`delta=0`, CI `[0.0, 0.0]`).

#### 2. Forensic Diagnosis & 3-Way Deciding Verdict (**DOUBLE BOTTLENECK -> NO-GO on Zero-Training Partial-Graph Completion with `GC v4`**)
1. **Decoder Completion Bottleneck (Arm 1 Oracle):**
   - On strict `v4clean` `<550 Da` molecules, topology-correct `40–65%` truth partial graphs DO unlock a real 4x–6x jump (`raw 2 -> 12/204`, `SU@24/32 2 -> 8/204`, `+7` net-new `SU@24` QIDs `[74323, 86462, 169686, 215456, 239480, 240985, 269125]` with masses `235–510 Da`), and on `masked` they add `+3` net-new `SU@24` (`[215574, 239480, 240985]`, `+7` raw).
   - **HOWEVER**, even with Oracle `40–65%` truth subgraphs, `GC v4` solves ONLY `12–13 / 157` (`7.6–8.3%`) of formula-covered `z_np` queries raw (`8–9/157 = 5.1–5.7%` at `SU@24`) and **`0 / 80` (`0.0%`)** of heavy `>=550 Da` molecules (losing all `17/17` heavy `masked` hits and `1/1` heavy `v4clean` hit `QID 226191` from `arm0_control`). Only `1` hit came from `oracle_2frag_disjoint` across `378` 2-fragment disjoint jobs (`10–11` came from `oracle_1frag_cut`). `GC v4` was trained primarily on high-keep single cores and cannot reliably assemble the remaining 35–60% of heavy natural products at fixed draw budget.
2. **Blind Fragment Retrieval / Selection Bottleneck (Arm 2 Blind):**
   - Even on the `<550 Da` `v4clean` queries where Oracle `40–65%` partial graphs succeed, zero-training blind multi-donor fragment-posterior selection (`SpecEmbed-v3` top-24 clustered to `mean 3.92` distinct families/slot + `SpecDelta` conserved/NL peaks + cross-family WL consensus) recovered **`0` net-new keys** (`masked`: `2/204` both already in `arm0_control`; `v4clean`: `0/204`).
   - Pruning close `masked` donors down from `~86%` to `40–75%` destroyed `arm0_control`'s `38 -> 2` whole-donor completion rate without compensating via multi-family fragments.
3. **Decision**: **NO-GO** on zero-training heuristic multi-donor partial-graph selection on top of `GC v4`. Unlocking `z_np` absent-truth reach via partial graphs requires **BOTH** (a) a decoder trained specifically for 40–65% / multi-fragment heavy-molecule completion (`>=550 Da`), and (b) a learned spectrum-to-subgraph posterior model rather than heuristic peak-mass matching over `SpecEmbed-v3` donors.

#### 3. Measured Compute & Memory Peaks
- `gpu_retrieve` (`33538`, GPU): `peak VRAM 0.80 GiB`, `anon 2.3 GiB`.
- `cpu_plan` (`33560`, 2 CPUs): `peak anon 1.1 GiB`, `CPU peak 1.00`.
- `gpu_decode` (`33561`, `33571`, `33579`, `33580`, GPU FP16): `172–384 s/arm` (`67–143 dr/s`), `peak VRAM 5.25 GiB`, `anon 1.9–2.0 GiB`.
- `cpu_render` (`33575` Stage 1 `48,864` graphs: `700.5 s`, `2745.5 CPU-s`, `anon 3.41 GiB`; `33581` Stage 2 `70,869` graphs: `1005.5 s`, `3953.3 CPU-s`, `anon 3.64 GiB`).
- `gpu_rerank` (`33576` Stage 1 GPU: `anon 5.4 GiB`; `33598` Stage 2 exact `--hits-only-rerank` CPU: `31.5 s`, `anon 5.81 GiB`).

Failure locus: both decoder completion (0/80 heavy >=550 Da even with Oracle 40-65% truth anchors) and blind fragment retrieval (0 net-new keys in zero-training multi-donor fragment-posterior).

Cited receipts: [report_frag_partial.json](../../data/tmp/znp_frag_partial_test_20261206/report_frag_partial.json) · [plan_summary.json](../../data/tmp/znp_frag_partial_test_20261206/plan_summary.json).
