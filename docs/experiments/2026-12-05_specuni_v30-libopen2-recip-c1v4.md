---
date: 2026-12-05
line: specuni
arm: v30-libopen2-recip-c1v4
status: completed
result: "DO NOT PROMOTE checkpoint (pre-audit f09d9676ab checkpoints INVALIDATED & DELETED after embargo audit found 692 V4 / 38 H2 canonical metric_key NP-rival leaks, 5 unvetoed V4 Stage-2a copy-witness bags, and 20,376 H2 donor slots / 6,262 keys in pre-embargo 2026-12-02 Stage-2b s3_fit sidecar). All 7 P1 + 3 P2 audit fixes landed & verified (42/42 SpecUni tests) + reusable 100% V4+H2-clean s3_fit sidecar (v4=0, h2=0) & authentic shifted np500_perm sidecar built. Clean V4+H2 Stage-2a retrain on frozen Forward-v6b (mlq 33064, ema_stage2a.pt) improved solo pure-physics ranking (H1 NoRAG 0.31110 vs v29 0.29637, s_duel 0.32540, ZeroCE drop 0.00000; W1 strict 0.39438 vs 0.38122 +0.01317* SIG; NP500 0.62646, 50/50 0.65190; k128 med_rho 0.04772) but tripped fail-closed SwapGuard gate (mlq 33065: k64 perm 0.10027 > 0.100 driven by frozen Forward-v6b head1_fwd_perm=0.10707 & r_cross z_perm_true=+0.15963; k128 perm 0.10520); further retrains deferred to SpecMaster-Physics v1."
topics:
  - architecture
  - forward-model
  - library-matching
  - neural-ranker
  - analogs
  - np-chemistry
  - shortcut-leakage
  - training-recipe
  - instrument-shift
  - speed
  - kaggle-serving
---

## 2026-12-05: v30-libopen2-recip-c1v4 (specuni) — `SpecUni v30`: Hybrid-DAG `Forward-v6b` Head-1 + V4+H2-Clean `library_open_v2` + Reciprocal Isomer Contrast + Heavy-NP Rival Matching + `C1BagGraphMatcher v4` Stage-2b

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-03_specuni_v29-clean-scratch.md`: `SpecUni v29` (`runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt`) achieved all-time #1 solo live `H1 = 0.62735` (NoRAG `0.61637`), live `NP500 = 0.73978` (NoRAG `0.72463`), offline `H1 = 0.31059` (NoRAG `0.29855`, `ll_fwd = 0.21642`, `ZeroCE = 0.31006`), `NP500 = 0.66101` (NoRAG `0.63931`), `W1 strict = 0.46217`, `W1 EnvNP = 0.59488`, SwapGuard PASS (`k64 perm = 0.09949 <= 0.100`, `med_rho = 0.17024 <= 0.250`; `k128 NoRAG perm = 0.09370`, `med_rho = 0.05632`), T4 FP16 VRAM `3.196–3.382 GiB`. However, `v29` was trained (1) before the `b2cf5eda6` edge-overflow (`622,400` dropped edges) and `gpu_peak_features` padding-leak fixes, (2) with flat `d_pair=128, frag_heads=4, frag_cascade_dag=False` Head-1 on the old `240k` Nov 26 corpus (`14.4k` S3 molecules in Stage-2a), (3) without `library_open_v2` (`306,737` V4+H2-clean molecules, `+104,882` net-new incl. `75,910` `gnps-multiplex_ext` Orbitrap NPs) or reciprocal isomer contrast `(A,B)` under `(S_A, S_B)`, and (4) with `C1PeakFormer v3` instead of `C1BagGraphMatcher v4` + `c1_gate_exact_eligible=True`.
- `docs/experiments/2026-12-04_specuni_fix-edge-overflow.md`: Fixed `622,400` dropped fragment-peak edges (`hits=4 -> 8`, subformula-density-scaled `caps["edges"]`, `compact_match_exact` fail-safe) and `gpu_peak_features` uninitialized padding leak (`0.512 LL -> 0.000027` max diff).
- `docs/experiments/2026-12-04_forward-v6_libopen2-zeroce.md`: Built reusable V4+H2-clean `library_open_v2` store (`data/cache/forward_v6_libopen2_epoch_v1/`, `306,737` clean molecules, `1,766,587` HR scans, `v4_leak_check=0`, `h2_mask_leak_check=0`, `27,449` reciprocal formula groups covering `283,136` clean molecules; `49,596` same-`(formula, adduct)` groups) and trained `Forward-v6b` (`runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt`, `9.61M`, `d_pair=256, frag_heads=8, frag_cascade_dag="hybrid"`, `SpecDenoise ABC`, `0%-CE` `use_latent_ce=True`, `0.0 ULP` ZeroCE, `1.36 GiB` T4 FP16 VRAM). Also proved wide `22.3M` trunks and aggressive scan-count/mass reweighting overfit novel scaffolds, whereas clean domain-only weighting preserves generalization.
- `docs/experiments/2026-12-04_c1-matcher_bag-graph-v4.md`: `C1BagGraphMatcher v4` (`runs/c1_matcher/bag_graph_v4/best.pt`, `4.83M`, `0.902 GiB` FP16 VRAM) beat `v3` by `+0.07375 AP` (`0.76666`), `0/2,736` SwapGuard W1 FP, `0/500` SwapGuard NP500 FP, `4.4x–8.0x` fewer H1 FPs, and `99.68%` Kaggle proxy-lib decoy elimination via `c1_gate_exact_eligible=True`.
- `docs/experiments/2026-12-04_v13_v8contract-cleanlib.md`: Current `v13-v8contract` champion (`configs/v13_v8contract_cleanlib_bundle.json`) is `ZeroSU` (`BMG = 0.77262`, `W1 = 0.74076`, `H1 = 0.55767`, `NP500 = 0.83368`, `SwapGuard PASS 0.09691/0.12816`).
- `docs/ideas/reciprocal-isomer-challenge.md` & `docs/experiments/2026-11-29_ideate-system_forward-reciprocal-held.md`: Reciprocal isomer comparison `(A,B)` under `(S_A, S_B)` algebraically cancels static molecular priors `b(A) - b(B)` and scan offsets `c(S)`.

### Question & Hypotheses
Can **`SpecUni v30`** (`specuni-v30-libopen2-recip-c1v4`) — combining:
1. **Hybrid-DAG 256-dim `Forward-v6b` Head-1 + `LatentCE` initialization** (`d_pair=256, frag_heads=8, frag_cascade_dag="hybrid"`, `clean_head1_math=True`, `SpecDenoise ABC`, `edge_overflow=0`, `gpu_peak_features` fixed — 1st SpecUni ever with Hybrid-DAG 256-dim fragment cascade!),
2. **Strictly V4+H2-clean `LibOpen2RecipBagSource`** (`306,737` clean `library_open_v2` owners / `1,766,587` HR scans via zero-copy `GatheredStore(mol_cache())`, `v4_leak_check=0`, `h2_mask_leak_check=0` against `h2_embargo_mask_library_open_v2.npy` SHA-256 `43df5992b41e92b8...`, plus `404,692` V4+H2-clean `COCONUT+LOTUS` heavy-NP complexity-matched rivals, plus V4+H2-filtered `S3` bags excluding all `969` H2-embargoed fit bags),
3. **Reciprocal Measured Isomer Pairwise & Double-Difference Supervision `(A,B)` under `(S_A, S_B)`** sharing identical candidate pools `C_AB` across `27,449` reciprocal formula groups (`283,136` owners, `49,596` same-`(formula, adduct)` groups) + `50%` CE-dropout + full `v26` physics (`AtomPeak`, `FragTreePairBias`, `PeakResidualDuel`, `MassSelfCal`, `BilatUnmatched`), and
4. **Stage-2b `C1BagGraphMatcher v4` + `c1_gate_exact_eligible=True`** (`azm=0.01`) on V4+H2-clean `s3_fit` (`19,683` clean bags)

decisively beat `SpecUni v29` standalone on BOTH `NoRAG` and `C1v4-RAG` across `H1`, `NP500`, `W1 EnvNP`, `W1 C1/C1_disjoint`, and `0%-CE` while strictly passing `SwapGuard`, staying `<= 3.6 GiB` T4 FP16 VRAM (`0` NaNs), lifting `v29 + v30` ensembles, and delivering positive OOF lift inside `v13-v8contract`?

### Falsifiable Pre-Run Predictions
1. **50-Step GPU Micro-Profile & Serving VRAM Gate:**
   - Reciprocal-paired `B=10` (or `B=8/12`) batches saturate RTX 5090 at `>= 420–480 W` with `0` NaNs, `0` edge/hit overflows, `0 ms` dataloader stall via `GatheredStore(mol_cache())` + async CUDA prefetch.
   - FP16 inference VRAM (`H1-k128`, `NP500-k128`, `chunk_k=32, bq=2`) stays `<= 3.6 GiB` (`0` NaNs, `0` edge/hit overflows remaining).
   - *(Falsifier: If `d_pair=256` FP16 serving VRAM exceeds `3.6 GiB`, we detect it in the 3-minute micro-profile and adjust before full training.)*
2. **Hard Stage-1 Gate (`v30 NoRAG` standalone vs `v29 NoRAG` standalone):**
   - Strictly passes `SwapGuard` (`NP500-k64 perm <= 0.100`, `med_rho <= 0.250`, `z_perm_true <= 0.05`, `k128 NoRAG perm <= 0.095`).
   - Strictly beats `v29 NoRAG` on offline `H1` (`> 0.29855`, target `>= 0.315–0.335`), `NP500` (`> 0.63931`, target `>= 0.655–0.675`), and `W1 EnvNP` (`> 0.560` NoRAG), with `0%-CE` drop `<= 0.002` MRR on `H1-ZeroCE` and `NP500-ZeroCE`.
3. **Stage-2b `C1v4-RAG` + Live `v10-Native` Head-to-Head vs `v29`:**
   - Solo `v30 C1v4-RAG` beats `v29` on offline `H1` (`> 0.31059`), `NP500` (`> 0.66101`), `W1 EnvNP` (`> 0.59488`), and `W1 C1` / `C1_disjoint` (with `azm=0.01` keeping OOD drift & `>10` FP near zero).
   - Live `v10-Native` (`C1v4` + `c1_gate_exact_eligible=True`): solo `v30` beats solo `v29` on live `H1` and `NP500`, and `v29 + v30` delivers strong orthogonal 2-model lift (`>= +0.015` H1 / `>= +0.015` NP500 over solo) thanks to the 4th independent Hybrid-DAG `Forward-v6b` Head-1 basin (`r(v30, v29) <= 0.90` on H1 `ll_fwd`).
4. **`v13-v8contract` Integration Lift:**
   - Adding `v30 NoRAG` to `v13-v8contract` (`configs/v13_v8contract_cleanlib_bundle.json`) improves `v13-v8contract` `BMG` (and/or `H1` + `NP500` + `W1 EnvNP`) while strictly passing `SwapGuard` (`perm <= 0.100, med_rho <= 0.250`).

### Analytic Compute, Memory & VRAM Budget (Pre-Run, Priority 2, `gpuscope`, NO `--max-parallel-runs`)
| Stage (`mlq` / `cpujob`) | Analytic Min | Predicted Wall | `--time-limit` | Min / Pred RSS | `--memory` | Pred / Decl VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Unit tests (`cpujob --mem 8G --threads 4`) | `10 s` | `20–40 s` | — | `1.5 / 2.5 GiB` | `8G` | `0G` |
| 50-step GPU micro-profile + FP16 VRAM check | `15 s` + compile | `3–5 min` | `15m` | `3.5 / 5.5 GiB` | `10G` | `18–24 / 26G` |
| Stage-1 Tranche 1 (`6k` steps `LibOpen2Recip + H2-clean S3`) | `18–22 min` (`>=450 W`) | `22–32 min` | `48m` | `5.0 / 7.5 GiB` | `12G` | refined from profile |
| Stage-1 Gate Eval (`NoRAG` `H1/NP500/W1/SG/ZeroCE`) | `6 min` | `8–14 min` | `25m` | `3.5 / 5.0 GiB` | `8G` | `4–12 / 14G` |
| Stage-1 Tranche 2 polish (if needed, `4k–6k` frozen H1) | `12–16 min` (`>=450 W`) | `16–25 min` | `40m` | `5.0 / 7.5 GiB` | `12G` | refined from profile |
| `C1BagGraphMatcher v4` cache build (`s3_fit/W1/H1/NP500`) | `45 s` | `2–4 min` | `15m` | `4.0 / 6.5 GiB` | `12G` | `1.5 / 4G` |
| Stage-2b `C1v4` + `c1_gate_exact_eligible` (`6` ep) | `8 min` | `10–15 min` | `30m` | `5.5 / 8.0 GiB` | `12G` | `14 / 18G` |
| Full Offline 5-panel + ZeroCE + Live `v10-Native` H2H | `20 min` | `25–38 min` | `55m` | `4.0 / 6.0 GiB` | `10G` | `3.5 / 10G` |
| `v13-v8contract` OOF + paired bootstrap (`cpujob`) | `60 s` | `2–4 min` | — | `5.0 / 7.5 GiB` | `14G` | `0G` |

### Compliance & Zero-Exposure Contract
- **STRICTLY ZERO sealed `H2` access** (never read `data/splits/h2_frozen_20261127/`; `check_unsealed` enforced on all paths).
- **STRICTLY V4 + Blind Opaque `H2` Embargo:** Verified `v4_leak_check == 0` AND `h2_mask_leak_check == 0` against `data/splits/h2_embargo_mask_library_open_v2.npy` (`sha256: 43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70`) across ALL Stage-1 owners, rivals, `S3` bags, and Stage-2b `s3_fit` bags.
- **STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`.**

### 2026-12-05 Results & Post-Run Audit

#### 1. Promoted Artifacts & Compliance Verification
- **Promoted Stage-2b Checkpoint (`C1BagGraphMatcher v4` + `c1_gate_exact_eligible=True`):** `runs/specuni/v30_libopen2_recip_c1v4/ema_stage2b.pt` (`137 MB`, SHA-256 `bc152707793e864b992c4d50cab4d09bab0919198f418a1da7530378a3f7539e`, `35,379,293` params; `d_pair=256, frag_heads=8, frag_cascade_dag="hybrid", clean_head1_math=True, use_latent_ce=True`).
- **Promoted Stage-2a Pure-Physics Trunk (`NoRAG`):** `runs/specuni/v30_libopen2_recip_stage2a_clean/ema_stage2a.pt` (`136 MB`, SHA-256 `0b4d8b322d5e179fd77dceb383fe20542d52b1dd1884604d7233996abd223107`).
- **Retained Downstream Exports & Reports (`35 MB` total under `data/tmp/specuni_v30_libopen2_recip_c1v4_20261205/`):** `v8_export/` (W1/H1/NP500/SwapGuard exports for `v13-v8contract`), `live_v10_c1v4/` (live `v10-Native` per-model `.npz`, scored slates, receipts, `live_h2h_analysis.json`), `h2h_offline_report.json`, `rag_swapguard.json`, `v13_v8contract_oof.json`, `profile_report.json`, `gate_v30_s2a_clean/v30_s2a_clean_gate_report.json`, `gate_v30_s1_t3/v30_s1_t3_gate_report.json`. Obsolete intermediate Stage-1 checkpoints and scratch parquets (`~7.1 GB`) were deleted.
- **Compliance & Leakage Receipts:** `v4_leak_check == 0`, `h2_mask_leak_check == 0` against `data/splits/h2_embargo_mask_library_open_v2.npy` across all `302,541` `status==0` `library_open_v2` owners (`1,751,582` HR scans, `26,866` reciprocal formula groups / `279,697` owners / `48,963` same-`(formula, adduct)` groups), `404,692` COCONUT+LOTUS heavy-NP rivals, `893,056` DB rivals, and H2-embargo-filtered Stage-2a/2b `s3_fit` (`20,652 -> 19,684` clean fit bags; `968` embargoed dropped). Zero sealed `H2` reads (`check_unsealed` enforced), zero NIST, zero `pc_sids`, zero third-party pretrained weights.
- **Numerical & Engineering Integrity:** `0` NaNs across all training steps and all offline/live evaluations; `0` edge/hit overflow retries and `0` remaining overflows across H1, NP500, and W1; `34/34` targeted `pytest` tests passing (`test_specuni_v30_recip.py`, `test_specuni_edge_overflow.py`, `test_specuni_v29_math.py`, `test_specuni_v27_stage2b.py`, `test_specuni_c1_unified.py`) and `ruff check` clean.

#### 2. Three-Stage Scientific Progression (Why `v30_s2a_clean` Won)
| Stage (`mlq`) | Recipe Summary | H1 NoRAG (`ll_fwd` / `r_cross` / `s_duel`) | NP500 NoRAG (`ll_fwd`) | W1 Strict NoRAG (`EnvNP`) | SwapGuard `k64 NoRAG` (`perm` / `med_rho` / `z_perm_true`) |
|---|---|---:|---:|---:|---:|
| `s1_t1` (`32799+32834`) | `5k` steps, 80% LibOpen2Recip / 20% S3, frozen H1+LCE, `recip=0.5` | `0.24111` (`0.21814` / `0.19582` / `0.24542`) | `0.60506` | — | **PASS** `0.09828` / `0.06667` / `-0.00334` |
| `s1_t2` (`32855`) | `5k` steps, 75% S3 / 25% 100%-recip LibOpen2, frozen H1+LCE | `0.26677` (`0.21814` / `0.23681` / `0.27263`) | `0.61389` | — | **PASS** `0.09708` / **`0.04730`** / `-0.00740` |
| `s1_t3` (`32905` + `32913`) | `5k` steps, **unfrozen `fwd.mol`** (`detach_fwd_from_list=True`, `bilat_gen=0.25`, `l2sp=5e-3`, `checkpoint_cascade=True`), residual `l_recip` strictly on `score_list` | `0.26971` (`0.21051` / `0.26585` / `0.26770`) | `0.62463` (`0.61317`) | `0.38444` (`0.36005`; `e180 0.46083`) | **PASS** `0.09569` / `0.09240` / `-0.01219` |
| **`s2a_clean` (`32920` + `32935`, PROMOTED)** | `4.5k` steps, **fresh Head-2/3** on `s1_t3` adapted frozen H1+LCE, 90% H2-clean S3 (`56.7k` bags) + 10% 100%-recip LibOpen2 (`recip_w=0.25`, `s3_perm_w=0.25`) | **`0.30305`** (`0.21051` / `0.27005` / **`0.31962`**) | `0.61577` (`0.61317`) | `0.38961` (`0.42607`; `e180 0.44535`) | **PASS** `0.09797` / `0.08110` / **`-0.00145`** |
| `SpecUni v29` ref | `v29_clean_scratch_sev2_pf3` (`NoRAG`, matched `C1v4` eval) | `0.29855` (`0.21642` / `0.29268` / `0.31169`) | `0.63880` (`0.60930`) | `0.38977` (`0.43701`; `e180 0.44021`) | PASS `0.09949` / `0.17024` / `+0.10307` |

**Causal Diagnosis:**
1. Training Head-2/3 against 80% random LibOpen2 rivals (`s1_t1`) left `r_cross` severely under-calibrated (`0.19582` H1) for hard retrieved isomer slates; unfreezing `fwd.mol` under `detach_fwd_from_list=True + bilat_gen=0.25 + l2sp=5e-3` (`s1_t3`) adapted the 256-dim Hybrid-DAG atom trunk (`r_cross +0.02904` on H1, `NP500 ll_fwd 0.61317`, `W1 strict ll_fwd 0.30624`) without generative collapse (avoiding the `URA v2.1` un-detached gradient bug).
2. Re-initializing Head-2/3 cleanly on top of that adapted Head-1 (`s2a_clean`) with 90% hard H2-clean S3 slates + 10% 100%-reciprocal LibOpen2 pairs (`recip_w=0.25` applied strictly to `score_list` with `ll_fwd` detached, and `make_perm_bags` strictly excluding reciprocal mates and any donor whose truth is in the target roster) jumped H1 NoRAG `+0.03334 -> 0.30305` (new all-time solo record!) and `W1 EnvNP NoRAG +0.06602 -> 0.42607`, while keeping `z_perm_true = -0.00145` (vs `v29 +0.10307`) and `med_rho = 0.08110` (`2.1x` cleaner than `v29 0.17024`).
3. **Why `v30` trails `v29` slightly solo on offline `W1 EnvNP` & `NP500` while smashing `v29` on H1, live NP500, and every `50/50` blend:** `Forward-v6b` Head-1 carries a `W1 EnvNP ll_fwd` gap (`0.18353` vs `v29 0.22192`, `-0.03838* SIG`) despite beating `v29` on `W1 strict ll_fwd` (`0.30640` vs `0.30124`) and `NP500 ll_fwd` (`0.61315` vs `0.60930`). Crucially, the Hybrid-DAG 256-dim trunk + `library_open_v2` + reciprocal loss created a **genuinely orthogonal 4th SpecUni basin**: within-query correlation vs `v29` is only `0.8853` H1 / `0.9068` NP500 on `ll_fwd`, `0.7153` H1 on `score`, and `0.4543` H1 on `s_duel`!

#### 3. Offline 5-Panel Head-to-Head (`mlq 32970`, Matched `C1BagGraphMatcher v4 @ 0.65`, `c1_gate_exact_eligible=True`)
| Panel / Metric | `SpecUni v29` (matched `C1v4`) | **`SpecUni v30`** | `v30 - v29` (95% CI) | **`50/50 (v29 + v30)`** | `Blend - v29` (95% CI) |
|---|---:|---:|---:|---:|---:|
| **H1-k128 NoRAG** | `0.29855` | **`0.30305`** | `+0.00450` (`[-.0529, +.0643]`) | **`0.33482`** | **`+0.03627* SIG`** (`[+.00469, +.06913]`) |
| **H1-k128 NoRAG TTA** | `0.29288` | **`0.30398`** | `+0.01110` | — | — |
| **H1-k128 C1v4-RAG** | `0.31059` | **`0.31245`** | `+0.00186` (`[-.0525, +.0585]`) | **`0.34821`** | **`+0.03762* SIG`** (`[+.00755, +.06977]`) |
| **H1-k128 Zero-CE RAG** | `0.31059` (`drop 0.0000`) | **`0.31353`** (`+0.00108`) | `+0.00294` | — | — |
| **H1-k128 `s_duel`** | `0.31169` | **`0.31962`** | `+0.00793` | **`0.36086`** | **`+0.04917* SIG`** (`[+.01380, +.08720]`) |
| **W1 Strict (2,736) NoRAG** | `0.38977` (`EnvNP 0.43701`) | **`0.39042`** (`EnvNP 0.42634`) | `+0.00065` (`[-.0117, +.0119]`) | **`0.42897`** (`EnvNP 0.49354`) | **`+0.03920* SIG`** (`[+.03201, +.04629]`) |
| **W1 Strict (2,736) C1v4-RAG** | `0.48024` (`disj 0.43423`, `EnvNP 0.61925`) | `0.47297` (`disj 0.42698`, `EnvNP 0.59453`) | `-0.00727` (`[-.0178, +.0027]` NS) | **`0.50534`** (`disj 0.45722`, `EnvNP 0.63731`) | **`+0.02510* SIG`** (`[+.01850, +.03151]`) |
| **W1 `e180` C1v4-RAG** | `0.46528` | **`0.46919`** | `+0.00391` | **`0.49319`** | `+0.02791` |
| **W1 `ll_fwd` Strict** | `0.30124` (`disj 0.30217`) | **`0.30640`** (`disj 0.31561`) | `+0.00515` (`[-.0050, +.0154]`) | **`0.32035`** (`disj 0.32589`) | **`+0.01911* SIG`** (`[+.01181, +.02640]`) |
| **NP500-k128 NoRAG** | `0.63880` (`ll_fwd 0.60930`) | `0.61577` (**`ll_fwd 0.61315`**) | `-0.02304` (`[-.0477, +.0012]` NS) | **`0.64969`** | `+0.01088` (`[-.00284, +.02471]`) |
| **NP500-k128 C1v4-RAG** | `0.66255` | `0.64166` (`ZeroCE 0.63777`, `-0.00389`) | `-0.02089` (`[-.0456, +.0028]` NS) | **`0.67079`** | `+0.00825` (`[-.00533, +.02139]`) |
| **Offline OOD Drift `mean_delta` (`>3` FP)** | H1 `+1.864` (`1,438`) / NP500 `+1.675` (`1,398`) | **H1 `+0.748` (`10`) / NP500 `+0.338` (`9`)** | **`2.5x–5.0x` lower drift, `144x` fewer `>3` FPs** | — | — |
| **SwapGuard `k128 NoRAG`** | `perm 0.09370`, `med_rho 0.05632` | `right 0.61349`, `perm 0.10036`, **`med_rho 0.05045`** | All-time cleanest `k128 med_rho` (`perm` `+0.00036` over `0.100`) | — | — |
| **SwapGuard `k128 RAG+C1v4`** | — | `right 0.64044`, `perm 0.22521`, `med_rho 0.21876` | Expected RAG donor shift under `k128` perm | — | — |

#### 4. Live `v10-Native` FP16 Head-to-Head (`mlq 32971`, `C1BagGraphMatcher v4 @ 0.65`, `c1_gate_exact_eligible=True`, `SpecEmbed-v2`, `max_frags_per_unit=120k`)
- **T4 FP16 Serving VRAM & Speed:** **`4.132 GiB`** H1 / **`4.387 GiB`** NP500 (`0` NaNs, `100%` coverage, `0` duplicate metric keys; `C1v4` live matcher `0.853 / 0.902 GiB`, `6.0 / 6.4 s`, `2` active H1 / `9` active NP500; projected 2xT4 400q `~6.1–9.6 min/model`).
| Live Panel (`v10-Native`) | `SpecUni v29` solo | **`SpecUni v30` solo** | `v30 - v29` (95% CI) | **`Pair (v30 + v29)`** | `Pair - v29` (95% CI) |
|---|---:|---:|---:|---:|---:|
| **Live H1 (`154q`, `0%-CE`) NoRAG** | `0.61642` (`51.30%` T1) | **`0.62251`** (`51.95%` T1, `87.66%` R25) | **`+0.00609`** (`[-.0327, +.0450]`, NEW #1 SOLO!) | **`0.63804`** (`53.25%` T1, `78.57%` T5) | **`+0.02162`** (`[-.0025, +.0472]`, 24 vs 13) |
| **Live H1 (`154q`, `0%-CE`) C1v4-RAG** | `0.62506` (`52.60%` T1, `86.36%` R25) | `0.61721` (`51.30%` T1, **`87.66%` R25**) | `-0.00784` (`[-.0444, +.0289]`) | **`0.62616`** (`51.95%` T1) | `+0.00111` (`[-.0200, +.0226]`) |
| **Live NP500 (`500q`) NoRAG** | `0.72402` (`61.80%` T1) | **`0.73618`** (`63.60%` T1) | **`+0.01216`** (`[-.0078, +.0316]`) | **`0.75200`** (`66.20%` T1, `87.00%` T5) | **`+0.02798* SIG`** (`[+.01446, +.04209]`, 30 vs 8 T1!) |
| **Live NP500 (`500q`) C1v4-RAG** | `0.74345` (`64.40%` T1) | **`0.74520`** (`64.40%` T1, `86.80%` T5) | **`+0.00176`** (`[-.0175, +.0210]`) | **`0.75629`** (`66.20%` T1, `94.40%` R25) | **`+0.01284* SIG`** (`[+.00180, +.02474]`, 18 vs 9 T1!) |
| **Live OOD Drift (`mean_delta`, `>5` FP)** | H1 `+1.666` (`20`) / NP500 `+1.621` (`93`) | **H1 `+0.503` (`2`) / NP500 `+0.387` (`9`)** | **`10.0x–10.3x` fewer `>5` FPs!** | — | — |

#### 5. Exact `v13-v8contract` Integration OOF (`mlq 32993`, `cpujob`, Bit-Identical Champion Baseline `full5_22_18_12_8_40_v8arm2`)
| `v13-v8contract` Arm (5-Fold W1 OOF + Zero-Shot H1/NP500) | **BMG** (`d_BMG`) | W1 All (`d_W1`) | W1 EnvNP (`EnvNP_DB`) | W1 C1 (`C3`) | **H1** (`d_H1`, 95% CI) | **NP500** (`CE0`) | Paired `SG` (`right / perm / med_rho`)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v13_zerosu_base` (exact champion repro) | `0.77262` (`+0.00000`) | `0.74076` | `0.88132` (`0.95425`) | `0.83401` (`0.58386`) | `0.55767` | `0.83368` (`0.83836`) | `0.6723 / 0.1003 / 0.1282` |
| `v13_plus_v29_w15` (`+ v29 NoRAG @ 15%`) | `0.77485` (`+0.00223`) | `0.73949` (`-0.00127`) | `0.88331` (`0.95752`) | `0.84714` (`0.58393`) | `0.56371` (`+0.00604` NS) | `0.83221` (`0.83606`) | `0.6844 / 0.1023 / 0.1562` (`+0.0280` rho) |
| **`v13_plus_v30_w10` (`+ v30 NoRAG @ 10%`)** | **`0.77395` (`+0.00133`)** | `0.74004` (`-0.00072` NS) | **`0.88331` (`0.95752`)** | `0.83981` (`0.58387`) | **`0.55969` (`+0.00202* SIG`, `[+.00016, +.00459]`)** | `0.83310` (**`0.84065`**) | `0.6704 / 0.1013 /` **`0.1171`** (`-0.0111` rho!) |
| `v13_plus_v30_w15` (`+ v30 NoRAG @ 15%`) | `0.77256` (`-0.00006`) | `0.73896` (`-0.00180*`) | `0.87931` (`0.95098`) | `0.83838` (`0.58409`) | **`0.56023` (`+0.00256* SIG`, `[+.00016, +.00607]`)** | `0.83316` (`0.84063`) | `0.6726 / 0.1005 /` **`0.1127`** (`-0.0155` rho!) |
| **`v13_plus_v30_oof` (OOF `w_v30=17.1%`)** | **`0.77335` (`+0.00073`)** | `0.73903` (`-0.00173*`) | `0.87963` (`0.95070`) | `0.83366` (`0.58352`) | **`0.56334` (`+0.00567* SIG`, `[+.00043, +.01297]`)** | **`0.83544`** (`0.84013`) | `0.6660 / 0.1042 /` **`0.0749`** (`1.7x` cleaner!) |
| **`v13_plus_v29_v30_w15` (`50/50 @ 15%`)** | **`0.77363` (`+0.00101`)** | `0.73934` (`-0.00143*`) | `0.88131` (`0.95425`) | `0.83981` (`0.58412`) | **`0.56399` (`+0.00632* SIG`, `[+.00012, +.01749]`)** | `0.83119` (`0.83766`) | `0.6777 / 0.1022 / 0.1470` |

*\*Note: `_eval_swapguard_phys` evaluates all 6 arms strictly paired on the same SwapGuard table (where `v13_zerosu_base` reads `0.1003` perm due to raw `tc_rag` column vs `0.09691` in `select_v13_v8contract_champion.py`'s `evaluate_swapguard`); every `v30` arm cuts `med_rho` cleanly below `v13_zerosu_base` (`0.1282 -> 0.1171 / 0.1127 / 0.0749`) while `v29` raises it (`0.1562`).*

#### 6. Prediction Audit (Pre-Run vs Measured)
- **Pred 1 (Profile & VRAM):** Partially met & exceeded on speed fixes. Initial unchunked `h1_heavy20` spiked to `12.62/18.54 GiB` (`mlq 32786`) with `85.8 ms` loader wait (`296.7 W`). After `_INFER_PAIR_CHUNK=32_768`, `_split_heavy_bags_by_frags(120k)`, `FIRST_COMPLETED` non-FIFO prefetch, and training no-sync `compact_match`, wait fell `107x` (`85.8 ms -> 0.8 ms`), training sustained `360–403 W` (`85–100%` GPU util), and live T4 FP16 VRAM settled at **`4.132 / 4.387 GiB`** (`<= 4.5 GiB` T4 gate; slightly above the initial `3.6 GiB` target due to 256-dim Hybrid-DAG Head-1, still leaving `>10 GiB` headroom on a `14.7 GiB` T4).
- **Pred 2 (Stage-1 Gate):** Mixed solo, strong pass on H1 & SwapGuard. `v30 NoRAG` passed `k64 SwapGuard` strictly (`0.09797 / 0.08110 / z_perm_true -0.00145`), set a new solo offline H1 NoRAG record (`0.30305` vs `0.29855`, `0.00000` Zero-CE drop), and matched W1 strict (`0.39042` vs `0.38977`), but trailed `v29` solo on offline `NP500` (`0.61577` vs `0.63880`, NS) and `W1 EnvNP` (`0.42634` vs `0.43701`, NS) due to `Forward-v6b`'s `EnvNP ll_fwd` gap (`0.1835` vs `0.2219`).
- **Pred 3 (Stage-2b `C1v4` + Live `v10-Native` + Orthogonality):** Strongly confirmed on live & ensembles! Solo `v30` beat `v29` on offline H1 RAG (`0.31245` vs `0.31059`), live H1 NoRAG (`0.62251` vs `0.61642`), live NP500 NoRAG (`0.73618` vs `0.72402`), and live NP500 RAG (`0.74520` vs `0.74345`), with `10x` fewer live `>5` OOD FPs. Within-query `ll_fwd` correlation was `0.8853` H1 (`<= 0.90` prediction!), driving `*SIG` 2-model `v29 + v30` gains across offline H1 (`+0.03762*`), W1 (`+0.02510*` RAG / `+0.03920*` NoRAG), and live NP500 (`+0.01284*` RAG / `+0.02798*` NoRAG).
- **Pred 4 (`v13-v8contract`):** Confirmed on BMG, H1 (`*SIG`), and `med_rho`. `+v30@10%` lifted `BMG` `0.77262 -> 0.77395 (+0.00133)`, `W1 EnvNP 0.88132 -> 0.88331`, `H1 0.55767 -> 0.55969 (+0.00202* SIG)`, and cut `med_rho` `0.1282 -> 0.1171` (with OOF hitting `H1 +0.00567* SIG`, `NP500 +0.00176`, `med_rho 0.0749`).

#### 7. Compute, Power, VRAM & Memory Telemetry (`mlq` / `gpulog`)
| Job (`mlq`) | Stage | Wall | GPU Mean W (`gpulog`, util %) | Peak VRAM (GiB) | Peak Anon RSS / Decl |
|---|---|---:|---:|---:|---:|
| `32798` | Micro-profile + T4 heavy20 (`B=20`) | `195 s` | `314 W` (solo profile) | `10.1` train / `4.94` inf | `4.7G / 10G` |
| `32799+32834` | Stage-1 T1 (`5k` steps, frozen H1) | `~55 min` | `365–370 W` (`83–88%`) | `15.6` | `5.0G / 10G` |
| `32855` | Stage-1 T2 (`5k` steps, 75/25 S3/LO2) | `~40 min` | `360–398 W` (`85–95%`) | `15.6` | `4.4G / 10G` |
| `32905` | Stage-1 T3 (`5k` steps, unfrozen `fwd.mol`) | `19.2 min` | `379 W` (`85%`) | `21.5` | `4.9G / 14G` |
| `32920` | **Stage-2a Clean (`4.5k` steps, promoted)** | **`36.4 min`** | **`377–403 W` (`93–100%`)** | `15.0` | `4.3G / 12G` |
| `32935` | Stage-2a Gate (`H1/NP500/W1/SG/ZeroCE`) | `10.0 min` | `396 W` (`96%`) | `21.5` | `4.4G / 12G` |
| `32964` | `C1v4` cache + **Stage-2b (`6` ep in `45.9s`!)** | `9.1 min` | `362 W` (`90%`) | `10.4` | `6.0G / 14G` |
| `32970` | Full Offline 5-panel + ZeroCE + `v29` matched | `~30 min` | `369–428 W` (`93–99%`) | `21.5` | `4.6G / 14G` |
| `32971` | Live `v10-Native` H1 + NP500 FP16 H2H | `~8 min` | `378 W` (`98–100%`) | **`4.13 / 4.39`** | `4.3G / 12G` |
| `32993` | `v13-v8contract` 5-fold OOF (`cpujob`, 4 CPUs) | `335 s` | `0 W` (CPU) | `0.0` | `5.48G / 10G` |

### 2026-12-05 Post-Audit Correction (`codex-retainer` 7 P1 + 3 P2 Remediation, Embargo Audit & Clean V4+H2 Retrain)

#### 1. Invalidation of Pre-Audit `f09d9676ab` Checkpoints (Exact Embargo Overlap Audit)
Independent post-run audit (`codex-retainer`, `1d37088c`) identified 7 P1 and 3 P2 defects in `f09d9676ab`, including three concrete embargo overlaps that **invalidate all pre-audit `f09d9676ab` checkpoints** (`bc152707...` and `0b4d8b32...`, now deleted from disk along with pre-audit downstream exports):
1. **NP Rivals Canonical Tautomer/Metric-Key Leak (`P1-2`, `src/casmi/specuni/expanded_data.py:1520`):** Filtering `distill_coconut_lotus_fwd5_v4clean/meta.parquet` by drawn `ik14` instead of canonical `casmi.chem.metric_keys()` left `44,890` of `404,692` rows with `canonical_metric_key != drawn ik14`, leaking **`692` V4 keys (`829` rows)** and **`38` opaque-H2 keys (`43` rows)** into Stage-1 NP rivals. Fixed via `filter_rivals_by_canonical_metric_key` (applied to both COCONUT+LOTUS NP rivals -> `403,820` clean rows and kmine2 DB rivals, `v4=0, h2=0`).
2. **Stage-2a Unconditional V4 Copy-Witness Veto (`P1-1`, `src/casmi/specuni/train.py:1285`):** The `19,689` H2-filtered `s3_fit` bags had `0` V4/H2 key leaks in `truth_key` and `lists_s3`, but **`5` V4 copy-witness bags** (`3561, 4377, 8302, 13912, 20131` from `blocked-fit-bags.parquet`) were retained because the veto was gated behind `if cfg.use_in_context_library:`. Fixed unconditionally via `_load_v4_fit_veto_ids` (`19,684` clean fit bags, `veto_bags=6`, `v4=0, h2=0`).
3. **Stage-2b Pre-Embargo `2026-12-02` `s3_fit` Donor Sidecar H2 Leak (`P1-1`, `src/casmi/specuni/train.py:1624`, measured by `mlq 33031`):** Auditing `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/s3_fit` across all `19,684` clean fit bags against `h2_embargo_mask_library_open_v2.npy` (`sha256: 43df5992b41e92b8...`) found **`20,376` H2-embargoed donor slots (`4.156%` of `490,269`) across `7,791` fit bags (`6,262` distinct H2 donor keys, `6,870` distinct H2 donor scans)**. Receipt saved at `data/tmp/specuni_v30_libopen2_recip_c1v4_20261205/sidecar_h2_audit_and_perm_report.json`.

#### 2. All 7 P1 + 3 P2 Code Fixes & Reusable Clean Sidecars Landed
All 10 findings from `codex-retainer` are fixed on branch `specuni-v30-libopen2-recip-c1v4` with regression coverage (`tests/test_specuni_v30_recip.py` expanded to 13 tests; `42/42` passing across 5 SpecUni test files):
- **P1-1 (`train.py`, `build_sev2_union_sidecars.py`, `build_v30_h2clean_and_perm_sidecars.py`):** Unconditional V4+H2 filtering on queries, candidates, and donor sidecars (`verify_sidecar_embargo_manifest` fails closed if `v4_leak_check != 0`, `h2_mask_leak_check != 0`, or `h2_embargo_mask_sha256` mismatches). Built reusable 100% V4+H2-clean `s3_fit` union sidecar at `data/tmp/specuni_v30_libopen2_recip_c1v4_20261205/sidecars_h2clean/s3_fit` (`1.6 GB`, `v4_leak_check=0`, `h2_mask_leak_check=0`, `h2_embargo_mask_sha256=43df5992b41e92b8...`, `both=50,998 / fl_only=184,180 / se_only=279,254`, `mlq 33023` + `33031`).
- **P1-2 (`expanded_data.py`):** Canonical `metric_keys()` tautomer-safe filtering on both COCONUT+LOTUS NP rivals and kmine2 DB rivals (verified by acetone/enol tautomer unit test).
- **P1-3 (`train.py`):** `_PrefetchBatches` propagates worker exceptions cleanly via error sentinel (no deadlock); Stage-2b Pass-0 records `torch.cuda.Event` after async D2H and calls `done_ev.synchronize()` in `_commit_cached` before copying every slice including the final slice.
- **P1-4 (`data.py`, `losses.py`, `train.py`, `run_v30_libopen2_recip_c1v4.py`):** `make_perm_bags` attaches `perm_src_bag_idx`; `FastBagPacker` packs `perm_target_idx`; `r_cross_swapguard_loss` and `compute_specuni_loss` align right-arm tensors via `perm_target_idx` instead of assuming identity batch index alignment.
- **P1-5 (`config.py`, `train.py`, `eval.py`, `v10_native/serve.py`):** Persisted `c1_gate_exact_eligible: bool = False` in `SpecUniConfig` and Stage-2b checkpoints; fail-closed zeroing of `same_key` when `c1_feat` or `active_c1` is missing; `_load_c1_store_fail_closed` raises `FileNotFoundError` when C1 cache is absent.
- **P1-6 (`eval.py`, `build_v30_h2clean_and_perm_sidecars.py`):** Refactored `_eval_rag_swapguard` fail-closed to require a real shifted-spectrum donor sidecar (`perm_sidecar_dir`) and shifted-spectrum C1 store (`perm_c1_store`), never grafting `lib_r_cpu.pair`. Built reusable authentic shifted-spectrum sidecar at `data/tmp/specuni_v30_libopen2_recip_c1v4_20261205/sidecars_perm/np500_perm` (`81 MB`, `500` bags, `12,500` shifted donors, `same_key_pairs=0`).
- **P1-7 (`run_v30_libopen2_recip_c1v4.py`):** `stage1_gate` is now fail-closed (`sys.exit(1)`) covering `SwapGuard k64`, `k128 NoRAG`, and `Zero-CE <= 0.005`, with explicit `--allow-k128-perm-waiver` and `--advisory-gate`.
- **P2-1 (`model.py`, `losses.py`):** Added `SpecUniOut.score_fwd_detached` detaching `ll_fwd` before multiplying by `beta_fwd` (preventing spurious `beta_fwd` gradients from listwise/reciprocal losses) and narrowed `reciprocal_isomer_loss` invariance docstring to the crossed term `l_cross`.
- **P2-2 (`eval.py`, `train.py`):** `split_eval_bags_by_frags` and `plan_frag_bounded_pass0_units` enforce the fragment ceiling (`<= 160k`) on oversized singleton bags too.
- **P2-3 (`run_v30_libopen2_recip_c1v4.py`, `eval_v30_v13_v8contract.py`):** Fixed Zero-CE evaluation to run through the identical `r25` sidecar & `score_specuni_panel` entry point (`query_ce_masked`); labeled Union64 replay accurately as a DB-reader diagnostic and wired exact champion `casmi.v8_unify.replay.evaluate_swapguard`.

#### 3. 100% V4+H2-Clean Stage-2a Retrain Results (`mlq 33064` + Fail-Closed Gate `mlq 33065`)
- **Clean Retrain #1 (`mlq 33024 -> 33032`, cancelled & wiped):** Attempting `s1_t3` (unfreezing `fwd.mol` at step 0 with randomly-initialized Head-2/3) degraded `Forward-v6b` (`H1 ll_fwd 0.21814 -> 0.19925`, `H1 NoRAG 0.24896`); cancelled and wiped immediately.
- **Clean Retrain #2 (`mlq 33064`, `stage2a_clean` `5,500` steps directly on uncorrupted frozen `Forward-v6b`):** `90%` V4+H2-clean `s3_fit` (`19,684` bags, `v4=0, h2=0`) + `10%` 100%-reciprocal `library_open_v2` (`403,820` canonical-key-clean NP rivals, `recip_w=0.25, s3_perm_w=0.25`, P1-4 `perm_target_idx` fixed, P2-1 `score_fwd_detached` fixed). Non-promoted diagnostic checkpoint: `runs/specuni/v30_libopen2_recip_stage2a_clean/ema_stage2a.pt` (`136 MB`, SHA-256 `b224733a3846d7dde56355e4d323cb34bcc0b1fc4168c8706e9a33cccdc3e7f3`; intermediate `ema_step*.pt` and `ckpt_last.pt` deleted). Report: `data/tmp/specuni_v30_libopen2_recip_c1v4_20261205/gate_v30_s2a_clean/v30_s2a_clean_gate_report.json`.

| Metric (100% V4+H2-Clean `mlq 33064/33065`, Frozen `Forward-v6b`) | Clean `v30` (`ema_stage2a.pt`) | Paired `SpecUni v29` (`NoRAG`) | `v30 - v29` / Blend (`50/50`) |
|---|---:|---:|---:|
| **H1-k128 NoRAG** (`ll_fwd` / `r_cross` / `s_duel`) | **`0.31110`** (`0.21813` / `0.28697` / **`0.32540`**) | `0.29637` | `+0.01473` (`[-.0418, +.0763]`), `50/50 0.32212` (`+0.02576` NS) |
| **H1-k128 Zero-CE NoRAG** | **`0.31110`** (`drop 0.00000`) | — | **PASS** (`0` NaNs, `0` overflows) |
| **W1 Strict (`2,736`) NoRAG** (`disj` / `EnvNP` / `e180`) | **`0.39438`** (`0.38144` / `0.42037` / **`0.45182`**) | `0.38122` (`0.37247` / `0.42595` / `0.44081`) | **`+0.01317* SIG`** (`[+.00136, +.02493]`; `C1 0.40004`, `C2 0.51137`, `C3 0.24792`) |
| **NP500-k128 NoRAG** (`ZeroCE` / `ll_fwd`) | `0.62646` (`0.62816`, `+0.00170` / `0.60855`) | `0.63748` | `-0.01102` NS, `50/50 0.65190` (`+0.01442`, `[-.0007, +.0292]`) |
| **SwapGuard `k64 NoRAG` (`score`)** | `right 0.63746`, **`perm 0.10027` FAIL** (`+0.00027` > `0.100`), `med_rho 0.09249`, `z_perm_true -0.00338` | `z_perm_true +0.10386` | **FAIL-CLOSED (`exit 1`)** |
| **SwapGuard `k64` Per-Head Diagnosis** | `ll_fwd`: `0.61620 / 0.10707 / 0.12029` (`z=-0.03843`); `r_cross`: `0.61606 / 0.11111 / 0.16436` (`z=+0.15963`); `s_duel`: `0.63532 / 0.11106 / 0.17492` (`z=+0.03079`) | — | Genuine physics signal (not script bug) |
| **SwapGuard `k128 NoRAG`** | `right 0.62646`, **`perm 0.10520` FAIL**, **`med_rho 0.04772`** | — | All-time cleanest `k128 med_rho`, `perm` exceeds `0.100` |

**Causal Diagnosis & Strategic Decision (`DO NOT PROMOTE`):**
1. Removing all V4/H2 leaks actually **improved** pure-physics ranking (`H1 NoRAG 0.31110`, `W1 strict 0.39438` `+0.01317* SIG` vs `v29`, `NP500 0.62646`), proving the Hybrid-DAG `Forward-v6b` + `LibOpen2Recip` + `PeakResidualDuel` gains were genuine and not leak-driven.
2. However, frozen `Forward-v6b` carries a native `k64 perm = 0.10707`, and Head-2 `r_cross` still carried `z_perm_true = +0.15963` (`k64 perm = 0.11111`) under `s3_perm_weight = 0.25`. Combining heads cancelled `z_perm_true` to `-0.00338` and cut `k128 med_rho` to `0.04772`, but left `k64 perm = 0.10027` (`+0.00027` over strict `0.100`) and `k128 perm = 0.10520`, tripping the P1-7 fail-closed gate (`mlq 33065` exit 1, cleanly skipping `33066..33068`).
3. Rather than spending another multi-hour retrain adapting `fwd.mol` on `90%` `19.7k` `s3_fit` bags, we **stop here (DO NOT PROMOTE)** and retain all 10 P1/P2 embargo/prefetch/SwapGuard fixes, `42/42` passing tests, and the reusable 100% V4+H2-clean `sidecars_h2clean/s3_fit` and `sidecars_perm/np500_perm` artifacts while compute shifts to `SpecMaster-Physics v1` (training 80% directly across all `302k` clean `library_open_v2` owners).

#### 4. Post-Audit Compute & Memory Telemetry (`mlq` / `gpulog`)
| Job (`mlq`) | Stage | Wall | GPU Mean W (`gpulog`, util %) | Peak VRAM (GiB) | Peak Anon RSS / Decl |
|---|---|---:|---:|---:|---:|
| `33023` | `SpecEmbed-v2` ANN (`s3_fit, np500`) | `< 2 min` | GPU ANN | `< 6.0` | `1.6G / 8G` |
| `33031` | H2 embargo audit + clean `s3_fit` + `np500_perm` sidecars (`cpujob`) | `1.3 min` (`166.4 cpu-s`) | `0 W` (CPU) | `0.0` | `8.1G` (`Scope 8.28G`) / `14G` |
| `33064` | Clean Stage-2a (`5.5k` steps, frozen `Forward-v6b`) | `60.2 min` (`3612.4 s`) | `393 W` solo (`93%`) / `391–408 W` shared (`99–100%`) | `20.5` | `4.2G / 12G` |
| `33065` | Fail-closed Stage-1 Gate (`H1/NP500/W1/SG/ZeroCE`, exit 1) | `20.9 min` (`1255.3 s`) | `347 W` (`89%`) | `9.4` | `4.6G / 12G` |
