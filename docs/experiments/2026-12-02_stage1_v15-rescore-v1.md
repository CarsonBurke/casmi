---
date: 2026-12-02
line: stage1
arm: v15-rescore-v1
status: completed
topics:
  - retrieval-recall
  - kaggle-serving
  - neural-ranker
  - speed
  - shortcut-leakage
result: "NO-GO for H1 v10-Native promotion despite Stage-1 Recall@80/+128 wins and SwapGuard PASS (0.09414<=0.100, med_rho=0.15478<=0.250): (1) NP500 (500q, top-2000, ZERO pc_sids): kin2+0.25*v5 lifts R@80 .954->.964 (+5/23 misses, 482/500), kin2+0.5*v5 lifts R@128 .960->.978 (+9/20 misses, 489/500), union_64_16 lifts R@80 .954->.962 (481/500). (2) H1 (154q, 0%-CE Orbitrap, DB-member ~generated top-1000/2000): union_64_16 lifts R@80 .87662->.88961 (135->137/154, +2/-0 rescuing qid=16 [rk=615] & qid=133 [rk=796], 2/5 DB-member Stage-1 misses; union_48_32 ties 135/154 +2/-2; 2.90s GPU / 100.8k mols/s on 292k mols, 2.08 GiB VRAM). (3) Live FP16 v10-Native Arm D on H1 (mlq 31415): BOTH rescued truths landed outside Top-25 (rr=0.0000, specuni_rag=0.52/0.60), while injecting 16 v5-selected hard 0%-CE tail isomers/query caused severe decoy-swap regression: default 0.61816->0.59294 (-0.02522, Top-1 53.25%->50.00%, R@25 83.77%->82.47%, 17 harmed vs 12 helped), wc2_light 0.62135->0.59047 (-0.03088), wc2=0 0.61976->0.52310 (-0.09666), norag 0.62381->0.60818 (-0.01563). Also caught & fixed generated=True edit-to-member channel leakage (+0.06013 vs buggy 0.53281) with permanent unit tests."
---

## 2026-12-02: v15-rescore-v1 (stage1) — Closing the 5.2% H1 Stage-1 Shortlist Ceiling with `Stage1-Unified v5`

### Question
On `H1` (`154q`, `154/154` in DB), `v10-Native`'s `k_member=80` (`top_k=96`) slate recovers `135/154` (`87.66%`) truths, while `ranked.parquet` (`2.69M` rows) contains `145/154` (`94.16%`) truths — `8/154` (`5.2%`) cut by legacy Stage-1's ~400-row shortlist (`5/8` at ranks `615–802`, `3/8` at ranks `2671–5358`) plus `2/154` (`qid=41, 107`) in `base-slots.parquet` ranked `> 80` by `release`.
Can pure-physics **`Stage1-Unified v5`** (`runs/stage1_unified/v5/ema_final.pt`, `109,318 mols/s`, SwapGuard PASS `0.0941 / rho 0.1548`, ZERO `pc_sids`, ZERO `s2`) rescue Stage-1 misses from `top-1,000` / `top-2,000` candidates into `k_member=80` on **BOTH** `H1` (`154q`) and `NP500` (`500q`, `table.parquet` `815k` DB rows), AND lift end-to-end **`v10-Native` (`Arm D`)** live FP16 `H1` `MRR@25` and `Recall@25` — all within `< 2s` (400q scaled) / `< 2 GiB` VRAM and `SwapGuard PASS`?

### Prior Evidence Checked (`casmi.records find`)
- `docs/experiments/2026-12-01_stage1-unified_v5.md`: `Stage1-Unified v5` passed BOTH SwapGuard gates (`NP500 table_perm=.09411<=.100`, `med_rho=.15478<=.25`) at `109,318.5 mols/s` on RTX 5090; on `NP500` (`500q`), `kin2 + 0.5*v5` cut `R@128` misses `21 -> 11` (`.958 -> .978`) and lifted `MRR@25` `.60017 -> .62125`; on `H1` wide pool (`2.69M`, `n=145`), `logrk_leg + 0.30*v5` lifted `R@500` `.9448 -> .9586` (rescued `3/8` K500 + `1/13` K128 misses).
- `docs/experiments/2026-12-01_zero-lgbm_v10-audit.md`: Earlier offline audit (`mlq 31298`) found that rescues from wide Stage-1 tails are hard isomers whose downstream `SpecUni` rank can be low (`0/3` H1 K500 rescues reached Top-25 under `su3467/su6`, while `1/13` K128 rescue `qid=107` reached rank 3 for `+0.00162` MRR@25), AND warned of decoy-swap cost when replacing high-recall legacy top slots with lower-precision Stage-1 candidates.
- `docs/experiments/2026-12-01_v10-release_rc1.md`: Locked `v10-Native Arm D` (`v19_peakduel_s3_c1rag` + `data10x_v3_c1rag` + `data10x_v1_c1rag` + `v7_arch_c1_unified_v3`, `C1PeakFormer v2`, `library_gnps 404k`, `SpecEmbed-ANN v1` Union RAG, `k_member=80 / top_k=96`) achieved live FP16 `H1 default=0.61816`, `wc2_light=0.62135`, `wc2=0=0.61965` (`R@25=88.3%`), `NP500 default=0.73596`, `SwapGuard 0.66381/0.09537/rho 0.11724 PASS`.

### Treatment & Control
- **Control:** Legacy `release` top-`k_member` (`48 / 80 / 128`) on `H1` (`base-slots.parquet`, `135/154` at `k_member=80`) and legacy `kin2` top-`k` (`48 / 80 / 128`) on `NP500` (`table.parquet`, `478/500` at `k=80`, `481/500` at `k=128`).
- **Treatments (`Stage1-v15-Rescore`, pure physics, ZERO `pc_sids`, ZERO `s2` as feature):**
  1. **Candidate Pool:** `top-1,000` and `top-2,000` per query from `ranked.parquet` (`H1`, `295,858` rows / `281,817` unique SMILES, `100.0%` already in `fp_cache` + `graph_cache`) and `top-1,000` / `top-2,000` per query by `kin2` from `NP500 table.parquet` (`500q`, `500/500` truths in top-2,000). Note: we do NOT pull masked-out truths from `np500-ranked-right` into `np500-right` `base-slots.parquet` because `np500-right` deliberately masks DB-absent truths.
  2. **Rescoring & Slate Fusion Policies:**
     - **Union quota (`release` top-`K_rel` union `v5` top-`K_v5` -> `k_member=80`):** sweep `(K_rel, K_v5) in {(48, 32), (64, 16), (72, 8)}` (preserving the top `K_rel` `release`/`kin2` candidates intact so decoy-swap cost on easy queries is near zero, while dedicating `K_v5` slots to `Stage1-Unified v5`'s highest-scoring novel candidates!).
     - **Score / Rank Blend (`kin2 + alpha * v5` on NP500; `logrk + alpha * v5` / `z(release) + alpha * z(v5)` on H1):** sweep `alpha in {0.25, 0.50, 0.75}` across `top-1,000` and `top-2,000`.
  3. **End-to-End `v10-Native` (`Arm D`) Live FP16 H1 Eval:** Feed the best `H1` rescued `k_member=80` (`top_k=96`) slate(s) into live FP16 `v10-Native Arm D` (`DEFAULT_SPECUNI_CKPTS` + `C1PeakFormer v2` + `library_gnps 404k` + `SpecEmbed-ANN v1` Union RAG) alongside the exact legacy `release` top-80 control in the same run, measuring `MRR@25`, `Top-1`, `Top-5`, `Recall@25` across `default`, `wc2_light`, `wc2=0`, and `norag`!

### Predictions (Pre-Run)
1. **NP500 (`500q`, `table.parquet`):**
   - `kin2 + 0.5*v5` on `top-1,000` / `top-2,000` will lift `R@48` (`0.936 -> >=0.954`), `R@80` (`0.956 -> >=0.970`, recovering `>=7/22` misses), and `R@128` (`0.962 -> >=0.978`, recovering `>=8/19` misses), matching full-DB `kin2 + 0.5*v5` (`R@128=0.978`).
   - `kin2 top-48 union v5 top-32` (`k=80`) will recover `>=5/22` `R@80` misses with ZERO loss on the `468` queries already in `kin2` top-48.
   - `SwapGuard` (`NP500 table` vs `table_perm`) will PASS cleanly (`table_perm <= 0.096 <= 0.100`, `med_rho <= 0.16 <= 0.250`).
2. **H1 (`154q`, `ranked.parquet` `top-1,000` / `top-2,000`):**
   - Because `Stage1-Unified v5` is weaker standalone on 0%-CE Orbitrap (`H1 wide R@128=0.4138`, `R@500=0.5448`), pure `v5` top-32 union with `release` top-48 may recover `1–3` of the `8` Stage-1 misses (`ranks 615–802`) plus `1–2` of the `2` `release`-cut misses (`qid=41, 107`), lifting `H1 R@80` from `135/154 (87.66%)` to `136–139/154 (88.3–90.3%)`.
   - Risk: Dropping `release` ranks `49–80` (which contain `3/154` H1 truths: `R@48=132` vs `R@80=135`) to make room for `v5` top-32 could trade `1–3` `release` ranks `49–80` truths for `1–3` rescued tail truths! That is why testing `(K_rel=64, K_v5=16)` and `(K_rel=72, K_v5=8)` alongside `(48, 32)` is essential.
3. **End-to-End `v10-Native Arm D` on `H1` (`154q`):**
   - Expected net `H1 MRR@25` delta: `-0.002` to `+0.008` (`default` `0.61816 -> 0.616–0.626`), with `Recall@25` `+0.0%` to `+1.9%` (`88.3% -> 88.3–90.3%`), depending on how many rescued truths `Arm D` ranks in Top-25 vs any dropped rank `49–80` truths.
4. **Runtime & VRAM:**
   - `Stage1-Unified v5` rescoring of `top-1,000` (`~145k` unique mols on `H1`) in `< 1.8s` GPU (`< 2s` for `400q` at `top-500`, `~3.5s` for `400q` at `top-1,000`), peak VRAM `< 2.0 GiB`.

### Analytic Compute & Memory Minimum
- **Stage1-Unified v5 rescoring (`H1` `top-2,000`: `281.8k` unique mols + `NP500` `table` + `table_perm`: `~160k` unique mols):**
  - Analytic minimum on RTX 5090 at `109k mols/s`: `~2.6s` (H1) + `~1.5s` (NP500) + `~10s` CPU cache gather/scoring = `~15s`, peak VRAM `~1.2–1.6 GiB`, peak host anon `~3.5 GiB`.
- **End-to-End `v10-Native Arm D` live FP16 `H1` (`154q`, Control + 1–2 best rescued slates):**
  - Analytic minimum on RTX 5090 (4 SpecUni models, `bq=1`, warm compile cache): `~140–160s` per slate -> `~5 min` for Control + Treatment, peak FP16 VRAM `~3.1 GiB`, peak host anon `~5.5 GiB`.
- **Submitted mlq job:** `--memory 10G --vram 8G --cpus 4 --time-limit 15m` (via `gpuscope --mem 10G --vram 8`).

### Code & Compliance
- Branch / worktree: `stage1-v15-rescore` (`.worktrees/stage1-v15-rescore`).
- Helper module: `src/casmi/v10_native/stage1_rescore.py`
- Unit tests: `tests/test_stage1_rescore.py`
- Benchmark script: `scripts/v10_native/eval_stage1_rescore.py`
- Strict compliance: ZERO NIST, ZERO `pc_sids`, ZERO `s2` as Stage-2 feature, strict V4 zero-exposure, NEVER touches sealed `H2`.

---

## 2026-12-02: Measured Results (`mlq 31407`, `31415`, `31420`)

Evidence files: `data/tmp/stage1_v15_rescore_20261202/s1only/stage1_rescore_report.json` (`mlq 31420`), `mlq 31415` live `v10-Native Arm D` H1 logs (`ctrl_release_80` + `union_64_16_top1k`).

### 1. Stage-1 Recall & SwapGuard on `NP500` (`500q`, `table.parquet` `815k` DB rows, ZERO `pc_sids`)

| Policy (`top-1000` / `top-2000`) | `R@48` (`hits`) | `R@80` (`hits`) | `R@128` (`hits`) | Misses Recovered (`R@80` / `R@128`) |
|---|---:|---:|---:|---:|
| `kin2` (control, full DB) | `0.9320 (466)` | `0.9540 (477)` | `0.9600 (480)` | — |
| `v5_standalone` (`top-1000`) | `0.8760 (438)` | `0.9060 (453)` | `0.9360 (468)` | — |
| `kin2 + 0.25*v5` (`top-2000`) | `0.9340 (467)` | **`0.9640 (482)`** | `0.9720 (486)` | **`+5/23` (`R@80`)**, `+6/20` (`R@128`) |
| `kin2 + 0.50*v5` (`top-2000`) | `0.9380 (469)` | `0.9620 (481)` | **`0.9780 (489)`** | `+4/23` (`R@80`), **`+9/20` (`R@128`)** |
| `kin2 + 0.75*v5` (`top-2000`) | **`0.9400 (470)`** | `0.9600 (480)` | `0.9740 (487)` | `+3/23` (`R@80`), `+7/20` (`R@128`) |
| `union_48_32` (`top-1000` / `top-2000`) | — | `0.9580 (479)` / `0.9600 (480)` | — | `+2` / `+3` |
| `union_64_16` (`top-1000` / `top-2000`) | — | `0.9600 (480)` / `0.9620 (481)` | — | `+3` / `+4` |
| `union_72_8` (`top-1000` / `top-2000`) | — | `0.9620 (481)` / `0.9600 (480)` | — | `+4` / `+3` |

- **SwapGuard (`NP500 table` vs `table_perm`, kin2 top-64):** `table MRR@25 = 0.45338`, **`table_perm = 0.09414 <= 0.100`**, **`median_rho = 0.15478 <= 0.250`** -> **BOTH PASS** (`20.16s` wall including `table` + `table_perm`).

### 2. Stage-1 Recall, Runtime & VRAM on `H1` (`154q`, `0%-CE` Orbitrap, DB-member `~generated` `ranked.parquet`)

Of the `8/154` Stage-1 shortlist misses in `ranked.parquet`, `5` are DB members (`generated=False`: `qid=16 [rk=615]`, `133 [rk=796]`, `55 [rk=2671]`, `100 [rk=4109]`, `83 [rk=5358]`) and `3` are guided edits (`generated=True`: `qid=15 [rk=621]`, `118 [rk=685]`, `49 [rk=802]`).

| Policy (`top-1000` & `top-2000` identical on unions) | `R@48` (`hits`) | `R@80` (`hits`) | `R@128` (`hits`) | Gained / Lost vs `ctrl@80` |
|---|---:|---:|---:|---|
| `ctrl_release` (`base-slots` member) | `0.85714 (132)` | `0.87662 (135)` | `0.87662 (135)` | — |
| `union_48_32` (`release` 48 + `v5` 32 -> 80) | — | `0.87662 (135)` | — | `+2 (16, 133)` / `-2 (90, 120)` |
| **`union_64_16` (`release` 64 + `v5` 16 -> 80)** | — | **`0.88961 (137)`** | — | **`+2 (16, 133)` / `-0` (ZERO drops!)** |
| `union_72_8` (`release` 72 + `v5` 8 -> 80) | — | `0.87662 (135)` | — | `+0` / `-0` |
| `union_96_32` (`release` 96 + `v5` 32 -> 128) | — | — | `0.88961 (137)` | `+2 (16, 133)` / `-0` |

- **Runtime & VRAM (RTX 5090, `100.0%` cache hit on `fp_cache` + `graph_cache`, zero RDKit):**
  - Warm `torch.compile(model.encode_mol_graph, fullgraph=True)` throughput (`mlq 31407` `top-2000`): **`292,301` unique mols in `2.90s` GPU (`100,755 mols/s`)**, implying **`~1.48s` GPU** for `top-1,000` (`149,327` unique mols; `~3.85s` projected for `400q` at `top-1,000`, `< 2s` for `400q` at `top-500`).
  - Peak VRAM with `block_queries=16` streaming: **`2.081 GiB`** (`top-1,000`) / **`2.112 GiB`** (`top-2,000`), peak host anon `2.65 GiB` (`mlq 31420`).

### 3. End-to-End Live FP16 `v10-Native` (`Arm D`) on `H1` (`154q`, `mlq 31415`)

| Arm (`k_member=80 / top_k=96`, `library_gnps 404k` + `SpecEmbed-ANN v1` + `C1PeakFormer v2`) | Slate Recall | `default` MRR@25 (Top-1 / Top-5 / R@25) | `wc2_light` | `wc2=0` (R@25) | `norag` | Peak VRAM |
|---|---:|---|---:|---|---:|---:|
| **`ctrl_release_80` (Control)** | `135/154 (87.66%)` | **`0.61816`** (`53.25% / 73.38% / 83.77%`) | **`0.62135`** | **`0.61976`** (`88.31%`) | **`0.62381`** | `3.229 GiB` |
| `union_64_16_top1k` (pre-fix, `generated=True` leak, `31407`) | `136/154 (88.31%)` | `0.53281` (`42.21% / 68.18% / 82.47%`) | `0.54197` | `0.49104` (`87.01%`) | `0.53765` | `3.089 GiB` |
| **`union_64_16_top1k` (clean `~generated`, `31415`)** | **`137/154 (88.96%)`** | **`0.59294`** (`-0.02522`; `50.00% / 72.08% / 82.47%`) | `0.59047` (`-0.03088`) | `0.52310` (`-0.09666`; `87.01%`) | `0.60818` (`-0.01563`) | `3.086 GiB` |

### 4. Root-Cause Diagnosis & Decision (**NO-GO** for H1 `v10-Native` Promotion)
1. **Rescued tail truths yielded `+0.00000` MRR@25:** Both rescued DB-member truths (`qid=16` from `rk=615` and `qid=133` from `rk=796`) received weak `SpecUni-RAG` scores (`0.5226` and `0.6001`) and landed **outside Top-25 (`rr = 0.0000`)**.
2. **Severe decoy-swap cost on `0%-CE` Orbitrap (`17` harmed vs `12` helped):** `Stage1-Unified v5` is weak standalone on `0%-CE` Orbitrap (`H1` wide `R@128=0.4138`, `MRR@25=0.0827`). Injecting `16` `v5`-selected tail isomers per query (`~2,400` hard decoys across `154q`) flooded `SpecUni` with structurally ambiguous `0%-CE` isomers that `SpecUni` also scored highly (e.g. `qid=40`, where a new tail decoy `YAHNAGPHOAMNHO` hit `specuni_rag=2.045`, dropping the rank-1 truth to rank 12). This drove a **`-0.09666`** collapse on pure `SpecUni-RAG` (`wc2=0`) and **`-0.02522`** on `default` (where `q=None` -> `z_q_null=-1.5` only partially damped the new decoys).
3. **Engineering bug caught & permanently guarded:** Before adding the `~generated` + anti-`hyp` channel-purity guard in `fuse_stage1_rescore_slate`, `ranked.parquet`'s `generated=True` guided edits leaked into the `member` channel (`member=True, hyp=False`), bypassing `pi(q)` and causing an extra `-0.06013` drop (`0.53281` vs `0.59294`). Locked with `test_generated_and_hyp_candidates_never_promoted_to_member`.
4. **Actionable takeaway:** Do NOT promote `Stage1-Unified v5` union rescoring into `v10-Native` on `H1` / `0%-CE` Orbitrap until Stage-1 itself has strong `0%-CE` Orbitrap precision (currently `R@128=0.4138`) AND downstream `SpecUni` is trained/calibrated against hard Stage-1 tail decoys (negative-mining those exact false positives) so wider slates don't incur decoy-swap loss.
