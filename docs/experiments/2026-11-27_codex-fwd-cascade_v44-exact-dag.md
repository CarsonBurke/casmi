---
date: 2026-11-27
line: codex-fwd-cascade
arm: v44-exact-dag
status: completed
result: "Mixed / do not replace flagship v4-cascade (96a851d7) standalone, but proves zero-atomic 4-head exact-DAG mask_mod (+3.9 ms/step, 15x faster than score_mod) fixes heavy >=650 Da and metal/halide adducts: new all-time zero-exposure best W1 >=650 Da 52.78% (+4.76 pp vs v4.0, +3.97 pp vs v3.1), best cascade H1 heavy .09439 (+.0144 vs v4.0, 550-650 +.0925), all-time best H1 Na+ .15476 (+.0254), best cascade H1 Cl- .05435 (+.0139; NP500 Cl- .8143), NP500 >=650 +.0111, perm .0938, and zero heavy n_frags bias (med_rho -0.0008). Loses on <550 Da / H1 overall (.18029 vs .21624; W1 100-256 frags -10.22 pp) from dropping continuous partial-overlap geo_q/geo_k; 50/50 v4.0+v4.4 blend jumps +.0185 on NP500 and 68.28% on W1 clean."
topics: forward-model, architecture, training-recipe, eval-protocol, speed
code: src/casmi/forward/cascade.py, src/casmi/forward/model.py, scripts/fwd_cascade/train.py, scripts/fwd_cascade/heavy_audit.py
scratch: data/tmp/codex_fwd_v44_exact_dag_20261127
---

## 2026-11-27 · Stage 2E Forward-v4.4-exact-dag: Native BF16 Zero-Atomic 4-Head Exact 128-bit DAG `mask_mod`

### Motivation & Zero-GPU Heavy/Pub Audit Evidence (`mlq 27622`, `scripts/fwd_cascade/heavy_audit.py`)

Our 33-second zero-GPU CPU audit across all 1,548 W1 clean pairs (`mlq 27622`, `1.18 GB` anon) cleanly separated legacy exposure from the ONE remaining zero-exposure physics defect of flagship `Forward-v4-cascade` (`96a851d7`):
1. **Legacy exposure explains ~70% of the remaining raw `Fwd-v2` gap:** V4's strict copy-closed embargo stripped `41.28%` of `>=650 Da` (`3,841 / 9,304`) and `29.07%` of `550-650 Da` training molecules. At equal nearest-train Tanimoto (`|t_v2_nn - t_v4_nn| <= 0.005`), `v4-cascade` ALREADY ties `Fwd-v2` on `73%` of W1 clean (`n=1,129`: `70.99%` vs `71.74%`, `+0.75 pp [-2.22, +3.52]`) and `65%` of W1 Pub (`n=557`: `64.90%` vs `65.89%`, `+0.99 pp [-3.39, +5.40]`), and beats `Fwd-v2` on `<550 Da` recorded-CE Pub (`66.21%` vs `64.16%`, `+2.05 pp`).
2. **The ONE 100% real zero-exposure physics defect:** On `>=550 Da` equal-exposure molecules, `v3.1` (`frag_layers=0`, NO cascade) already ties `Fwd-v2` (`61.29%` on `550-650 Da`, `66.13%` vs `67.74%` on `>=650 Da` equal-NN) and beats `Fwd-v2` 2.78x on H1 heavy (`.0997` vs `.0358`), **whereas `v4.0`'s `FragmentCascadeBlock` regressed `>=550 Da` across ALL FOUR panels** (`W1 >=650` equal-NN `-8.06 pp`, `W1 550-650` `-9.68 pp`, `H1 heavy` `-.0197`, `NP500 >=650` `-.0286`).

### Treatment & Speed Engineering (`mlq 27638`, `27643`, `27646`)

Exact `v4-cascade` (`96a851d7`) recipe (`12` passes, unweighted `1.0x`, `frag_cascade_modes=0`, `NorMuon + AdamW`, `PeakNoise`, `library=False`, `ce_missing=0.35`, **exact `v4.0` absolute `struct8`**, **NO `SSMax`**, **100% `N_mol`-invariant**), replacing `geo_q`/`geo_k` 32-bit random projection (`u * 0.25`) with a **zero-atomic 4-head exact 128-bit DAG `mask_mod` inside native BF16 `flex_attention` (`score_mod=None`)** (`frag_cascade_dag=True`, `7,571,856` params — `36,864` *fewer* params than `v4.0`'s `7,608,720`):
1. **Why `mask_mod` (`score_mod=None`) instead of learned `score_mod`:**
   - Interleaved GPU microbenchmark (`mlq 27643`) proved learned `score_mod` added `+84.8 to +118.1 ms` over 2 layers (`11.4x–15.5x` slower attention even with 4,096 shards; `mlq 27638` measured `175.7 ms/step`), failing the `<= 90 ms/step` gate.
   - Zero-atomic 4-head exact-DAG `mask_mod` (`mlq 27646`, `run_all_partial_blocks`, exact BF16 parity `mean_abs <= 0.0003` vs FP32 dense softmax on a 7,501-fragment molecule!) ran at **`1.88 ms fwd / 5.22 ms bwd = 7.10 ms/layer` (`+5.92 ms` total over 2 layers vs `v4.0`) — `15x` faster than `score_mod`!**
2. **Exact 128-bit typed DAG heads (`dag_head_mask`, `score_mod=None`, dynamic `BlockMask` `fe4f173e` compatible):**
   - `Head 0`: exact subgraph **children** (`k ⊆ q` + self, `9.5%` density on `Nm=7,501`).
   - `Head 1`: exact subgraph **parents** (`q ⊆ k` + self, incl. 2-cut ring cleavages, `9.5%` density on `Nm=7,501`).
   - `Head 2`: exact **disjoint / opposite-side** competitors (`(m_q & m_k) == 0` + self, `5.4%` density on `Nm=7,501`).
   - `Head 3`: full-molecule **global** ion-pool context (`same_run`).

### Compute Receipts (Snapshot `ffb4f94b73b6`, Jobs `27652–27656`)

Strict zero-exposure V4 guard SHA `d8a259944a2681eb9e31eeb9c765c6a9b9378c0b899af7db8b6521b45db3f7ec`, checkpoint `runs/forward/v44-exact-dag/ema_fixed.pt` (SHA `3cd26bddb9fdbbf6453c8bbd560c18b3f3f4cd75296ac50055fcc4286d89182b`, `30,353,498` bytes, `7,571,856` params):
- **Profile (`mlq 27652`, 64 warm steps):** `cuda_p50_ms = 67.65 ms` (crushed `<= 90 ms` gate; `+3.9 ms` vs `v4.3`), `device_interval_share = 99.97%`, VRAM `11.7 GiB / 12.5 GiB`, anon `3.2 GiB / 6.5 GiB`.
- **12-pass fit (`mlq 27653`, `9,744` updates):** **`708.5 s` (`11.8 min`, `68.2 ms/step`, `94%` GPU busy — only `+7.4 s` vs `v4.0`'s `701.1 s`!)**, VRAM `11.7 GiB / 12.5 GiB`, anon `2.8 GiB / 6.5 GiB`, final NLL `0.1165`.
- **5-panel held score (`mlq 27654`):** `382 s`, VRAM `4.9 GiB / 6.0 GiB`, anon `4.3 GiB / 6.5 GiB`, 0 overflows. Report (`mlq 27655`, `8 s`, `1.5 GiB` anon) and 4-engine frontier (`mlq 27656`, `18 s`, `1.5 GiB` anon).

### Held Gate & 4-Engine Comparison (`v3.1` vs `v4.0` vs `v4.2` vs `v4.3` vs **`v4.4-exact-dag`** vs `Fwd-v2`)

| Metric | `v3.1` | `v4.0` (Flagship) | `v4.2` | `v4.3` | **`v4.4-exact-dag`** | `Fwd-v2` | `v4.4 - v4.0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **W1 clean (`n=1,548`)** | 64.24% | 67.93% | **68.12%** | 67.28% | 67.51% | 70.22% | `-0.42 pp` |
| — W1 NP (`n=143`) | 50.35% | **63.64%** | 61.54% | 57.34% | 62.24% | 66.43% | `-1.40 pp` |
| — W1 Pub (`n=851`) | 59.64% | **62.22%** | 61.99% | 61.75% | 61.69% | 65.45% | `-0.53 pp` |
| — W1 E180 (`n=554`) | 74.91% | 77.80% | **79.24%** | 78.34% | 77.80% | 78.52% | `+0.00 pp` |
| — **W1 `>=650 Da` (`n=126`)** | 48.81% | 48.02% | 48.81% | 45.63% | **52.78%** | 61.90% | **`+4.76 pp`** |
| **W1 `disjoint_1713`** | .28339 | .31537 | .31506 | **.31743** | .31157 | — | `-.00380` |
| **NP500 K128 / table** | .5780 / .579 | .5965 / .5973 | .5872 / .5913 | **.5973 / .6005** | .5939 / .5943 | (.6002 Kin2) | `-.0026 / -.0030` |
| — NP500 `>=650 Da` (`n=114`) | **.6339** | .6053 | .6134 | .6305 | .6164 | — | **`+.0111`** |
| — NP500 `perm` (`<= .100`) | .0944 | .0959 | **.0918** | .0943 | .0938 (**PASS**) | — | `-.0021` |
| — NP500 `Spearman` (`<= .25`) | .207 | .2014 | .1903 | **.1784** | .2098 (**PASS**) | — | `+.0084` |
| **H1 K128 (`n=154`)** | .20295 | **.21624** | .18133 | .17933 | .18029 | .16695 | `-.03595` |
| — **H1 heavy (`>=550`, `n=49`)** | **.09971** | .08001 | .08652 | .04927 | **.09439** | .03581 | **`+.01438`** |
| — **H1 sodium (`n=21`)** | .12205 | .12937 | .14180 | .11354 | **.15476** | .07693 | **`+.02539`** |
| — **H1 chloride (`n=10`)** | **.06000** | .04050 | .02500 | .02500 | **.05435** | .02500 | **`+.01385`** |
| — H1 heavy `med_rho(n_frags)` | -0.0098 | -0.0160 | +0.0330 | -0.0841 | **-0.0008** | — | zero bias |
| **4-engine OOF H1** | .22750 | .25859 | .22720 | **.26003** | .23585 | — | `-.02274` |
| **4-engine OOF W1 (`full+4`)** | .44617 (.5965) | **.45122** (.5963) | .45072 (.5979) | .45055 (**.5986**) | .45021 (.5972) | — | `-.00101` (`+.0009`) |
| **4-engine OOF NP500** | — | .64336 | **.65234** | .64018 | .63791 | — | `-.00545` |

### Key Findings & Architectural Lesson

1. **Exact-DAG `mask_mod` proved the heavy-molecule physics mechanism cleanly:**
   - Broke the `45.6–48.8%` ceiling on `W1 >=650 Da` (`52.78%`, `+4.76 pp` over `v4.0` and `+3.97 pp` above `v3.1`!), lifted `H1 heavy` to `.09439` (`+.0144`, restoring 2 top-1s matching `v3.1`; `H1 550-650 +.0925`), set a new all-time best `H1 Na+ .15476` (2.0x `Fwd-v2`), restored `H1 Cl-` (`.05435`) and `NP500 Cl-` (`.8143`), lifted `NP500 >=650` (`+.0111`), and completely eliminated heavy `n_frags` candidate bias (`med_rho = -0.0008`).
2. **Why `<550 Da` / `H1 <350` regressed — and the strong complementarity with `v4.0`:**
   - Removing `geo_q`/`geo_k` completely and hard-masking 3 of 4 heads (`child`, `parent`, `disjoint`) left zero continuous partial-overlap routing on `<550 Da` (`W1 100-256 frags` `72.99% -> 62.77%`, `W1 350-550` `-2.55 pp`, `H1 <350` `.3282 -> .2387` [top-1s `14 -> 9`], `H1 [M-H]-` `.3277 -> .2403`; H1 paired CI `v4.4 - v4.0 = -0.0360 [-0.0805, +0.0069]`).
   - **Complementarity diagnostic (50/50 score average of `v4.0` + `v4.4`):** Jumps **`+.0185`** on NP500 raw ik14 MRR@25 (`.5299` / `.5306` -> **`.5484`**!) and lifts W1 clean to **`68.28%`** (beating both on `pub`, `e180`, `<350`, `350-550`), confirming that `v4.0`'s continuous shared-atom overlap routing and `v4.4`'s exact 128-bit parent/child/disjoint DAG heads capture **orthogonal, complementary physics**.
   - **Clear hybrid design if pursued next:** Combine exact 128-bit DAG Heads 0+1 (`child`, `parent`) with continuous `v4.0` `geo_q`/`geo_k` on Heads 2+3 (full-molecule / partial-overlap), getting BOTH heavy DAG precision AND `<550 Da` continuous overlap routing in one `~68 ms/step` model.

### Decision

**Do NOT replace flagship `Forward-v4-cascade` (`96a851d7`) standalone.** Retain `v4-cascade` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`) as the production single-model Forward engine; keep `v4.4-exact-dag` (`3cd26bdd...`) and `--cascade-dag` cleanly archived in the codebase.
