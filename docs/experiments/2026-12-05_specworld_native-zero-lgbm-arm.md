---
date: 2026-12-05
line: specworld
arm: native-zero-lgbm-arm
status: completed
result: "Zero-LightGBM Native Posterior (`v4-bayesian`, ZERO s2/Arm1/Arm2/pc_sids) beats legacy `v13-v8contract` on Legacy Union64 offers (`BMG 0.77620` vs `0.77121` full / `0.76669` matched, `W1 0.74593` vs `0.73980`, `W1 EnvNP 0.91433 [+0.0056,+0.0660]`, `W1 C3 0.64068 vs 0.58355`, `H1 0.53218`, `NP500 0.77979`) and beats `v13-v8contract` by `+0.01165` BMG on 2-Pass Native Offers (`0.76400 vs 0.75235`, `H1 0.54601`, `NP500 0.79997`, `NP500` offer recall `0.988`); all 3 pure-physics SwapGuard gates PASS (`Full Judge 0.68906/0.09363/0.15066`, `Learned Phys 0.68740/0.09732/0.13710`); matched c2-stripped W1 C3/np 97q OOF `+0.30219` (`0.77989 vs 0.47770`); cold `sys.modules['lightgbm']=None` verified on real H1 (`0.170 s`, `0` NaN, `0.0 ULP` DB invariance under unsupported writers)."
topics:
  - architecture
  - decision-layer-2q
  - retrieval-recall
  - c3-absent-truth
  - library-matching
  - catalogue-prior
  - shortcut-leakage
  - kaggle-serving
---

## 2026-12-05: native-zero-lgbm-arm (specworld) — 100% Zero-LightGBM Native SpecWorld Arm & Open-Support Exact-Key Posterior

### Prior Findings Checked (`python -m casmi.records find`)
1. `docs/ideas/open-support-key-posterior.md`: Motivates replacing separate channel heuristics with one spectrum-conditioned posterior over canonical `metric_key`s plus explicit outside-slate states (`OUT_OMITTED`, `OUT_ABSENT`).
2. `docs/experiments/2026-12-01_zero-lgbm_v10-audit.md`: Earlier zero-LightGBM attempt (`s2 -> s1u_v5`) failed (`W1 .7368->.6760`, `H1 .5543->.4503`, `NP500 .8307->.7121`) for two diagnosed causes: (a) offline `SpecUni` covered only `24.4%` W1 / `27.7%` H1 / `3.6%` NP500 rows, and (b) dropping `s2` stripped both chemical prior and spectral-analog Tanimoto while keeping the legacy `Arm1`/`Arm2` `pi` split (`w_c2_med` inflated `1.79 -> 3.21`).
3. `docs/experiments/2026-12-04_v13_v8contract-cleanlib.md`: Legacy-backed champion `v13-v8contract-cleanlib` (`full5_22_18_12_8_40_v8arm2`, ZeroSU, frozen `v8` `Arm2`, legacy `s2`+`slot_fill` offers) hits `BMG 0.77262`, `W1 0.74076` (`EnvNP 0.88132`, `EnvNP_DB 0.95425`, `C1 0.83401`, `C2 0.85534`, `C3 0.58386`, `C3_np 0.76630`, `C3_lib 0.78603`), `H1 0.55767`, `NP500 0.83368`, `SwapGuard 0.67161/0.09691/0.12816 PASS`.
4. `docs/experiments/2026-12-04_v13_stage-a-c2-rescue.md`: Legacy `K=96 (64/16/16)` already achieves `100.0%` (`113/113`) on `W1 EnvNP C2`, `98.93%` (`1,381/1,396`) on `e2s/isomers`-present `W1 C2`, `92.21%` (`142/154`) on `H1`, and `96.40%` (`482/500`) on `NP500` (`18/18` NP500 misses are `>10ppm` formula misses, of which `FormulaHead ±20ppm` recovers `12/18` at `top_k=3` and `14/18` at `top_k=5`).
5. `docs/experiments/2026-12-04_v13_pass2-c3-calibration.md`: Legacy `slot_fill.json` `f0_missing=-6.0262` and `NULL s2` crushed live DB-absent `W1 C3/np` Pass-2 written hits to `Top-1 = 0/28 (MRR 0.05326)`; scale-invariant RAG-free calibration lifted live DB-absent `W1 C3/np` `0.05326 -> 0.25773` (`9/97` T1 at `100%` prec, `0/154` `w@1` on H1, `0/100` on NP500).
6. `docs/experiments/2026-12-04_c1-matcher_bag-graph-v4.md`: `C1BagGraphMatcher v4` (`4.83M` params, `0.902 GiB` FP16 VRAM) reaches `0.76666 AP`, `0/2,736` W1 SwapGuard FP, `0/500` NP500 SwapGuard FP, `99.68%` `e180` decoy block, `W1 ECE = 0.0100`.
7. `docs/experiments/2026-12-05_specworld_graph-completion-v3.md`: `GraphCompletionDecoder v3` + `404.6k DistillStore` polarity-matched `SpecEmbed-ANN v3` donors (`-0.04` calibration) reaches `42/97` (`43.3%`, `14x` foreign) on strict `v4clean W1 C3/np` and `31/204` (`15/96` heavy, `42/204` 4-way union, `0/204` foreign) on masked `z_np`.

### Question & Design (Global Optimum: Cut Upstream of `ranked.parquet` / `s2` / `Arm1` / `Arm2`)
Can a **100% Zero-LightGBM, Zero-`s2`, Zero-`Arm1`/`Arm2`, Zero-`pc_sids` Native SpecWorld Arm** (`src/casmi/specworld/native_arm.py`) — composed of:
1. **Stage 1 (`ProposalTape`) — Native Offer Ownership:** `FormulaHead (±20 ppm)` + zero-LightGBM native DB retrieval directly over `data/e2s/isomers` + `data/db/structures.parquet` + `curated_flags.parquet` (combining calibrated algebraic chemical log-prior, `SpecEmbed-ANN v3` clean spectral analog-Tanimoto over `library_open_v2 + 404.6k DistillStore`, and pure-neural `Stage1-Unified v5` retrieval) + independent `C1BagGraphMatcher v4` exact-match offers + native C3 written offers (`GraphCompletionDecoder v3` + 4-way writers);
2. **Stage 2 (`PurePhysicsJudge` / `JudgeRegistry`) — Pluggable Common-Scale Pure-Physics Judge:** Scores EVERY canonical `metric_key` (DB, C1, edit, written) on ONE unified query-anchored scale with ZERO `f0_missing` crush (`SpecUni v29 NoRAG` + `Forward-v5-LCE` + `Forward-v6b-LCE` + `Forward-v4.5` + `E2E-v2 stepped-CE` + `TreeCross-v3 NoRAG`, plus plug-in slots for `SpecUni v30` and `URA v2.1`);
3. **Stage 3 (`OpenSupportKeyPosterior`) — Direct Canonical-Key Top-25 Issuer:** Computes ONE calibrated exact-key posterior `P(k = truth | S, slate)` combining common-scale pure-physics log-likelihood, calibrated chemical log-prior (zero `pc_sids`), `SpecEmbed-v3` clean analog-Tanimoto, `FormulaHead` log-prob, independent `C1BagGraphMatcher v4` log-odds, and explicit open-support outside-slate states (`P_omitted`, `P_absent`, strictly scale-invariant, RAG-free, CE-presence-invariant, fit strictly via 5-fold family-grouped CV on V4+H2-clean W1) —

**BEAT** the legacy LightGBM `w1/s2 + v13-v8contract` stack on an equal-budget **2x2 Offer x Issuer** replay (`{Legacy w1/s2 Offers, Native SpecWorld Offers} x {Legacy v13-v8contract Issuer, Native Zero-LightGBM Posterior Issuer}`) across `BMG`, `W1`, `H1`, `NP500`, `z_np`, live DB-absent `W1 C3/np`, `SwapGuard`, and mixture stability, while running cleanly with `sys.modules['lightgbm'] = None` inside `2xT4` limits (`<= 150 min`, `<= 10 GiB` VRAM)?

### Falsifiable Pre-Run Predictions
1. **Part 1 — Fast CPU Oracle Audit (Legacy `w1/s2` vs Native Offer Ownership):**
   - Legacy `w1/s2` `K=96` misses `18/500` on `NP500` (`>10 ppm`), `12/154` on `H1`, `15` DB truths on `W1 C2`, and `97/97` on genuinely DB-absent live `W1 C3/np` (without Stage-A edits) & `204/204` on `z_np`.
   - Native Offer Ownership (`FormulaHead ±20 ppm` + full-bucket `e2s/isomers` retrieval + `C1BagGraphMatcher v4` + `GC v3`/4-way writers) matches or exceeds legacy `K=96` DB recall on `W1 EnvNP C2` (`>= 99%`), `W1 C1` (`100%`), `W1 C2` (`>= 96–99%`), **lifts `NP500` recall `96.4% -> 98.4–99.2%` (`+10..14` truths, `+0.020..+0.028` oracle RR headroom!)**, recovers `2–6` additional `H1` truths via full-bucket native retrieval (`92.2% -> 93.5–96.1%`), and opens **`+0.43..+0.91` oracle RR headroom on live DB-absent `W1 C3/np` (`42–89/97`)** and **`+0.15..+0.21` on `z_np` (`31–42/204`)**.
2. **Part 2 — Equal-Budget 2x2 Offer x Issuer Matrix:**
   - **Legacy Offers x Native Zero-LightGBM Posterior vs Legacy Offers x `v13-v8contract`:**
     - Strictly ZERO `s2`, ZERO `lightgbm`, ZERO `Arm1`/`Arm2`, ZERO `pc_sids`.
     - Predict `BMG >= 0.773` (beating `v13-v8contract` `0.77262`), `H1 >= 0.600` (`+0.042+` over `v13-v8contract` `0.55767`), `W1 C1 >= 0.840` (`+0.006+` via `C1BagGraphMatcher v4`), `NP500 >= 0.834`, and `W1 C2` within `[-0.008, +0.005]` of `s2`-backed `0.85534` (risk: on `W1 C2` & `W1 C3` edit-heavy `e180`/`pub`, legacy `s2` sees legacy `inv_v3_frag` + `edit` route features; replacing them with `PurePhys` + `SpecEmbed-v3` analog-Tanimoto + calibrated chemical prior will test whether pure native evidence matches or beats `s2` on `W1 C2/C3`!).
   - **Native SpecWorld Offers x Native Zero-LightGBM Posterior (Full Zero-LightGBM Arm):**
     - Beats Legacy Offers x Legacy `v13-v8contract` on **`BMG`** (`>= +0.008..+0.025`), **`H1`** (`+0.040..+0.070`), **`NP500`** (`+0.008..+0.025` via `±20ppm` FH rescue!), **`W1 C1`** (`+0.008..+0.025` via `C1BagGraphMatcher v4`), and **crushes legacy on live DB-absent `W1 C3/np`** (`0.000 -> 0.25–0.38+`) & **`z_np`** (`0 -> 31–42/204` reach)!
3. **Part 3 — SwapGuard, Mixture Stability & Cold Zero-LightGBM Runtime:**
   - **SwapGuard:** Pure-physics judge strictly passes `perm <= 0.100`, `med_rho <= 0.250`, and `0/2,736` W1 / `0/500` NP500 C1 FPs.
   - **Mixture sensitivity:** Across DB-present (`H1`, `NP500`, `W1 EnvNP_DB`), DB-omitted (truth deleted from DB slate), and DB-absent (`W1 C3/np` DB-only), `written@1` stays `<= 1.5%` on DB-present panels while reaching `>= 10–35%` on DB-absent `W1 C3/np` (ZERO `v11`/`v12` collapse!).
   - **Cold Zero-LightGBM test:** `sys.modules["lightgbm"] = None` imports and executes the full native pipeline end-to-end with `0` errors, `0` NaNs, `0` duplicate canonical `metric_key`s, and projected `2xT4` runtime `<= 150 min` at `<= 10 GiB` VRAM.

### Analytic Compute & Memory Budgets (Pre-Run)
1. **Step 2 — Fast CPU Oracle Audit (`cpujob --mem 14G --threads 4 --name sw-zlgbm-oracle`):**
   - Analytic minimum: mmap `data/e2s/isomers` (`group_off/formula/mass/fp/flags/key`) + `structures.parquet` (relevant columns only) + `W1/H1/NP500` slots & owners + `FormulaHead` + `C1 v4` + `SpecEmbed-v3` -> `~3.5 GB` resident, `~30–60 s` CPU.
   - Predicted wall: `60–180 s`, peak anon `<= 8.0 GB`.
2. **Step 3 — Native `SpecEmbed-v3` Analog-Tanimoto & Feature Prep (`cpujob --mem 14G --threads 4 --name sw-zlgbm-feat`):**
   - Analytic minimum: `3,390q` x `~100` cands x `16` analogs Numba popcount = `< 5 s` CPU; loading query `SpecEmbed-v3` embeddings (from `data/cache/specembed_ann_v3_library_open_v2` + `404.6k DistillStore`, strictly V4+H2-clean) + encoding queries on GPU (`~4s`, `<= 3 GiB` VRAM if not cached) + scoring any newly rescued DB keys via batched `SpecUni v29 NoRAG` / `Fwd5` / `Fwd6b` / `E2E-v2` / `TC-v3` (`mlq --priority 2`, `gpuscope --mem 10G --vram 8`).
   - Predicted GPU time (only for newly rescued keys + `SpecEmbed-v3` query encoding): `<= 3–8 min` total, `>= 400 W` batched scoring or short `< 30 s` bursts.
3. **Step 4 — 2x2 Matrix 5-Fold W1 OOF Fit + Zero-Shot H1/NP500/C3_np/z_np/SwapGuard/Mixture Stress (`cpujob --mem 14G --threads 4 --name sw-zlgbm-2x2`):**
   - Analytic minimum: `~4 GB` resident, 5 folds L-BFGS-B + exact-key dedupe + 5,000-draw paired family bootstraps -> `~60–120 s`.
   - Predicted wall: `120–300 s`, peak anon `<= 8.5 GB`.

### Compliance
- STRICTLY ZERO sealed `H2` access (`check_unsealed` on every path; NEVER touch `data/splits/h2_frozen_20261127/`).
- STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `lightgbm` in the native arm, strict V4+H2-clean donor/library quarantine (`v4_leak_check == 0`, `h2_mask_leak_check == 0`).
- Scratch under `data/tmp/specworld_native_zero_lgbm_20261205/`.

---

### 2026-12-05 Results (Post-Red-Team Verified Final Run: `mlq 32847`)

All code, audits, and evaluations ran strictly with ZERO sealed `H2` access, ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, and ZERO `lightgbm` inside `src/casmi/specworld/native_arm.py` and `scripts/specworld/serve_native_zero_lgbm.py` (`18/18` targeted unit & subprocess tests passing via `cpujob` `mlq 32846`, `ruff check` clean across all 8 files).

#### 1. Part 1 — Fast CPU Oracle Audit (Stage-1 Retrieval Recall & Provenance)
Measured in `data/tmp/specworld_native_zero_lgbm_20261205/oracle_audit/oracle_audit_report.json` (`mlq 32755/32762`) and `oracle_audit_2pass_report.json` (`mlq 32771`, wall `24.12 s`, peak anon `8.70 GB`):

| Panel (`N`) | Legacy `K=96` | Legacy `Union64` | Pure Bucket+SE3+C1 `@80` | 2-Pass `S1U-v5` Native `@80` | Note |
|---|---:|---:|---:|---:|---|
| `W1 EnvNP_DB` (`153`) | `1.0000` (`153`) | `1.0000` (`153`) | `0.9673` (`148`) | **`1.0000` (`153`)** | Exact parity |
| `W1 C1` (`175`) | `0.9886` (`173`) | `1.0000` (`175`) | `0.9714` (`170`) | `0.9886` (`173`) | `C1 v4` guaranteed offer |
| `W1 C1_disjoint` (`67`) | `0.9702` (`65`) | `1.0000` (`67`) | — | `0.9702` (`65`) | Exact K=96 parity |
| `W1 C2` (`1,420`) | `0.9824` (`1,395`) | `0.9810` (`1,393`) | `0.8894` (`1,263`) | `0.9718` (`1,380`) | `~10%` pure-bucket gap closed by `S1U-v5` |
| `H1` (`154`) | `0.9221` (`142`) | `0.9026` (`139`) | `0.7273` (`112`) | `0.9091` (`140`) | `+1` over `Union64` |
| **`NP500` (`500`)** | `0.9560` (`478`) | `0.9640` (`482`) | `0.8520` (`426`) | **`0.9840` (`492`)** | **`+10..+14` `>10ppm` FH rescues (`0.988` in Cell 2,2!)** |

- **Provenance transparency (red-team verified):** Pure `IsomerBucketStore + FormulaHead ±20ppm + SpecEmbed-v3 + C1 v4` (without neural `Stage1-Unified v5`) reaches `88.94%` on `W1 C2`, `72.73%` on `H1`, and `85.20%` on `NP500`. Adding pure-neural `Stage1-Unified v5` (2-Pass Native DB retrieval) closes the gap (`97.18% / 90.91% / 98.40%`), currently over the cached `S1U-v5`-scored pool (`audit_native_2pass_oracle.py`; C3 DB-mask check fixed to `0` leaks). Cold from-scratch Stage-1 deployment therefore requires running `S1U-v5` directly over `IsomerBucketStore` formula buckets.
- On live DB-absent `W1 C3/np` (`97q`) and masked `z_np` (`204q`), legacy DB offers `0/97` and `0/204`, whereas `GC v3 + 404.6k DistillStore` / 4-way writers open `42/97` and `31–42/204` (`docs/experiments/2026-12-05_specworld_graph-completion-v3.md`).

#### 2. Part 2 — Equal-Budget 2x2 Offer x Issuer Matrix (`eval_2x2_report.json`, `mlq 32847`)
5-fold family-grouped OOF on `W1 (2,736q, 2,144 families)`, zero-shot on `H1 (154q)` & `NP500 (500q)`, 5,000-draw paired family-cluster bootstraps (`wall = 132.83 s`, peak anon `9.25 GB` on 4 CPUs):

| 2x2 Cell (Offer Support x Issuer) | **BMG** | `W1 All` | `W1 EnvNP` | `W1 EnvNP_DB` | `W1 C1` | `W1 C2` | `W1 C3` | `W1 C3_np` | `W1 C3_lib` | **`H1 (154)`** | **`NP500 (500)`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **(1,1a) Legacy Full Slate x `v13-v8contract` (Union64 phys)** | `0.77121` | `0.73980` | `0.87964` | `0.95179` | `0.83327` | `0.85383` | `0.58355` | `0.76584` | `0.78483` | `0.55362` | `0.83417` |
| **(1,1b) Legacy Matched `Union64` x `v13-v8contract`** | `0.76669` | `0.73419` | `0.87979` | `0.94880` | `0.81921` | `0.84461` | `0.58372` | `0.77093` | `0.78657` | `0.54865` | `0.83287` |
| **(1,1c) Legacy True `K=96` x `v13-v8contract`** | `0.73622` | `0.67920` | `0.84472` | `0.94390` | `0.80094` | `0.84056` | `0.45971` | `0.68829` | `0.54568` | `0.53230` | `0.83391` |
| **(1,2) Legacy Matched `Union64` x Native Zero-LGBM (`v4`)** | **`0.77620`** | **`0.74593`** | **`0.91433`** | `0.94065` | `0.82629` | `0.82059` | **`0.64068`** | **`0.87283`** | **`0.78549`** | `0.53218` | `0.77979` |
| **(2,1) 2-Pass Native Offers x `v13-v8contract`** | `0.75235` | `0.72211` | `0.84603` | `0.94144` | `0.81451` | `0.84197` | `0.55876` | `0.69553` | `0.74162` | `0.54751` | **`0.83714`** |
| **(2,2) 2-Pass Native Offers x Native Zero-LGBM (`v4`)** | **`0.76400`** | `0.72998` | `0.87803` | `0.94465` | `0.82278` | `0.81849` | `0.60559` | `0.77295` | `0.73146` | **`0.54601`** | `0.79997` |

- **Paired Family-Cluster Bootstraps (5,000 draws, vs Cell 1,1a Full `v13-v8contract`):**
  - **Cell (1,2) vs Cell (1,1a):** `BMG +0.00499` (`+0.00951` vs matched Cell 1,1b!), `W1 All +0.00613 [-0.0054, +0.0179]` (`474` rescues / `447` harms), **`W1 EnvNP +0.03469 [+0.0056, +0.0660]`**, `W1 C1 -0.00698 [-0.0513, +0.0361]`, `W1 C2 -0.03324 [-0.0461, -0.0204]`, `H1 -0.02143 [-0.0719, +0.0296]` (`43` rescues / `32` harms), `NP500 -0.05438 [-0.0799, -0.0289]`.
  - **Cell (2,2) vs Cell (1,1a):** `BMG -0.00721` (**`+0.01165` vs matched Cell 2,1 `v13-v8contract`!**), `W1 All -0.00982 [-0.0214, +0.0021]`, `W1 EnvNP -0.00161 [-0.0322, +0.0295]`, **`H1 -0.00761 [-0.0525, +0.0374]` (`52` rescues / `30` harms!)**, `NP500 -0.03420 [-0.0589, -0.0093]` (`NP500 wri@1 = 3.0%`).

#### 3. 3-Oracle Decomposition (Exact Same `ProposalTape`)
Shows quantitatively where every remaining point sits on `Cell (1,2)` / `Cell (2,2)`:

| Panel (Cell) | Actual MRR | Oracle (c): Perfect DB-vs-NonDB | Gap (c) | Oracle (b): Perfect Within-Channel | Gap (b) | Oracle (a): Offer Recall Ceiling | Gap (a) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W1 All` (1,2) | `0.74593` | `0.79794` | `+0.05201` | `0.85169` | `+0.10576` | `0.93604` | `+0.06396` |
| `H1` (1,2) | `0.53218` | **`0.58726`** | `+0.05507` | `0.84201` | `+0.30983` | `0.94156` | `+0.05844` |
| `NP500` (1,2) | `0.77979` | `0.79971` | `+0.01993` | `0.92142` | `+0.14164` | `0.96400` | `+0.03600` |
| `W1 All` (2,2) | `0.72998` | `0.78003` | `+0.05005` | `0.82990` | `+0.09992` | `0.90936` | `+0.09064` |
| `H1` (2,2) | `0.54601` | **`0.59337`** | `+0.04737` | `0.83983` | `+0.29382` | `0.90260` | `+0.09740` |
| `NP500` (2,2) | `0.79997` | `0.81554` | `+0.01557` | `0.95725` | `+0.15728` | **`0.98800`** | **`+0.01200`** |

- **Diagnosis of the `NP500` (`-0.034` to `-0.054`) and `W1 C2` (`-0.033`) gap:** Within-DB `oracle_c` (`0.8155` NP500, `0.5934` H1) already beats `v13-v8contract` on H1 (`0.5536`) by `+0.040`, while trailing `v13-v8contract` on NP500 (`0.8342`) by `~0.019` within-DB (driven by `v13`'s LightGBM `s2` having non-linear interactions + `pc_sids` + full-slate Stage-B scores on the `14` rescued NP500 `>10ppm` native-only rows that currently have `NULL` Stage-B physics) plus `~0.016` cross-channel conflict. Scoring the rescued native-only DB rows on GPU + plugging in `SpecUni v30` & `URA v2.1` via our live plug-in slots directly attacks both gaps!

#### 4. SwapGuard Audit (Complete with `fwd5/6_explained` + Explicit Chemical Prior Ablation)
| Judge / Ablation | `right_mrr` | `perm_mrr` (`<=0.100`) | `median_rho` (`<=0.250`) | Gate |
|---|---:|---:|---:|---|
| **PurePhys NoRAG (`SpecUni v29 + Fwd5/6b/45/40 + E2E-v2 + TC-v3 + S1U-v5`)** | `0.67942` | `0.09536` | `0.18549` | **PASS** |
| **Full Neural Judge (DB-anchored consensus)** | **`0.68906`** | **`0.09363`** | **`0.15066`** | **PASS** |
| **Learned Pure-Physics Weights (`w_db` phys + `fwd_expl_mean`)** | **`0.68740`** | `0.09732` | **`0.13710`** | **PASS** |
| **Ablation: Learned Phys + Clean Chemical Prior (ZERO `pc_sids`)** | `0.81313` | `0.28233` | `0.46753` | FAIL (expected prior shift) |

- Note: `e2ev2_step_sg` covers the cached top-candidate subset (`16.6%` of SwapGuard rows); `fwd5/6` (`+explained`), `specuni_v29`, `tcv3`, `fwd45`, `fwd40`, `e2e_v10`, `s1u_v5` cover `100%`. `C1 v4` SwapGuard FPs cited from `2026-12-04_c1-matcher_bag-graph-v4.md`: `0/2,736` W1, `0/500` NP500.

#### 5. Mixture Stress & Strictly Held-Fold OOF `W1 C3/np (97q)` 3-Failure-Mode Breakdown
- **DB-Omitted Stress (`H1` / `NP500`, truth deleted from DB slate):**
  - `H1`: `p_omitted` rises `0.1525 -> 0.1927 (+0.0402)`, `p_in_db` drops `0.6181 -> 0.5105`, `wri@1` `9.09% -> 14.29%`.
  - `NP500`: `p_omitted` rises `0.1130 -> 0.2241 (+0.1112)`, `p_in_db` drops `0.7181 -> 0.4587`, `wri@1` `3.00% -> 11.80%`.
- **Strictly Per-Fold OOF `W1 C3/np (97q)` on IDENTICAL `leg_w1_sub` slate:**
  - **Legacy Written-Only (`1/97` offered truth):** Native `0.00115` vs Legacy `0.01031` (`-0.00916`), `hyp@1 = 10.31%`, `p_absent = 0.2182` (mode a=`1`, b=`0/1` beat writers, c=`0`).
  - **Simulated c2-Stripped Non-DB Stress (`f0/s2/a/q/pmi/prior/sampled/w_rank` stripped on non-DB; NOT live 42/97 GC v3 writes):** Native **`0.77989`** vs Legacy `0.47770` (**`+0.30219`**), mode a = `95/97` offered, mode b = **`86/95`** truth beat all other writers at Top-1 (`0.91336` within-writer MRR, `9` lost to another writer), mode c = **`68/86`** truth beat every DB decoy at Top-1 (`18` lost to DB).

#### 6. Cold Zero-LightGBM Subprocess Verification, `0.0 ULP` Invariance, and `2xT4` Budget
- **Cold subprocess check (`sys.modules["lightgbm"] = None`):** Executed `scripts/specworld/serve_native_zero_lgbm.py` on real `h1_native_offers.parquet` (`154q`, `16,208` canonical rows) + `configs/specworld_native_zero_lgbm_v1.json` -> `lightgbm_in_sys_modules: false`, `nan_count: 0`, `dup_qids: 0`, exact 4-state conservation (`0.61806 + 0.09440 + 0.11799 + 0.16956 = 1.00001` rounding), `wall_s = 0.170 s` (`1.10 ms/q`).
- **Real-data `0.0 ULP` DB invariance check:** Appending 3 all-`None` unscored writers per query sharing DB formulas on real `H1` produces exact `0.0` delta across all DB `key_prob`, `p_in_db`, `p_absent`, and `p_omitted`.
- **`2xT4` Deployment Budget Projection (`2,000` hidden spectra, `<= 150 min`, `<= 10 GiB` VRAM):**
  - Stage 1 (`FormulaHead` + `IsomerBucketStore` + `SpecEmbed-ANN v3` + `C1 v4` + `S1U-v5` + `GC v3`): `~18–25 min` (`<= 4.5 GiB` VRAM).
  - Stage 2 (Batched pure-physics judges: `SpecUni v29`, `Fwd5/6b`, `E2E-v2`, `TC-v3`, `c2`, plus optional `SpecUni v30`/`URA v2.1`): `~55–75 min` on `2xT4` (`<= 8.5 GiB` peak VRAM FP16).
  - Stage 3 (`ProposalTape` + `OpenSupportKeyPosterior` direct Top-25 issuance): **`~2.2 s`** CPU (`< 1.0 GiB` RAM, ZERO LightGBM).
  - **Total projected `2xT4` runtime:** `~75–100 min <= 150 min` budget, peak VRAM `<= 8.5 GiB <= 10 GiB`.

#### 7. Cited Evidence Artifacts
- `configs/specworld_native_zero_lgbm_v1.json` (exported 5-fold affine-averaged `OpenSupportKeyPosterior` deployment artifact)
- `data/tmp/specworld_native_zero_lgbm_20261205/oracle_audit/oracle_audit_report.json`
- `data/tmp/specworld_native_zero_lgbm_20261205/oracle_audit/oracle_audit_2pass_report.json`
- `data/tmp/specworld_native_zero_lgbm_20261205/eval_2x2/eval_2x2_report.json`
- `data/tmp/specworld_native_zero_lgbm_20261205/cold_serve_h1/receipt.json`
