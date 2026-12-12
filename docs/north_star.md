# CASMI 2026 Global Optimum — Binding North Star

This is the binding architectural, epistemic, and evaluation contract for our global-optimum line. **Read Section 0 first after every compaction.** Update this document only when measured evidence genuinely changes the design — never devolve into patches, hype, or moving baselines.

---

## 0. Anti-Amnesia Ledger (Read First After Every Compaction)

### Board Reality & Hard Counter-Evidence (NEVER Omit)
- **Kaggle Leaderboard (`~133` public molecules, `±0.013–0.02` noise):** top of board **`0.578`**, public baseline notebook **`0.531`** (`~1,023` teams), our best **`0.529`** (`v13-v8contract-cleanlib`, `ref 59392985`), `v8 = 0.526`, `v11 = 0.516`, `v12 = 0.515`, **`v15.9 = 0.495`** (`-0.034` vs `v13`, 5th straight `+0.03` H2 gain that lost on board; serving harness proven!), `v10.6 = 0.492`, **`v22.1 = 0.293`** (first clean SpecAF3 rerun), **`v15.8 = 0.121`** (degraded fallback), `v22fs = 0.000` (missing GPU image pin).
- **Direct counter-evidence against our `SpecAF3` (`v20–v25.1`) line (exact `metric_key` vs `v13_shipped` `0.529` LB & `v8`):**
  - Full `all-W1`: `SpecAF3` Stage-B scored **`0.627` vs `v8` `0.735` (`-0.109`, `panel_gate_pass: false`)**.
  - `NP500 (500q)`: `v25.1` scored **`0.633` vs `v13_shipped` `0.834` (`-0.201* SIG`, 41:189)** — `R@25` `82%` vs `96%`.
  - `W1 C3/np (97q)`: `v25.1` scored **`0.620` vs `v13_shipped` `0.766` (`-0.146* SIG`, 15:42)**.
  - `H1 (154q, Orbitrap standards)`: `v25.1` scored **`0.649` vs `v13_shipped` `0.558` (`+0.091* SIG`)** — the panel LEAST predictive of LB (`H1` slope vs board `-0.20 ± 0.14`).
  - **Every gate is strictly against `v13_shipped` (`0.529` LB; `0.533` `W1_board_poststrat`, `0.623` `H2`, `0.834` `NP500`, `0.766` `W1 C3/np`, `0.954` `W1_EnvNP_DB`) and `v8` (`0.735` `all-W1`) — NEVER against a weak predecessor (`v24.1`/`v25`).**

### Non-Negotiable User Epistemic Directives (Verbatim)
- *"Be anxious about every part of the solution — always have the global optimum in mind as your North Star."*
- *"C1/C2 should be near 100%; failures are deep-rooted."*
- *"Breakthroughs against your predictions should make you rethink."*
- *"Be skeptical of legacy; don't devolve into suboptimalities and patches."*
- *"Require `>= +0.03` on `W1_board_poststrat` to claim a real win outside noise."*

### Open Doubts & What Could Still Be Wrong
1. We have **not yet** finished evaluating our unified single model (`SpecAF3-v8-Unified` plumbing run `mlq 34555` running now; `SpecAF3-v9-Optimum` in build) — until we beat `v13_shipped` cleanly on **paired per-query bootstrap delta CIs** across `timstof_nhood` (`e180`/`np`/`H2-EnvedaExt`), clean `c2`-off `W1-all`, and `EnvNP`, our global-optimum line is **unproven**.
2. `W1_board_poststrat` (`data/cache/board_poststrat_w1.json`) is **degenerate** (top-20 queries carry `47%` of weight; `44%` CE-absent and `26%` timsTOF were artifacts of free knobs absorbing difficulty shift, whereas `test.parquet` and `enveda-np-examples` have **CE on 100% of scans** and `100%` timsTOF). Steering uses the non-degenerate **Step-0 steering panel** (`timstof_nhood` `1,360q`, clean `c2`-off `W1-all`, `H2-EnvedaExt`) + the **6-param LOCO / 31-submission mechanistic eval**, reporting **paired per-query bootstrap delta CIs** vs `v13_shipped`. Note: `76.3%` (`45/59`) of `H2-MultiplexHeavy` failures are literal GNPS multiplex duplicate-scan collisions (`cos = 1.0000` under two annotations) — exclude duplicate-scan collisions from eval and audit training corpora (`Track 5`).
3. `W1 C3` single-structure masking leaves close congeners (`W1 C3/np` median `nn_lib = 0.776`, `W1 C3/pub = 0.744`, vs `z_np = 0.417`). On `v4clean z_np <= 460 Da` (`n=94`), the `>= 12%` R@25 rows (`18.1%` / `0.117` MRR) are **oracle-formula**, NOT blind (blind `SpecSynthon-Flow` is `3–7%` R@25; realistic blind C3 MRR is `~0.05–0.08`, EV `a * MRR ~ +0.01..+0.04`). Head C remains strictly secondary to `SpecAF3-v9-Optimum`'s joint `(K+1)` posterior.
4. On true unseen formulas at `±20 ppm` (`Track 2`), `H2-EnvedaExt` unseen (`n=43`) is `79.07%` Top-1 / `90.70%` Top-3 (`H2-MultiplexHeavy` `75.00%` / `86.11%`) with catastrophic Gaussian tail blowup (`NLL = 93.8` on poly-fluorinated formulas) -> `SpecAF3-v9-Optimum` uses **pure whole-DB `±20 ppm` marginalization (ZERO Top-N formula cutoff)** with a **Student-t / robust tail** in `FormulaHead`.
5. `GeMS` pseudo-label harvest precision is upper-bounded at `<= 53–60%` (likely `13–33%` on dark matter) -> ZERO GeMS pseudo-labels; use `GeMS` (`8.01M` real timsTOF spectra) strictly for **self-supervised** masked-peak pretraining if pretraining at scale.

---

## 1. Coherent 4-Step Unified Macro Plan (Single Model, Zero Stitched Patches)

**Objective:** One single unified model (`SpecAF3-v8-Unified`, `~62M` params / `~119 MiB` BF16) computing calibrated:
`log p(m_k | S) = log L_theta(S | m_k) + log pi_phi(m_k) - log Z(S)`
with an explicit `ABSENT` outcome, `metric_key` `logsumexp` dedup, and test-set transductive inference (Sinkhorn + MolNet). No stitched 4–6 model stacks, no hand-tuned linear weights, no stacked C3 proposer patches.

### Step 0 — Steering & Serving Path (Nothing Else Is Trustworthy Without It)
- **Board-format eval panel:** `raw_top256`, `min_frag_rel_int=0.002`, `instrument=unknown`, `44%` CE-absent, `--mask-w1-c3-db-truth` (`99f3e4d97`), `31.3x` skeleton-gated `metric_keys_s14` (`2eebaae95`).
- **Paired delta CIs:** Gate every model strictly on **paired per-query bootstrap delta CIs vs `v13_shipped`** (`all-W1` per pool `pub / e180 / np`, `W1_board_poststrat`, `H2` per-stratum `H2-EnvedaExt / H2-ExtZeroCE / H2-MultiplexHeavy`, `NP500` slices, `SwapGuard`, `cond_nll / top1_ece / absent_brier`).
- **Kaggle serving path:** Validated via isolated `python -I` `casmi_src.zip` rehearsal (`cd446f0d3`, `75/75` pass, `GO` checklist) and commit runs — **never waste submission slots on unverified or un-beating candidates**.

### Step 1 — One Unified Likelihood Model `p(S | m)` (Highest Leverage: Format + C2 Ordering)
One shared weak-peak, dual-polarity, zero-`instrument_emb` spectrum–molecule trunk (`SpecAF3-v8-Unified`, `.worktrees/specaf3-v8-unified`):
- **Observations:** `p_max=256` with cap/floor augmentation, `5` vectorized peak-physics features (`cross_scan_support` w/ `p=0.35` dropout, `has_multiscan_flag`, `log_snr_floor`, `is_isotope_peak`, `is_above_precursor`), `cross_grass_tau=0.001`, **zero `instrument_emb`**, `44%` CE-absent, `25%` clean dual-polarity `data/corpus` (`69,795` `[M+H]+ & [M-H]-` owners, `0` leaks), optional `GeMS` masked-peak SSL at scale (zero pseudo-labels).
- **Head A — Bi-Encoder Retrieval + Formula Head (on shared `H_spec`/`z_spec`):**
  - `2048`-bit FP + `d=256` JointCov over existing `data/e2s/isomers/fp.npy` (`< 10 ms/q` over `90.8M` DB) + `FormulaHead` (verified genuine MS2 inference: `0.7377 -> 0.9425` Top-1, `7.2x` NLL drop on `957` unseen-structure + unseen-formula `W1 C3` queries).
  - **Retirement bar:** Retires standalone `Spec2FP-v4` ONLY once it matches `W1 R@128 >= 0.957` and `MRR >= 0.51` at `instrument=unknown`, `raw_top256`.
- **Embedded Forward Physics (`ForwardPhysicsV5` inside the same trunk) + Cross-Encoder + Analog Cross-Attention:**
  - `L_bilat_gen` active on every step + `score_fwd_detached` anti-interference firewall (prevents Head-1 starvation); `SpecAF3AnalogCrossAttn` handles C1/library matching natively (no separate hand-gated C1 matcher); trained **listwise on serve-matched shortlists (`K >= 64..128` / sampled-softmax with `logQ` + isomer hard negatives, NOT `cands=20`)** + ungated `duel_sg` SwapGuard flatness loss.
- *Note:* `mlq 34483` (`SpecAF3-v8` `stageA`, `3k` steps, `cands=20`, `lr*0.075`) is strictly a **22-min format-adaptation probe** paired against `v7-GeMS` — NOT the full Step-1 trunk.

### Step 2 — Unified Posterior `p(m | S)` in the Same Model (Head B)
- Algebraic **Two-Loss Gradient Firewall** inside `UnifiedPosteriorHead`:
  `log p(m_k | S) = log L_theta(S | m_k).detach() + log pi_phi(m_k) - log Z(S)` (`0.000000` prior gradient into physics trunk), `metric_key` `logsumexp` dedup, `15%` truth-deletion for calibrated `P(absent | S)`.
- Separable prior `log pi_phi` over clean continuous `A1` (`data/cache/a1_priors_u8.npy`, zero `pc_sids`/`in_library`) + NP-DB membership + `is_c3`, cross-fitted with **board post-stratification weights** (never uniform W1).
- Followed by CPU-only **Tier-4 Transductive Inference** (`src/casmi/kaggle/transductive.py`: Sinkhorn uniqueness + MolNet smoothing, `< 20 ms`).
- *Fallback:* Until Head B beats it on Step-0 paired deltas, a cross-fitted listwise/LGBM combiner over raw columns (`compare_decision_layers.py`) serves strictly as the measured fallback.

### Step 3 — Unified C3 Writer Head (`Head C`, Staged Last)
- `6L` causal SMILES decoder (`15.05M` / `28.7 MiB` BF16) attached directly to `H_spec` + formula + retrieved neighbors (`UnifiedContextAttention`), with generated proposals competing directly in the **same unified `(K+1)` softmax** as DB candidates (**zero threshold `tau`**) and scored by the exact same trunk.
- **Gated on calibrated C3 priority:** Track 6's model-free probe algebra reconciles hidden DB-absent share to **`a ~ 0.28 [0.22, 0.33]`** (superseding the falsified `0.165` `board_poststrat_w1.json` figure). At `a = 0.28`, catalogue-present (`C1+C2 = 0.72`) still holds `~+0.265` board points remaining (dominated by C2 `~+0.19`) vs blind C3 EV `~+0.014..+0.022`, so Step 1+2 (`SpecAF3-v9-Optimum` present-truth ranking) stays primary, with Head C gated on offline top-k exact-hit rate (`k = 1/5/25`) on writer-unexposed C3.

---

## 2. Binding Pre-Registered `v9-vs-v13` Promotion Rule (Locked Before Any `v9` Numbers Exist)

**Pre-registered Promotion Rule:** `SpecAF3-v9-Optimum` is promoted over `v13_shipped (0.529 LB, permanently protected as Pick #1)` ONLY if it passes: (1) **Serve & Physics Parity:** eval-vs-serve parity Test #12 (`per-query rank corr >= 0.9999`), SwapGuard (`z_perm_true <= 0`), and a clean forced Kaggle rerun (`isolated_from_zip=true`, `fp16` T4-safe, `0` fallbacks); (2) **Leak-Free Apples-to-Apples Frame:** both `v9` and `v13` scored on identical whole-DB `±20 ppm` candidate windows for DB strata, with `c2-served` non-catalogue written rows removed from `v13` (and every stratum split by `c2-served` writer exposure), comparing DB strata and C3 strata strictly separately (never left-joining DB-only arms against C3 as `0.0`); (3) **Primary Strata & CI Threshold:** paired per-query 2,000-draw bootstrap 95% delta CI strictly `> 0` (targeting `>= +0.03`) on `timstof_nhood_W1` (`13-strong OOC4 RMSE 0.0223`) + `writer_unexposed_DB` (`pub-C2` diagnostic only, `e180 C2` demoted), with no significant regression on deduplicated `H2-EnvedaExt (109q, 0% PA, 0% writer exposure)` (dropping full `H2` / `H2-MultiplexHeavy` / `EnvNP_DB` as promotion gates); (4) **Out-of-Cohort Caveat (Track 16 Falsification):** Every W1 slice (including `writer_unexposed_W1` `+0.091*` / `13-strong +0.069*` and `timstof_nhood_W1` `+0.063*` / `13-strong +0.040*`) overpredicts `v15.9 (0.495 LB)` by `+0.038..+0.091`. Offline W1/H2 gates are therefore **necessary screening filters, NOT sufficient proof of cross-family board gain** — a clean Kaggle board submission is required to certify `SpecAF3-v9-Optimum` over `v13_shipped (0.529)`.

Every candidate release is additionally logged with proper scoring rules (`cond_nll`, `10-bin top1_ece`, `absent_brier`, `coverage_k`) and Kaggle rerun safety (`specaf3-failsafe` GPU Docker pin, `"machine_shape": "NvidiaTeslaT4"`, symlink scan, graceful degradation, zero `raise SystemExit`, isolated `python -I` zip rehearsal).

---

## 3. Explicit Stop-Doing List & Standing Engineering Rules (`9ff328f5`)
- **Ceiling accounting before building:** Before any GPU spend on a component, state (a) inherited inputs & board-population match (`timsTOF`, `CE present`, `lit <= 2`, NP-like), (b) oracle ceiling given those inputs, and (c) whether this component or an upstream one binds.
- **End-to-end from day one:** A model is not a candidate until it has a verified path from raw `test.parquet` to `submission.csv`, measured end-to-end on the board-shaped panel.
- **Every gate must be shown able to fail:** Demonstrate a known-bad input failing every guard/gate before trusting it.
- **Every inherited artifact is guilty until checked:** State provenance, leakage exposure, and coverage for every list, panel, prior, and table.
- **Mandatory pre-flight red-team before every GPU launch:** Read-only subagent audits shortcuts/leaks, domain/CE regime, wall-budget sizing, train/eval/serve packer parity, and warm-start key diff; launch only on `PASS`.
- **STOP** stitching 4–6 separate models (`Spec2FP` + `SpecAF3` + `Fwd-LatentCE` + `Pairformer` + stacked C3 proposers) with hand weights.
- **STOP** training with `GeMS` pseudo-labels (precision `<= 53–60%`) or `instrument_emb` (memorizes `Enveda-180`).
- **STOP** chasing `< 0.03` deltas on single panels (`H1` or `NP500` alone) or gating on overlapping point estimates instead of paired delta CIs.

---

## 4. Active Execution Sequence
1. Collect **`mlq 34476`** (`v26-all-w1-posteriors-fast`) -> run `<10s` CPU `compare_decision_layers.py` (`A1` off vs uniform-W1-OOF vs poststrat-weighted-W1-OOF per pool/class + `H2` zero-shot + Tier-4 Sinkhorn/MolNet).
2. Collect **`mlq 34483`** (`SpecAF3-v8` format-adaptation probe) -> paired eval vs `v7-GeMS` on `raw_top256` / `instrument=unknown` / masked-C3.
3. Land hostile red-team fixes in `.worktrees/specaf3-v8-unified` (`8acc24ca`: wire real Head A/B/C training losses + `score_fwd_detached` + serve-matched shortlist `K>=64` + live-gradient regression test), re-verify clean red-team `GO`, then train **Step 1+2 `SpecAF3-v8-Unified`** on 5090.
4. **Fallback Trigger & Protected Final Picks:** `v13_shipped (0.529)` is permanently protected as Pick #1. Before launching full `SpecAF3-v9-Optimum` training, verify measured steady-state `steps/s`, `GPU W`, and total GPU-hours to convergence from Track 7. If `SpecAF3-v9-Optimum` fails to produce a converged checkpoint passing eval-vs-serve parity Test #12 (`rank corr >= 0.999`), clean promotion gates (`c2`-off W1 DB + `timstof_nhood` + deduplicated `H2-EnvedaExt`), and a forced Kaggle rerun cleanly ahead of the final submission cutoff, Pick #2 falls back to the best cleanly verified `v13`-family / calibrated-posterior candidate.

## 4. Measured Gate Baselines & Pre-Registration Deviations

- **`Spec2FP-v4` 90.8M `±20 ppm` Baseline (`mlq 34636`, `data/cache/spec2fp_v4_90m_gate_baseline.json`, `scoring_mode=spec2fp_v4_m2_nb_jointcov_90m`, `uses_maccs=false`, wall `14.81s`):**
  - `dedup_h2_enveda_ext` (109q): `R@25 = 0.8073`, `R@64 = 0.8440`, `R@128 = 0.8624`, `MRR@25 = 0.5040`
  - `writer_unexposed_DB` (378q): `R@25 = 0.5661`, `R@64 = 0.6349`, `R@128 = 0.6905`, `MRR@25 = 0.2476`
  - `timstof_nhood_DB` (798q): `R@25 = 0.8684`, `R@64 = 0.8997`, `R@128 = 0.9123`, `MRR@25 = 0.5916`
  - `timstof_nhood_DB_np` (153q): `R@25 = 0.7386`, `R@64 = 0.7974`, `R@128 = 0.8105`, `MRR@25 = 0.4037`
  - `c2_nhood70_exact_clean_dedup_461q` (461q): `R@25 = 0.8829`, `R@64 = 0.9111`, `R@128 = 0.9284`, `MRR@25 = 0.5999`
  - *Caveat (flagged by `136b6f7a`):* `data/e2s/isomers/` has no MACCS-167 array, so `score_slice_joint_fast` runs M2-only. Bounding NB-only vs M2-only vs M2+MACCS on `dedup_h2_enveda_ext` before treating a Head-A pass as matching full `Spec2FP-v4`.
- **Pre-Registration Deviation (`mlq 34633`, `v9-90m-head-a-v3`, 2026-12-09):** Pre-registered stop rule was `inbatch >= 3.2` at step 1,000; measured `3.2493` at step 1,000, then `2.9454` at step 1,200, `2.6797` at step 1,400, and `2.1211` at step 2,000 (missing `< 1.8` step-2,000 healthy bar). Overrode stop rule to obtain the full 4,000-step paired 90.8M-DB `R@{25,64,128}` read while running CPU diagnostics (`in-batch dup ik14 = 0.0000`, `tau/alpha_nb/nb_scale` unsaturated at `9.97/1.00/0.08`). The paired 90.8M-DB `R@64` gate vs `Spec2FP-v4` decides Head A.

## 5. Binding Milestone Gates, Board-Slot Rules & Absent-Truth Track Decision

- **Milestone Gates (Compute-Budgeted, No Calendar Schedules):**
  1. **Head-A 90.8M Gate (Binding):** `Head-A R@64 >= Spec2FP-v4 R@64 - 0.01` per slice (`dedup_h2_enveda_ext`, `writer_unexposed_DB`, `timstof_nhood_DB`) on the exact same 90.8M `±20 ppm` pool, plus SwapGuard true-vs-permuted KL ratio & low top-1 agreement. Phase-2 slates are mined ONLY from a checkpoint passing this gate (with ckpt SHA recorded in `meta.json`).
  2. **Phase-2 Milestone-1 Gate (Step 2,000, `~1 GPU-h`):** Measure (a) Head-A top-64 Jaccard drift vs warmup slates on the 1,095 gate queries (if `< 0.90`, re-mine slates every 5k steps), (b) `v9_present * (1 - 0.28)` vs leak-free `v13` on `timstof_nhood_W1` + `writer_unexposed_DB`, and (c) serving SwapGuard.
  3. **Phase-2 Converged Kill/Promotion Gate (Step 25,000, `~8-10 GPU-h`):** Must beat leak-free `v13` on `v9_present * (1 - 0.28)` across `timstof_nhood_W1` + `writer_unexposed_DB`, pass `dedup_h2_enveda_ext`, pass serving SwapGuard, and pass isolated `--force-fp16` 400-row forced rehearsal (`0` fallbacks, `0` NaNs). **On miss:** either diagnose & fix the identified failure locus (e.g. re-rank/train inside `v13` slates to isolate retrieval vs scoring) or stop the `v9` line and promote the best verified fallback.
- **Board-Slot Plan (Subject to User OK Before Any Push):**
  - `v13_shipped (0.529, ref 59392985)` is permanently protected as **Final Pick #1**.
  - **Clean `v9` Board Probe:** Once `v9` passes the Phase-2 converged gate + `--force-fp16` forced rehearsal, request user OK to use 1 board slot for a clean `v9` probe (because Track 16 showed offline panels screen but only a clean board read certifies cross-family gain).
  - **Pick #2 Promotion Rule:** A clean `v9` probe becomes **Final Pick #2** if it scores strictly above `v13 (0.529)` or within noise (`>= 0.515`) while demonstrating clear headroom on `timstof_nhood_W1` + `writer_unexposed_DB` and serving cleanly with `0` fallbacks; if it underperforms materially (`< 0.51`), diagnose or fall back to the strongest verified candidate for Pick #2.
- **Catalogue-Absent Truth Track (`a ~ 0.28`, Explicit Decision):**
  - **Current cycle priority:** Catalogue-present `SpecAF3-v9-Optimum` (`~+0.265` remaining board ceiling vs `+0.014..+0.022` blind Head C EV per Track 6) takes 100% of 5090 GPU priority until `v9` passes the converged Phase-2 gate.
  - **Cheap CPU feasibility check:** Measure formula-conditioned exact-hit@{1,5,25} on `writer_unexposed` C3 using existing repo structure-edit/writer tools before allocating any GPU budget to Head C; if exact-hit@25 is `< 0.05` (`< +0.01` board EV), keep Head C deferred and focus GPU budget on catalogue-present accuracy + transductive joint inference.
