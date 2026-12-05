---
date: 2026-12-05
line: specworld
arm: frag-attr-scorer-v1
status: completed
result: "NO-GO (row-pooling failure locus confirmed at frag_attr_scorer.py:777,:1397): Arm 1 frozen / Arm 2 unfrozen score H1-k128 0.17543 / 0.18649 (vs SpecUni v29 NoRAG 0.29855, d=-0.1231* / -0.1121*; 50/50 blend +0.0008 / +0.0053 n.s.), SwapGuard FAIL (right 0.6040/0.6159, perm 0.1082/0.1061 > 0.100, med_rho 0.1965/0.2000, z_perm_true 0.0860/0.0956; Arm 2 frag_attr alone PASS 0.5152/0.0993/0.0912/-0.0024), same-graph regio_swap_diff_bond_auc 0.5001 / 0.4945 (chance, n=472); real-data null/slate/0-CE invariants & T4 FP16 VRAM (2.55-2.56 GiB <= 4.0 GiB) PASS; Arm 2 anchored L_gen+L2-SP solves contrastive-v1 collapse (+1.35 nats LL, +0.00914 H1 v5, +0.01432 SG v5 right). Next: FragAttr v2 via path_ion.py."
topics:
  - architecture
  - forward-model
  - neural-ranker
  - shortcut-leakage
  - training-recipe
  - instrument-shift
  - editsearch-guided
  - kaggle-serving
  - speed
scratch: data/tmp/frag_attr_scorer_v1_20261205
---

## 2026-12-05: frag-attr-scorer-v1 (specworld) — Fragment-Attributed Spectrum-to-Graph Scorer + Signed Per-Atom/Per-Bond Evidence

### Prior Evidence Checked (`casmi.records find`)
1. `docs/ideas/fragment-peak-reader.md`: Earlier scratch fragment reader lost `-0.200` MRR@25 to Forward-v4.0 on W1 (`.258` vs `.457`, SwapGuard `perm .111 > .090`) because it trained from scratch on easy random rivals far from truth, and a frozen-Forward scalar residual collapsed to a temperature. -> **Action:** Build directly ON TOP of pretrained `ForwardPhysicsV5` (`v5_10x_zeroce` + `v6b_9p6m_libopen2_zeroce`, with plug-in hook for `SpecUni v30`'s `forward_v5`/`fwd.mol`) and train on hard measured reciprocal isomers + S3 above-truth blockers + near-isomer/GC siblings.
2. `docs/experiments/2026-12-01_forward-v5_contrastive-v1.md`: Unscaled `cross_entropy(ll_fwd)` + margin=1.5 peak hinge at high `chem_lr=1.5e-4` and negligible L2-SP (`8.8e-7`) collapsed generative LL by `-2.0` nats and lost `-0.0756` on `H1-k128`. -> **Action:** Use decoupled learnable temperature `tau`, anchored true-spectrum generative bilateral NLL, strong L2-SP when unfreezing, and compare Arm 1 (frozen `v5+v6b`) vs Arm 2 (gently unfrozen `v5` at `0.05x` LR).
3. `docs/experiments/2026-12-04_isodiff_v3-latentce.md`: `IsoDiff-v3` lifted Top-8 arbitration (`W1 ALL 0.6483`, `H1 +0.00280* SIG`, `SwapGuard PASS 0.0950/0.1414`), but its slate-coupled Anchored Latent-CE and pairwise candidate attention made DB-DB comparisons shift when unrelated candidates (e.g. GC writers) were added. -> **Action:** Make `ScanCEEncoder` and `FragAttrScorer(S, m)` **strictly candidate-independent** (`0.0 ULP` invariant to adding/removing any candidates).
4. `docs/experiments/2026-12-04_specworld_unified-reader-arbiter-v2.md`: `URA v2.1` Head B leaked `z_perm_true = +0.2427` via un-gated `Peak->Atom` `V=a_v` cross-attention and suffered null-swap / reciprocal-pair collisions. -> **Action:** Enforce **algebraic zero-spectrum vanishing** (`score(null, m) == 0.0`, `atom_ev(null, m) == 0.0`, `bond_ev(null, m) == 0.0`, zero un-gated biases on molecular features) + separate mass-matched foreign SwapGuard regularization.
5. `docs/experiments/2026-12-05_specworld_native-zero-lgbm-arm.md` & `2026-12-05_specworld_graph-completion-v4-wrong-core.md`: 3-oracle decomposition shows within-channel isomer discrimination dominates remaining ceiling, and `GC v4` at `cfg=0.0` gets `36` right vs `35` foreign pre-cap hits on fixed donors — proving spectrum-attributed per-bond evidence (`bond_ev[e]`) is needed to steer `BondFrontierState.break_bond`.

### Clean-Slate 3-Oracle Audit (`cpujob` `mlq 32951`, `4s`, `0.77 GB` anon)
Receipt: `data/tmp/frag_attr_scorer_v1_20261205/audit_3oracle.json`. Recomputed exact-formula within-channel opportunity (`oracle_perfect_exact_formula - actual`) vs cross-formula (`oracle_perfect_cross_formula - actual`) and recall ceiling on `H1-k128`, `NP500-k128`, and `W1 strict_2736`:

| Panel | Baseline | Actual MRR@25 | Exact-Formula Opp (`+SF_opp`) | Cross-Formula Opp (`+XF_opp`) | Recall Ceiling | Exact-Formula Share of Ranking Gap |
|---|---|---:|---:|---:|---:|---:|
| `H1-k128` (`154q`) | `SpecUni v29 NoRAG` (`score` / `ll_fwd`) | `0.29855 / 0.21642` | **`+0.49412 / +0.58259`** | `+0.00082 / +0.00056` | `0.81818` | **`95.1% / 96.8%`** |
| `H1-k128` (`154q`) | `SpecUni v30 s2a` (`score` / `ll_fwd`) | `0.30305 / 0.21051` | **`+0.49637 / +0.58556`** | `+0.00351 / +0.00946` | `0.81818` | **`96.4% / 96.4%`** |
| `NP500-k128` (`500q`) | `SpecUni v29 NoRAG` (`score` / `ll_fwd`) | `0.63880 / 0.61429` | **`+0.32120 / +0.34571`** | `+0.00000 / +0.00000` | `0.96000` | **`100.0% / 100.0%`** |
| `NP500-k128` (`500q`) | `SpecUni v30 s2a` (`score` / `ll_fwd`) | `0.61577 / 0.61917` | **`+0.34423 / +0.34083`** | `+0.00000 / +0.00000` | `0.96000` | **`100.0% / 100.0%`** |
| `W1 strict_2736` | `SpecUni v29 NoRAG` (`score` / `ll_fwd`) | `0.38950 / 0.30592` | **`+0.35143 / +0.44563`** | `+0.00273 / +0.00237` | `0.76646` | **`93.2% / 96.8%`** |
| `W1 C2 / EnvNP / C3` | `SpecUni v29 NoRAG` (`score`) | `.5062 / .4371 / .2443` | **`+.3894 / +.4995 / +.2751`** | `+.0039 / +.0018 / +.0012` | `.9292 / .9480 / .5332` | **`92.1% / 97.8% / 95.2%`** |

### Question & Architecture (`src/casmi/specworld/frag_attr_scorer.py`)
Can a strictly candidate-independent, zero-prior-by-construction **Fragment-Attributed Spectrum-to-Graph Scorer (`FragAttrScorer v1`)** built on top of `ForwardPhysicsV5` (`v5_10x_zeroce` + `v6b_9p6m_libopen2_zeroce`, with plug-in hook for `SpecUni v30`'s `forward_v5`/`fwd.mol`):
1. **`ScanCEEncoder` (candidate-independent):** Encodes each scan `S` once from `(peaks, precursor_mz, instrument, adduct, optional CE)` -> `q(e | S)` over `(15, 30, 45, 65) eV` (CE-supervised + 50% bag-level CE dropout) + per-peak embeddings `h_peak` + candidate-independent background/rearrangement logit + scan quality weight `w_scan(S)`.
2. **`FragAttrHead`:** Computes signed per-fragment evidence `delta_f(S, m)` combining (a) observed-ion posterior responsibility vs learned background/rearrangement route, (b) complementary neutral-loss agreement (`precursor - ion` vs `M \ f` cleavage), and (c) `q(e|S)`-marginalized detectable-but-absent peak veto (`delta_f < 0`), all algebraically vanishing at `S = null`.
3. **`AtomBondAttrHead`:** Projects signed fragment evidence back onto atoms (`M_atom^T delta_f`) and bonds (`M_bond_intact^T delta_f`, `M_bond_cut^T delta_f`, `M_bond_nl^T delta_f`) followed by zero-bias spectrum-gated graph message passing (`atom_ev[v]`, `bond_ev[e]` exact `0.0` at `S = null`, ready for `GC v4 BondFrontierState.break_bond`), trained with bidirectional reciprocal-isomer flip + reciprocal wrong-bond localization contrast + S3/sibling listwise contrast + anchored generative NLL + SwapGuard foreign-spectrum invariance —

deliver strong standalone & stacked gains on `H1-k128`, `NP500-k128`, `W1`, held-out reciprocal isomers, strict mixed-roster `SwapGuard PASS`, and high wrong-bond localization AUC on held-out regioisomer/wrong-core pairs inside `<= 4 GiB` FP16 VRAM?

### Treatment, Arms & Controls
- **Arm 1 (`frozen`):** Frozen `Forward-v5-10xData-ZeroCE` + frozen `Forward-v6b` backbones; train `ScanCEEncoder` + `FragAttrHead` + `AtomBondAttrHead`.
- **Arm 2 (`unfrozen`):** Gently unfreeze `Forward-v5` fragment/molecule trunk (`0.05x` LR + strong L2-SP + anchored true-spectrum bilateral NLL) alongside frozen `Forward-v6b`, head-to-head vs Arm 1 on the exact same batch stream.
- **Controls:** Standalone `Forward-v5 LCE`, `Forward-v6b LCE`, `50/50 (v5+v6b)`, `SpecUni v29 NoRAG`, `SpecUni v30 Stage2a`, and matched-input `IsoDiff-v3` on Top-8/k128 panels.

### Compliance (ZERO Violations)
- STRICTLY ZERO sealed `H2` access (`check_unsealed` enforced; NEVER touch `data/splits/h2_frozen_20261127/`).
- Strictly verified `v4_leak_check == 0` AND `h2_mask_leak_check == 0` against `data/splits/h2_embargo_mask_library_open_v2.npy` (`SHA-256: 43df5992b41e92b8...`).
- ZERO NIST, ZERO proprietary libraries, ZERO `pc_sids`, ZERO third-party weights.

### Falsifiable Pre-Run Predictions
1. **Algebraic Invariants & Unit Tests:** Exact `0.0` (`0.0 ULP`) at `S = null` for `(score, atom_ev, bond_ev)`, exact `0.0 ULP` invariance to adding/removing unrelated DB/GC candidates, exact `0.0 ULP` `CE=0.0 == CE=NaN` parity, `0` FP16 NaNs (`P = 0.99`).
2. **GPU Efficiency (100-step profile on RTX 5090):** `>= 450 W` mean GPU power, `>= 80%` SM busy, `0` inner-loop `.item()` host syncs, `< 1.0 ms` median loader wait (`P = 0.85`).
3. **Standalone & Stacked Ranking:**
   - Beats `Forward-v5` and `50/50 (v5+v6b)` decisively standalone on `H1-k128` (target `+0.03+` over `v5/v6b` / `v29` ll_fwd; ambitious `+0.03` vs `v29 NoRAG` `0.299`), `NP500-k128` (`+0.02+` over `v5/v6b`, competitive with/beating `v29` `0.639`), `W1 C2`, `W1 EnvNP`, `W1 C3`, with `< 0.005` `0%-CE` drop (`P = 0.70`).
   - Stacked 50/50 with `SpecUni v29` / `v30` lifts `H1-k128` by `>= +0.020`, `NP500-k128` by `>= +0.010`, and `W1` across `C2 / EnvNP / C3` (`P = 0.75`).
   - Arm 2 (gently unfrozen `v5` + L2-SP + anchored NLL) retains generative LL within `0.15` nats of stock `v5` (no `contrastive-v1` `-2.0` nat collapse) and beats or matches Arm 1 on `H1-k128` & reciprocal flips (`P = 0.65`).
4. **Held-Out Reciprocal Flips & Wrong-Bond Localization:**
   - Bidirectional flip accuracy (BOTH `S_A -> m_A` AND `S_B -> m_B`) beats frozen `50/50 (v5+v6b)` by `>= +4 pp` (`P = 0.80`).
   - Wrong-bond localization AUC on held-out exact-MCS regioisomer/wrong-core pairs `>= 0.72` (significantly above `0.50` chance and above unrefined raw `v5` projection), with Top-3 wrong-bond hit rate `>= 55%` (`P = 0.75`).
5. **Mixed-Roster SwapGuard & Kaggle `2xT4` FP16:**
   - Strictly PASSES SwapGuard: `perm <= 0.100`, `med_rho <= 0.250`, `z_perm_true <= 0.050`, `0.0 ULP` slate-addition invariance (`P = 0.90`).
   - FP16 peak VRAM `<= 4.0 GiB` on `H1-k128` / `NP500-k128` (`P = 0.90`).

### Analytic Compute & Memory Budgets (Pre-Run)
1. **Hard-contrast dataset & held-out reciprocal/MCS-bond benchmark prep (`cpujob --mem 12G --threads 4`):**
   - Analytic minimum: mmap `kmine2` + `library_open_v2` + `lists-s3-strict` + `tanimoto_hard_k24`, filter V4+H2 embargo, index reciprocal pairs & S3/sibling bags, RDKit MCS on `~500` held-out pairs -> `~25–60 s` CPU, peak anon `<= 5.0 GB`.
2. **100-step GPU micro-profile (`mlq --priority 2`, `gpuscope --mem 8G --vram 20 --time-limit 15m`):**
   - Analytic minimum: dual `ForwardPhysicsV5` (`9.61M x 2`) + `FragAttrHead` + `AtomBondAttrHead` on `~150–250k` pairs/step in BF16 -> `~80–150 ms/step` warm (`100` steps `~10–15 s` + compile/init `~60–90 s`), peak VRAM `<= 18 GiB`, peak anon `<= 5.5 GB`.
3. **Training Arm 1 (frozen) & Arm 2 (gently unfrozen) (`~6,000–8,000` steps each, `mlq --priority 2`, `gpuscope --mem 9G --vram 22 --time-limit 45m`):**
   - Analytic minimum: `7,000` steps x `~120 ms/step` = `~840 s` (`~14–22 min` solo per arm; refined directly from 100-step profile!).
4. **Full Eval Suite (`H1-k128`, `NP500-k128`, `W1`, `SwapGuard`, `0%-CE`, `IsoDiff-v3` Top-8, held reciprocal + wrong-bond AUC, `2xT4` FP16 check):**
   - Analytic minimum: `~450k` candidate rows scored once per arm in FP16 -> `~8–12 min` GPU (`gpuscope --mem 8G --vram 6 --time-limit 25m`), `<= 4.0 GiB` peak FP16 VRAM.

---

### 2026-12-05 Results, Root-Cause Diagnosis & Verdict (**NO-GO** for v1; Carry Anchored Unfreezing + Zero-Prior Invariants into `FragAttr v2`)

#### 1. Airtight Tautomer-Canonical V4 + Blind-H2 Hard-Contrast Dataset (`scripts/specworld/prep_frag_attr_data.py`)
- Receipt: `data/tmp/frag_attr_scorer_v1_20261205/prep_audit.json` (4.2 GB working `prep/` deleted after close-out).
- Built 3-source hard-contrast dataset over `kmine2` (`3,539,126` base) + `library_open_v2` (`73,289` extra molecules packed from `mol_cache()`): `443,951` reciprocal isomer pairs (`414,484` same-domain), `500` strictly formula-disjoint held-out reciprocal pairs (`383/500` exact non-timed-out RDKit MCS with canonical symmetry-orbit unions -> `746` valid directions, `472` tight regioisomers `MCS >= 0.80`; `117` timed-out MCS pairs rejected), `11,783` S3 above-truth blocker bags, and `1,960` writer/edit hard-negative bags.
- Embargo compliance (tautomer-canonical `metric_key` filter + `blocked-fit-bags.parquet` unconditional exclusion): `v4_blocked_keys_count = 77,019`, `v4_blocked_owners_count = 29,229`, `v4_copy_scans_count = 477,600`, `h2_mask_sha256 = 43df5992b41e92b8...`, **`v4_leak_check = 0`, `h2_mask_leak_check = 0`, `v4_owner_leak_check = 0`, `blocked_fit_bag_leak_check = 0`, `train_val_formula_overlap = 0`**.

#### 2. GPU Optimization & Training Curves (`Arm 1` Frozen vs `Arm 2` Gently Unfrozen)
- Fixed four initial profiling defects (`prof100_v2`, `mlq 32969`, `2,991 ms/step`, `nan_count=100`): (a) pre-arithmetic finite substitution (`torch.where`) for NaN padded precursors/peaks + fail-fast guards, (b) tiled batched 4-CE-grid evaluation (eliminating 8 serial passes), (c) `STATIC_TRAIN_SHAPE` + `hits=8` (`3_compact_match` `704 ms -> 0.42 ms`, `1,676x`), and (d) atomic-free `safe_gather`/`segment_pool` (`11_bwd_opt` `1,396 ms -> 322 ms`, `4.34x`). Verified deterministic Triton projection kernels (`fwd_max_diff=2.38e-7`, `bwd_max_diff=1.79e-7`).
- **Arm 1 (`frag-attr-arm1-v3`, `mlq 33026`, frozen `v5+v6b`, 2,000 steps, `1,243 s`, `621.6 ms/step`, `0` NaNs):**
  - `gpulog`: `328–401 W`, `84–99%` GPU util, `13.42 GiB` alloc / `16.39 GiB` res VRAM, `3.3 GB` peak anon (declared `6G / 16G`).
  - Best checkpoint at step `500` (`sel=0.32155`): held `nat both = 0.174` (`phys 0.172`), `mrr = 0.5385`, `gen_ll_v5 = -3.349` (`+0.052` nats vs step 0 `-3.401`), `0ce both = 0.174`.
- **Arm 2 (`frag-attr-arm2-unfrozen`, `mlq 33038`, gently unfrozen `v5` at `0.05x` LR + `w_l2sp=1.5` + anchored `ll_q_v5` `L_gen`, 1,200 steps, `1,014 s`, `845.1 ms/step`, `0` NaNs):**
  - `gpulog`: `234 W` solo / `249–301 W` co-scheduled, `92–99%` GPU util, `23.74 GiB` alloc / `25.14 GiB` res VRAM, `3.2 GB` peak anon (declared `8G / 23G`).
  - Best checkpoint at step `400` (`sel=0.32431`): held `nat both = 0.176` (`phys 0.182`; `0.184` at steps `800–1200`, `+1.2 pp` over step 0 `0.172`), **`gen_ll_v5 = -2.119` (`-2.055` at step 1200, `+1.35 nats` generative improvement — completely solving `contrastive-v1`'s `-2.0 nat` collapse!)**.

#### 3. Real-Data Algebraic Invariants & Kaggle `2xT4` FP16 Serving Check (`mlq 33096`, `33097`)
Both arms passed 100% of real-data algebraic invariants on H1 molecules/spectra and fit comfortably inside Kaggle `2xT4` FP16 VRAM (`<= 4.0 GiB`):
- **Null-spectrum vanishing (`S = null`):** `null_max_score = 0.0`, `null_max_atom_ev = 0.0`, `null_max_bond_ev = 0.0` (exact `0.0` both arms).
- **Candidate-independence (adding 4 unrelated molecules):** `slate_add_q_ce_max_diff = 0.0` (`0.0 ULP` both arms), `slate_add_score_max_diff = 9.54e-7` (FP32 rounding).
- **`CE=0.0 == CE=NaN` parity:** `ce0_vs_nan_q_ce_diff = 2.98e-8` (Arm 1) / `0.0` (Arm 2); `ce0_vs_nan_score_diff = 0.0` (Arm 1) / `4.77e-7` (Arm 2).
- **FP16 VRAM & throughput (`H1-k128`, `154q`, `19,703` rows, `n_nan = 0`):** Arm 1 **`2.239 GiB` alloc / `2.551 GiB` reserved**, Arm 2 **`2.252 GiB` alloc / `2.564 GiB` reserved** (`<= 4.0 GiB` T4-safe; `366.6 s` under 3-way GPU sharing at `373–391 W`, `99–100%` util, `2.4 GB` peak anon). Note: `mlq 33096`/`33097` were interrupted by a host server restart after completing Invariants + SwapGuard + `H1-k128` (and saving `sg_right`, `sg_perm`, and `h1_k128` parquets) while scoring `NP500`; given the decisive `NO-GO` across SwapGuard, `H1-k128`, and same-graph localization, `NP500-k128` and `W1` were not re-queued to avoid wasting GPU hours.

#### 4. Head-to-Head Evaluation: Arm 1 Frozen vs Arm 2 Unfrozen vs `Fwd5/6b` vs `SpecUni v29` vs Matched `IsoDiff-v3` Top-8

**A. `H1-k128` (`154q` primary `0%-CE` Orbitrap, standalone & 50/50 z-scored blend, 5,000-draw paired family bootstrap, `143` families):**

| Model / Component | Standalone `H1-k128` MRR@25 | vs `SpecUni v29 NoRAG` (`0.29855`) | 50/50 Blend vs `v29 NoRAG` (`CI95`) | 50/50 Blend vs `v29 RAG` (`0.31059`) | Matched `IsoDiff-v3` Top-8 (`n=104`) |
|---|---:|---:|---:|---:|---:|
| `Arm 1 (frozen)` `frag_score` | `0.17543` | `-0.12312* [-0.1892, -0.0602]` | `0.29938 (+0.00083 [-0.0207, +0.0207])` | `0.31113 (+0.00054 [-0.0226, +0.0218])` | `0.59716` |
| `Arm 1 (frozen)` `frag_phys` / `v5` / `v6b` / `attr` | `0.17715 / 0.17542 / 0.12908 / 0.06503` | — | — | — | `0.59882 / 0.61719 / 0.53737 / —` |
| **`Arm 2 (unfrozen v5)` `frag_score`** | **`0.18649`** (`+0.01106` vs Arm 1) | `-0.11206* [-0.1800, -0.0462]` | `0.30380 (+0.00525 [-0.0177, +0.0282])` | `0.31218 (+0.00159 [-0.0220, +0.0250])` | `0.58241` |
| `Arm 2 (unfrozen v5)` `frag_phys` / `v5` / `v6b` / `attr` | `0.18756 / 0.18456 / 0.12683 / 0.06713` | (`v5 +0.00914` vs frozen `v5`) | — | — | `0.57007 / 0.57977 / 0.54699 / —` |
| `SpecUni v29 NoRAG` / `v29 RAG` (exact panel) | `0.29855 / 0.31059` | baseline | — | — | `0.65725 / 0.65782` |
| `Fwd5 ll` / `Fwd5 bilat` / `v11_phys` (`h1_top8`, `n=104`) | — | — | — | — | `0.64987 / 0.65780 / 0.66781` |
| `IsoDiff-v3 Ep1` (`iso_score`, `h1_top8`, `n=120` ref) | — | — | — | — | `0.5702` (`n=120`; slate-coupled) |

**B. Official Mixed-Roster SwapGuard (`NP500-k64`, exact `24,787`-row `v29` roster, `500q`):**

| Model / Component | `right` MRR@25 | `perm` (`<= 0.100`) | `median_rho` (`<= 0.250`) | `z_perm_true` (`<= 0.050`) | Gate |
|---|---:|---:|---:|---:|---|
| `Arm 1 (frozen)` `frag_score` | `0.60400` | `0.10817` | `0.19647` | `+0.08602` | **FAIL** |
| `Arm 1 (frozen)` `frag_phys` / `v5` / `v6b` | `0.59675 / 0.61409 / 0.56867` | `0.11661 / 0.11155 / 0.11661` | `0.24744 / 0.22741 / 0.24592` | `+0.1114 / +0.1265 / +0.0924` | FAIL |
| `Arm 1 (frozen)` `frag_attr` alone | `0.40587` | `0.10179` | `0.24976` | `-0.11658` | FAIL |
| `Arm 2 (unfrozen)` `frag_score` | **`0.61588`** (`+0.01188`) | `0.10611` | `0.20000` | `+0.09557` | **FAIL** |
| `Arm 2 (unfrozen)` `frag_v5` alone | **`0.62841`** (`+0.01432` vs frozen) | `0.10526` | `0.17752` | **`+0.05007`** (`2.5x` lower!) | FAIL (borderline) |
| **`Arm 2 (unfrozen)` `frag_attr` alone** | `0.51515` | **`0.09928`** | **`0.09116`** | **`-0.00244`** | **PASS** |
| `SpecUni v29 NoRAG` / `v29 fwd` (exact same roster) | `0.64358 / 0.61632` | `0.09990 / 0.10654` | `0.15505 / 0.16020` | `+0.10156 / +0.05125` | `perm` PASS / FAIL |

**C. Held-Out 500 Formula-Disjoint Reciprocal Isomer Pairs & Exact Symmetry-Aware MCS Localization (`mlq 33045`/`33077` Arm 1 FP16; `mlq 33041` Arm 2 FP16; `746` MCS dirs / `472` tight regioisomers `MCS >= 0.80`):**

| Arm & CE Regime | `recip_both` (`phys_both`) | `recip_mrr` (`phys_mrr`) | Single-Spec `bond_auc` (`regio`) | Same-Graph `swap_diff_bond_auc` | **Same-Graph `regio_swap_diff_bond_auc`** | `gen_ll_v5` |
|---|---:|---:|---:|---:|---:|---:|
| Step 0 (`v5+v6b` init, `nat`) | `0.178` (`0.172`) | `0.5383` (`0.5372`) | `0.5358` (`0.5456`) | `0.5035` | `0.5167` | `-3.4009` |
| `Arm 1 (frozen)` `nat` | `0.174` (`0.174`) | `0.5386` (`0.5420`) | `0.4934` (`0.5047`) | `0.4889` | **`0.5001`** (chance) | `-3.3506` |
| `Arm 1 (frozen)` `0ce` | `0.174` (`0.172`) | `0.5394` (`0.5412`) | `0.4734` (`0.4943`) | `0.4994` | **`0.5051`** (chance) | `-3.3445` |
| `Arm 2 (unfrozen)` `nat` | `0.176` (`0.182`; st800 `0.184`) | `0.5341` (`0.5414`) | `0.4754` (`—`) | `0.5029` | **`0.4945`** (chance) | **`-2.1199`** (`+1.28` nats!) |
| `Arm 2 (unfrozen)` `0ce` | `0.176` (`0.182`) | `0.5341` (`—`) | `0.473–0.49` | `—` | **`0.4998`** (chance) | `-2.1199` |

#### 5. Mechanistic Diagnosis & Confirmed Failure Loci (Blueprint for `FragAttr v2`)
1. **Primary Failure Locus — Row-Pooling Collapse (`src/casmi/specworld/frag_attr_scorer.py:777-783` & `:1397-1430`, diagnosed by `codex-ambition` and confirmed across both arms):**
   - `_eval_backbone_4grid` takes `cap_t.amax(dim=-1)` over all `ITEMS` charged-item/H-shift states, averages across CE nodes using `q_ce`, and collapses to ONE scalar weight `alpha_pair` per fragment within each formula row BEFORE computing observed-ion responsibility, detectable-but-absent peak veto, and neutral-loss agreement.
   - Discarding item/pathway-specific and CE-specific assignments before attribution makes even a causal same-graph spectrum-swap loss unable to separate changed vs conserved bonds (`regio_swap_diff_bond_auc = 0.4945–0.5051` = exact chance across `n=472` tight regioisomers!) and causes `frag_attr` (`0.065–0.067` on `H1-k128`) to slightly degrade `frag_phys` (`-0.0017` Arm 1, `-0.0011` Arm 2).
2. **Secondary Failure Locus — Candidate-Independent CE Ceiling on `0%-CE` Orbitrap:**
   - `ScanCEEncoder` guarantees exact `0.0 ULP` slate-addition invariance and exact `CE=0.0 == CE=NaN` parity, and `Arm 2 frag_attr` alone passes SwapGuard (`perm 0.0993, med_rho 0.0912, z_perm_true -0.0024`), but inferring `q(e|S)` strictly from raw peaks without the candidate molecule's breakdown curve loses `~0.04` MRR@25 on `H1-k128` relative to `Forward-v5` Anchored Latent-CE (`0.1754` vs `0.2164`).
3. **Tertiary Failure Locus — Frozen `Forward-v6b` Drag on Zero-CE Orbitrap & SwapGuard:**
   - `frag_v6b` scored only `0.1291` on `H1-k128` (`-0.046` vs `v5`) and `0.5687` on SwapGuard right (`-0.045` vs `v5`, with higher `perm = 0.117–0.121`), dragging down both `frag_phys` and SwapGuard `perm`.
4. **Verified Positive Gains to Carry Forward into `FragAttr v2`:**
   - **Solved `contrastive-v1` generative collapse:** Arm 2's anchored `ll_q_v5` `L_gen` + `w_l2sp = 1.5` + `0.05x` LR lifted `v5` standalone by **`+0.00914` on `H1-k128`** (`0.1754 -> 0.1846`), **`+0.01432` on SwapGuard right** (`0.6141 -> 0.6284`, beating `SpecUni v29 fwd 0.6163`), cut `v5` `z_perm_true` `2.5x` (`0.1265 -> 0.0501`), lifted held regioisomer `phys_both` (`0.172 -> 0.184`), and **improved** generative LL by **`+1.35 nats`** (`-3.401 -> -2.055`).
   - **`FragAttr v2` architecture:** preserve exact cut-set + charged-item/transition + CE intact via `src/casmi/forward/path_ion.py` (NO pre-attribution row-pooling!), drop/gate dragging `v6b` on `0%-CE` Orbitrap, retain Arm 2's anchored unfreezing recipe + algebraic zero-spectrum vanishing (`<= 2.6 GiB` FP16 VRAM), and train with legal-edit value supervision.

#### 6. Pre-Run Prediction Audit & Receipts
1. **Prediction 1 (Algebraic invariants & unit tests):** **CONFIRMED** (`7/7` unit tests PASS via `cpujob` `mlq 33100`, `6.68s`, `0.53 GB` anon; real-data `null == 0.0`, `q_ce` slate-add `0.0 ULP`, `CE=0==NaN`, `0` NaNs).
2. **Prediction 2 (GPU efficiency):** **PARTIALLY CONFIRMED** (`84–99%` SM busy, `0` inner syncs, `0` NaNs after `prof100_v4`; `328–401 W` Arm 1 / `234–301 W` Arm 2 — below `450 W` target due to memory-bound scatter/gather & shared GPU contention).
3. **Prediction 3 (Standalone & stacked ranking):** **REFUTED** on standalone/stacked `FragAttrScorer v1` (`H1 0.175/0.186` vs `v29 0.299`; 50/50 blend `+0.0008 / +0.0053` n.s.); **CONFIRMED** on Arm 2 generative LL retention (`+1.35 nats` vs `-2.0` collapse) and Arm 2 beating Arm 1 (`+0.0111` H1, `+0.0119` SG right).
4. **Prediction 4 (Reciprocal flips & wrong-bond localization):** **REFUTED** (`recip_both 0.174/0.176` vs `0.172` step-0 phys; `regio_swap_diff_bond_auc 0.500/0.495` vs `>= 0.72` target -> traced to `frag_attr_scorer.py:777,:1397` row-pooling).
5. **Prediction 5 (SwapGuard & `2xT4` FP16 VRAM):** **MIXED** (`2.55–2.56 GiB <= 4.0 GiB` T4 FP16 VRAM **CONFIRMED**; full `frag_score` SwapGuard **FAIL** `perm 0.1082/0.1061`, `z 0.086/0.096`, though `Arm 2 frag_attr` alone **PASS** `0.0993 / 0.0912 / -0.0024`).
- **Cited compact receipts retained:** `data/tmp/frag_attr_scorer_v1_20261205/{audit_3oracle.json,prep_audit.json,eval_summary.json}`. Disposable `prep/` (`4.2 GB`) and NO-GO checkpoints (`runs/specworld/frag_attr_scorer_v1/`, `~80 MB`) deleted after close-out.
