# `SpecWorld`: One Unified Spectral-Molecular Complex Replacing the 10-Component Stack

## 1. Why Replace the Stack Instead of Patching Pieces

The served `active-v7` stack stitches together **10 separate models/heuristics** across narrow scalar bottlenecks:
1. Legacy `v7` Stage-1 formula/bi-encoder/GBDT (drops `11.5%` of present truths on zero-exposure `H2`, `111` on `W1`, `11%` on `NP500` before Stage-2 ever runs).
2. `E2E v10.2` (`IsoFormer + Omni-v5` + scalar Flash v3 RAG).
3. `Forward-v4.0` (generative 2-cut cascade only — blind to rivals, analogs, and non-2-cut peaks; `-0.049` on `[M+Na]+`; `117/120` shared Top-5 misses across `NP500/W1/H1` are same-formula isomers with excess unexplained TIC).
4. `TreeCross-v8b-rag` (redundant second graph-spectrum transformer).
5. `writer_v4` (`analog_v4_24k`, disconnected SMILES writer).
6. `writer_v5` (`analog_v5_24k`, second disconnected SMILES writer).
7. `CoreDecorator-v2` (third disconnected generator).
8. `Omni V4` (fourth separate model, pointwise C3 verifier blind to DB rivals — loses `56%` of `NP500` queries to generative decoys).
9. `Stage2-v5.3` LightGBM (119-feature scalar blender that never sees a peak, atom, bond, or unexplained fragment — adding `TreeCross-v8b` + graph consensus features immediately broke `table_perm` to `.1023/.1079`).
10. `c3_router` + `V7Placement` (hand-crafted DB-vs-C3 interleaver).

Because each component operates on a disconnected representation, improving one piece rarely lifts the whole system cleanly and frequently destabilizes downstream fusion or `table_perm`.

**`SpecWorld`** replaces **8 of these 10 components** with **one coherent neural-physical complex** (`~20–25M` parameters total, zero widening, `< 5 min` serving for 400 queries on 1x T4) built from **four mutually reinforcing modules sharing one `MolTrunk` and one `SpecAnalogTrunk`**.

---

## 2. Architecture & Why Every Part Reinforces Every Other Part

```
                     ┌────────────────────────────────────────────────────────┐
  Query scans Q      │  MODULE 1: SpecAnalogTrunk                             │
  (multi-CE/ramped/  │  - Multi-scan peak + neutral-loss pair transformer     │
   multi-adduct/+/-) │  - AF3-style in-context alignment to top-L library     │
  + Library analogs  │    analogs at 0-shift (conserved) & Delta_M (shifted)  │
    {(M_l, S_l)}     │  -> H_peak, H_analog_shift, query slots Phi(Q)         │
                     └───────────────┬──────────────────────┬─────────────────┘
                                     │                      │
  Whole formula slice                │ whole-slice matmul   │
  C_DB (N=1k..25k) ──► MolTrunk(M) ──┼─► Phi(Q)·Psi(M) ─────┼─► Top-K_DB (48)
  (cached Psi slots)   (shared GNN   │   (retires Stage-1!) │       │
                        H_atom,      │                      │       │
                        H_frag, Psi) │                      │       ▼
                           ▲         │                      │  Unified Pool
                           │         ▼                      │  C_DB U C_Gen
                           │  ┌──────────────────────────┐  │  (ONE bag!)
                           │  │ MODULE 2: HybridFragPhys │  │       │
                           │  │ - Exact 2-cut + isotope  │  │       │
                           ├──┤   cascade likelihood     │◄─┼───────┤
                           │  │ - Continuous unexplained │  │       │
                           │  │   TIC residual channel   │  │       │
                           │  │ -> ll_phys, peak_resid,  │  │       │
                           │  │    per-atom error_map    │  │       │
                           │  └──────┬──────────┬────────┘  │       │
                           │         │          │           │       │
                           │    error_map   peak_resid      │       │
                           │    + shift     + hit_mask      │       │
                           │         ▼          ▼           │       ▼
                           │  ┌──────────────┐  ┌──────────────────────────┐
                           │  │ MODULE 4:    │  │ MODULE 3: ComplexJudge   │
                           └──┤ SpecWorld-   │◄─┤ - Joint DB+Gen peak-atom │
                    C_Gen     │ Editor       │──┤   complex cross-attn     │
                    (exact-F  │ (error-map & │  │ - Same-formula peak comp │
                     edits)   │ shift-guided │  │ - Top-16 antisymmetric   │
                              │ decoder +    │  │   subgraph-diff IsoDiff  │
                              │ self-play)   │  │   A(i,j,Q) = -A(j,i,Q)   │
                              └──────────────┘  │ - Unified softmax +      │
                                                │   p_absent + 3-param     │
                                                │   calibrated DB prior    │
                                                └──────────────────────────┘
```

### Module 1 — Shared `MolTrunk` + `SpecAnalogTrunk` + Whole-Slice Retrieval (`src/casmi/specworld/trunk.py`, `retrieve.py`)
- **`MolTrunk(M)`** (spectrum-independent, computed once per unique structure):
  - Compact graph+bond transformer (`d=256`, 4 layers) over cached `molstore` graphs -> outputs atom states `H_atom (N_a, d)`, 2-cut fragment states `H_frag (N_f, d)`, and factorized retrieval slots `Psi(M) (K_slot=8, d_slot=64)` (`1 KB/mol` in `fp16`).
- **`SpecAnalogTrunk(Q, {(M_l, S_l)})`**:
  - Jointly encodes ALL scans of query `Q` (multi-CE, ramped `[20,40,60]`, multi-adduct, dual-polarity `+`/`-`) with continuous peak-pair mass-difference (`mz_i - mz_j`, `pmz - mz_i`) neutral-loss attention.
  - Retrieves top-`L` (`L=8`) measured library analogs (leave-self-out with similarity-radius dropout during training) and computes **peak-level shift alignment** against each analog's peaks at BOTH `0` shift (conserved fragment!) and `Delta_M = pmz_Q - pmz_l` shift (modified fragment!), cross-attending to cached `H_atom(M_l)`.
- **Whole-Slice Retrieval:** Scores EVERY DB candidate in the formula slice (`N=1,000..25,000`) via one `N x K_slot x P` dot product (`Phi(Q) · Psi(M)`), trained with whole-slice contrastive CE + `S_perm` anti-prior -> selects `Top-K_DB` (`48`) with `>98%` recall.
- **Reinforcement:** Every gradient from Modules 2, 3, and 4 sharpens `MolTrunk` and `SpecAnalogTrunk`, directly raising Stage-1 retrieval recall; conversely, better peak-shift alignment gives Module 2 analog-calibrated intensities and tells Module 4 *exactly which atoms on seed `M_l` changed*.

### Module 2 — `HybridFragPhysics`: Exact 2-Cut/Isotope Cascade + Unexplained-TIC Residual (`src/casmi/specworld/physics.py`)
- Reads `H_frag(M)`, `H_atom(M)` from `MolTrunk` and `H_peak(Q)` from `SpecAnalogTrunk`.
- **Channel A (Exact Physical Cascade):** Predicts ion probabilities over exact 2-cut subformulas + isotope/adduct shifts (reusing exact mass/isotope math cleanly), producing per-peak matched likelihood AND **explicit signed peak residuals** (`unexplained observed TIC` and `missing predicted major peaks`).
- **Channel B (Continuous Unexplained-TIC Channel):** Scores compatibility between `H_atom(M)` and the **unexplained peaks & neutral losses** via continuous `MassRoPE` + neutral-loss cross-attention (capturing rearrangements, 3-cut cascades, ring contractions, `[M+Na]+`, and H-transfers that 2-cut tables miss!).
- **Error Map Output:** Emits `peak_residual (P,)` AND `atom_error (N_a,)` (which atoms belong to predicted-but-missing fragments vs explained fragments).
- **Joint Objective:** `L_gen (generative spectrum NLL) + L_contrast (same-formula isomer discrimination) + L_swap (wrong-spectrum anti-prior)`.
- **Reinforcement:** Joint generative + contrastive training eliminates `Forward-v4`'s isomer blindness AND `DiffFrag-v1`'s unanchored drift; `peak_residual` focuses Module 3 on diagnostic unexplained peaks; `atom_error` tells Module 4 which atoms of seed `M_l` to edit!

### Module 3 — `ComplexJudge`: Unified `{C_DB U C_Gen}` Comparative Complex + Antisymmetric Subgraph-Diff (`src/casmi/specworld/judge.py`)
- Operates on ONE unified candidate bag `C_top = Top-K_DB (48) U C_Gen (16..32)` (`<= 80` rows).
- **Stage 3A (Peak-Atom Complex + Same-Formula Peak Competition):** Atom tokens `H_atom(M_i)` cross-attend to `H_peak(Q)` and `H_analog_shift`, conditioned on Module 2's 2-cut hit mask + `peak_residual`, with same-formula peak competition (`hit_reach`, `smoking_gun_hit`, `smoking_gun_miss`, leave-one-out `yield_margin`, `unexplained_TIC_advantage`).
- **Stage 3B (Top-16 Antisymmetric Pairwise Subgraph-Diff `IsoDiff`):** On the top-16 finalists (DB + DeNovo mixed!), computes explicit **atom/WL-neighborhood uniqueness masks** between candidate `i` and rival `j` (`unique_i_vs_j`, `unique_j_vs_i`), cross-attends those unique motifs to `H_peak` + `peak_residual`, and emits **strictly antisymmetric pairwise logits** `A(i, j, Q) = h(u_{i\j}, Q) - h(u_{j\i}, Q) = -A(j, i, Q)` -> `s_diff(i) = mean_j A(i, j, Q)`.
- **Truth-Deletion Joint Softmax + AF3-Style Supervised Confidence Head + 3-Param Source Prior:** On `30%` of training steps, deletes the truth from `C_DB` so the truth exists only in `C_Gen` (or nowhere -> `absent` class). Trains ONE unified softmax over `C_DB U C_Gen U {absent}` PLUS an **AlphaFold-3 style supervised structural-fidelity head (`pred_tanimoto`)** regressed directly against true Morgan Tanimoto / exactness on EVERY DB candidate and EVERY sampled generation from Module 4 (stop-grad through sampling — dense supervision on near-misses with zero RL required!), guarded by exact `S_perm` antisymmetry loss (`table_perm <= 0.095`, `median_rho <= 0.10` by construction!). Adds only a strictly separated, OOF-calibrated 3-parameter source prior (`is_db`, `is_np_db`, `log1p(n_curated_dbs)`; **zero `pc_sids`**, **zero GBDT**).
- **Reinforcement:** Eliminates the `57.6%` C3 router loss AND `56%` generative-decoy FP trap because DB and generated candidates compete directly peak-for-peak in one bag, while graded Tanimoto regression gives `ComplexJudge` dense signal on Module 4's near-misses!

### Module 4 — `SpecWorld-Generator`: Deep One-Step / Few-Step Supervised Generator (`src/casmi/specworld/editor.py`)
- Shares `MolTrunk`, `SpecAnalogTrunk`, and Module 2's `(atom_error, peak_residual)` — NO separate blind SMILES encoder, NO multi-round sequential edit loop at inference, and NO RL required.
- Fires automatically whenever `SpecWorld`'s own calibrated `p_absent` (or per-Dalton residual) triggers — retiring `c3_router`.
- Buys generative capacity through **network depth** (deep single-shot / one-step or 2–4 step distilled latent-flow / diffusion / conditional generator) rather than slow multi-step inference edits: attends over seed `H_atom(M_l)` weighted by **`atom_error` + analog shift localization** AND `H_peak(Q)` weighted by **`peak_residual`**, emitting `K_gen = 16..24` complete exact-formula structures `C_Gen` in ONE pass.
- **AF3-Style Supervised Sampling -> Judge Confidence Regression:** Trained purely by supervised generation/flow-matching on V4 embargoed `(analog_seed, spectrum, residual) -> truth` pairs; at training time, its sampled rollouts `C_Gen` (stop-grad) feed directly into Module 2 + Module 3 (`ComplexJudge`) for both unified `{C_DB U C_Gen}` ranking and supervised Tanimoto/exactness confidence regression! (MaxRL + RIPO remain optional for later, not required.)

---

## 3. Exact Retirement Ledger

| Current `active-v7` Piece | Status in `SpecWorld` |
|---|---|
| Legacy `v7` Stage-1 Bi-Encoder + Stage-1 GBDT | **RETIRED** -> Module 1 Whole-Slice Retrieval |
| `Forward-v4.0` | **RETIRED** -> Module 2 `HybridFragPhysics` |
| `TreeCross-v8b-rag` | **RETIRED** -> Module 3 `ComplexJudge` |
| `E2E v10.2` (`IsoFormer + Omni-v5`) | **RETIRED** -> Modules 1 + 3 |
| `Stage2-v5.3` LightGBM (119 feats) | **RETIRED** -> Module 3 + 3-param calibrated source prior |
| `c3_router` + `V7Placement` | **RETIRED** -> Module 3 joint `C_DB U C_Gen` softmax + `p_absent` |
| `Omni V4` pointwise C3 verifier | **RETIRED** -> Module 3 `ComplexJudge` |
| `writer_v4` + `writer_v5` + `CoreDecorator-v2` | **RETIRED** -> Module 4 `SpecWorld-Editor` |
| *Cached stores (`molstore`, `spectra_store`, `2-cut frags`, `V4 embargo`, `FormulaHead`)* | **KEPT** (pure data/chemistry infrastructure) |

---

## 4. Hard Verification Gates & Phased Replacement Plan

- **Data & Seals:** Strictly signed V4 zero-exposure embargoed corpus; zero NIST; zero third-party pretrained weights; zero `pc_sids`; **`H2` (`data/splits/h2_frozen_20261127/`) strictly sealed** until `SpecWorld` is locked for final comparison.
- **Shared Contract:** `src/casmi/specworld/contracts.py` defines exact immutable tensor contracts across all 4 modules so every worker develops, unit-tests, and profiles against one unified `SpecWorld` forward/backward graph.
- **Phase 1 (Parallel Module Build & Fast Component Proof):** All 4 modules built and verified independently + through the shared `contracts.py` interface (`MolTrunk + SpecAnalogTrunk` whole-slice recall > legacy Stage-1; `HybridFragPhysics` beats `Forward-v4` on NP500/W1/H1 with `perm <= 0.095`; `ComplexJudge` beats `TreeCross-v8 + E2E` on joint DB+Gen bags with `perm <= 0.095`; `SpecWorld-Editor` beats `v5_24k` on residual-guided blind `@16/@48`).
- **Phase 2 (Joint End-to-End `SpecWorld` Training):** Unified multi-task training with truth deletion + closed-loop self-play hard negatives on the signed V4 corpus.
- **Phase 3 (Full Replacement Benchmark vs `active-v7`):** Head-to-head replacement evaluation on `W1 disjoint_1713` (full C2+C3), `NP500` (`right`, `heavy`, **`table_perm <= 0.095`**, **`median_rho <= 0.15`**), `H1-154`, and ONE locked zero-shot `H2` read before Kaggle submission.
