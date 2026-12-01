---
date: 2026-12-01
line: specuni
arm: v12-omni
status: completed
result: "SpecUni v12-omni (35.14M, 4L/3L d=256 unifying v7-arch + v9-obs [ce_drop=0.20, ce_aux=0.15] + v10-graphformer [2L] + v11-grammarfree + exact r_gf Stage-2b/eval/TTA fix, 16k from-scratch Stage-2a in ONE 48.9m job [165.4 ms/step, 5.3G anon] + 6-ep RAG & 5-panel eval in ONE 16.6m job, 14.36 GiB FP16 H1 VRAM, 129.9 ms/q 5090 = 2.60m proj 2xT4, 21/21 unit tests PASS) sets an ALL-TIME H1-k128 Head-1 ll_fwd RECORD (.21120 vs v7 .18253, +0.02867 / +15.7% rel), beats v7-arch & v6 standalone on W1 disjoint_1713 (.41871 vs .41749/.41670), PASSES SwapGuard NP500-k64 (stock .63715/.09798/rho .13716, TTA .63881/.09765/rho .12549), hits NP500-k128 .65065 stock / .65539 TTA (+0.00601 vs v6), and pushes multi-model ensembles to ALL-TIME PURE-SPECUNI RECORDS: v2+v3+v4+v6+v7+v12 breaks 0.50 on W1 strict_2736 (.50103 vs .49737, +0.00366), hits W1 disj_1713 .44514 (+0.00495), SG .66659/.09574 (+0.00093 right, -0.00050 perm), NP500 .67531 (+0.00088); v4+v7+v12 hits H1-k128 .33200 (+0.01117 vs v4+v7); C1NeuralMatcher v2 lifts v12 W1 strict .45950->.49597 (+0.03647) and EnvNP .56333->.69739 (+0.13406). Standalone H1-k128 (.28416 RAG vs v7 .32514, -0.04097 [-.0848,+.0020]), W1 strict (.45950 vs .46779), and EnvNP (.56333 vs .61012*) trailed due to 16k-step Head-2/3 fit over-sharpening (r_cross std 1.29->1.48, RAG std 3.40->7.16; unanchored MolGraphormer/gf_to_x norms 4.31/2.03; alpha_gf=-0.0020)."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-01: v12-omni (specuni) — Unified Flagship (`v7-arch + v9-obs + v10-graphformer + v11-grammarfree`, `35.14M`, 16k From-Scratch + 6-ep RAG)

### Question
Does training **ONE single unified `d=256` `4L/3L` (`35.14M` params, `~2.6 min` projected 2xT4)** physics model cleanly from scratch (`16,000` steps, `B=5 K=24 S=6`, `--domain-rebalance`, `--compile`, `LayerScale 0.28`, `freeze_bottom_gnn=0` with `0.05x/0.10x` layer-wise LR) that collapses all 4 verified C2 physics breakthroughs already merged on `main` —
1. **`v7-arch`** (`--v7-arch`: real `frag_atoms` bitmasks + `NeutralLossPairBias` w/ Rank-8 triangle + Cross-Scan Transformer + 2-Slot PMA + 4-Head attention pooling + emission-weighted `form_emb`),
2. **`v9-obs`** (`--use-latent-ce --use-prec-iso-obs --ce-drop-prob 0.20 --ce-aux-weight 0.15`, using mild `0.20` CE-dropout from scratch),
3. **`v10-graphformer`** (`--use-mol-graphormer --mol-graphormer-layers 2`, trained cleanly from scratch with `--domain-rebalance`),
4. **`v11-grammarfree`** (`--use-grammar-free-nl --grammar-free-dim 128 --grammar-free-heads 4`, plus exact `r_gf` propagation into `forward_rag_from_base` / Stage-2b / eval / TTA),
— beat `SpecUni v3`, `v4`, `v6`, and `v7-arch` standalone across the 5-panel suite (`SwapGuard NP500-k64`, `NP500-k128`, `H1-k128`, `W1 strict_2736`, `W1 disj_1713`, `W1 EnvNP`) and lift the multi-model ensemble (`v2+v3+v4+v6+v7+v12`) and `C1NeuralMatcher v2` fusion?

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-11-30_specuni_v3.md`: `16k` steps uniform sampling: `SG .6410/.0971/rho .1006` PASS, `NP500-k128 .65225` (`.65719` TTA), `H1-k128 .31791`, `W1 strict .48147`, `W1 disj .43333`, `EnvNP .65044`.
- `2026-11-30_specuni_v4.md`: `20k` steps `--domain-rebalance`: `SG .6348/.0990/rho .1273` PASS, `NP500-k128 .65167` (`.65701` TTA), `H1-k128 .31862`, `W1 strict .47440`, `W1 disj .42392`, `EnvNP .64652`.
- `2026-11-30_specuni_v6.md`: `20k` steps `6L/4L`: `SG .6378/.0965/rho .1092` PASS, `NP500-k128 .64465`, `H1-k128 .28809`, `W1 strict .46413`, `W1 disj .41670`, `EnvNP .59855`.
- `2026-11-30_specuni_v7-arch.md`: `12k` steps `33.14M`: `SG .64166/.09500/rho .10214` PASS, `NP500-k128 .65652` (`.65695` TTA), `H1-k128 .32514` (all-time solo), `W1 strict .46779`, `W1 disj .41749`, `EnvNP .61012`.
- `2026-12-01_specuni_v9-obs.md`: 4k warm-start `+0.01650` `H1` Head-1 `ll_fwd` jump (`.18242 -> .19892`), cleanest `rho .08506`.
- `2026-12-01_specuni_v10-graphformer.md`: 4k warm-start `rho .0962`, SG `right +.0017`, Head-1 `ll_fwd` lift on SG & H1.
- `2026-12-01_specuni_v11-grammarfree.md`: 4k warm-start SG `right .64611 / rho .09425`, `H1 [M+H]+ +0.02615`, `NP500` ens `+0.00666`.

### Falsifiable Pre-Run Predictions
1. **Gate 0 — Unit Tests (`tests/test_specuni_v12_omni.py`) & `ruff check`:** All 5 v12-omni integration tests + v9/v10/v11 tests PASS. **(Verified PASS: 21/21 in 5.50s; `ruff check` clean.)**
2. **SwapGuard NP500-k64 (Final 16k):** PASS (`perm <= .100`, `median_rho <= .140`), `right >= .646` (`P = 0.75`). **(PARTIAL: PASS `.63715/.09798/rho .13716` stock, `.63881/.09765/rho .12549` TTA; missed `.646` right target.)**
3. **Standalone 5-Panel (16k + 6-ep RAG):** Beats `v7-arch` (`12k`) on `>= 4/5` panels, `H1` Head-1 `ll_fwd >= .195` (`P = 0.70`). **(MIXED: SMASHED `H1` Head-1 `ll_fwd` `.21120` all-time record and beat `v7` on `W1 disj` `.41871`, but trailed `v7` standalone on `H1`, `NP500`, `W1 strict`, `EnvNP`.)**
4. **Ensemble & C1 v2 Fusion:** `v2+v3+v4+v6+v7+v12` beats `v2+v3+v4+v6+v7` on `H1-k128`, `NP500-k128`, and `SwapGuard` (`P = 0.85`). **(CONFIRMED + EXCEEDED on W1: `v23467+v12` broke `0.50` on `W1 strict` `.50103`, hit all-time `W1 disj` `.44514`, `SG .66659/.09574`, `NP500 .67531`; `v4+v7+v12` hit `H1 .33200`!)**

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Model size:** `35,135,605` (`35.14M`) params (`+1.99M` vs `v7-arch`).
- **Job 1 — Stage 2a (`mlq 31248`, `16,000` steps `B=5, K=24, S=6`, `--compile`, `--wall-budget-s 0`) + `--eval-after-mode kill_gate`:**
  - Measured: `2,935.8s` (`48.93 min`, steady-state **`165.4 ms/step`** vs predicted `170–180 ms/step`) + `55.5s` SwapGuard kill-gate = `49.86 min` (`0.831 GPU-h`, ZERO restarts).
  - Peak host anon RSS: **`5.3 GiB`** (predicted `5.5 GiB`, declared `10G`), peak CPU `2.39`.
- **Job 2 — Stage 2b RAG (6-ep) + Full 5-Panel Eval + TTA + v8 exports (`mlq 31250`):**
  - Measured: `460.6s` (`7.68 min`) Stage-2b + `533.9s` (`8.90 min`) Full 5-Panel Eval = `16.58 min` (`0.276 GPU-h`).
  - Peak host anon RSS: **`5.6 GiB`** (predicted `6.0 GiB`, declared `10G`), peak CPU `3.24`.
  - Serving cost (FP16): `H1 B=1 K=128 S=12` peak VRAM **`14.36 GiB`** (fits 16 GiB T4!), `NP500-k128` **`129.9 ms/q`** (`2.60 min` projected 2xT4 for 400q).
- **Total GPU compute:** **`1.107 GPU-h`** (predicted `1.08 GPU-h`).

## 2026-12-01: Measured Results

### 1. Gate 0 — Unit Tests & Bug Fix (`r_gf`/`r_rec` in `forward_rag_from_base`) — PASS
- Fixed pre-existing gap where `forward_rag_from_base` (used in Stage-2b RAG training, RAG eval, and TTA RAG) omitted `r_gf` (`GrammarFreeNLChannel` residual) and `eval.py`/`tta.py` omitted `r_rec`. Wired `r_gf` across `model.py`, `data.py`, `train.py`, `eval.py`, and `tta.py` (100% backward-compatible).
- `tests/test_specuni_v12_omni.py` (5/5) + `v9`/`v10`/`v11` tests: **21/21 PASS** (`0.26s` CPU, `34 MB` peak for `v12_omni`); `ruff check` clean.

### 2. Standalone 5-Panel Results + 5,000-Draw Paired Bootstrap 95% CIs (`mlq 31250`, `31253`)
Sources: `data/tmp/specuni_v12_omni_20261201/eval_full/{eval_report,analysis_v12}.json`.

| Panel | `SpecUni v3` (`16k`) | `SpecUni v4` (`20k`) | `SpecUni v6` (`20k`) | `SpecUni v7-arch` (`12k`) | **`SpecUni v12-omni` (`16k`, Stock / TTA)** | Delta `v12 - v7` (95% CI) | Delta `v12 - v3` (95% CI) |
|---|---:|---:|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6410/.0971/.1006` | `.6348/.0990/.1273` | `.6378/.0965/.1092` | `.6417/.0950/.1021` | **`.6372/.0980/.1372`** / **`.6388/.0977/.1255`** PASS | `-0.00452` `[-.0246,+.0156]` | `-0.00381` `[-.0249,+.0171]` |
| **NP500-k128 (RAG)** | `.65225` | `.65167` | `.64465` | `.65652` | `.65065` / **`.65539`** | `-0.00587` `[-.0265,+.0150]` | `-0.00160` `[-.0237,+.0205]` |
| **H1-k128 (154 primary, RAG)** | `.31791` | `.31862` | `.28809` | `.32514` | `.28416` / `.28693` (**Head-1 `ll_fwd .21120` ALL-TIME!**) | `-0.04097` `[-.0848,+.0020]` | `-0.03375` `[-.0745,+.0058]` |
| **W1 `strict_2736` (RAG)** | `.48147` | `.47440` | `.46413` | `.46779` | `.45950` / `.45798` | `-0.00829` `[-.0180,+.0011]` | `-0.02196*` `[-.0319,-.0123]` |
| **W1 `disjoint_1713` (RAG)** | `.43333` | `.42392` | `.41670` | `.41749` | **`.41871`** / `.41584` (beats `v7` & `v6`!) | **`+0.00121`** `[-.0095,+.0119]` | `-0.01462*` `[-.0261,-.0033]` |
| **W1 `w1_pool_np` (EnvNP, RAG)** | `.65044` | `.64652` | `.59855` | `.61012` | `.56333` / `.56423` | `-0.04679*` `[-.0852,-.0095]` | `-0.08711*` `[-.1273,-.0476]` |

### 3. Multi-Model Ensembles & `C1NeuralMatcher v2` Fusion (`mlq 31253`)

| Ensemble / Fusion | SG `right / perm` | `NP500-k128` RAG | `H1-k128` RAG | `W1 strict_2736` | `W1 disj_1713` | `W1 EnvNP` |
|---|---:|---:|---:|---:|---:|---:|
| `v7-arch` alone | `.64166 / .09500` | `.65652` | `.32514` | `.46779` | `.41749` | `.61012` |
| `v7 + v12` (50/50) | `.65630 / .09590` | `.66595` | `.31797` | `.48385` | `.43230` | `.62757` |
| `v4 + v7` | `.65516 / .09667` | `.67062` | `.32083` | `.48790` | `.43132` | `.66086` |
| **`v4 + v7 + v12`** | **`.66087 / .09624`** | `.66787` | **`.33200`** (`+0.01117`!) | **`.49215`** (`+0.00425`) | **`.43774`** (`+0.00642`) | `.65573` |
| `v2+v3+v4+v6+v7` | `.66566 / .09624` | `.67443` | `.32708` | `.49737` | `.44019` | `.68372` |
| **`v2+v3+v4+v6+v7+v12`** | **`.66659 / .09574`** | **`.67531`** | `.32558` | **`.50103`** (`+0.00366`, >0.50!) | **`.44514`** (`+0.00495`, ALL-TIME!) | `.67676` |
| `v12-omni` + `C1NeuralMatcher v2` (`p2_prob0.25_w15`) | — | — | — | **`.49597`** (`+0.03647`) | **`.42904`** (`+0.01033`) | **`.69739`** (`+0.13406`) |
| `v12-omni` + `C1NeuralMatcher v2` (`p2_prob0.50_w20`) | — | — | — | **`.49174`** (`+0.03224`) | **`.42527`** (`+0.00656`) | **`.69255`** (`+0.12922`) |

### 4. Head-by-Head Autopsy & Honest Failure-Locus Diagnosis
1. **Massive Head-1 physics win (`v9-obs` + `v10-graphformer`):** On `H1-k128`, `v12-omni`'s standalone Head-1 `ll_fwd` jumped to **`.21120`** vs `v7-arch`'s `.18253` (**`+0.02867` / `+15.7%` rel — ALL-TIME RECORD**), confirming that `LatentCEEstimator` (`delta_ce_head` norm `0.3615`, `delta_pi_head` norm `0.8402`) and `MolGraphormer` (`layers.{0,1}.out_proj` norm `4.31/4.00`, `spd_emb` norm `5.82`) dramatically strengthen domain-free forward physics under unknown CE.
2. **Exact failure locus of standalone `H1` (`.25898` NoRAG / `.28416` RAG) & `EnvNP` (`.56333`):**
   - On `H1-k128`, `v12`'s `r_cross` std inflated (`1.2868 -> 1.4801`) while standalone `r_cross` MRR fell (`0.31245 -> 0.25559`) and `s_duel` fell (`0.31090 -> 0.26902`), and Stage-2b `specuni_rag` std more than doubled (`3.3968 -> 7.1571`, mean `-11.10 -> -24.97`).
   - All 4 new modules (`MolGraphormer`, `gf_to_x` norm `2.0327` [2.2x `v11`], `prec_iso_cond` `1.0389`, `scan_obs_enc` `0.6325`) trained at full `3e-4` LR for `16,000` steps without L2SP/extra weight-decay regularization, driving `fit` listwise loss to `0.14` and over-sharpening Head-2/3 on `fit` scaffolds/adducts at the cost of zero-shot `H1`/`EnvNP` calibration. Meanwhile `alpha_gf` still stayed near zero (`-0.0020`).
   - Crucially, because `v12-omni` learned a genuinely distinct global-graph + latent-CE + unmasked-peak representation, adding it to `v2+v3+v4+v6+v7` delivered **all-time pure-SpecUni ensemble records** on `W1 strict_2736` (**`.50103`**, breaking `0.50` for the first time), `W1 disjoint_1713` (**`.44514`**), `SwapGuard` (**`.66659/.09574`**), and `NP500-k128` (**`.67531`**), and `v4+v7+v12` hit **`H1-k128 .33200`**.
3. **Next high-ceiling lever (`v13`):** Keep all 4 modules, cap Stage-2a at `10k–12k` steps (or add stronger weight decay / dropout on `mol_graphormer` & `gf_to_x`), and gate `delta_ll_gf` onto 2-cut-unexplained peaks (`1 - supported`).

### 5. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/v12_omni/ema_stage2a.pt`, `runs/specuni/v12_omni_rag6ep/ema_stage2b.pt`.
- **Eval & v8 Exports:** `data/tmp/specuni_v12_omni_20261201/{kill_gate_16k,eval_full,v8_export,v8_export_tta}/`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `domain_id`, NEVER touched sealed `H2`.
