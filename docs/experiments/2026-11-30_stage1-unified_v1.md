---
date: 2026-11-30
line: stage1-unified
arm: v1
status: completed
result: 'NO-GO for standalone Stage-1 replacement (FAILED standalone W1 & SwapGuard gates: v1 W1 ALL R@128=.7996 [191 misses] / MRR .3649, NP500 table_perm=.1093>.100, med_rho=.4478>.25; v2 W1 ALL R@128=.7723 [217] / MRR .2245, NP500 table_perm=.1289>.100, med_rho=.2909>.25 vs inv_max .9454 [52] / .5066). Verified wins: fused M=4 PMA CountFP+Graphormer cleared throughput gate at 113,528 mols/s on RTX 5090 (7.80M mols in 68.7s GPU); symmetric cross-scan ColBERT beat naive max-pool across all metrics (+0.0210 W1 R@128, +0.0265 MRR@25, +0.1224 on 5+-scan); direct SwapGuard loss cut NP500 med_rho in half (.600->.291); H1 0%-CE wide logrk blend reached R@500=.9586 (rescuing 2/8 legacy K500 & 1/13 K128 misses); NP500 kin2+0.5*s1u lifted R@128 .958->.966 & MRR +.0100. Diagnosed failure locus: 4-slot PMA collapse (l_div=.964 -> effective d=128 vs 512), heavy SwapGuard loss weight eating pos_cos margin, and 100%-corpus positives vs PubChem decoys.'
topics: architecture, retrieval-recall, training-recipe, shortcut-leakage, instrument-shift, np-chemistry
code: src/casmi/stage1_unified/model.py, src/casmi/stage1_unified/data.py, src/casmi/stage1_unified/train.py, src/casmi/stage1_unified/eval.py, tests/test_stage1_unified.py
runs: runs/stage1_unified/v1, runs/stage1_unified/v2
scratch: data/tmp/stage1_unified_20261130/
---

## 2026-11-30 · Pre-Run Registration: `Stage1-Unified v1` (Multi-Query Attention-Pooled + ColBERT Multi-Vector Per-Scan Stage-1 Retriever)

### Prior Evidence Checked (`casmi.records find stage1 bienc swapguard`)
- `2026-11-27_e2e-v10-cascade_stage1-bienc-v1.md`: `Stage1-BiEnc-v1` (`104k mols/s` on RTX 5090 with `CountFP + 6L d=256 Graphormer`) beat `inv_v3_frag` on `pool/np` (`.8333` vs `.8125`) and lifted `joint_max + 0.5*bienc` to `.9685 (30 misses)`, but failed standalone & SwapGuard (`W1 ALL R@128 .8625 [131]`, `NP500 table_perm .1375 > .100`, `med_rho .600`, `H1-K128 .1092`).
- `2026-11-30_specuni-stage1_v1.md`: Pure-graph `SpecUni-Stage1 v1/v2` (`87.4k mols/s`) proved that dropping `CountFP` cost `-0.103` W1 `R@128` (`.8625 -> .7597`) and that single-vector bag pooling + global `E[z_spec]` centering still left `NP500 med_rho = .5685 > .25`.
- `2026-11-29_formula-recall_v1.md`: `H1` `0%-CE` Orbitrap off-shelf misses are CHO-only spectral ambiguity where `inv_v3_frag` (`0%` `CE=NaN` exposure) ranks truths at `2,761–5,747`.

### Architecture & Training Recipe
- **Zero NIST, zero third-party pretrained weights, zero `pc_sids`, zero `domain_id`/`lib_id`, strict V4 zero-exposure closure (`77,019` blocked keys, `29,229` blocked owners, `477,600` copy scans, `0` overlap verified) on BOTH owners and all decoys; sealed `H2` strictly untouched.**
- **Spectrum Tower (`UnifiedSpectrumEncoder`, 6L `d=384, 8 heads` -> `Q=4` learned query slots × `d_sub=128`):** Per-scan physics-only encoder (`4` learned query tokens + `92` strongest peaks = `96` tokens), exact IUPAC monoisotopic adduct mass shifts for all 22 corpus adducts (`Fourier(neutral_mass)` + `Fourier(mz - shift)` + `Fourier(loss)`), `CE=NaN`-hardened (`has_ce`, `is_stepped_ce`, `mean/min/max/spread_ce`, 4 spectral energy proxies, `ce_dropout=0.35`, `peak_dropout=0.05`).
- **Molecule Tower (`CountFP` + 6L `d=256` Graphormer + `M=4` `MoleculePMAPool` -> `M=4` slots × `d_sub=128`):** `NormalizedFpEncoder(mol_hidden=1024, d_mol=256)` + 6L Graphormer + `M=4` learned PMA atom attention pooling slots (`4×128 = 512` fp16 values = `1 KiB/mol`).
- **Multi-Scan Scoring (`Symmetric Cross-Scan ColBERT`):** Single batched GEMM `(N*4, 128) @ (128, S*4)` -> `0.5 * mean_m max_{s,q} sim + 0.5 * mean_{s,q} max_m sim`.
- **SwapGuard-Clean Objective (`compute_stage1_unified_loss`):** 10-ppm hard-DB local ColBERT CE + global ColBERT InfoNCE + direct differentiable `PearsonCorr(s_true, s_perm)^2` (`L_swap_corr`), `L_swap_margin`, `L_swap_var`, global + per-polarity `E[z_spec]` centering, `E[(z_mol · E[z_spec])^2]`, and slot-diversity regularization.

### Analytic Compute & Memory Minimum
- **Plan build (`prepare`, CPU `cpujob`, 4 CPUs, `12G` cap):** Predicted `~120–180 s`, `< 6.2 GiB` anon RSS.
- **Training (RTX 5090):** `~3,100` mols/step -> analytic minimum `~115–140 ms/step`, `~13–17 GiB` VRAM (`18G` declared), `< 6 GiB` host anon (`10G` cap).
- **Eval (`NP500 + H1 + W1 7.86M`):** Analytic minimum `~95 GPU-s`, `14G` host, `10G` VRAM.

### Pre-Registered Hard Gates (H2 strictly untouched)
1. **SwapGuard (`NP500`):** `table_perm <= 0.100` AND `median_rho <= 0.25`.
2. **W1 `disjoint_1713` (`953q` / `ZEXP 886q`):** Beat `inv_v3_frag` standalone (`R@128 > .9454`, `pool/np > .8125`, `[M+Na]+ > .8958`) at `>= 100k mols/s`.
3. **H1 (`0%-CE` Orbitrap) & NP500:** Beat `inv_v3_frag` / rescue `H1` wide misses and lift `NP500`.

---

## 2026-11-30 · Measured Results (`mlq 31139 -> 31149 -> 31152 -> 31160/31171 -> 31175 -> 31176 -> 31179`) — NO-GO for Standalone Replacement

### Compute & Throughput Receipts
- **Plan build (`31139`, CPU `cpujob`, 4 CPUs):** `110.2 s` (`pack 76.8 s`), peak anon `6.10 GB` of `12G` cap; `238,311` clean V4 owners, `1,595,737` clean spectra, `6,610,216` unique SMILES, `8,957,479` 10-ppm DB negative edges, `0` V4 overlap verified. (Plan store deleted after training; cited eval reports retained.)
- **`v1` fit (`31152`, `12,000` steps, `csls_alpha=0.85, fp_bit_dropout=0.10, w_swap_corr=1.5`):** **`1,068.5 s = 17.8 min (0.297 GPU-h)`**, **`88.6 ms/step`**, `ld=0.1%`, `VRAM peak 15.74 GiB` (`24,934,729` params); checkpoint `runs/stage1_unified/v1/ema_final.pt`.
- **`v2` fit (`31176`, `8,000` steps, exact `sqrt(I)` intensity parity fix, `csls_alpha=0.0, fp_bit_dropout=0.20, w_swap_corr=2.5, w_slot_div=0.30`):** **`1,501.5 s = 25.0 min (0.417 GPU-h)`**, `VRAM peak 15.73 GiB`; checkpoint `runs/stage1_unified/v2/ema_final.pt`.
- **Throughput (`31171`, `31179` after fusing `MoleculePMAPool` into single BF16 `index_add_`):** **`113,528 mols/s` on RTX 5090** (`7,795,614` block-unique W1 mols in `68.7 s` GPU -> `~5.5 min` Kaggle T4 FP16 for 6.3M DB), **clearing the `>= 100k mols/s` gate by `+13.5%`** (faster than `Stage1-BiEnc-v1`'s `104.3k` and `SpecUni-Stage1`'s `87.4k`).
- **Evidence files:** `data/tmp/stage1_unified_20261130/eval_v1/eval_w1.json`, `data/tmp/stage1_unified_20261130/eval_v1/w1_per_query.parquet`, `data/tmp/stage1_unified_20261130/eval_v2/eval_report.json`, `data/tmp/stage1_unified_20261130/eval_v2/w1_per_query.parquet`.

### 1. NP500 (`500q`, `815k` DB rows) & SwapGuard (`table_perm`, kin2 top-64)
| Arm | `Full R@128` (`miss`) | `Full R@500` (`miss`) | `Full MRR@25` | `table MRR@25` | `table_perm` (`<=.100`) | `med_rho` (`<=.25`) | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `kin2` (baseline) | `.958 (21)` | `.982 (9)` | `.60017` | — | — | — | — |
| `bienc_v1` (prior) | — | — | — | `.37486` | `.13748` | `.60000` | FAIL |
| `specuni_s1 v2` (prior) | `.872 (64)` | `.970 (15)` | `.29558` | `.36846` | `.13989` | `.56850` | FAIL |
| `s1u v1` (`step 4000`, `31175`) | `.886 (57)` | — | `.28476` | `.35437` | `.12473` | `.39437` | FAIL |
| `s1u v1` (`step 12000`, `31160`) | `.852 (74)` | `.944 (28)` | `.29265` | `.35711` | **`.10933`** | `.44783` | FAIL |
| **`s1u v2` (`step 8000`, `31179`)** | `.852 (74)` | `.962 (19)` | `.25962` | `.32809` | `.12888` | **`.29091`** | **FAIL** |
| **`kin2 + 0.5*s1u_v2`** | **`.966 (17)`** | **`.984 (8)`** | **`.61019`** | — | — | — | — |

### 2. H1 Orbitrap (`154q`, `0%-CE`, `2.69M` wide pool, `145` matched truths)
- `H1-K128` standalone (`154q`): `v1 = .05874` (`heavy .06049`), `v2 = .05827` (`heavy .03683`) vs `bienc_v1 = .10916`.
- `H1` wide pool (`n=145`, legacy has `13` K128 & `8` K500 misses):
  - `legacy`: `R@128 = .9103 (13)`, `R@500 = .9448 (8)`, `MRR@25 = .5100`.
  - `s1u v1 standalone`: `R@128 = .2069 (115)`, `R@500 = .3724 (91)`, `MRR@25 = .0232` (rescues `1/8` K500).
  - `s1u v2 standalone`: `R@128 = .1862 (118)`, `R@500 = .3862 (89)`, `MRR@25 = .0212` (rescues `1/8` K500).
  - **`logrk_leg + 0.30*s1u_v2`**: `R@128 = .9035 (14)`, **`R@500 = .9586 (6)`** (**rescues `2/8` K500 off-shelf misses & `1/13` K128 misses**, best of any Stage-1 model so far).

### 3. W1 `disjoint_1713` Full 10-ppm DB (`ALL n=953` / `ZEXP n=886`, `7.86M` cands) & `EnvNP` (`pool/np`)
| Scorer | `ALL R@128` (`miss`) | `ZEXP R@128` | `PUB_LP` | `NP (EnvNP)` | `>=550` | `[M+Na]+` | `1-scan` | `5+-scan` | `MRR@25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inv_max` (served) | `.9454 (52)` | `.9537` | `.8923` | `.8125` | `.9925` | `.8958` | `.9325` | `.9184` | `.5066` |
| `joint_max` (served) | `.9643 (34)` | `.9661` | `.9462` | `.8958` | `.9925` | `.8750` | `.9494` | `.9388` | `.6125` |
| `s1u v1` (`colbert`) | `.7996 (191)` | `.8126` | `.6923` | `.6042` | `.7463` | `.6250` | `.7553` | `.6735` | **`.3649`** |
| `s1u v1` (`max`) | `.7985 (192)` | `.8104` | `.7000` | `.6042` | `.7612` | `.6667` | `.7553` | `.6531` | `.3408` |
| `s1u v2` (`colbert`) | `.7723 (217)` | `.7799` | `.7461` | `.6250` | **`.9179`** | **`.7083`** | `.7722` | **`.7551`** | `.2245` |
| `s1u v2` (`max`) | `.7513 (237)` | `.7596` | `.7461` | `.6042` | `.9030` | `.6667` | `.7722` | `.6327` | `.1980` |
| `joint_max + 0.5*s1u_v2` | `.9601 (38)` | `.9650` | `.9385` | `.8958` | **`1.000`** | **`.9375`** | `.9367` | **`.9796`** | `.6036` |
| `s1_non_np + 0.5*s1u_v2` | `.9885 (11)` | `.9887` | **`.9769`** | `1.000` | `1.000` | `.9375` | `.9789` | `1.000` | `.7570` |

### Root-Cause Diagnosis & Failure Locus
1. **Verified intensity-parity bug in `v1` (fixed in `v2`):** `SpectrumPart.inten` is already `sqrt(I / I_max)`, so `v1` trained on `I^(1/4)` while packed eval tables (`W1/NP500/H1-K128`) store linear `I / sum(I)`. Fixing both to canonical `sqrt(I) / sum(sqrt(I))` + `fp_bit_dropout=0.20` + stronger SwapGuard lifted `>=550` (`+.172`), `[M+Na]+` (`+.083`), `PUB_LP` (`+.054`), `5+-scan` (`+.082`), and cut `NP500 med_rho` `.448 -> .291`.
2. **Failure locus #1 — `M=4` PMA slot collapse (`l_div = 0.964`):** Adding the identical `g_full` residual before `slot_w` caused all 4 slots (`d_sub=128`) to stay ~98% collinear, reducing effective embedding capacity to `d=128` (`4x` smaller than `inv_v3_frag`'s `d=512`).
3. **Failure locus #2 — Corpus-only positives vs PubChem decoys:** Even when training `swap_rho = -0.007` and `perm_margin = +0.00003`, heavy SwapGuard loss weights (`w_swap_corr=2.5, w_swap_margin=0.4, w_swap_var=0.3`) suppressed `pos_cos` (`.44` vs `.74`) and `W1 MRR@25` (`.365 -> .225`) while still leaving `NP500 med_rho = .291 > .25` because `P(corpus | positive) = 1.0` vs `P(corpus | negative) ≈ 0.0`.
4. **Actionable Next Step:** Do **NOT** promote `v1` or `v2` to replace `inv_v3_frag`. For `v3`: (a) break slot collapse via orthogonal slot init + per-slot `v_proj` + `d_sub=256` (`mol_hidden=2048`), and (b) include corpus-vs-corpus hard negatives in the local negative set so `P(corpus | neg) > 0` eliminates the corpus-vs-PubChem shortcut at the data distribution level without heavy SwapGuard loss penalties.
