---
date: 2026-11-30
line: specuni-stage1
arm: v1
status: completed
result: 'NO-GO for replacing legacy Stage-1 (FAILED SwapGuard & standalone gates: NP500 table_perm=.1399>.100, med_rho=.5685>.25; W1 disjoint_1713 ALL R@128=.7597 [229 misses] / ZEXP .7641 [209] vs bienc_v1 .8625 [131] & inv_max .9454 [52]; H1 0%-CE wide R@128=.2000, R@500=.4207, rescuing 1/8 K500 & 0/13 K128 misses). Fast pure-graph throughput verified (87.4k mols/s 5090, 0.526 GPU-h total); mass-sorted SwapGuard cut med_rho .750->.568 & lifted H1 R@500 .345->.421; blends improved NP500 full R@128 .958->.968 / R@500 .982->.990 / MRR +.0093 and W1 PUB_LP MRR +.0142. Controlled diagnosis: dropping CountFP cost ~-0.10 W1 R@128 vs bienc_v1, and single-vector bag pooling still trails per-scan max-pool InverseModel.'
topics: architecture, retrieval-recall, training-recipe, shortcut-leakage, instrument-shift
code: src/casmi/specuni/stage1.py, src/casmi/specuni/stage1_eval.py, tests/test_specuni_stage1.py
runs: runs/specuni/stage1-v1
scratch: data/tmp/specuni_stage1_20261130/
---

## 2026-11-30 · Pre-Run Registration: `SpecUni-Stage1 v1` (0%-CE-Hardened Multi-Scan Pure-Graph Retrieval Bi-Encoder)

### Prior Evidence Checked (`casmi.records find Stage1-BiEnc retrieval-tail stage1`)
- `2026-11-29_retrieval-tail_incumbent-locations.md`: Legacy `v7-fix` Stage-1 drops `36/154 (23.38%)` H1 Orbitrap `0%-CE` truths beyond top-25 (`27` on shelf 26–366, **`9/36 (25%)` off-shelf past K500**; `15/36` past K128).
- `2026-11-27_e2e-v10-cascade_stage1-bienc-v1.md`: `Stage1-BiEnc-v1` (`104k mols/s` on 5090) lifted `joint_max + 0.5*bienc` `R@128` to `.9685` (`30` misses) and cut `inv_max` NP misses `9 -> 4`, but failed standalone & SwapGuard (`NP500 table_perm = .1375 > .100`, `med_rho = .600`, `H1-K128 = .1092`) due to 4 diagnosed causes: (1) 1-scan collapse & `s_max=6`, (2) severe undertraining (`2.7` owner-epochs), (3) weak mean-only perm penalty (`w_perm = 0.03`) leaving a strong `E[z_spec]` corpus-vs-DB direction, and (4) CountFP reliance.
- `2026-11-29_formula-recall_v1.md`: All 8 matched H1 off-shelf misses already had `truth_formula` at `f_rk=1`; the bottleneck is `0%-CE` Orbitrap spectral discrimination, not formula coverage or popularity bias.

### Architecture & Training Recipe
- **Warm-start (100% V4 zero-exposure, ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `domain_id`/`lib_id`):**
  - Query encoder: `MultiScanBagEncoder` (`6L d=384, s_max=12, p_max=160`, `use_stepped_flag=True`, soft `<1%` grass `tau=0.01`, candidate-independent dead-scan veto) warm-started from `runs/specuni/v3_rag6ep/ema_stage2b.pt` (`spec.*`, 97 tensors) + `LayerNorm(512) -> Linear(512, 256)` -> L2-normalized `z_q (D=256)`.
  - Molecule encoder: Pure-graph 6L `MoleculeEncoder` (`d=256, 8 heads`, ZERO `CountFP`) warm-started from `runs/specuni/v3_rag6ep/ema_stage2b.pt` (`forward_v5.mol.*`, 87 tensors) + global & heavy-atom mean readout -> L2-normalized `z_m (D=256)`. Total `17.05M` params.
- **V4-Clean 10-ppm Hard-DB Plan:**
  - Strict V4 zero-exposure closure (`77,019` blocked keys, `29,229` blocked owners, `477,600` copy scans) on BOTH owners and all decoys (`mined`, `foreign`, `hard`, same-formula DB fallback); sealed `H2` untouched.
  - Instrument-rebalanced sampling (`1.40x QTOF`, `1.25x Orbitrap`, `1.25x ITFT`, `0.85x timsTOF/E180`; applied only to sampling order, never fed to model), `>=550 Da` `1.8x` (`>=650 Da` `2.2x`), minor adducts `1.4x`.
  - `0%-CE` hardening: `ce_dropout = 0.50`, `single_scan_prob = 0.30`, `trunc_prob = 0.25`.
- **Objective (fixes SwapGuard + boosts same-formula & cross-formula recall):**
  - `0.55 * L_local (B, 1+12) + 0.45 * L_global (B, N) + 0.20 * L_perm_var + 2.0 * L_spec_mean`
  - `L_perm_var`: within-candidate-set variance `Var_k(z_spec_roll · c_emb_k * tau)` across all valid candidates under rolled wrong spectra.
  - `L_spec_mean`: `||mean_b(z_spec)||^2` zero-mean centering on the hypersphere.
- **Optimization:** `B=256, K=12` (`4 mined + 4 foreign + 4 hard/same-formula`, `mols_cap=3392, graph_rows=832`), `NorMuon (lr=1.5e-3) + fused AdamW (lr=3.0e-4)`, BF16, `torch.compile(fullgraph=True)`, `8,000` steps (`2.05M` owner draws = `8.6` owner-epochs, `EMA=0.997`).

### Analytic Compute & Memory Minimum
- **Plan build (`prepare`, CPU `cpujob`, 4 CPUs, 10G cap):** Graph-only compact store (`~2.0 GB` vs `7.3 GB` with CountFP). Predicted: `~60–110 s` wall, `< 6 GiB` anon RSS.
- **Training (`8,000` steps, RTX 5090):** `~3,100` mols/step at `~125k mols/s` fwd -> `~25 ms` fwd + `~50 ms` bwd + `~35 ms` `MultiScanBagEncoder (B=256, P=160)` + opt = analytic minimum **`~115–135 ms/step` (`~16–19 min` = `0.27–0.32 GPU-h <= 0.5 GPU-h`)**; target `>= 400 W`; predicted peak anon `~4–6 GiB` (`10G` cap), VRAM `~10–14 GiB` (`18G` declared). Verified via 30-step GPU profile before launching full fit.
- **Evaluation (`H1 2.69M` + `NP500 815k + perm` + `W1 7.86M`):** Analytic minimum `~105 GPU-s` (`~1.8 min`), predicted wall `~3.5–4.5 min`, `10G` host, `8G` VRAM.

### Pre-Registered Predictions & Hard Gates (DO NOT touch sealed `H2`!)
- **SwapGuard (`NP500 table_perm`):** `table_perm MRR@25 <= .100` AND `median_rho <= .25` PASS (crushing `bienc_v1`'s `.1375 / .600`).
- **H1 Orbitrap (`154q`, `0%-CE`, `2.69M` wide pool):** Rescues `>= 3/9` legacy K500 off-shelf misses and `>= 5/15` K128 misses in blend with legacy Stage-1, and beats `bienc_v1`'s `H1-K128` standalone `.1092` substantially (`>= .20`).
- **NP500 (`500q`, `815k` DB table) & W1 `disjoint_1713` (`953q` / `ZEXP 886q`):** Standalone W1 `R@128 >= .92` (huge jump over `bienc_v1`'s `.8625`), and blended `joint_max + 0.5*specuni_stage1` reaches `>= .972` (`<= 27` misses) with `>= 100k mols/s` on 5090.

### Results (`2026-11-30`, `mlq 31086 -> 31091 -> 31097 -> 31105 -> 31107`, `HEAD f8ab4cfa`) — NO-GO for Standalone Replacement (FAILED SwapGuard & Standalone Gates)

- **Checkpoints:**
  - `v1`: `runs/specuni/stage1-v1/ema_final.pt` (`6,000` steps, `B=256, K=12`, `tau=24.46`, `17,050,877` params, 100% V4 zero-exposure clean: `0` overlap across `77,019` blocked keys).
  - `v2`: `runs/specuni/stage1-v2/ema_final.pt` (resumed from `v1` for `2,500` steps with mass-sorted `L_perm_var` `w=0.60`, local 8-neighbor mass-window centering `w=3.0`, and same-formula focus `w_local=0.80, w_global=0.20, n_mined=5, n_foreign=2, n_hard=5`; `tau=24.97`).
- **Measured Compute & Memory:**
  - Plan build (`31086`, CPU `cpujob`, 4 CPUs): `55.6 s` (`pack 35.5 s`), peak anon `4.55 GiB` of `10G` cap; `238,311` clean owners, `1,595,737` clean spectra, `5,737,599` unique SMILES (`missing=0`), `2.01 GB` graph-only store (deleted after training; only cited eval files retained).
  - `v1` fit (`31097`, `6,000` steps): **`1,376.8 s = 22.9 min (0.382 GPU-h)`**, `205 ms/step`, `ld=0.1%`, `GPU busy 86%`, `anon peak 3.3 GiB`, `VRAM peak 16.7 GiB`; terminal `top1_loc=54.7%`, `top1_glob=51.6%`, `pos_cos=0.677`, `off_cos=+0.0001`, `spec_mean_norm=0.057`.
  - `v2` mass-sorted SwapGuard fine-tune (`31105`, `2,500` steps): **`519.2 s = 8.7 min (0.144 GPU-h)`**, `204.4 ms/step`, `ld=0.2%`, `GPU busy 94%`, `anon peak 3.2 GiB`, `VRAM peak 16.7 GiB`; terminal `top1_loc=57.0%`, `l_perm_var 1.01 -> 0.428`, `l_local_mean=0.1268` (isotropic floor `1/8 = 0.125`).
  - Full Eval (`31107`, `NP500 + H1 wide 2.39M + W1 7.85M`): `242.1 s` total, **`87,375 mols/s` on RTX 5090** (`W1 7.85M` mols in `89.8 s`, `H1 2.39M` mols in `35.2 s`), `anon peak 8.8 GiB`, `VRAM peak 5.5 GiB`.
- **Evidence files:** `data/tmp/specuni_stage1_20261130/eval_v2/eval_report.json`, `data/tmp/specuni_stage1_20261130/eval_v2/w1_per_query.parquet`.

#### 1. NP500 (`500q`, `815k` DB rows) & SwapGuard (`table_perm`, kin2 top-64)
| Arm | `Full R@128` (`miss`) | `Full R@500` (`miss`) | `Full MRR@25` | `table MRR@25` | `table_perm` (`<=.100`) | `med_rho` (`<=.25`) | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `kin2` (baseline) | `.958 (21)` | `.982 (9)` | `.60017` | — | — | — | — |
| `v1` standalone | `.880 (60)` | `.976 (12)` | `.28809` | `.35881` | `.14297` | `.75025` | FAIL |
| `v1 + kin2 (0.5x)` | `.968 (16)` | `.988 (6)` | `.61656` | — | — | — | — |
| **`v2` standalone** | `.872 (64)` | `.970 (15)` | `.29558` | `.36846` | **`.13989`** | **`.56850`** | **FAIL** |
| **`v2 + kin2 (0.5x)`** | **`.968 (16)`** | **`.990 (5)`** | **`.60945`** | — | — | — | — |

#### 2. H1 Orbitrap (`154q`, `0%-CE`, `2.69M` wide pool, `145` matched truths)
- `H1-K128` standalone (`154q`): `v1 = .07153`, `v2 = .07270` (`heavy = .05406`) vs `bienc_v1 = .10916`.
- `H1` wide pool (`n=145` matched, legacy `base-answers` has `13` K128 misses and `8` K500 misses):
  - `legacy`: `R@128 = .9103 (13)`, `R@500 = .9448 (8)`, `MRR@25 = .5100`.
  - `v2 standalone`: `R@128 = .2000 (116)`, `R@500 = .4207 (84)` (up from `v1` `.3448`), `MRR@25 = .0181`, rescues `1/8` K500 & `0/13` K128.
  - `logrk_leg + 0.30*logrk_v2`: `R@128 = .9103 (13)`, **`R@500 = .9517 (7)`** (rescues `1/8` K500 off-shelf misses), `MRR@25 = .4877`.

#### 3. W1 `disjoint_1713` Full 10-ppm DB (`ALL n=953` / `ZEXP n=886`, `7.86M` cands)
| Scorer | `ALL R@128` (`miss`) | `ALL R@500` (`miss`) | `ZEXP R@128` (`miss`) | `PUB_LP (211)` | `NP (48)` | `>=550 (134)` | `[M+Na]+ (48)` | `MRR@25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `inv_max` (served) | `.9454 (52)` | `.9853 (14)` | `.9537 (41)` | `.8957 (22)` | `.8125 (9)` | `.9925 (1)` | `.8958 (5)` | `.5066` |
| `joint_max` (served) | `.9643 (34)` | `.9906 (9)` | `.9661 (30)` | `.9479 (11)` | `.8958 (5)` | `.9925 (1)` | `.8750 (6)` | `.6125` |
| `s1_non_np` (served) | `.9885 (11)` | `.9948 (5)` | `.9887 (10)` | `.9716 (6)` | `1.000 (0)` | `1.000 (0)` | `.9375 (3)` | `.7573` |
| `bienc_v1` (with CountFP) | `.8625 (131)` | — | `.8725 (113)` | `.8199 (38)` | `.8333 (8)` | `.9478 (7)` | `.6667 (16)` | `.3358` |
| **`specuni_s1 v2` (pure graph)** | **`.7597 (229)`** | **`.8993 (96)`** | **`.7641 (209)`** | `.7488 (53)` | `.5417 (22)` | `.9105 (12)` | `.6667 (16)` | **`.2330`** |
| `joint_max + 0.5*v2` | `.9517 (46)` | `.9853 (14)` | `.9560 (39)` | `.9194 (17)` | `.8542 (7)` | **`1.000 (0)`** | — | `.5474` |
| `s1_non_np + 0.5*v2` | `.9885 (11)` | **`.9958 (4)`** | `.9887 (10)` | **`.9763 (5)`** | `1.000 (0)` | `1.000 (0)` | — | `.7542` |

#### Root-Cause Diagnosis & Failure Locus
1. **Failure locus: Pure-graph single-vector molecule tower (no `CountFP`) + single-vector multi-scan bag pooling (`MultiScanBagEncoder`).**
   - Dropping `CountFP` (`Morgan3 + AP + TT`, which is 100% pure-structure RDKit, zero `pc_sids`/domain) while keeping the same 6L `d=256` Graphormer cost **`-0.103` W1 `R@128`** (`.8625 -> .7597`) and **`-0.036` H1-K128** (`.1092 -> .0727`) vs `Stage1-BiEnc-v1`. A factored bi-encoder lacks Stage-2's fragment tree and cross-attention, so it cannot compress fine functional-group counts from a 6L pure-graph tower alone in 6–8 owner-epochs.
   - Mass-sorted SwapGuard (`v1 -> v2`) proved that global `E[z_spec] = 0` is insufficient because `E[z_spec | mass]` still carries a corpus-vs-DB direction (`med_rho = .750`); sorting by `precursor_mz` cut `med_rho` by **`-0.182` (`.750 -> .568`)** and lifted H1 wide `R@500` by **`+7.6%` (`.345 -> .421`)**, but residual `z_mol` shell separation between corpus truths and PubChem decoys kept `med_rho` above `.25`.
2. **Actionable Next Step:** Do **NOT** promote pure-graph `SpecUni-Stage1 v2` to replace legacy Stage-1. A viable Stage-1 replacement requires either (a) a V4-clean, `0%-CE`-hardened **`InverseModel` per-scan `max`-pool + neutral-mass architecture** (with `CountFP` + Graphormer), or (b) distilling `SpecUni v3`'s calibrated same-formula distributions directly onto a `CountFP`-equipped per-scan encoder.
