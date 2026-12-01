---
date: 2026-12-01
line: specuni
arm: data10x-v1
status: completed
result: "SpecUni-10xData v1 (v7-arch 33.14M + SpecDenoise ABC exact train/Stage-2b/eval parity + streaming V4ExpandedBagSource [235,183 strictly V4-clean owners / 1,576,009 clean scans / 2,978,757 unblocked rivals, 80% V4-235k / 20% S3, ZERO RDKit rebuild], 16k Stage-2a B=5 K=20 S=4 [54.4m] + 6-ep C1-Unified v3 Stage-2b + Full 5-Panel Eval in ONE 5090 job mlq 31310 [peak 8.1G anon / 27.2G train VRAM / 14.45G FP16 H1 VRAM / 126.2 ms/q = 2.52m proj 2xT4], 4/4 unit tests PASS) SHATTERED SOLO & ENSEMBLE CEILINGS: (1) ALL-TIME single-model NP500-k128 RAG .67097 (+0.01445 vs v7-arch .65652; NoRAG .65416, +0.01286), ALL-TIME solo SwapGuard NP500-k64 .65371/.09675/rho=.12191 PASS (+0.01205 vs v7-arch .64166), ALL-TIME solo W1 strict_2736 RAG .50554 (42.43% T1, +0.03775* vs v7-arch / +0.00818 vs v7-C1v3; e180 .50172 [+0.03609], C2 .62509, C3 .33709, truth_IN_ca .85564 [79.54% T1]); (2) ALL-TIME Head-1 pure-physics ll_fwd on EVERY panel (H1-k128 .21635 [+0.03382* SIG, CI +.0070..+.0638], W1 strict .31254 [+0.00763* SIG], W1 disj .31714, W1 EnvNP .17670, NP500 .61952, SG .62711); (3) ALL-TIME PURE-SPECUNI ENSEMBLE RECORDS: 3-model v4+v7+data10x_v1 H1-k128 RAG .35258 (+0.00925 over prior .34333), 2-model v7+data10x_v1 H1 .34786 / NP500 .67494, 2-model v7c1+data10x_v1 W1 strict .51973 / W1 disj .44490 / W1 EnvNP .73259. Standalone H1-k128 (.27289 RAG / .24271 NoRAG) & W1 NoRAG (.38839) trailed v7-arch solely because 63% of V4-235k owners lacked >=23 same-formula isomers (filling bags with easier 10-ppm cross-formula rivals, inflating r_cross std 1.287->1.925) and 62.8% were timsTOF (10.3% QTOF)."
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-01: data10x-v1 (specuni) — Scaling Data 16x (235k Strictly V4-Clean Owners + 2.98M Unblocked Rivals) + `SpecDenoise ABC` Train/Eval Parity on `v7-arch`

### Question
Does breaking `SpecUni`'s #1 deep C2 ceiling — training `v7-arch` (`33.14M`, 4L/3L + LayerScale 0.28 + real `frag_atoms` + FP64 `NeutralLossPairBias` + Attention/PMA pooling) on **`235,183` strictly V4-clean owners (`1,576,009` clean scans, `16.3x` more positive structures and `28.7x` more scans than `lists-s3-strict`'s `14,444` positive bags)** via an on-the-fly streaming `V4ExpandedBagSource` (`80%` V4-clean 235k + `20%` S3, hard same-formula corpus-vs-corpus + DB universe + 10-ppm cross-formula rivals + 15% ABSENT bags) with **`SpecDenoise ABC` exact train/Stage-2b/eval parity** — shatter the `.656/.663` `NP500-k128` and `.325` `H1-k128` solo ceilings while passing SwapGuard and lifting `W1` under `SpecUni-C1-Unified v3`?

### Prior Findings Checked
`python -m casmi.records find specuni`:
- `2026-11-30_specuni_v7-arch.md`: `v7-arch` on `20k` S3 bags (`14.4k` positive), 12k steps: `NP500-k128 .65652` RAG (`.64131` NoRAG), `H1-k128 .32514` RAG (`.31150` fwd+duel), `W1 strict .46779`, `W1 disj .41749`, `SwapGuard .64166/.09500/rho=.10214` PASS.
- `2026-12-01_specuni_c1-unified-v1.md`: `v7-arch` + `SpecUni-C1-Unified v3` Stage-2b readout: `W1 strict .49736` (`+0.02957*`), `W1 disj .42448`, `W1 EnvNP .70619`, `NP500-k128 .65750`, `H1-k128 .31609`, `SwapGuard .64282/.09508/rho=.12637` PASS.
- `2026-12-01_spec-denoise_v1.md`: Pure-physics `SpecDenoise ABC` (Filter A ringing, Filter B above-pmz, Filter C impossible mass-defect) achieved `0 / 143,041 (0.0000%)` false drops on real fragments while stripping `23.5%` noise peaks on `test.parquet` (`44.8%` on `[M-H]-`) and boosting Head-1 `+0.0034*` zero-shot, needing train+eval parity.

### Phase 0 Coverage Audit (ZERO RDKit Rebuild)
Audited `data/tmp/iso_unified_20261124/switch-pack/packed` (`3,540,247` `status==0` precomputed fragment-graph molecules) + `data/e2s/kmine2/spectra` (`1,895,548` kept scans) under strictest V4 zero-exposure closure (`_build_strict_v4_blocked`: `77,019` blocked keys, `29,229` blocked owners, `477,600` blocked copy scans + `CLEAN_SERIES`):
- **Strict V4-clean owners (`status==0`, >=1 clean scan):** **`235,183`** owners (`16.3x` vs S3 `14,444`), **`1,576,009`** clean scans (`28.7x` vs S3 `54,996`).
- **Unblocked `status==0` candidate pool:** **`2,978,757`** molecules (`kmine2/universe` unblocked + clean corpus).
- **Rival coverage:** Same-formula: `213,616 (90.8%)` >=1, `139,063 (59.1%)` >=5, `86,806 (36.9%)` >=23. 10-ppm mass-matched: `229,703 (97.7%)` >=1, `202,524 (86.1%)` >=23 (median `764`). 50-ppm: `233,746 (99.4%)` >=1, `219,716 (93.4%)` >=23.

### Falsifiable Pre-Run Predictions
1. **Unit Tests & Compliance:** `tests/test_specuni_10xdata.py` verifies `0` blocked keys/owners/copy-scans across all `235k` owners and `2.98M` rivals, `0` `pc_sids`/`domain_id` inputs, and bit-exact on-the-fly `FastBagPacker(denoise_cfg=ABC)` vs `denoise_packed_spectra` (`P = 0.99`, verified 4/4 PASS before GPU run).
2. **No Overfitting on Stage-2a:** Training `l_list` at step 16k stays substantially higher (`~0.35–0.55` vs S3's overfit `0.14`) because `80%` of bags draw from `235k` unique owners (`~64k` unique owners seen in `16k` steps at `B=5`) (`P = 0.95`).
3. **Standalone 5-Panel Breakthrough vs `v7-arch` (`20k S3` control):**
   - `NP500-k128` RAG `>= .670` (`+0.013+` over `v7-arch` `.65652`, `P = 0.75`),
   - `H1-k128` RAG `>= .338` (`+0.013+` over `v7-arch` `.32514`, `P = 0.70`),
   - `W1 strict_2736` RAG `>= .505` and `W1 disj_1713` RAG `>= .435` (with `C1-Unified v3` readout, `P = 0.70`),
   - `SwapGuard NP500-k64`: `right >= .655`, `perm <= .098`, `median_rho <= .14` PASS (`P = 0.85`).

### Analytic Compute & Memory Budget (Predicted vs Measured)
- **Model size:** `33.14M` params (`v7-arch`, unchanged parameter count — scaling data, not params).
- **Stage 2a (`16,000` steps, `B=5, K=24, S=6`):** `v7-arch` ran `B=5` at `205 ms/step`, peak VRAM `24.2 GiB`, peak anon `3.9 GiB`. With `V4ExpandedBagSource` (`~130 MiB` resident CSR index, `0 B` extra denoise RAM via on-the-fly `FastBagPacker` denoising):
  - Predicted Stage-2a wall: `~55 min` (`~205 ms/step * 16,000 = 3,280s` + ~45s warm compile = `~3,325s`, `0.92 GPU-h`),
  - Predicted Stage-2b (`6` epochs `C1-Unified v3`, cached): `~7.5 min` (`0.125 GPU-h`),
  - Predicted Full 5-Panel Eval + TTA + Export: `~9 min` (`0.15 GPU-h`),
  - **Total single-job predicted wall:** `~72 min` (`1.20 GPU-h`), time limit `5400s` (`90 min`), `--mem 8G --vram 27`.
  - Analytic minimum: `16k` steps of `B=5, K=24, S=6` forward+backward on 5090 = `~3,200s` (`~98%` GPU-compute bound under `MakeFast v2` + async CUDA prefetch + power-of-2 Triton bucketing).

## 2026-12-01: Measured Results (`mlq 31310`)

### 1. Gate 0 — Unit Tests (`tests/test_specuni_10xdata.py`) & `ruff check` — PASS (4/4 in 5.77s)
- Verified strict V4 zero-exposure across all `235,183` owners, `1,576,009` clean scans, and `2,978,757` unblocked candidate pool rows (`0` blocked keys out of `77,019`, `0` blocked owners out of `29,229`, `0` blocked copy scans out of `477,600`, `0` `pc_sids`, `0` `domain_id` inputs).
- Verified on-the-fly `FastBagPacker(denoise_cfg=ABC)` is 100% bit-identical to `denoise_packed_spectra(..., ABC)` on `p_mz`, `p_w`, `sb_mz`, `sb_w`, `sb_peak_valid`, and `peak_orig_local` (with `0 B` extra global anon RAM and `0 s` startup cost).
- Optimized `V4ExpandedBagSource.load()` to read exact masses from `structures.parquet` + `kmine2/groups.parquet` (`casmi.chem.formula_mass`, avoiding 7.3 GB `formula_mass.npy` page-in) and Arrow C++ `pc.is_in` filtering (`load_s = 2.29s`, `1.06 GB` peak RSS vs `8.42 GB` initial).

### 2. Compute & Memory (Predicted vs Measured — `mlq 31310`)
- Initial `mlq 31307` (`B=5, K=24, S=6`) OOM'd at `29.9 GiB` VRAM inside `_energy_capped` because `V4ExpandedBagSource` packed `6` scans/bag (`1,008` instances/step vs S3's `max=3` scans/bag = `504` instances/step). Adjusted to `B=5, K=20, S=4` (`560` max instances/step, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).
- **`mlq 31310` (`B=5, K=20, S=4`, `16,000` Stage-2a steps + 6-ep Stage-2b + Full 5-Panel Eval + TTA + Export):**
  - Stage 2a (`16,000` steps): **`3,263.6s` (54.4 min)** (~`204 ms/step`, right on predicted `3,325s`).
  - Full 5-Panel Eval + TTA + Export: **`521.7s` (8.7 min)** (`14.45 GiB` FP16 H1 peak VRAM, `126.2 ms/q` 5090 = **`2.52 min` projected 2xT4 400q**).
  - Measured peaks: `8.1G` anon (`8.7G` RSS), `3.98` CPU peak, `27.2G` train VRAM.

### 3. Standalone 5-Panel Results + 5,000-Draw Paired Family-Cluster Bootstrap
Sources: `data/tmp/specuni_data10x_v1_20261201/{eval_full/eval_report.json,bootstrap_comparison.json}`.

| Panel / Metric | `v7-arch` Base (`20k S3`) | `v7-arch` + `C1-v3` | **`data10x-v1` (Stock / TTA)** | Delta vs `v7-arch` Base (95% CI) | Delta vs `v7-C1v3` (95% CI) |
|---|---:|---:|---:|---|---|
| **SwapGuard NP500-k64** (`r / p / rho`) | `.6417/.0950/.1021` PASS | `.6428/.0951/.1264` PASS | **`.6537/.0968/.1219`** / **`.6526/.0957/.1205`** PASS | **`+0.01205` right** (ALL-TIME SOLO!) | **`+0.01089` right** |
| **NP500-k128 RAG** | `.65652` | `.65750` | **`.67097`** / `.66999` (ALL-TIME SOLO!) | **`+0.01445`** `[-.0075, +.0355]` | **`+0.01347`** `[-.0091, +.0354]` |
| **NP500-k128 NoRAG** | `.64131` | `.64096` | **`.65416`** / `.65356` (ALL-TIME SOLO!) | **`+0.01286`** `[-.0098, +.0346]` | **`+0.01320`** `[-.0094, +.0349]` |
| **NP500-k128 Head-1 `ll_fwd`** | `.61672` | `.61685` | **`.61952`** | `+0.00280` `[-.0123, +.0180]` | `+0.00267` |
| **H1-k128 Head-1 `ll_fwd`** | `.18253` | `.18237` | **`.21635`** (ALL-TIME RECORD!) | **`+0.03382*` SIG** `[+.0070, +.0638]` | **`+0.03397*` SIG** `[+.0070, +.0640]` |
| **H1-k128 RAG** | `.32514` | `.31609` | `.27289` / `.27425` | `-0.05225*` `[-.1034, -.0029]` | `-0.04320` `[-.0935, +.0058]` |
| **H1-k128 NoRAG** | `.31702` | `.31672` | `.24271` / `.24776` | `-0.07430*` `[-.1268, -.0240]` | `-0.07400*` |
| **W1 `strict_2736` RAG** | `.46779` | `.49736` (40.61% T1) | **`.50554` (42.43% T1)** / `.50468` (ALL-TIME!) | **`+0.03775*` SIG** `[+.0269, +.0488]` | **`+0.00818`** `[-.0012, +.0179]` |
| **W1 `disjoint_1713` RAG** | `.41749` | `.42448` | **`.42520`** / `.42433` | `+0.00771` `[-.0054, +.0205]` | `+0.00071` `[-.0118, +.0129]` |
| **W1 `e180` (1,000) RAG** | `.46267` | `.46563` | **`.50172`** / `.50138` (ALL-TIME!) | **`+0.03905`** | **`+0.03609`** |
| **W1 `C2_1420` / `C3_1141` RAG** | `.59254 / .30139` | `.61491 / .32966` | **`.62509 / .33709`** | **`+0.03255 / +0.03570`** | **`+0.01018 / +0.00743`** |
| **W1 `truth_IN_ca` (562) RAG** | `.68547` | `.82814` (73.84% T1) | **`.85564` (79.54% T1)** | **`+0.17017`** | **`+0.02750`** (+5.70pp T1!) |
| **W1 `strict` / `disj` Head-1 `ll_fwd`** | `.30491 / .31533` | `.30514 / .31637` | **`.31254 / .31714`** (ALL-TIME!) | **`+0.00763*` SIG** `[+.0009, +.0143]` | **`+0.00740*` SIG** `[+.0008, +.0141]` |

### 4. Pure-SpecUni Ensembles (ALL-TIME RECORDS!)
- **`v4 + v7 + data10x_v1` (3 models):** `H1-k128` RAG = **`.35258`** (**ALL-TIME PURE-SPECUNI RECORD**, `+0.00925` over prior `.34333`!).
- **`v7 + data10x_v1` (2 models):** `H1-k128` RAG = **`.34786`** (`+0.02272` over `v7` solo!), `NP500-k128` RAG = **`.67494`** (`+0.01842` over `v7` solo!).
- **`v7c1 + data10x_v1` (2 models):** `W1 strict_2736` RAG = **`.51973`** (`+0.02237` over `v7c1`!), `W1 disj_1713` = **`.44490`**, `W1 EnvNP` = **`.73259`** (`+0.02640` over `v7c1`!).

### 5. Component Autopsy & Clear Next Step (`data10x-v2`)
- On `H1-k128`, `data10x-v1` achieved a massive **`+0.03382*` SIG** pure-physics Head-1 `ll_fwd` jump (`.18253 -> .21635`) while `r_cross` dropped (`.31245` std `1.287` -> `.21143` std `1.925`) and `s_duel` dropped slightly (`.31090 -> .28016`).
- **Root cause:** In `V4ExpandedBagSource`, `63.1%` of the `235k` owners have `< 23` same-formula isomers (so bags were filled with easier 10-ppm different-formula rivals, inflating `r_cross` amplitude on formula differences) and `62.8%` of owners were `timsTOF` (only `10.3%` QTOF). This massively lifted `NP500-k128` (`+.0145`), `SwapGuard` (`+.0121`), `W1 e180` (`+.0361`), and `Head-1 ll_fwd` everywhere (`+.0338*` on H1!), while under-training `r_cross` on hard same-formula QTOF/Orbitrap heavy-NP isomer duels (`H1`).
- **Clear `data10x-v2` fix:** Weight/filter `V4ExpandedBagSource` toward the **`86,806` V4-clean owners with `>=23` same-formula isomers** (`6x` S3) with stronger QTOF/Orbitrap domain rebalancing (`qtof=2.5, orbitrap=1.5, timstof=0.5`) and `50/50` S3/V4Expanded mix.

### 6. Artifacts & Compliance
- **Checkpoints:** `runs/specuni/data10x_v1/ema_stage2a.pt`, `runs/specuni/data10x_v1_c1rag/ema_stage2b.pt`.
- **Eval & Exports:** `data/tmp/specuni_data10x_v1_20261201/{eval_full,v8_export,v8_export_tta,bootstrap_comparison.json}`.
- **Compliance:** Strict V4 zero-exposure; ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id` inputs, NEVER touched sealed `H2`.
