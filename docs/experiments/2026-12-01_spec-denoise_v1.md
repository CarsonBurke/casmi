---
date: 2026-12-01
line: spec-denoise
arm: v1
status: completed
result: "PHASE 0 ZERO-RETRAIN MIXED (HEAD-1 & v7-RAG POSITIVE, FROZEN TRAIN/TEST SHIFT ON v15-RAG & v7-W1-NORAG): Pure-physics SpecDenoise (Filter A: precursor ringing 0.05<|mz-pmz|<0.55; Filter B: >pmz+0.45; Filter C: |z|=1 organic/halogenated/sodiated mass-defect envelope; <2 peak safety fallback; sum(w)=1 renorm before p_max=160; 7/7 tests PASS) achieved 0/143,041 (0.0000%) false drops for A & C across H1-k128 + NP500-k128 true matched fragments while dropping 13.4% peaks / 12.9% w on H1, 7.9% / 8.9% on NP500, 9.3% / 5.6% on W1, and 23.5% / 7.7% on test.parquet (44.8% peaks / 13.8% w on test [M-H]-). One combined 4-panel GPU eval (mlq 31290, 1856s, 3.8G anon, 14.64 GiB VRAM) across frozen v7-arch & v15-clean-ce showed: (1) Monotonic Head-1 ll_fwd gains on NP500-k128 (v7 ABC +0.00343* sig [+0.0004,+0.0075], [M+Na]+ +0.01556; v15 ABC +0.00462, [M+Na]+ +0.02928) and SwapGuard k64 head1_fwd_right (+0.00371 v7 / +0.00380 v15) with monotonically cleaner median_rho (v7 .1194->.1046, v15 .1090->.0978, all PASS); (2) v7-arch RAG ABC was positive on ALL 3 main panels (NP500 .65602->.65870 [+0.00268, [M+Na]+ +0.00985], H1 .32164->.32381 [+0.00217, [M+Na]+ +0.01218], W1 strict .46787->.46944 [+0.00156], disj .41751->.41777 [+0.00027]) and v15 W1 strict NoRAG rose +0.00278* sig [+0.0006,+0.0050]; (3) HOWEVER, zero-retrain ABC caused frozen train/test unmatched_w shift on v15 NP500 (-0.00358 NoRAG / -0.00226 RAG) and H1 RAG (-0.00668) and v7 W1 disj NoRAG (-0.00242* sig). Does NOT clear universal >=+0.003 zero-retrain serving gate; train-time denoising is the clean path."
topics: spectrum-density, instrument-shift, forward-model, eval-protocol, kaggle-serving
code: src/casmi/specuni/denoise.py, scripts/specuni/validate_denoise_bounds.py, scripts/specuni/eval_denoise_phase0.py, tests/test_spec_denoise.py
scratch: data/tmp/spec_denoise_v1_20261201
---

## 2026-12-01 · SpecDenoise v1 Phase 0: Zero-Retrain Pure-Physics Spectrum Denoising

### Question & Hypothesis

Forensic anatomy of unexplained peaks (`docs/experiments/2026-12-01_forward-v6_richlosses-phase0.md`) found two zero-parameter physical failure modes in MS/MS scans:
1. **FT electronic noise (non-organic mass defects):** On `H1 [M+Na]+` / `[M+Cl]-`, `55–70%` of `sqrt(I)` weight sits on chemically impossible mass-defect peaks (`80.3223, 58.7475, 180.7478, 321.5543`) that steal both `sqrt(I)` normalization weight and `p_max=160` peak slots.
2. **QTOF precursor ringing & above-precursor isotopes:** On `NP500`, `6–11%` of scan weight sits in precursor ringing sidelobes (`0.05 < |mz - pmz| < 0.55 Da`, physically impossible since smallest real neutral loss is `H = 1.0078 Da`) and `mz > pmz + 0.45 Da` (`[M+Na+1]` / `[M+H+1]` C13 isotopes + noise).

**Preregistered Gate:** Zero-retrain `>= +0.003` MRR@25 on `H1-k128` or `NP500-k128` with zero regression on `W1 strict/disj` and `SwapGuard`.

### Pure-Physics Bounds Validation (`validate_denoise_bounds.py`, mlq `31286`, `6 s`, `0.62 GB` anon)

| Panel | Kept Scans | Mode | Peak Drop % | `sqrt(I)` Weight Drop % | True Matched False-Drop % | Fallbacks |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `H1-k128` (`43,525` matched peaks) | `1,997` | `A` | `0.571%` | `0.382%` | **`0.0000%`** (`0`) | `0` |
| `H1-k128` | `1,997` | `B` | `0.085%` | `0.104%` | `0.0253%` (`11`, C13) | `0` |
| `H1-k128` | `1,997` | `C` | **`12.829%`** | **`12.453%`** | **`0.0000%`** (`0`) | `2` |
| `H1-k128` | `1,997` | `ABC` | `13.443%` | `12.916%` | `0.0253%` (`11`) | `2` |
| `NP500-k128` (`99,516` matched peaks) | `3,569` | `A` | `0.978%` | `2.809%` | **`0.0000%`** (`0`) | `1` |
| `NP500-k128` | `3,569` | `B` | `1.669%` | `3.953%` | `0.7205%` (`717`, C13) | `11` |
| `NP500-k128` | `3,569` | `C` | `5.475%` | `2.725%` | **`0.0000%`** (`0`) | `1` |
| `NP500-k128` | `3,569` | `ABC` | `7.926%` | `8.913%` | `0.7165%` (`713`, C13) | `36` |
| `test.parquet` (zero-leak peak stats) | `1,213` | `A` | `0.983%` | `0.331%` | — | `0` |
| `test.parquet` | `1,213` | `B` | `2.783%` | `2.193%` | — | `0` |
| `test.parquet` | `1,213` | `C` | **`20.337%`** | **`5.322%`** (`[M-H]-`: `11.00%`) | — | `0` |
| `test.parquet` | `1,213` | `ABC` | **`23.541%`** | **`7.676%`** (`[M-H]-`: `13.80%`) | — | `0` |

Note: Filter B's `0.72%` BASE42 match hits on `NP500` are `[M+H+1]` C13 isotopes (`pmz + 1.00335 Da`) colliding with BASE42's unphysical `H_shift=+1` (`+1.0078 Da`) within 30 ppm, NOT real fragment ions. Filters A and C had **0 / 143,041 (`0.0000%`)** false drops.

### Compute & Telemetry Receipts

| Stage | mlq Job | Wall | Peak VRAM (decl) | Peak Anon (decl) | Artifact |
| --- | --- | --- | --- | --- | --- |
| Bounds Validation (`H1`, `NP500`, `test.parquet`) | `31286` | `6 s` | `0` (`0`) | `0.62 GB` (`4.0`) | stdout receipt |
| Phase 0 4-Panel x 4-Mode x 2-Model Eval | `31290` | `1856.2 s` (`30.9 m`) | `14.643 GiB` (`20.0`) | `3.8 GB` (`8.0`) | `data/tmp/spec_denoise_v1_20261201/phase0_eval.json` |

### Measured Results (`phase0_eval.json`, 5,000-draw Paired Family Bootstrap vs `raw`)

#### 1. `SpecUni v7-arch` (`runs/specuni/v7_arch_rag6ep/ema_stage2b.pt`)

| Mode | `SG_R` / `SG_P` / `rho` / `SG_F1` | `NP500 NoRAG` | `NP500 RAG` | `NP500 Head-1` | `H1 NoRAG` | `H1 RAG` | `H1 Head-1` | `W1 Strict RAG` | `W1 Disj RAG` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | `.64244/.09519/.1194/.62276` | `.64017` | `.65602` | `.61678` | `.32007` | `.32164` | `.18280` | `.46787` | `.41751` |
| `A` | `.64256/.09525/.1110/.62449` | `.64009` | `.65648` | `.61800` | `.31958` | `.32132` | `.18235` | `.46770` | `.41795` (`+0.00044*`) |
| `AB` | `.64261/.09547/.1064/.62627` | `.63827` | `.65508` | `.61987` | `.31961` | `.32138` | `.18238` | `.46863` | `.41853` |
| `ABC` | `.64041/.09624/.1046/.62647` | `.63953` | **`.65870`** | **`.62021`** (`+0.00343*`) | `.31956` | **`.32381`** | `.18191` | **`.46944`** | `.41777` |

Key `v7-arch` `ABC vs raw` 95% CIs & adduct slices:
- `NP500-k128 Head-1`: **`+0.00343*`** `[+0.0004, +0.0075]` (`[M+Na]+` `n=32`: `0.45528 -> 0.47084`, **`+0.01556`**; `[M+H]+` `n=373`: `+0.00326`).
- `NP500-k128 RAG`: `+0.00268` `[-0.0007, +0.0068]` (`[M+Na]+`: `0.54238 -> 0.55223`, **`+0.00985`**).
- `H1-k128 RAG`: `+0.00217` `[-0.0003, +0.0054]` (`[M+Na]+` `n=21`: `0.16200 -> 0.17418`, **`+0.01218`**; `[M+NH4]+` `n=27`: `+0.00196`; `[M-H]-` `n=40`: `+0.00093`; `[M+Cl]-` `n=10`: `+0.00029`; `[M+H]+` `n=39`: `0.00000`).
- `W1 RAG`: `strict +0.00156` `[-0.0007, +0.0040]`, `disj +0.00027` `[-0.0023, +0.0028]`.
- `W1 NoRAG` / `Head-1` regressions on `ABC`: `disj NoRAG -0.00242*` `[-0.0049, -0.0001]`, `strict Head-1 -0.00152*` `[-0.0031, -0.0001]`, `disj Head-1 -0.00198*` `[-0.0040, -0.0001]`.

#### 2. `SpecUni v15-clean-ce` (`runs/specuni/v15_clean_ce_rag6ep/ema_stage2b.pt`)

| Mode | `SG_R` / `SG_P` / `rho` / `SG_F1` | `NP500 NoRAG` | `NP500 RAG` | `NP500 Head-1` | `H1 NoRAG` | `H1 RAG` | `H1 Head-1` | `W1 Strict RAG` | `W1 Disj RAG` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | `.64889/.09456/.1090/.62469` | `.64604` | `.66260` | `.61797` | `.25469` | `.28996` | `.19914` | `.44815` | `.40150` |
| `A` | `.64926/.09466/.1078/.62732` | `.64435` | `.66113` | `.61861` | `.25398` | `.29129` | `.19914` | `.44794` | `.40171` |
| `AB` | `.64812/.09409/.1043/.62749` | `.64364` | `.66201` | `.62069` | `.25398` | `.29125` | `.19911` | `.44812` | `.40120` |
| `ABC` | `.64845/.09412/.0978/.62849` | `.64245` | `.66033` | **`.62259`** | **`.25935`** | `.28328` | `.20005` | `.44794` | `.39990` |

Key `v15-clean-ce` `ABC vs raw` 95% CIs & adduct slices:
- `NP500-k128 Head-1`: `+0.00462` `[-0.0013, +0.0110]` (`[M+Na]+` `n=32`: `0.36292 -> 0.39220`, **`+0.02928`**; `[M+H]+`: `+0.00391`).
- `W1 strict_2736 NoRAG`: **`+0.00278*`** `[+0.0006, +0.0050]` (`0.38802 -> 0.39080`); `W1 AB Head-1`: `strict +0.00143*` `[+0.0003, +0.0027]`, `disj +0.00154*` `[+0.0001, +0.0033]`.
- `H1-k128 NoRAG`: `+0.00466` `[-0.0073, +0.0173]` (`[M-H]-` `n=40`: `+0.01872`, `[M+Na]+`: `+0.00139`, `[M+Cl]-`: `0.00000`, `[M+H]+`: `-0.00553`, `[M+NH4]+`: `-0.01414`).
- Regressions on frozen `v15`: `NP500 NoRAG -0.00358` `[-0.0082, +0.0001]`, `NP500 RAG -0.00226` `[-0.0077, +0.0027]`, `H1 RAG -0.00668` `[-0.0198, +0.0047]`, `W1 disj RAG -0.00160` `[-0.0044, +0.0011]`.

### Mechanistic Diagnosis & Next Step

1. **Physical signal confirmed:** Removing ringing sidelobes (`A`), above-precursor isotopes (`B`), and chemically impossible mass-defect FT noise (`C`, `0.0000%` false drop on `143,041` matched peaks) monotonically improves pure-physics **Head-1 `ll_fwd`** on `NP500-k128` (`+0.00343*` v7 / `+0.00462` v15, with **`+0.0156..+0.0293` on `[M+Na]+`**), monotonically cleans **SwapGuard `median_rho`** on both models, and lifts **`v7-arch` RAG** on all three panels (`NP500 +0.00268`, `H1 +0.00217`, `W1 strict +0.00156`).
2. **Why zero-retrain fails the universal gate:** Frozen `Head-2/3` (`r_cross`, `s_duel`, `bag_spec_gate`, `LatentCE`) and `lib_readout` were trained on raw spectra where `unmatched_w` and peak counts included FT noise; dropping `12.9%` of H1 weight and `5.6%` of W1 weight at inference shifts `unmatched_w` out of distribution for `v15`'s `LatentCE`/RAG head and `v7`'s `W1` NoRAG head.
3. **Decision:** Do NOT deploy `SpecDenoise ABC` as a blind zero-retrain wrapper on frozen checkpoints. Instead, keep `casmi.specuni.denoise` ready for **train+eval matched denoising** in next-generation `SpecUni` / `Forward` training (where `test.parquet` has `23.5%` droppable noise peaks and `44.8%` on `[M-H]-`).
