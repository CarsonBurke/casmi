---
date: 2026-11-27
line: codex-fwd-cascade
arm: v43-ssmax-asym
status: completed
result: "Mixed / do not promote over v4-cascade (96a851d7); falsifies 18-pass/3-mode-only attribution of v4.2's H1 drop. Wins: new best NP500 K128 .59726 / table .60050 (beats leaked Kin2 .60023; >=650 +.0252 vs v4.0), cleanest NP500 shortcuts (perm .0943, Spearman .1784), new best W1 disjoint .31743 (full+4 .59856), W1 550-650 +8.06 pp (51.61%->59.68%), W1 [M+H]+ +0.84 pp (68.58%), 4-eng H1 OOF .26003. Losses: reproduces v4.2's H1 drop (.21624->.17933; H1 heavy .0493, [M+NH4]+ -.110, 256-700 -.085), W1 clean 67.28% (-0.65 pp; 100-256 frags -7.30 pp), W1 NP 57.34% (-6.29 pp), and adds H1 heavy n_frags bias (med_rho -0.0841)."
topics: forward-model, architecture, training-recipe, eval-protocol, speed
code: src/casmi/forward/cascade.py, src/casmi/forward/model.py, scripts/fwd_cascade/train.py
scratch: data/tmp/codex_fwd_v43_ssmax_asym_20261127
---

## 2026-11-27 · Stage 2D Forward-v4.3-ssmax-asym: Clean 12-Pass De-Confounded SSMax + Bounded-Norm Asymmetric Containment

### Motivation & De-Confounding of `v4.2-physics`

Stage 2C (`Forward-v4.2-physics`, commit `06df7d2c`, `docs/experiments/2026-11-27_codex-fwd-cascade_v42-physics.md`) bundled four changes on top of flagship `Forward-v4-cascade` (`96a851d7`) and produced a split result:
- **What won:** `SSMax` cut heavy (`Nm=7,036`) attention entropy `exp(H): 2,730 -> 712`, lifted heavy `>=550/650 Da` across all 3 panels, set W1 clean `68.12%`, and produced cleaner NP500 shortcuts (`perm .0918`, `Spearman .1903`).
- **What regressed:** `H1` dropped `.21624 -> .18133` (`H1 [M-H]- -.083`), `W1 NP` dropped `63.64% -> 61.54%`, and `350-550 Da` dropped across all 3 panels. We hypothesized two confounds: (1) 18-pass E180 overfit + split `neg_anion` head (`frag_cascade_modes=3`), and (2) symmetric `(u/sqrt(n_in), u/sqrt(n_mol))` dropping directional `1/n_in` parent-child asymmetry.

### Treatment (`Forward-v4.3-ssmax-asym`, Strictly De-Confounded 1-Variable Arm)

Exact `Forward-v4-cascade` (`96a851d7`) recipe and capacity (`d_model=256, d_pair=128, frag_layers=2, frag_heads=4, PeakNoise, library=False, ce_missing=0.35, NorMuon + AdamW`, **12 passes**, **unweighted `1.0x`** V4 copy-closed positive epoch `data/tmp/path_ion_full_20261126/epoch`, **`frag_cascade_modes=0`**), changing ONLY cascade geometry + `SSMax` (`+8` scalar parameters total, `7,608,728` vs `7,608,720`):
1. **Bounded-norm asymmetric containment (`frag_cascade_scale=True, frag_cascade_asym=True`):** `geo_feat = [u / sqrt(n_in), u / n_in, struct8]` + `[0, 1]`-bounded `struct8` (`n_in/n_mol`, `log1p(n_in)/log1p(n_mol)`, one-hot cuts `0..3`, `log1p(other_cnt)/log1p(n_frags_mol)`, `has_comp`).
2. **Smooth strictly positive `SSMax`:** `q_scale = max(log(max(N_mol, 2)) / log(256), 0.25) ** clamp(softplus(alpha_h), max=2.5)`.

### Compute & Mechanistic Verification (Jobs `27592`, `27593`, `27594`, `27595`, `27596`, `27607`)

Immutable snapshot `22b14d804370`, zero-exposure V4 guard SHA `d8a259944a2681eb9e31eeb9c765c6a9b9378c0b899af7db8b6521b45db3f7ec`, checkpoint `runs/forward/v43-ssmax-asym/ema_fixed.pt` (SHA `48784684d63a1fd44d4cba32d84409a03a167c7e0c413795b7bb7cd67d2bd9d4`, `31,027,503` bytes, `7,608,728` params):
- **Profile (`mlq 27592`, 64 warm steps):** `cuda_p50_ms = 63.7 ms` (predicted `~65 ms`), `device_interval_share = 99.5%`, VRAM peak `11.9 GiB / 12.5 GiB`, anon peak `3.2 GiB / 6.5 GiB`.
- **12-pass fit (`mlq 27593`, `9,744` updates):** `870.6 s` (`14.5 min` under 2-job concurrency, `p50 80.1 ms`), VRAM peak `11.9 GiB / 12.5 GiB`, anon peak `2.8 GiB / 6.5 GiB`, final train NLL `0.1107` (cleanly matching `v4.0`, no 18-pass memorization). Learned `SSMax` exponents `s_h`: Layer 0 `[0.992, 1.002, 1.016, 1.102]`, Layer 1 `[0.975, 1.108, 1.003, 1.042]`.
- **5-panel held score (`mlq 27594`):** `609 s`, VRAM peak `4.5 GiB / 6.0 GiB`, anon peak `4.2 GiB / 6.5 GiB`, zero overflows across all 5 panels. Report (`mlq 27595`, `9 s`, `1.4 GiB` anon) and 4-engine frontier (`mlq 27596`, `19 s`, `1.5 GiB` anon).
- **Mechanistic attention probe on real H1 molecules (`mlq 27607`, `127 s`, `3.13 GiB` anon):**
  - `geo_q/content` ratio blowup eliminated: `v4.0` `0.336 -> 0.699` (`2.08x`) vs `v4.3` `0.346 -> 0.440` (`1.27x`, `geo_k/c` flat `0.274 -> 0.225`).
  - Heavy (`Nm=7,036`, `n=14`) attention sharpened: `exp(H)` `2,730.4 -> 1,532.8`, `top1` `0.019 -> 0.088` (`4.6x`), `top5` `0.068 -> 0.198` (`2.9x`), `child` `0.235 -> 0.260`, while matching `v4.0` on light (`Nm=293`: `exp(H) 124.6` vs `124.3`).

### Held Gate & 4-Engine Frontier Results (`v3.1` vs `v4.0` vs `v4.2` vs `v4.3` vs Legacy `Fwd-v2`)

| Metric | `v3.1` | `v4.0` (Flagship) | `v4.2-physics` | **`v4.3-ssmax-asym`** | Legacy `Fwd-v2` | `v4.3 - v4.0` |
|---|---:|---:|---:|---:|---:|---:|
| **W1 clean (`n=1,548`)** | 64.24% | 67.93% | **68.12%** | 67.28% | 70.22% | `-0.65 pp` |
| — W1 NP (`n=143`) | 50.35% | **63.64%** | 61.54% | 57.34% | 66.43% | `-6.29 pp` |
| — W1 Pub (`n=851`) | 59.64% | **62.22%** | 61.99% | 61.75% | 65.45% | `-0.47 pp` |
| — W1 E180 (`n=554`) | 74.91% | 77.80% | **79.24%** | 78.34% | 78.52% | `+0.54 pp` |
| **W1 `disjoint_1713` MRR@25** | .28339 | .31537 | .31506 | **.31743** | — | `+.00206` |
| **NP500 K128 MRR@25** | .57800 | .59651 | .58721 | **.59726** | — | `+.00075` |
| **NP500 table MRR@25** | .579 | .59727 | .59129 | **.60050** | (.60023 Kin2) | `+.00323` |
| — NP500 `table_perm` (`<= .100`) | .0944 | .0959 | **.0918** | .0943 (**PASS**) | — | `-.0016` |
| — NP500 `median Spearman` (`<= .25`) | .207 | .2014 | .1903 | **.1784** (**PASS**) | — | `-.0230` |
| **H1 K128 MRR@25 (`n=154`)** | .20295 | **.21624** | .18133 | .17933 | .16695 | `-.03691` |
| — H1 heavy (`>=550`, `n=49`) | **.09971** | .08001 | .08652 | .04927 | .03581 | `-.03074` |
| — H1 sodium (`n=21`) | .12205 | .12937 | **.14180** | .11354 | .07693 | `-.01583` |
| — H1 chloride (`n=10`) | **.06000** | .04050 | .02500 | .02500 | .02500 | `-.01550` |
| **4-engine OOF H1** | .22750 | .25859 | .22720 | **.26003** | — | `+.00144` |
| **4-engine OOF W1 (`full+4`)** | .44617 (.59645) | **.45122** (.59629) | .45072 (.59788) | .45055 (**.59856**) | — | `-.00067` (`+.00227`) |
| **4-engine OOF NP500** | — | .64336 | **.65234** | .64018 | — | `-.00318` |

### Key Diagnostic Findings (Why `v4.3` Falsified Our `v4.2` Attribution)

1. **What `v4.3` genuinely won (isolating `SSMax` + asymmetric containment cleanly):**
   - First zero-exposure Forward model to break `.600` on NP500 table (`.60050`, edging leaked `Kin2` `.60023`) with the cleanest shortcut controls yet (`perm .0943`, `median Spearman .1784`). Recovered `NP500 >=650 Da` (`n=114`) by `+.0252` over `v4.0` (`.6053 -> .6305`, closing 88% of the gap to `v3.1`'s `.6339`), plus `NP500 <350 Da` (`+.0228`) and `NP500 [M+H]+` (`+.0094`).
   - New best `W1 disjoint_1713` (`.31743`), `W1 550-650 Da` (`+8.06 pp`: `51.61% -> 59.68%`), `W1 [M+H]+` (`+0.84 pp`: `67.74% -> 68.58%`), `W1 full+4` (`.59856`), and 4-engine H1 OOF (`.26003`).
   - Removing the 18-pass + split `neg_anion` head rescued `H1 [M-H]-` by `+.0421` vs `v4.2` (`.2447 -> .2869`) and `H1 700-1500 frags` by `+.0642` (`.2199 -> .2841`).
2. **What `v4.3` falsified — and the exact root cause of the shared `v4.2` / `v4.3` regression:**
   - Despite exact 12-pass unweighted `v4.0` training and `frag_cascade_modes=0`, `v4.3` reproduced the **exact same `H1` collapse** (`.21624 -> .17933`, matching `v4.2`'s `.18133`) and **`W1 t_nf 100-256` collapse** (`v4.0 72.99%` -> `v4.2 64.23%` [`-8.76 pp`], `v4.3 65.69%` [`-7.30 pp`]; `W1 NP <256 frags`: `74.07% -> 62.96%`).
   - Identical slice signatures across both `v4.2` and `v4.3`: `H1 <350 Da` (`v4.0 .3282` -> `v4.2 .2681`, `v4.3 .2635`), `H1 256-700 frags` (`.3055` -> `.2146`, `.2205`), `H1 [M+NH4]+` (`n=27`: `.2132` -> `.1247`, `.1035`; `W1 [M+NH4]+`: `54.17% -> 41.67%`), and a new negative `n_frags` bias on `H1 heavy` (`med_rho(score, n_frags)` `-0.0160 -> -0.0841`).
   - **Root causes isolated to the exact 3 features shared by `v4.2` & `v4.3` (absent in `v4.0`):**
     1. **Two-sided `SSMax` (`log_n_ratio < 1` for `N < 256`)** actively *flattened* softmax on small/medium molecules (`100-256` frags), crashing `W1 100-256` by `-7.3 to -8.8 pp` and `H1 <350` by `-.060 to -.065`, while making fragment representations vary with candidate `N_mol` across same-formula isomers.
     2. **Relative `struct8` (`log1p(n_in)/log1p(n_mol)` and `log1p(other_cnt)/log1p(n_frags_mol)`)** destroyed absolute fragment atom count and exact statistical-mechanics isomer log-multiplicity `log(K)`, introducing `N_mol` distortion across candidate isomers (`H1 heavy med_rho -0.0841`).
     3. **`u / sqrt(n_in)` in `v4.3`** reduced `<b1(parent), b2(child)>` by `1/sqrt(n_parent)` on heavy parents (vs `v4.0`'s constant `0.25` child-in-parent indicator).

### Decision

**Do NOT promote `v4.3-ssmax-asym` over flagship `Forward-v4-cascade` (`96a851d7`).** Retain `v4-cascade` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`) as the production flagship Forward engine; archive `v4.3-ssmax-asym` (`48784684...`) and its code flag `--cascade-asym` for clean reproducibility and comparison.
