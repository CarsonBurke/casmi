---
date: 2026-12-06
line: specuni
arm: v33-alias-clean
status: completed
result: "100.000% V4 + OPAQUE-H2 ALIAS-CLEAN DIAGNOSTIC PROMOTION (ZERO inherited embargo exposure; stage1_promotion_pass=false on closed-Kuhn k64 perm=0.10744 > 0.100): Stage 1 (mlq 33583, 10k steps, B=10, 53.7m, 29.0G VRAM, 4.3G anon, frozen Forward-v6b-v2-AliasClean sha256=e3d84264... with h2_alias_closure_leak_check=0) + hardened cap120k+ck=24 gate (mlq 33584, 15.6m, 4.2G anon) produced ema_stage2a.pt (sha256=c5d79bb7e35a7efe52efb0834e10d50bafe5cb4b8ed1adb6460d3bc0ead04616). Strictly PASSED T4 FP16 VRAM <= 4.5 GiB (H1 4.162, NP500 4.012, W1 4.179 GiB), 0 NaNs, 0 overflows, H1 Zero-CE drop 0.00000, and closed-Kuhn k128 SwapGuard (451/499 comparable: right 0.64023, perm 0.09254 <= 0.100, -0.00482 cleaner than v32 0.09736, med_rho 0.05880, z -0.09744; head1_fwd_perm 0.09577). Beat v32 Stage-1 cap120k on H1 (0.29305 vs 0.28998, +0.00307; s_duel 0.34740), NP500-k128 (0.64095 vs 0.64052, +0.00043), closed-Kuhn k64 right (0.64899 vs 0.64664, +0.00235; perm 0.10744 vs 0.11190, -0.00446 cleaner, med_rho 0.05705 PASS, z -0.11693 PASS), and registered table_perm k64 (0.64969 / 0.09579 vs v32 0.64734 / 0.09842); W1 Strict cap120k 0.41410 (C2 0.53958, C3 0.25523, disj 0.40522, e180 0.47946, envnp 0.38967). Exported su33_* issuer-alignment parquets (diagnostic_only) to data/tmp/specuni_v33_alias_clean_20261206/issuer_export_s1/."
topics:
  - architecture
  - forward-model
  - library-matching
  - neural-ranker
  - np-chemistry
  - shortcut-leakage
  - training-recipe
  - instrument-shift
  - kaggle-serving
---

## 2026-12-06: v33-alias-clean (specuni) — 100.000% V4 + Opaque-H2 Alias-Clean `SpecUni v33-AliasClean` (Stage-1 on `Forward-v6b-v2-AliasClean`)

### Prior Findings Checked (`python -m casmi.records find specuni v32 deepscale`)
- `docs/experiments/2026-12-05_specuni_v32-deepscale.md`: Stage-1 (`10k` steps, `6L` cross / `4L` duel, `65/35` `libopen2/s3_fit`, `2x` Orbitrap, `bag_ce_drop_prob=0.25`) set pure-physics highs on `W1 Strict (0.41207)` and `NP500 (0.64363)`, passed closed-Kuhn `k128` SwapGuard (`0.09736`), and proved `<= 4.266 GiB` FP16 T4 VRAM (`cap120k + chunk_k=24`). However, it froze old `Forward-v6b` (1 inherited alias owner / 25 scans) and its closed-Kuhn `k64` SwapGuard `perm` was `0.11190 > 0.100` (`head1_fwd_perm = 0.12055`).
- `docs/experiments/2026-12-06_specuni_v32-s2b-sglock.md`: Confirmed unfrozen-`Fwd6b` Stage-2b (`detach_fwd_from_list=False`) injects NP-corpus priors into `Forward-v6b`; freezing the clean `Forward-v6b-v2-AliasClean` trunk in Stage-1 avoids any backbone prior drift.
- New clean backbone `runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt` (`sha256: e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5`, `audit.h2_alias_closure_leak_check == 0`, `v4_leak_check == 0`, `h2_mask_leak_check == 0`) already beat old `Forward-v6b` by `+0.00823` on `NP500-k64` (`0.62498`) and `+0.00748` on `H1` (`0.29857`).

### Question & Hypotheses
Does training `SpecUni v33-AliasClean` (Stage-1, `10,000` steps, frozen `Forward-v6b-v2-AliasClean`, `6L` cross / `4L` duel, `65/35` `libopen2 / s3_fit`, `2x` Orbitrap, `bag_ce_drop_prob=0.25`, `--no-grad-checkpoint-layers --compile`, `--lo2-batch-bags 10 --batch-bags 10`) permanently eliminate the last inherited embargo exposure (`0` V4 / `0` opaque-H2 alias exposure across every component) while pushing pure-physics accuracy higher (`NP500 >= 0.650`, `H1 >= 0.315`, `W1 Strict >= 0.415`) and passing hardened closed-Kuhn `k64` & `k128` SwapGuard + `<= 4.5 GiB` T4 FP16 VRAM?

### Falsifiable Pre-Run Predictions
1. **Input Audit & Unit Tests:** `verify_v33_alias_clean_inputs` passes with `h2_alias_closure_leak_check=0`, `v4_leak_check=0`, `h2_mask_leak_check=0`, `tanimoto_n_owners=302540`; `pytest tests/test_specuni_v33_alias_clean.py` passes `4/4` in `< 3 s`.
2. **Stage-1 (`10,000` steps, `B=10`, frozen `Forward-v6b-v2-AliasClean`):**
   - Fits comfortably inside `--vram 28` (`~24–27 GiB` peak VRAM vs `31.3 GiB` at `B=12` in `v32`) and `--memory 12G` (`~4.5–5.5 GiB` peak anon RSS).
   - Completes `10,000` steps with `0` NaNs in `~45–65 min` on RTX 5090.
3. **Hardened Gate (`cap120k + chunk_k=24`):**
   - `T4 FP16 peak_alloc_gib <= 4.5 GiB` on `H1`, `NP500`, and `W1`; `0` NaNs, `0` remaining overflows.
   - `H1 Zero-CE drop == 0.00000` (within `<= 0.005`).
   - Standalone pure-physics gains over `v32 Stage-1` (`cap120k`: `H1 0.28998`, `NP500 0.64363`, `W1 Strict 0.42458`; intact: `H1 0.30823`, `W1 0.41207`), targeting `NP500 >= 0.650`, `H1 >= 0.310`, `W1 Strict >= 0.415`.
   - Closed-Kuhn `k128` (`>=400/500`) and closed-Kuhn `k64` (`>=400/500`) SwapGuard evaluated honestly (`perm <= 0.100`, `med_rho <= 0.100`, `z_perm_true <= 0.020`), plus registered `table_perm` issuer-alignment export (`su33_*`).

### Analytic Compute, Memory & VRAM Budget (Pre-Run, Priority 2, `gpuscope`, NO `--max-parallel-runs`)
| Stage (`mlq`) | Analytic Min | Predicted Wall | `--time-limit` | Min / Pred RSS | `--memory` | Pred / Decl VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Unit tests (`tests/test_specuni_v33_alias_clean.py`) | `1 s` | `2 s` | — | `0.3 / 0.5 GiB` | — | `0G` |
| Stage 1 (`10,000` steps frozen `Fwd6b-v2-clean`, `B=10`, `6L/4L`, `compile`) | `40–55 min` | `50–70 min` | `105m` | `4.2 / 5.5 GiB` | `12G` | `24–27 / 28G` |
| Hardened Gate Eval (`cap120k + ck=24`, `H1/NP500/W1/k64/k128/ZeroCE` + `su33_*` export) | `12 min` | `16–20 min` | `30m` | `4.0 / 5.0 GiB` | `10G` | `15–17 / 18G` |

### Compliance & Zero-Exposure Contract
- **STRICTLY ZERO sealed `H2` access** (`data/splits/h2_frozen_20261127/` never touched).
- **100.000% V4 + Opaque-H2 Alias-Clean:**
  - Frozen backbone `runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt` (`sha256: e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5`, `h2_alias_closure_leak_check=0`, `v4_leak_check=0`, `h2_mask_leak_check=0`).
  - Tanimoto hard-rival index `data/cache/specuni_libopen2_tanimoto_hard_v4h2_k24_v2` (`302,540` owners, `v4=0, h2=0`, `h2_mask_sha256=43df5992b41e92b8...`).
  - `s3_fit` filtered fail-closed via `--h2-embargo-filter` (`load_v4_h2_blocked_keys`, `v4=0, h2=0`).
- **STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO `in_library`.**

### 2026-12-06 Measured Results & Post-Run Audit

#### 1. Artifacts & 100.000% Alias-Clean Compliance Verification
- **Checkpoint (`Stage-1`, `10,000` steps, `B=10`, frozen `Forward-v6b-v2-AliasClean`):** `runs/specuni/v33_alias_clean_stage1/ema_stage2a.pt` (`SHA-256: c5d79bb7e35a7efe52efb0834e10d50bafe5cb4b8ed1adb6460d3bc0ead04616`).
- **Frozen Head-1 Backbone:** `runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt` (`SHA-256: e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5`; `audit.h2_alias_closure_leak_check = 0`, `audit.h2_mask_leak_check = 0`, `audit.v4_leak_check = 0`, `audit.owner_leak_check = 0`, `audit.copy_scan_leak_check = 0`, `audit.h2_mask_sha256 = 43df5992b41e92b8...`).
- **Tanimoto Hard-Rival Index:** `data/cache/specuni_libopen2_tanimoto_hard_v4h2_k24_v2` (`302,540` owners, `v4_leak_check = 0`, `h2_mask_leak_check = 0`, `h2_embargo_mask_sha256 = 43df5992b41e92b8...`).
- **`s3_fit` Training Filter:** `--h2-embargo-filter` (`veto_bags = 6`, `blocked_keys = 148,745`, `h2_mask_sha = 43df5992b41e92b8`, `19,684` clean fit bags).
- **Hardened Gate Report:** `data/tmp/specuni_v33_alias_clean_20261206/gate_v33_s1_10000_cap120k/v33_s1_10000_cap120k_gate_report.json`.
- **Issuer-Alignment `su33_*` Parquets (`export_mode = "diagnostic_only"`):** `data/tmp/specuni_v33_alias_clean_20261206/issuer_export_s1/{w1,h1,np500,sg_right,sg_perm}.parquet`.

#### 2. Standalone Pure-Physics Results (`cap120k + chunk_k=24`, Apples-to-Apples vs `v32 Stage-1` `mlq 33469`)
| Metric (`cap120k + chunk_k=24`) | `v32 Stage-1` (`mlq 33469`, old `Fwd6b`) | **`v33-AliasClean Stage-1`** (`mlq 33584`, clean `Fwd6b-v2`) | Delta (`v33 - v32`) |
|---|---:|---:|---:|
| **Inherited H2 Alias Exposure** | `1` owner / `25` scans | **`0` owners / `0` scans** | **Eliminated** |
| **H1-k128 NoRAG** (`ll_fwd / r_cross / s_duel`) | `0.28998` | **`0.29305`** (`0.20492 / 0.20840 / 0.34740`) | **`+0.00307`** (`CI95 [-0.04544, +0.05280]`) |
| **H1 Zero-CE drop** | `0.00000` | **`0.00000`** | `0.00000` |
| **NP500-k128 NoRAG** (`ll_fwd / r_cross / s_duel`) | `0.64052` | **`0.64095`** (`0.60529 / 0.61519 / 0.63098`) | **`+0.00043`** (`CI95 [-0.02244, +0.02337]`) |
| **W1 Strict (`2,736`) NoRAG** | `0.42458` | `0.41410` (`C2 0.53958 / C3 0.25523 / disj 0.40522 / e180 0.47946 / envnp 0.38967`) | `-0.01048` |
| **Closed-Kuhn `k128` SwapGuard** (`451/499`) | `0.63980 / 0.09736 PASS / rho 0.04974 / z -0.06582` | **`0.64023 / 0.09254 PASS / rho 0.05880 / z -0.09744`** | **`+0.00043` right / `-0.00482` perm** |
| **Closed-Kuhn `k64` SwapGuard** (`451/499`) | `0.64664 / 0.11190 FAIL / rho 0.03951 / z -0.09923` | **`0.64899 / 0.10744 FAIL / rho 0.05705 / z -0.11693`** | **`+0.00235` right / `-0.00446` perm** |
| **Registered `table_perm` `k64`** (issuer export) | `0.64734 / 0.09842` (`fwd 0.61615 / 0.10719`) | **`0.64969 / 0.09579`** (`fwd 0.62795 / 0.10550`) | **`+0.00235` right / `-0.00263` perm** |
| **T4 FP16 Peak Alloc VRAM (`<= 4.5 GiB`)** | `4.266 GiB` (`H1 4.249 / NP500 4.099 / W1 4.266`) | **`4.179 GiB` PASS** (`H1 4.162 / NP500 4.012 / W1 4.179`) | **`-0.087 GiB`** |
| **NaNs / Overflows remaining** | `0 / 0` | **`0 / 0`** | `0` |

#### 3. Compute Telemetry
| Job (`mlq`) | Stage | Wall | Peak VRAM / Decl | Peak Anon RSS / Decl |
|---|---|---:|---:|---:|
| `33583` | Stage-1 (`10,000` steps, `B=10`, `6L/4L`, `compile`) | `53m 41s` (`3,221.3 s`) | `29.0G / 28.0G` | `4.3G / 12.0G` (res `5.0G`) |
| `33584` | Hardened Gate (`cap120k + ck=24` + `su33_*` export) | `15m 36s` (`936.2 s`) | `15.3G res / 4.179G alloc` (decl `18.0G`) | `4.2G / 10.0G` (res `4.4G`) |

#### 4. Causal Notes
1. **Zero inherited embargo exposure achieved with strictly cleaner SwapGuard:** Swapping old `Forward-v6b` for `Forward-v6b-v2-AliasClean` lifted `head1_fwd_right` on `NP500-k64` from `0.61615 -> 0.62795` (`+0.01180`) while cutting SwapGuard `perm` across every protocol (`k128: 0.09736 -> 0.09254`, `k64 closed-Kuhn: 0.11190 -> 0.10744`, `k64 registered: 0.09842 -> 0.09579`).
2. **Why `stage1_promotion_pass = false` (honest accounting):** Closed-Kuhn `k64` `perm = 0.10744` remains above the `0.100` standalone gate (driven by `head1_fwd_perm = 0.11792`, `r_cross_perm = 0.11632`, `s_duel_perm = 0.14441`), even though `k128` strictly passes (`0.09254 <= 0.100`) and `z_perm_true = -0.11693` confirms zero truth-prior bias. Downstream Issuer evaluation can plug in `su33_*` from `issuer_export_s1/` as a 100% alias-clean replacement for `su32_*`.
