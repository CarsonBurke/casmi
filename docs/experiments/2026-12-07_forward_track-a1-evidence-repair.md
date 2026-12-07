---
date: 2026-12-07
line: forward
arm: track-a1-evidence-repair
status: completed
result: "3/3 INDEPENDENT NO-GO as zero-retrain plug-ins on frozen Forward-v6b-v2-AliasClean (sha256=e3d84264..., 0 NaNs, 0 H2 access): A1.1 prioritized 3-cut fails SwapGuard perm (8192: 0.10251, 16384: 0.10263 vs 0.09959 baseline) and W1_C2_any_s1 (-0.01424 / -0.00771) due to fragment-count score inflation on frozen 2-cut-trained weights despite +0.018/+0.020 truth_s1 lifts on NP500/H1 at 16384; A1.2 conserved M+1/M+2 isotope envelope (casmi.forward.isotopes, 2.38e-7 zero-transmission parity) lifts W1_C2 (+0.00430 stock / +0.00623 lce, 107-misses +0.00862 / +0.01085) with cleaner SwapGuard perm (0.09456 PASS) but hurts NP500 (-0.00450 stock / -0.00693 lce), while satellite peak masking hurts NP500 (-0.00856) and W1_C2 (-0.00405); A1.3 per-formula d4 masking is confirmed to game cross-formula counterevidence (synthetic unit test + H1 -0.01208, NP500 -0.00430), while 100% candidate-blind query-consensus union d4 masking (zero gaming, SG perm=0.09968 PASS) lifts W1_C2_107 (+0.00781 stock / +0.02005 lce, 3 Top-1 fixed / 0 broken) and NP500 lce (+0.00303) but dips H1 (-0.00072 stock / -0.00191 lce) and NP500 stock (-0.00189)."
topics: forward-model, likelihood-q, np-chemistry, eval-protocol
---

## 2026-12-07: track-a1-evidence-repair (forward)

### Question
On frozen 100% H2-alias-clean `Forward-v6b-v2-AliasClean` (`runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt`, `sha256: e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5`), do three independent, zero-degeneracy, zero-free-parameter evidence repairs improve exact-key MRR on `H1` (`154q`), `NP500` (`500q`), `W1 C2` (`1,419q` incl. the `107` all-5-engine misses), while passing official `NP500` SwapGuard (`perm <= 0.100`, `med_rho <= 0.250`)?

1. **A1.1 — Chemically-prioritized 3-cut vs `status=1` 2-cut downgrade:**
   `src/casmi/molstore.py:148-152` falls back from 3-cut to 2-cut (`status=1`) whenever 3-cut exceeds `MAX_FRAGMENTS = 8192`. Compare `status=1` 2-cut fallback against `casmi.fragments.fragment_prioritized` (all 0/1/2-cut + 3-cut ordered by bond chemical lability: acyclic heteroatom single -> acyclic C-C single -> non-aromatic ring heteroatom single -> non-aromatic ring C-C single -> double/triple -> aromatic) at the **exact same `8,192` fragment budget** (identical selection for truth and rivals), plus a **`16,384` budget arm** (with `fragset._MAX_RUN_OVERRIDE = 16384`).
2. **A1.2 — Deterministic fragment `M+1 / M+2` isotope channel:**
   Reuse `casmi.forward.isotopes` (`ISOTOPES`, `centroids`, `weights`, `order_log_shares`). Test:
   - (a) Conserved ion-envelope 3-order channel (`M+0, M+1, M+2`) across both `spec_ll` and `censored_absence_score` (`natural` `t1=t2=1.0`, `spectrum-gated` `t1/t2`, plus zero-transmission `t1=t2=0` parity check).
   - (b) Candidate-blind fragment-isotope satellite peak masking before `grass_safe_weights`, `noise_logits`, and `censored_absence_score`.
3. **A1.3 — Formula-level chimeric `d4` peak downweighting (with wrong-formula counterevidence guard):**
   Compare:
   - (a) **Query-consensus union subformula masking** (`union_all` and `union_top3`, 100% candidate-blind across every candidate of a query).
   - (b) **Per-formula masking** (red-team control on cross-formula slates `H1` 76% multi-formula, `NP500` 86% multi-formula, `W1 C2` 67% multi-formula, plus synthetic wrong-formula counterevidence unit test `tests/test_track_a1_evidence_repair.py`).

### Prior Records Checked
- `2026-11-26_forward-v3_continuation-ablation.md`: Peak + isotope reached 64.79% on W1 pairs with NP500 perm .09565 on Forward-v3.
- `2026-11-28_ideate-reach_fragment-isotope-availability.md` & `2026-11-28_ideate-system_isotope-assignment-contrast.md`: 30 routed `z_np` residuals had fragment M+1 anchor, 0 differentiating carbon counts at same monoisotopic mass.
- `data/tmp/forward_v6_v2_20261206/eval_report/forward_v6_eval_report.json`: Baseline `Forward-v6b-v2-AliasClean` standalone: `fwd6_stock` H1 `0.30329`, NP500 `0.25209`, official SG right `0.61927` / perm `0.09959` PASS.
- `data/tmp/unexplained_peak_audit_20261206/audit_report.json`: `status=1` 2.8x enriched on 107 misses; `c_fragment_isotope` `2.00%` ABC-linear on NP500; `d4` `16.87%` on NP500 and `18.46%` on 107 misses.

### Results & Verdicts (2026-12-07)

#### Test A1.1 — Prioritized 3-Cut (`mlq 33783`, 1183s wall, peak 3.82G VRAM / 7.1G anon, 0 NaNs)
- Receipt: `data/tmp/track_a1_20261207/a11/a11_results.json`, `scripts/track_a1/run_a11_prioritized_3cut.py`.
- Re-scored all `any_s1_q` queries (`28q` H1, `75q` NP500, `65q` SG, `94q` W1 C2; `19,388` unique SMILES, `10,371` `status=1`). H1 baseline parity `max_abs = 0.011`.

| Arm | Mode | H1 `truth_s1` (15q) | NP500 `truth_s1` (31q) | W1 C2 `truth_s1` (58q) | W1 C2 `any_s1` (94q) | Official SG right / perm | SG Pass |
|---|---|---:|---:|---:|---:|---:|:---:|
| Baseline (`status=1` 2-cut) | stock | 0.02695 | 0.06548 | 0.15589 | 0.13113 | 0.61927 / 0.09959 | PASS |
| `prio3cut_8192` | stock | **+0.03356** (8/3) | **+0.00295** (12/7) | **-0.00719** (22/19) | **-0.01424** (24/21) | 0.62036 / **0.10251** | **FAIL** |
| `prio3cut_8192` | lce | **+0.03097** (8/3) | **+0.00279** (11/8) | **-0.01177** (20/16) | **-0.01636** (21/18) | 0.62559 / **0.10543** | **FAIL** |
| `prio3cut_16384` | stock | **+0.01794** (7/4) | **+0.01076** (13/5) | **+0.00212** (20/23) | **-0.00771** (21/25) | 0.62240 / **0.10263** | **FAIL** |
| `prio3cut_16384` | lce | **+0.01984** (7/3) | **+0.01783** (15/5) | **+0.00424** (20/19) | **-0.00517** (21/23) | 0.62599 / **0.10632** | **FAIL** |

- **Verdict A1.1: NO-GO** on frozen `Forward-v6b-v2-AliasClean`.
- **Diagnosis:** Giving `status=1` molecules 5x–8x more fragments (`8,180` / `12,318` vs `~1,500` 2-cut seen in training) systematically inflates `status=1` scores on frozen weights: this boosts `truth_s1` on H1/NP500/W1_C2(16k) **and** boosts `status=1` rivals over `status=0` truths (`W1_C2_any_s1 -0.00771`) **and** boosts `status=1` truths on permuted spectra (`SG perm +0.0030` -> `0.10263` FAIL). Unlocking the `16,384` prioritized 3-cut signal (`+0.018` NP500 / `+0.020` H1 / `+0.004` W1_C2_ts1) requires **end-to-end retraining** with prioritized 3-cut so `censored_absence_score` calibrates the larger fragment table.

#### Test A1.2 — Fragment `M+1 / M+2` Isotope Channel (`mlq 33798` & `mlq 33806`, 0 NaNs, `<=4.80G` VRAM)
- Receipts: `data/tmp/track_a1_20261207/a12_a13/a12_a13_results.json` (`a12_iso_mask`), `data/tmp/track_a1_20261207/a12a_fixed/a12a_fixed_results.json` (`a12_iso_env_*`).
- Caught and fixed a kernel call bug in initial `_compact_op(..., shift=shift_3p, cols=None)` where `match_lik.py:1325` passed `mass` as `COLS` when `HAS_SHIFT=True`. Passing `cols = full(-1, int8)` achieved FP32 machine-epsilon zero-transmission parity on H1 (`a12_iso_env_off vs baseline`: `median_abs = 2.38e-7`, `p95 = 1.43e-6`).

| Arm | Mode | H1 (154q) | NP500 (500q) | W1 C2 (1,419q) | W1 C2 `107` | Official SG right / perm | SG Pass |
|---|---|---:|---:|---:|---:|---:|:---:|
| Baseline (`a12_a13`) | stock | 0.30329 | 0.25217 | 0.38769 | 0.11790 | 0.61919 / 0.09861 | PASS |
| `a12_iso_env_off` (parity) | stock | +0.00031 | +0.00007 | -0.00113 | +0.00000 | 0.61959 / 0.09868 | PASS |
| `a12_iso_mask` (A1.2b) | stock | +0.00452 | **-0.00856** | **-0.00405** | -0.00492 | 0.61364 / 0.09952 | PASS |
| `a12_iso_mask` (A1.2b) | lce | -0.00402 | **-0.00133** | +0.00632 | +0.01476 | 0.61426 / 0.09326 | PASS |
| `a12_iso_env_nat` (A1.2a) | stock | -0.00281 | **-0.00450** | **+0.00430** | **+0.00862** | 0.61643 / **0.09456** | PASS |
| `a12_iso_env_nat` (A1.2a) | lce | +0.00151 | **-0.00693** | **+0.00623** | **+0.01085** | 0.59963 / **0.09400** | PASS |
| `a12_iso_env_gated` (A1.2a) | stock | -0.00046 | **-0.00477** | **+0.00392** | +0.00217 | 0.61562 / **0.09617** | PASS |
| `a12_iso_env_gated` (A1.2a) | lce | -0.00048 | **-0.00449** | **+0.00434** | **+0.01117** | 0.60546 / **0.09421** | PASS |

- **Verdict A1.2: NO-GO** on frozen `Forward-v6b-v2-AliasClean`.
- **Diagnosis:** (1) `a12_iso_mask` fails NP500 (`-0.00856`) and W1 C2 (`-0.00405`) because 30 ppm `+1.0034 Da` masking deletes real monoisotopic fragment doublets (`NH`/`O`, `CH`/`N`, `H`-shifts). (2) Conserved `casmi.forward.isotopes` envelope (`a12_iso_env_nat`) genuinely lifts W1 C2 (`+0.00430` stock / `+0.00623` lce, 107-misses `+0.00862` / `+0.01085`) and makes SwapGuard perm cleaner (`0.09456` vs `0.09861`, `-0.00405`), **but** hurts QTOF `NP500` (`-0.00450` stock / `-0.00693` lce) on frozen weights trained without isotope sub-items. Worth testing **with training** in a future Forward-v7, not as a frozen plug-in.

#### Test A1.3 — Formula-Level Chimeric `d4` Peak Downweighting (`mlq 33798`, 0 NaNs, `<=4.43G` VRAM)
- Receipt: `data/tmp/track_a1_20261207/a12_a13/a12_a13_results.json`, `tests/test_track_a1_evidence_repair.py::test_a13_wrong_formula_counterevidence_guard`.
- H1 baseline parity vs cached `Forward-v6b-v2`: `max_abs lce = 0.00025`, `stock = 0.00034`.

| Arm | Mode | H1 (154q) | H1 multi-F (117q) | NP500 (500q) | W1 C2 (1,419q) | W1 C2 `107` | Official SG right / perm | Gaming Guard |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `a13_d4_union_all` | stock | **-0.00072** | +0.00180 | **-0.00189** | +0.00072 | **+0.00781** (9/3) | 0.61843 / 0.09968 (PASS) | **PASS (0)** |
| `a13_d4_union_all` | lce | **-0.00191** | -0.00249 | **+0.00303** | **+0.00220** | **+0.02005** (8/5) | 0.61333 / 0.09181 (PASS) | **PASS (0)** |
| `a13_d4_union_top3` | stock | **-0.00264** | -0.00073 | **-0.00226** | +0.00091 | **+0.00795** (9/3) | 0.61843 / 0.09968 (PASS) | **PASS (0)** |
| `a13_d4_union_top3` | lce | **-0.00504** | -0.00660 | **+0.00350** | **+0.00271** | **+0.02005** (8/5) | 0.61333 / 0.09181 (PASS) | **PASS (0)** |
| `a13_d4_per_formula` | stock | **-0.01208** | **-0.01316** | **-0.00430** | -0.00054 | +0.00773 (9/4) | 0.61843 / 0.09968 (PASS) | **FAIL (games)** |
| `a13_d4_per_formula` | lce | **-0.01087** | **-0.01428** | **-0.00506** | +0.00100 | +0.01936 (7/7) | 0.61333 / 0.09181 (PASS) | **FAIL (games)** |

- **Verdict A1.3: NO-GO** on the strict 3-panel pass bar for frozen `Forward-v6b-v2-AliasClean` (and **HARD NO-GO** on per-formula masking).
- **Diagnosis:** Red-team prediction (`codex-retainer`) was 100% confirmed: per-formula masking lets wrong formulas delete real counterevidence fragments (collapsing the synthetic true-vs-wrong margin to `0.0` in `test_a13_wrong_formula_counterevidence_guard` and crashing `H1_multiform -0.01316`, `NP500_multiform -0.00501`, `W1_C2_multiform -0.00470`). Candidate-blind query-consensus union masking eliminates wrong-formula gaming completely and delivers a real lift on chimeric-heavy `W1_C2_107` misses (`+0.00781` stock, `+0.02005` lce, 3 Top-1 fixed / 0 broken) and `NP500 lce` (`+0.00303`), but slightly dips clean `H1` (`-0.00072` stock / `-0.00191` lce) and `NP500 stock` (`-0.00189`), failing the strict 3-panel pass bar on frozen weights.
