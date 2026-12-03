---
date: 2026-12-03
line: specuni
arm: v29-math-audit
status: completed
result: "READY-FOR-GPU (NVML blocked; CPU audit/fix/test complete): quantified 3 P0/P1 Head-1 math bugs + 1 bonus WL cap overflow on unsealed NP500/H1 & 13 ckpts (Bug 1 all_bits->iv: up to 0.10773 nats spec_ll warp & 0.50314 L1 mixture-weight warp on NP500-ZeroCE, 0.07324 nats & 1/12 H1 bag top-1 flip on v28; Bug 2 slot_max_logit cross-bag/perm leak: 0.37609 top_e / 0.00401 s_duel bq=1 vs bq=4+perm2 leak; Bug 2b WL 1.5x cap overflow: 0.8768 u_obs / 0.0513 s_duel truncation; Bug 3 freeze_head1 no_grad: confirmed 0.0 grad & 100% untrained init on v19_peakduel_s3 [use_latent_ce=False], bypassed in v26/v28 [use_latent_ce=True]); all fixed strictly opt-in behind SpecUniConfig.clean_head1_math=False (0.0 ULP legacy parity), red-teamed by independent subagent (6 findings all resolved), 34/34 pytest PASS, ruff clean, v29 scratch pipeline scripts/specuni/run_v29_clean_scratch.sh dry-run verified"
topics:
  - architecture
  - forward-model
  - neural-ranker
  - shortcut-leakage
  - training-recipe
---

## 2026-12-03: v29-math-audit (specuni) — Quantitative Audit, Opt-In Fixes (`clean_head1_math=True`), Red-Team Review & Ready-to-Launch `SpecUni v29` Clean Scratch Pipeline

### Question
Code audit of `src/casmi/specuni/model.py` surfaced 3 P0/P1 training-side math defects in SpecUni Head-1:
1. **Bug 1 (`all_bits` before `match_likelihood`):** `SpecUni._run_head1_forward_impl` and `_eval_head1_multice_views` called `combine_energies_and_observe(..., all_bits)` (or `combine_energies_dual_observe`) and passed `log_p_all` into `match_likelihood`, while `censored_absence_score` and `_head1_post` used `log_p_det` computed on real `item_valid` (`iv`). How many nats of distortion and mixture-weight warp does this cause on real unsealed single-CE, stepped-CE, and Zero-CE spectra (`NP500`, `H1`), and does it flip candidate rankings?
2. **Bug 2 (`slot_max_logit` cross-bag/perm leak + padding/dead-slot pollution):** `row_emb` pooled fragment embeddings per formula via a molecule-slot-level `slot_max_logit` (`(SL,)` reduced over ALL bags, ALL scans, ALL `K_E` energy slots including dead `ce=0` slots, invalid items, and padding pairs `pair_frag=0`). Under real training (`bq > 1`, `perm_b = B // 2` sharing 100% of candidate molecules with mismatched spectra in one `RaggedShape`) vs eval (`bq == 1`), how large is the `top_e` / `s_duel` train-eval mismatch and cross-bag contamination?
3. **Bug 3 (`freeze_head1()` wrapping `_head1_post` in `torch.no_grad()` when `latent_ce_est is None`):** When `freeze_head1()` is active and `latent_ce_est is None`, wrapping the entire `run_head1_forward` call in `torch.no_grad()` silently blocks gradients into `duel_frag_proj`. Which historical checkpoints were affected (`v19_peakduel_s3`, `v26_physics_stage2a`, `v28_scratch_v26_stage2a`)?

Can we fix all 3 bugs (plus any newly discovered `bq > 1` mismatch) strictly opt-in behind `SpecUniConfig.clean_head1_math: bool = False` (guaranteeing `0.0 ULP` inference parity for all existing `v1..v28` checkpoints), verify with an independent read-only red-team review and unit tests, and prepare a ready-to-launch `SpecUni v29` (`seed=202629`, scratch Head-1 + `clean_head1_math=True` + Orbitrap/H1-balanced `10xData` + `ZeroCE`) pipeline for execution once host NVML recovers from the `620.70.06` vs `620.85` driver/library mismatch?

### Prior Findings Checked
`python -m casmi.records find specuni v28 v29 slot_max_logit duel_frag_proj all_bits` returned no prior record of these 3 Head-1 bugs. Related baselines read directly:
- `docs/experiments/2026-12-02_specuni_v26-physics-upgrade.md`: `v26_physics_pf3_g8` (`use_latent_ce=True`) W1 strict `.50899`, NP500 `.65509`, H1 `.31319` RAG / `.30001` NoRAG.
- `scripts/specuni/run_v28_scratch_v26.py`: `v28_scratch_v26_sev2_pf3` (`seed=202628`, `use_latent_ce=True`, scratch Head-1 without `V5_CKPT`).

### Quantitative Audit Findings (CPU via `cpujob`, Unsealed `NP500` & `H1` + 13 Checkpoints)
Raw measurement JSONs:
- `data/tmp/specuni_v29_audit_20261203/quantify_3_bugs.json` (`mlq 31761`)
- `data/tmp/specuni_v29_audit_20261203/quantify_h1_and_perm.json` (`mlq 31766`, peak anon `2.98 GB` / `4 GB`, exit 0)

#### Bug 1 — `combine_energies_and_observe(..., all_bits)` before `match_likelihood`
- **Exact mechanism:** For single-CE spectra (`K_eff=1`, `censored_floor=False`), the constant `-Z_all[0]` cancels inside `match_likelihood` (`|delta spec_ll| max = 1.0e-6` nats on `v26_sev2`, `0.0` on `v28_sev2`, `n=512` NP500 single-CE instances). For multi-energy spectra (stepped-CE and 100% of Zero-CE 3-point quadrature scans), combining energies over `all_bits` warps effective mixture weights from `pi_k` to `tilde_pi_k proportional to pi_k * alpha_k` where `alpha_k = Z_valid[k] / Z_all[k]`, while `censored_absence_score` and `_head1_post` use true `log_p_det` (`iv`). This creates a distribution mismatch inside `bilateral_ll` and backpropagates spurious gradients into invalid items during Stage-1 training.
- **Measured warp on real unsealed spectra:**

| Panel / Slice | Model | `n` insts | `|delta spec_ll|` mean / p99 / max (nats) | `|tilde_pi - pi|_1` mean / max (max 1-wt) | `alpha_k` mean | Max within-query diff range (nats) | Top-1 rank flips |
|---|---|---:|---:|---:|---:|---:|---:|
| NP500 single-CE | `v26_sev2` | 512 | 0.0 / 0.0 / 1.0e-6 | 0.0 / 0.0 | — | 0.0 | 0 |
| NP500 single-CE | `v28_sev2` | 512 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 | — | 0.0 | 0 |
| NP500 stepped-CE | `v26_sev2` | 128 | 0.00726 / 0.03301 / 0.03638 | 0.05381 / 0.19110 (0.09555) | 0.87154 | — | — |
| NP500 stepped-CE | `v28_sev2` | 128 | 0.00781 / 0.04339 / 0.05213 | 0.06706 / 0.22665 (0.11332) | 0.85625 | — | — |
| NP500 Zero-CE (3-pt quad) | `v26_sev2` | 640 | 0.00698 / 0.03472 / 0.05170 | 0.04803 / 0.21961 (0.10981) | 0.81204 | 0.03833 | 0/12 |
| NP500 Zero-CE (3-pt quad) | `v28_sev2` | 640 | 0.00949 / 0.05878 / **0.10773** | 0.06213 / **0.50314** (**0.25157**) | 0.77562 | 0.06355 | 0/12 |
| H1 (100% Zero-CE 3-pt quad) | `v26_sev2` | 768 | 0.00328 / 0.04986 / 0.06982 | 0.02333 / 0.41934 (0.20967) | 0.88091 | 0.03861 | 0/12 |
| H1 (100% Zero-CE 3-pt quad) | `v28_sev2` | 768 | 0.00472 / 0.03219 / 0.07324 | 0.04365 / 0.41654 (0.20827) | 0.84135 | **0.08674** | **1/12 (8.3%)** |

#### Bug 2 — `slot_max_logit` Cross-Bag / Perm Leak & Padding/Dead-Slot Pollution (+ Bonus Bug 2b WL Cap Overflow)
- **Exact mechanism:** `slot_max_logit` reduces fragment logits per molecule slot `(SL,)` across ALL bags, ALL scans, ALL `K_E` slots (including dead `ce=0` slots), invalid items, and padding pairs (`pair_frag=0`). Under real training (`FastBagPacker.pack(..., perm_b=B//2)`), right bags and perm bags share 100% of candidate molecules under mismatched spectra in one `RaggedShape`.
- **Measured `bq=1` vs `bq=4` discrepancy (`eval_nograd`, Bag 0 vs isolated `bq=1`):**

| Panel | Packing Mode | Model | `max_top_e_diff` | `max_s_duel_diff` | Multiplier vs `bq4_perm0` |
|---|---|---|---:|---:|---:|
| NP500 | `bq4_perm0` (no shared cands) | `v26_sev2` | 1.3e-6 | 1.0e-6 | 1x (FP32 BLAS floor) |
| NP500 | `shared_cand_4bags` (1 shared cand) | `v26_sev2` | — | **0.001822** (`train_gradpath`: `0.001819`) | ~900x |
| NP500 | `shared_cand_4bags` (1 shared cand) | `v28_sev2` | — | 5.67e-5 | ~110x |
| NP500 | `bq4_perm2_train_packing` | `v26_sev2` | **0.376093** | **0.001227** | 289,000x / 1,227x |
| NP500 | `bq4_perm2_train_packing` | `v28_sev2` | **0.283680** | **0.000928** | 218,000x / 663x |
| H1 | `bq4_perm0` (Bag 0, no shared cands) | `v26_sev2` / `v28_sev2` | 0.0 | 1.7e-6 / 5.3e-6 | 1x |
| H1 | `bq4_perm2_train_packing` | `v26_sev2` | **0.147449** | **0.004010** | >100,000x / 2,350x |
| H1 | `bq4_perm2_train_packing` | `v28_sev2` | **0.229791** | **0.002371** | >127,000x / 447x |

- **Bonus Finding (Bug 2b — `compute_wl_for_unified_batch` `F_cap`/`U_cap` Silent Truncation):** Discovered during `bq=1` vs `bq=4` unit testing when Bag 3 showed `0.0513` `s_duel` diff despite `0.0` `top_e` diff. `compute_wl_for_unified_batch` allocated `F_cap = 1.5 * shape.frags`, `U_cap = 1.5 * shape.formulas`; whenever shared candidates or `perm_b > 0` pushed `sum(slot_nf) > 1.5 * shape.frags`, `row_wl_u` silently clamped/truncated (`u_obs` diff `0.8768`, `top_u` diff `0.5819`, `s_duel` diff `0.0513`). Fixed via exact CPU-precomputed `wl_f_cap` / `wl_u_cap` in `FastBagPacker.pack` (zero GPU sync, `0.0 ULP` unchanged on `bq=1`).

#### Bug 3 — `freeze_head1()` Wrapping `_head1_post` in `torch.no_grad()` When `latent_ce_est is None`
- **Live autograd proof (`v28_sev2` on NP500):**
  - `latent_ce_est is not None`: `duel_frag_proj` grad norms `0.weight=1.7627, 0.bias=2.1044, 1.weight=28.6263, 1.bias=2.7535`.
  - `latent_ce_est is None` under `freeze_head1()`: all 4 tensors have `requires_grad=True`, YET `grad_norm == 0.0` (`grad is None`) on all 4 tensors.
- **Checkpoint forensics (13 checkpoints audited):**
  - **`v19_peakduel_s3/ema_stage2a.pt` (`use_latent_ce=False`, `--freeze-head1`):** `ln_w_max_dev_from_1 == 0.0`, `ln_w_mean == 1.0`, `ln_b_abs_max == 0.0`, `lin_w_max_abs == 0.088378` (exact `1/sqrt(128)` init — **100% untrained**).
  - **`v26_physics_stage2a` and `v28_scratch_v26_stage2a` (`use_latent_ce=True`):** both bypassed `and self.latent_ce_est is None` and **did** train `duel_frag_proj` (`v26`: `ln_w_max_dev=0.05306, lin_w_norm=3.31185`; `v28_stage2a`: `ln_w_max_dev=0.06355, lin_w_norm=3.28111`, max diff vs `v28_stage1` `1.weight=0.21423`).

### Implementation & Independent Red-Team Review
All fixes are strictly gated behind `SpecUniConfig.clean_head1_math: bool = False` (preserving `0.0 ULP` inference parity for all `v1..v28` checkpoints):
- `src/casmi/specuni/config.py`: added `clean_head1_math: bool = False`.
- `src/casmi/specuni/model.py`:
  - Bug 1: under `clean_head1_math=True`, runs `compact_match` first, computes ONE `combine_energies_and_observe(..., iv_match)` yielding `log_p_det`, and passes `log_p_det` consistently to `match_likelihood(..., precomputed_match=match_tup_clean)`, `censored_absence_score`, `_head1_post`, and `_eval_head1_multice_views`.
  - Bug 2: replaces `(SL,)` `slot_max_logit` with per-row `(spec, formula)` emission-weighted `row_emb` pooling over strictly real pairs (`pair_real`), live energies (`live`), and valid items (`iv_match`) across all 3 execution branches (Branch 1 `no_grad` presorted, Branch 2 `no_grad` chunked `presorted=False`, Branch 3 `enable_grad` presorted), with weights detached (`torch.no_grad()` in Branch 3) and computed in FP32 (`torch.autocast(enabled=False)`).
  - Bug 3: moves `head1_no_grad` inside `_run_head1_forward_impl` around `forward_v5` computations only, keeping `_head1_post`'s `duel_frag_proj` differentiable under `freeze_head1()` regardless of `latent_ce_est`.
- `src/casmi/forward/physics_v5.py`: guarded the two `not torch.is_grad_enabled()` `.tolist()` / `chunk_r` paths in `combine_energies_and_observe` with `and not torch.compiler.is_compiling()` so `torch.compile` stays graph-break-free under `head1_no_grad=True`.
- `src/casmi/specuni/data.py`, `src/casmi/specuni/tta.py`: exact CPU-precomputed `wl_f_cap` / `wl_u_cap` in `FastBagPacker.pack` passed into `compute_wl_for_unified_batch` (eliminates Bug 2b truncation on `bq > 1` / shared cands / `perm_b > 0` / 0-scan bags, `0.0 ULP` unchanged on `bq=1`).
- `src/casmi/specuni/train.py`: wired `--clean-head1-math` in `profile` and `stage2a` CLI parsers and `SpecUniConfig.from_v5_run_dir`.
- **Independent Read-Only Red-Team Review (`research` subagent `011ce8b5-16e2-4958-85f1-0257d2d8af9b`):** caught 6 concrete issues in the first draft — all 6 fixed and regression-tested:
  1. CRITICAL: `forward_v5.combine_energies_and_observe` `.tolist()` graph breaks when `head1_no_grad=True` under `torch.compile` (fixed with `not torch.compiler.is_compiling()`).
  2. CRITICAL: `Branch 3` `row_emb` weights were not detached from `row_pair_w` / `latent_ce_est` / `obs.step_pi_w` (fixed with `with torch.no_grad():` around `pair_score` / `row_w`, verified by `test_clean_row_emb_grad_isolation`).
  3. MODERATE: `Branch 1/2` vs `Branch 3` BF16 autocast parity (wrapped `pair_score` / `row_emb` weights in `torch.autocast(enabled=False)` FP32, verified by `test_clean_branch2_presorted_false_and_autocast_parity`).
  4. MODERATE: `compute_wl_for_unified_batch` edge cases on 0-scan bags and heavy candidate duplication (verified by `test_wl_cap_duplicate_cands_and_zero_scan_bag`).
  5. MODERATE: `run_v29_clean_scratch.py` reusing `v28` helper key `"v28_sev2"` / missing stage precondition asserts (replaced with dedicated v29 Head-1/blend/Zero-CE helpers using `"v29_sev2"` and explicit precondition asserts).
  6. MINOR: `run_v29_clean_scratch.sh` quoting and stage argument safety (verified with `bash -n` and `--dry-run`).

### Verification
- `tests/test_specuni_v29_math.py` + `tests/test_specuni_v28_scratch.py` + `tests/test_specuni_v26_physics.py` + `tests/test_forward_v5_physics.py` via `cpujob` (`--mem 4G --threads 2`): **34/34 PASS**, zero tests over the 2 CPU-s budget (one `bq=4+perm2` test marked `@pytest.mark.slow`).
- `ruff check` on all 8 touched/added Python files: **All checks passed**.
- `bash -n scripts/specuni/run_v29_clean_scratch.sh && scripts/specuni/run_v29_clean_scratch.sh --dry-run`: **exit 0**.

### Ready-to-Launch `SpecUni v29` Pipeline (Pending Host NVML Recovery)
- **Script:** `scripts/specuni/run_v29_clean_scratch.sh` -> `scripts/specuni/run_v29_clean_scratch.py`
- **Recipe:** 2nd independent scratch Head-1 (`seed=202629`, ZERO `V5_CKPT`, ZERO NIST, ZERO `pc_sids`, NEVER touches sealed `H2`), `--clean-head1-math`, Orbitrap/H1-balanced Head-1 (`absence_weight=0.20, grass_tau=0.001, domain_weights=timstof=0.60,orbitrap=1.50,qtof=1.50,itft=1.40`), `10xData` + `ZeroCE`, `v26/v28` Stage-2a/2b recipe.
- **Submission topology (`priority 2`, `scripts/host/gpuscope`, `--after-success`):**
  1. `specuni-v29-fwd` (`--mem 8G --vram 20 --time-limit 45m`): predicted ~30–35 min GPU, analytic minimum ~25 min at 5090 BF16 throughput, peak RSS <= 6.5 GiB.
  2. `specuni-v29-s1` (`--mem 10G --vram 25 --time-limit 45m`): Stage-1 SpecUni + Head-1 verification gate (`check_head1`).
  3. `specuni-v29-s2` (`--mem 12G --vram 20 --time-limit 65m`): Stage-2a (`8k` S3, frozen Head-1 + live `duel_frag_proj`/`latent_ce_est`) + Stage-2b (`PF3 g8`).
  4. `specuni-v29-eval` (`--mem 8G --vram 18 --time-limit 55m`): unsealed 5-panel + Zero-CE + SwapGuard + `v26 + v28 + v29` 3-model ensemble evaluation.
- **Falsifiable Predictions for `v29` GPU Run (Once NVML Recovers):**
  1. `v29` standalone H1 Zero-CE `ll_fwd` beats `v28` (`> +0.002` from eliminating Bug 1's 100% Zero-CE quadrature mixture-weight warp, `P = 0.70`).
  2. `v29` standalone `s_duel` / NoRAG on H1 & NP500 improves vs `v28` due to eliminating Bug 2's `0.376` `top_e` train-eval cross-bag/perm mismatch and Bug 2b's WL truncation (`P = 0.75`).
  3. 3-model ensemble `v26 + v28 + v29` beats `v26 + v28` on unsealed W1 strict & H1 (`>= +0.0015`, `P = 0.80`) via clean-math + `seed=202629` decorrelation.
