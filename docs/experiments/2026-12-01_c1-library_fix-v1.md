---
date: 2026-12-01
line: c1-library
arm: fix-v1
status: completed
topics: library-matching, analogs, instrument-shift, eval-protocol
result: "W1 flash_entropy fix restores 90.0% same_key coverage (+0.00018 strict_2736 MRR, -0.00742 C1 MRR on v7-arch because exact_ok ignores flash_entropy while analog_ok boosts close decoys; live serving unaffected); V4-clean Candidate-Anchored Lookup recovers 24/33 legally eligible missed C1 truths and lifts SpecUni v7-arch W1 strict_2736 +0.02823 MRR (0.46779->0.49602, Top-1 +4.17pp), C1 +0.09896 MRR (0.54049->0.63945), disjoint_exact0 +0.00398 MRR, SwapGuard perm FP 0.04%."
---

## 2026-12-01: fix-v1 (c1-library)

### Question
1. Why is `flash_entropy == 0.000` on 88.5% of `same_key=True` pairs and 92.1% of `exact_eligible=True` donors in `w1-r25` (`v4-flash-sidecars/w1-r25`), does live Kaggle serving share this bug, and what is the exact zero-retraining MRR/Top-1 impact on `SpecUni v7-arch`?
2. Among the 90/175 W1 strict `cls == C1` truths missing from `donors.parquet` top-25, how many are legally V4-recoverable by a Candidate-Anchored Cross-Instrument Library Lookup, and what is the MRR/Top-1 lift vs `disjoint_1713` / `e180` / SwapGuard false-positive cost?

### Findings & Root Causes

#### 1. `flash_entropy = 0.000` Audit & Fix
- **Exact root cause**: `scripts/iso_rag/stage_eval.py::_w1_exact` scores W1 prefix(0:4) donors with modified/fragment entropy (`_pair_sims`) rather than Flash-Entropy. `scripts/iso_rag/flash_fields.py::_w1_scores` then recovers Flash-Entropy by left-joining `w1-input/donors.parquet` onto the analog-only archive `eval/w1/donors.parquet`, leaving all 1,553 unmatched `exact_eligible=True` prefix slots (1,233 present slots) at `0.000`.
- **Live Kaggle serving audit**: `src/casmi/isoformer/library_live.py` + `src/casmi/v8_unify/serve_engines.py::upgrade_live_library_to_v3` **do NOT have this bug** — live serving populates `flash_entropy.npy` directly from `donors["sim"]` (live hybrid Flash-Entropy) for all donors, matching `fit-r25`.
- **Fix**: Added `_compute_missing_flash` to `scripts/iso_rag/flash_fields.py` using `FlashEntropySearchCore.search_hybrid(ms2_tolerance_in_da=TOL_DA)` with `casmi.analogs._clean` (`0.00e+00` max abs diff against archived Flash scores on 50 matched pairs). On `w1-r25`, this recovers 1,186 / 1,553 missing prefix slots (`same_key=True` with `flash > 0` rises from 11.5% / med `0.000` to 90.0% / med `0.771`; remaining 51 present zeros are genuinely empty after `< prec - 1.6` cleaning).
- **Exact paired GPU eval (`SpecUni v7-arch` `runs/specuni/v7_arch_rag6ep/ema_stage2b.pt`, 802 changed bags, 87.9s, `mlq 31216`)**:
  - `W1 strict_2736 (n=2,736)`: MRR `0.46779 -> 0.46797` (`+0.00018`), Top-1 `0.36404 -> 0.36586` (`+0.18 pp`).
  - `C1 (n=175)`: MRR `0.54049 -> 0.53307` (`-0.00742`), Top-1 `0.40000 -> 0.40000` (`0.00 pp`).
  - `C3 (n=1,141)`: MRR `0.30139 -> 0.30378` (`+0.00239`), Top-1 `0.21911 -> 0.22436` (`+0.53 pp`).
  - `disjoint_exact0 (n=2,017)`: MRR `0.42093 -> 0.42094` (`+0.00001`).
  - **Explanation**: In `src/casmi/isoformer/library.py::LibraryDonorReadout`, the exact branch (`exact_ok = same_key`) does **not** read `flash_entropy`, whereas the analog branch (`analog_ok = ~same_key & ~same_metric_key`) **does**. Restoring `flash_entropy` on exact donors therefore boosts close-Tanimoto decoys in C1 bags (and analog-matched truths in C3 bags). The fix is still required for offline-to-live parity, and flags that `exact_feat` should read `flash_entropy` in future training.
  - Also fixed a merge regression in `src/casmi/specuni/model.py` (`_head1_post` / `run_head1_forward` missing `e_row, ew, real_e` return values).

#### 2. V4-Clean Candidate-Anchored Cross-Instrument Library Lookup
- **Complete accounting of the 90/175 missed C1 truths**:
  - `6 / 90`: truth absent from Stage-2 candidates (`bag_has_truth == False`).
  - `51 / 90`: all public `high_res` library spectra are V4-embargoed (`prohib` without W1 exception or copy-component-vetoed).
  - `33 / 90`: legally V4-recoverable; **`24 / 33` (`72.7%`)** recovered by V4-clean `c1_pairs(..., cross_adduct=True)` (`19/33` with `>=2` matched peaks & sim `>=0.15`, `14/33` at `>=0.35`, `12/33` at `>=0.55`).
- **Implementation**: `src/casmi/isoformer/candidate_library.py` (`_cross_instrument_pair_metrics` Numba kernel + `_batch_flash_hybrid` + `score_candidate_anchored_pairs`), strictly reusing `reference_guard.eligible_reference_rows`, `copy_components` (with `contained-copy-witnesses.parquet`), and `c1_pairs(..., cross_adduct=True)`. Runtime: 66.0s on 4 CPUs, 4.36 GB peak anon (`mlq 31214`).
- **Zero-retraining fusion on `SpecUni v7-arch` W1 (`ca_ge3_t050_w10`, requiring `>=3` matched peaks & cross-instrument sim `>=0.50`)**:
  - `W1 strict_2736 (n=2,736)`: MRR `0.46779 -> 0.49602` (`+0.02823`), Top-1 `0.36404 -> 0.40570` (`+4.17 pp`).
  - `C1 (n=175)`: MRR `0.54049 -> 0.63945` (`+0.09896`), Top-1 `0.40000 -> 0.54286` (`+14.29 pp`).
  - `C2 (n=1,420)`: MRR `0.59254 -> 0.61411` (`+0.02157`), Top-1 `0.47606 -> 0.50704` (`+3.10 pp`).
  - `C3 (n=1,141)`: MRR `0.30139 -> 0.32706` (`+0.02567`), Top-1 `0.21911 -> 0.25855` (`+3.94 pp`).
  - `truth_IN_ca (n=562)`: MRR `0.68547 -> 0.83622` (`+0.15075`), Top-1 `0.54626 -> 0.76690` (`+22.06 pp`).
  - `e180 (n=1,000, 0 library truths)`: MRR `0.46267 -> 0.46201` (`-0.00066`, 1/1,000 Top-1 flip).
  - `disjoint_exact0 (n=2,017)`: MRR `0.42093 -> 0.42491` (`+0.00398`), Top-1 `0.32871 -> 0.33168` (`+0.30 pp`).
  - **SwapGuard permuted-spectrum control**: `1 / 2,736` (`0.04%`) false-positive bags.

### Verification & Artifacts
- Unit tests: `tests/test_c1_library_fix.py` + `tests/test_iso_rag_flash_fields.py` (7/7 passed).
- Reports: `data/tmp/c1_library_fix_20261201/flash_fix_v7_report.json`, `data/tmp/c1_library_fix_20261201/candidate_anchored_report.json`.
