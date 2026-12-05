---
date: 2026-12-04
line: specworld
arm: unified-reader-arbiter
status: completed
result: v1 Stage 3a (rearr_off, 1.45 ep / 433k clean bags): Head A Lik PASSES SwapGuard (right 0.4877, perm 0.0854, rho 0.1203, z_perm_true -0.1244) and CE-toggle outside-prob invariance (|d_db|=0.00034, |d_abs|=0.00046), but standalone K=96 lags Fwd5-LCE/PurePhys_NR (Arbiter W1 0.1931 [CI -0.3752 vs PurePhys_NR], H1 0.1627, NP500 0.1664; Top-16 W1 0.3066, H1 0.3162, NP500 0.2895; Arbiter SG FAIL perm 0.1216, z_perm_true +0.2523; OOF v13 fusion beta=0.0). Forensic root causes isolated for v2.
topics: architecture, forward-model, neural-ranker, shortcut-leakage, eval-protocol, speed
code: src/casmi/specworld/unified_reader.py, src/casmi/specworld/unified_data.py, src/casmi/specworld/unified_serve.py, scripts/specworld/train_unified_reader.py, scripts/specworld/eval_unified_reader.py, tests/test_specworld_unified_reader.py
scratch: data/tmp/specworld_unified_reader_20261204
---

## 2026-12-04: SpecWorld Unified Shared Spectrum Reader & Exact-Key Arbiter

### Question

Can a single compact width-128 unified architecture — combining (1) a 4-block shared candidate-graph trunk, (2) a 4-block ragged multi-scan peak trunk with neutral-loss MassRoPE, (3) 2 sparse exact-ion/isotope peak-to-ion/atom attention blocks over `compact_match_exact` (zero silent overflow), (4) a bilateral measured-spectrum likelihood head with candidate-invariant CE marginalization (`45%` CE-dropout), shared scan-level background, and a normalized atom-conditioned competing rearrangement channel (`rearrangement_branch=True/False`), and (5) a permutation-equivariant Exact-Key Comparative Arbiter over all distinct `metric_key` candidates plus two explicit outside states (`p_outside_db`, `p_outside_absent`) — compete standalone against the separate `Forward`/`E2E`/`TreeCross`/`SpecUni` engines and `v13` stack without `s2`, `pc_sids`, or a `Top-8` `IsoDiff` boundary?

### Historical Context

Prior `specworld` quarter-data `FragmentReader` (`2026-11-28_specworld_specreader-frag-quarter.md`) scored W1 MRR@25 `0.258` vs Forward-v4.0 `0.457` (`-0.200`) and failed SwapGuard (`perm 0.111`). Its failure loci were: (a) uncalibrated discriminative per-acquisition logits with no generative measured-spectrum likelihood (deficit worsened from `-0.123` at 1 scan to `-0.281` at 4 scans), (b) easy training negatives (4 random catalogue rivals + edits instead of nearest-Tanimoto same-formula isomers and actual writer decoys), (c) no candidate-invariant CE marginalization or shared background channel, and (d) no comparative arbiter across rivals.

### Provenance & Data (Zero H2, Zero NIST, Zero Third-Party Weights, Zero `pc_sids`)

- Reuses the strictly V4 + blind opaque H2 zero-exposure `library_open_v2` pack (`data/tmp/e2e_v3_20261204/pack/`, `data/cache/forward_v6_libopen2_epoch_v1/packed_spectra`, `data/tmp/iso_unified_20261124/switch-pack/packed`):
  - `data/splits/h2_embargo_mask_library_open_v2.npy` (`sha256: 43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70`, `341,849` clean molecules out of `413,901`, `72,052` embargoed).
  - Union with V4 blocked keys (`77,131`) yields `306,737` clean HR singly-charged training owners (`1,766,587` scans across Orbitrap, QTOF, timsTOF, ITFT), `2,705,391` clean catalogue universe rivals across `51,106` formulas, and exact Top-24 Tanimoto hard same-formula rivals (`mean_hard = 17.57`, `median_top1_tan = 0.5556`).
  - Plus H2+V4-filtered writer hard-negative bags from `data/tmp/specuni_v5_20261130/writer_hn_pack/` (re-filtered against all `72,052` H2-embargoed keys + V4 blocked keys; assert `v4_leak_check == 0` and `h2_mask_leak_check == 0` in the training receipt).
- Never reads or touches `data/splits/h2_frozen_20261127/` or any sealed H2 file.

### Analytic Minimum & Compute Budget

One training step processes `B = 16` query bags x up to `K = 16` distinct canonical-key candidates x up to `S = 4` scans (`~640` physical `(cand, scan)` instances, `~240` unique candidate graphs, `~55` peaks/scan, `~220` neutral formulas/mol, `~360` isotope-expanded rows/mol):
- **Analytic FLOP/memory floor per step (BF16 on RTX 5090):**
  - 4 Graph blocks (`M <= 256, A <= 64, d = 128`): ~15 GFLOPs (~0.5 ms memory-bound) + bitmask fragment pooling (~0.5 ms).
  - 4 Ragged Peak blocks (`B = 16, P <= 256, d = 128`): ~3.7 GFLOPs (~0.4 ms).
  - Exact fp64 matching (`compact_match_exact` with M+0/M+1/M+2 isotope sub-rows, ~230k rows, ~35k peaks): ~3-6 ms.
  - Head A physics likelihood (`match_likelihood` + `item_presence` + competing rearrangement quadrature) + 2 Sparse Peak-to-Ion/Atom blocks + Head B Exact-Key Arbiter + reciprocal swap control + backward: ~12-20 ms.
  - **Analytic floor:** ~18-28 ms/step; **compiled BF16 target:** `30-80 ms/step` (`19,171` steps/epoch => `9.6-25.6 min/epoch`; 6 total passes = `1.0-2.6 GPU-hours`).
- **Memory budget:**
  - Peak GPU VRAM: training `<= 12 GiB` (declare `--vram 12`), FP16 serving `<= 8 GiB` (predicted `2.5-4.5 GiB`).
  - Peak Host RSS (anon): training `<= 8 GiB` (declare `--mem 10G`), eval/scoring `<= 6 GiB` (declare `--mem 8G`).

### Predictions (Registered Pre-Run)

1. **Profile gate (50 real packed steps, BF16, `torch.compile`):** warm step time `30-75 ms`, `device_interval_share >= 0.70`, peak VRAM `<= 10 GiB`, peak host anon `<= 6 GiB`, `0` NaNs, `0` silent edge/hit overflows.
2. **Stage 3a (rearrangement OFF, 4 epochs) -> Stage 3b (rearrangement ON, +2 epochs):**
   - Head A `likelihood_score` alone achieves W1 disjoint MRR@25 `>= 0.50` and NP500 MRR@25 `>= 0.65` with SwapGuard `perm <= 0.095`, `med_rho <= 0.12`.
   - Enabling the normalized competing rearrangement branch in Stage 3b improves measured-spectrum likelihood NLL and lifts NP500 / W1 EnvNP MRR@25 by `+0.005` to `+0.020` over branch-OFF while keeping SwapGuard `perm <= 0.100`, `med_rho <= 0.200`.
   - Head B `arbiter_logit` outperforms Head A standalone by `+0.015` to `+0.040` on W1 K=96 (`ALL`, `EnvNP`, `C2`, `C3_np`), H1 (`0%-CE`), and NP500, while keeping live SwapGuard `perm <= 0.100` and `med_rho <= 0.250`.
   - Crossed instrument-token intervention shifts W1/NP500 MRR@25 by `< 0.02` (confirming physics-grounded domain invariance rather than dataset-ID memorization).
   - Standalone `SpecWorld Unified Reader & Arbiter` reaches within `0.02` of or beats individual `Fwd5-LCE`, `E2E-v2`, `TreeCross-v3`, `SpecUni-NoRAG` engines, and yields positive paired gain when fused with `v13_hyb_ep1`.

### Step 2: Live Sparse-Path Profile Receipt (`profile_v1` -> `profile_v4` + `torch.profiler`)

Four progressive profile iterations on real packed V4+H2-clean `library_open_v2` batches (`B=16`, `K<=16`, BF16, `torch.compile`, `rearrangement_branch=True`, `n_params=2,573,841`):

1. **`profile_v1` (`job 32576`)**: Initial baseline hit `3,907 ms/step` CUDA and `1,050 ms/step` CPU collation. Stage breakdown (`job 32591`) pinpointed two root causes:
   - `_compute_rearrangement` gathered `(q_real, A, rd)` per peak inside a Python loop (`1,400 ms/pass` × 2 = `2,800 ms`). Replacing it with a single batched SDPA over `(B*K, P_bag + S_max*M_quad, rd)` reduced rearrangement to `< 1 ms` and VRAM by >2 GB.
   - `collate_unified_bags` suffered synchronous btrfs zstd page faults (`1,050 ms`). Adding 12-step async `MADV_WILLNEED` `read_ahead` on `ChainedMolStore` cut CPU collation to **`23.56 ms`** (`wait_ms_p50 = 4.25 ms`).
2. **`profile_v2` (`job 32592`)**: Dropped to `470.1 ms` CUDA p50 (`538.8 ms` wall p50, `91.1%` device share, `5.15 GiB` VRAM).
3. **`profile_v3` (`job 32593`)**: Factorized molecule-once emission exposed serialized `atomicAdd` contention in backward (`s_bias[m_scan]`: 180k rows colliding on 40 scan addresses -> `2,888 ms`).
4. **`profile_v4` (`job 32594`) + `torch.profiler` (`job 32595`)**: Replaced EVERY high-fan-out gather/reduction with deterministic zero-atomic `casmi.kernels.gather.gather` and `segment_pool(presorted=True)` and started `compact_match_exact` at `hits=16`:
   - `torch.profiler` (`job 32595`, under 4-way GPU co-tenancy): **Self CUDA time = `105.6 ms/step`** (projected uncontended **`35–60 ms/step`**, matching our `30–80 ms` target!).
   - `profile_v4` (`job 32594`, 50 real steps under 4-way GPU sharing): `wall_ms_p50 = 491.9 ms`, `collate_ms_p50 = 23.56 ms`, `wait_ms_p50 = 4.25 ms`, `device_interval_share = 0.9228`, `peak_vram_alloc_gib = 4.317 GiB` (`4.674 GiB` reserved), `anon_peak_gb = 3.53 GiB`, `edge_overflow_retries = 0`, `hit_overflow_retries = 0`, `n_nans = 0`.
   - Zero-exposure audit verified: `h2_mask_sha256 = 43df5992b41e92b8...` (`341,849` clean structures), `v4_leak_check = 0`, `h2_mask_leak_check = 0`, `306,737` clean owners (`305,537` train / `1,200` formula-disjoint internal val), `1,766,587` clean scans, `2,263` H2+V4-clean writer hard-negative bags (`125` overlapping H2 embargo keys filtered).
   - Also hardened `[OUT_DB]` / `[OUT_ABSENT]` heads to be strictly CE-presence-invariant (no raw `h_bag` CE-presence input; `50%` CE-dropout uniformly across present & outside-state bags) and verified `K=24` additive-union roster invariance in unit tests (`8/8` passing in `4.9 s`).

### 2026-12-04 — Pre-Eval Rigor Fixes & Planned v2 Structural Upgrades

1. **Pre-v1-eval fixes applied before scoring:**
   - **Canonical `metric_key` deduplication pre-softmax (`eval_unified_reader.py`):** resolve tautomer-canonical `metric_key` from `smiles` via `resolve_metric_keys` BEFORE candidate attention and softmax so equivalent tautomers/drawings never distort competition or double-count probability mass.
   - **CE-toggle invariance check on BOTH outside probabilities:** log exact per-query movement (`mean_signed_delta`, `mean_abs_delta`, `p95_abs_delta`, `max_abs_delta`) of BOTH `p_outside_db` AND `p_outside_absent` on identical fixed peaks & fixed slates when toggling `CE -> NaN` on NP500.
   - **Additive-Union admission roster evaluation:** score & compare exact `Full K=96` vs `Top-16` vs `Additive-Union` (`Top-16 base + Top-4 PurePhys_NR + Top-2 Writers`, `K<=22` canonical `metric_key`s) directly through the exact-key arbiter on W1, H1, and NP500.
2. **Training speed & memory fix (2026-12-04, `mlq 32612`):**
   - Diagnosed `mlq 32597` (`MemoryHigh` thrashing + 0 steps logged) and `mlq 32609` (`2,522 ms/step` with `--compile` dynamic-shape recompilation). Interleaved eager A/B/A/B (`mlq 32611`) proved pure eager BF16 + native CUDA/Triton kernels runs at `74.2 ms` Self CUDA / `131–184 ms` wall/step under 4-way GPU co-tenancy (`peak resident 3.2G`). Relaunched full 5-epoch training (`mlq 32612`, `--no-compile`, `B=16`, `workers=2`, `swap_every=3`) running smoothly at `237 ms/step`, `4.3G` cgroup resident (`8G`/`9G` cap), `6.35 GiB` VRAM (`7G` cap), `0 NaNs`.
3. **Concrete v2 structural upgrades logged (to follow clean v1 read):**
   - **Whole-scan latent CE marginalization:** move from ion-level CE mixture (`unified_reader.py:1412`) to whole-scan `logsumexp_g [log pi_g + sum_p log P(p | m, g)]` so all peaks in a scan share one coherent latent collision energy.
   - **Matched rearrangement normalizer mass interval:** match the rearrangement quadrature normalizer (`unified_reader.py:1153`) exactly to the scan's physical mass window `[0, pmz + delta]` / `scan_log_range` so rearrangement and background densities integrate over identical supports.
   - **Harder negative mining:** mine actual incumbent (`v13_hyb_ep1` / `PurePhys_NR`) wrong winners + Mandate #2 failed writer rollouts (beyond the 5% writer-HN bags in v1).
   - **Antisymmetric atom/bond-difference comparison head + C1 reference-spectrum channel:** add explicit pairwise antisymmetric graph-difference features inside the exact-key arbiter and an orthogonal C1 reference-spectrum channel for library hits.
   - **Rival-complexity matching (`COCONUT/LOTUS` heavy-NP rivals):** `E2E-v3` (`a296201b`) showed `75,910` `gnps-multiplex_ext` heavy NPs have `2.23x` higher CountFP complexity (`nnz=333.4`) than `kmine2/pool` rivals (`nnz=149.2`), inflating `z_perm_true` (`+0.0048 -> +0.0831`) and failing SwapGuard (`perm=0.104–0.106`). v1 explicitly logs `z_perm_true` alongside SwapGuard `perm` & `med_rho` (and trains with live reciprocal SwapGuard every 3 steps); v2 will match rival complexity using `COCONUT/LOTUS` heavy-NP rivals to eliminate any residual complexity-shortcut gradient.

### 2026-12-04 — Final v1 Measured Results, Telemetry & Forensic Root-Cause Diagnosis

#### 1. Training Telemetry & Memory/Speed Engineering (`mlq 32624`, `stage3a_rearr_off.pt`)
- **Triton `tl.constexpr` Leak Fix:** Un-bucketed `s_cap`, `r_cap`, `q_cap` passed to `match_lik.py` (`R`/`Q`/`S` `tl.constexpr`) and `item_presence.py` (`capacity` `tl.constexpr`) caused 8 Triton kernels to recompile & cache in RAM every step (`+6 MB/step` host anon leak). Power-of-2 bucketing (`dummy_s = s_cap - 1`) + `pin_memory=False` + `casmi.cache.release_random()` + eager BF16 (`--no-compile`) eliminated the leak completely (`anon` rock-flat `2.94G -> 3.06G` over `19,096` steps; `3.2–3.3G` cgroup resident vs `7G`/`8G` cap; `5.96–6.19 GiB` peak VRAM; `66–87 ms/step` solo / `120.4 ms` p50 shared; `0 NaNs`).
- **Epoch 1 internal val (formula-disjoint 512 bags vs Top-24 Tanimoto hard rivals, `rearr_off`):** `val_nll = -0.2695`, `val_mrr_lik = 0.8353`, `val_mrr_arb = 0.8629`, `val_top1_lik = 0.7344`, `val_top1_arb = 0.7734`, `val_expl = 0.8499`.
- **Early-cut to Stage 3a snapshot (`ep=2 step=8000`, `1.45` full epochs = `433k` clean bags, `loss=2.0191`, `gen=0.4929`, `arb=1.3913`, `swap=0.0454`):** Cut per speed-watchdog (`197 W` under-utilization at `B=16`) to get the clean v1 read immediately before v2. Stage 3b (`rearr_on`) was not run on v1 after `e2e-v3` removed temporary `data/tmp/e2e_v3_20261204/pack/`; self-owned `eval_pack` (`0` dropped molecules) + `Top-16`/`Additive-Union` rosters were built cleanly via `cpujob 32647`.
- **FP16 Serving Telemetry (`mlq 32650`, `scores_v1/score_telemetry.json`):** `0 NaNs` across all 15 panels (`650k+` rows), `2.7G` host resident (`2.6G` anon), `W1 K=96` (`2,735q`): `110.0s` (`0.54 min/400q` on 2×T4, `5.74 GiB` VRAM); `W1 Top-16 / AddUnion`: `35.8–42.2s` (`0.17–0.21 min/400q`, `1.18–1.42 GiB` VRAM); `H1 K=96`: `12.8s` (`7.97 GiB`); `NP500 K=96`: `17.7–30.3s` (`10.84 GiB` at `batch_queries=2` -> use `batch_queries=1` for `<= 8 GiB` strict cap; `2.01–2.58 GiB` on `Top-16`/`AddUnion`).

#### 2. Live SwapGuard (`NP500-k64`, `z_perm_true`), CE-Toggle & Crossed-Instrument Interventions (`eval_v1/eval_report.json`)
- **SwapGuard (`NP500-k64`, gate: `perm <= 0.100`, `med_rho <= 0.250`):**
  - `Head A (ura_off_likelihood)`: **`right = 0.48769`, `perm = 0.08537`, `med_rho = 0.1203`, `z_perm_true = -0.12439` -> PASS**
  - `Head B (ura_off_arbiter)`: **`right = 0.55730` (`+0.0696` vs Head A), `perm = 0.12161`, `med_rho = 0.1966`, `z_perm_true = +0.25228` -> FAIL** (independently confirms `E2E-v3`'s heavy-NP rival-complexity shortcut in discriminative heads trained on `gnps-multiplex_ext` vs simpler `kmine2` rivals, despite `swap_every=3`!).
- **CE-Toggle Invariance (`NP500`, 500q, identical fixed peaks & fixed slates, `CE -> NaN`):**
  - `p_outside_db`: `mean_native = 0.056538 -> mean_zeroce = 0.056611`, `mean_signed_delta = +0.000073`, **`mean_abs_delta = 0.000338`**, `p95 = 0.001875`, `max = 0.010639` (**PASS**).
  - `p_outside_absent`: `mean_native = 0.058857 -> mean_zeroce = 0.058925`, `mean_signed_delta = +0.000068`, **`mean_abs_delta = 0.000455`**, `p95 = 0.002387`, `max = 0.015162` (**PASS**).
  - `NP500` MRR@25 under `CE -> NaN`: `0.16642 -> 0.16600` (`delta = -0.00042`).
- **Crossed Instrument-Token Interventions (Arbiter):**
  - `H1` (`Orbitrap -> QTOF`): `0.16272 -> 0.16232` (`delta = -0.00040`).
  - `NP500` (`QTOF -> Orbitrap`): `0.16642 -> 0.16880` (`+0.00237`); (`QTOF -> timsTOF`): `0.16642 -> 0.16599` (`-0.00043`).

#### 3. Standalone & Fusion Benchmark (`W1 K=96`, `H1`, `NP500`, `Top-16` vs `Additive-Union`)

| Model / Engine | W1 ALL | W1 EnvNP | W1 C1 | W1 C2 | W1 C3_np | H1 (0%-CE) | NP500 | BMG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SpecWorld_URA_Lik_OFF` (Head A, K=96) | 0.16386 | 0.10238 | 0.11171 | 0.17491 | 0.09669 | 0.17152 | 0.14059 | 0.13325 |
| `SpecWorld_URA_Arbiter_OFF` (Head B, K=96) | 0.19307 | 0.14778 | 0.13640 | 0.20524 | 0.15714 | 0.16272 | 0.16642 | 0.15925 |
| `SpecWorld_URA_Arbiter_OFF` (`Top-16` roster) | 0.30660 | 0.28322 | 0.27031 | 0.34241 | 0.28028 | 0.31620 | 0.28953 | — |
| `SpecWorld_URA_Arbiter_OFF` (`AddUnion` K~18) | 0.28068 | 0.24826 | 0.23830 | 0.30899 | 0.25005 | 0.25861 | 0.25021 | — |
| `Fwd5_LCE` (standalone) | 0.38919 | 0.27751 | 0.29331 | 0.41151 | 0.27750 | 0.31087 | 0.25382 | 0.30873 |
| `E2E_v2` (standalone) | 0.41005 | 0.36535 | 0.35278 | 0.42336 | 0.36777 | 0.30389 | 0.28255 | 0.34843 |
| `TreeCross_v3_NoRAG` (standalone) | 0.30553 | 0.29892 | 0.26385 | 0.32195 | 0.28256 | 0.21347 | 0.26795 | 0.27634 |
| `SpecUni_NoRAG` (standalone) | 0.52248 | 0.51688 | 0.48811 | 0.54529 | 0.49997 | 0.34385 | 0.40504 | 0.46820 |
| `v13_PurePhys_NR` (4-engine consensus) | 0.56828 | 0.62126 | 0.54771 | 0.59000 | 0.63139 | 0.38669 | 0.42961 | 0.52546 |
| `v13_hyb_ep1` (incumbent) | 0.74186 | 0.87704 | 0.83285 | 0.85555 | 0.78525 | 0.60490 | 0.83194 | 0.77859 |

- **Paired W1 family-bootstrap CIs:**
  - `URA_Arbiter_OFF` vs `v13_PurePhys_NR`: `-0.37521` `[-0.38955, -0.36068]` (`202` wins / `2,013` losses).
  - `URA_Arbiter_OFF` vs `v13_hyb_ep1`: `-0.54879` `[-0.56592, -0.53186]`.
  - `v13_hyb_ep1 + URA_Arbiter_OFF` (5-fold family-grouped OOF blend): selected `beta = 0.0` on all 5 folds (`0.00000` delta).
  - Roster comparison (`Top-16` vs `Additive-Union` K~17.6–18.4): `Additive-Union` lifted truth admission (`W1 0.9042 -> 0.9064`, `H1 0.8312 -> 0.8377`, `NP500 0.9500 -> 0.9500`), while `URA_Arbiter_OFF` lost `-0.0259` W1 `[-0.0294, -0.0224]`, `-0.0576` H1, `-0.0393` NP500 because the injected `PurePhys_NR`/writer decoys beat v1's weaker physics head.

#### 4. Forensic Root-Cause Diagnosis (Why v1 Lost & Exact v2 Blueprint)
Direct per-query comparison on `246,482` shared W1 rows between `SpecWorld_URA_Lik_OFF` (`0.1639` MRR) and `Fwd5_LCE` (`0.3892` MRR) exposed a striking diagnostic:
- **Within-query median Pearson correlation is `0.9436`**, and cross-formula accuracy is already high (`97.1%` W1, `95.2%` H1), **yet `URA_Lik` has `2.35x` smaller within-query score spread (`1.357` vs `3.186` nats) and explains `71.7%` of peaks on average across ALL 96 candidates (vs `46.0%` for `Fwd5_LCE`)!**
- On concrete W1 queries where `Fwd5_LCE` ranks truth #1 and `URA_Lik` ranks truth >=10 (`qid=33, 51`), `URA_Lik` collapses the top 5 same-formula isomers into a `0.05–0.09` nat band (`observed_support 0.901–0.938` flat across all isomers) where `Fwd5_LCE` achieves `0.31–0.77` nat separation. Four concrete failure loci explain this completely:
  1. **Per-ion CE marginalization (`unified_reader.py:1412`)** averages intensities per ion across all 4 CEs instead of whole-scan latent CE marginalization (`logsumexp_g [log pi_g + sum_p w_p log P(p | m, g)]`), smearing sharp CE-specific cleavage ratios.
  2. **Weak linear absence penalty (`-0.25 * missing_mass`, `~0.001–0.02` nats) + compressed `d=128` 4-layer bond-less graph trunk & rank-16 factorized emission:** lacks `Forward-v5`'s log-space bilateral absence (`absence_weight * log(observed_detectable_mass)`), bond-feature graph message passing, and scan-conditioned nonlinear emission.
  3. **Heavy-NP rival complexity mismatch in Head B (`z_perm_true = +0.252`, `perm = 0.122`):** confirms `E2E-v3`'s finding on `gnps-multiplex_ext` vs simpler `kmine2` rivals — must be fixed with complexity-matched `COCONUT/LOTUS` heavy-NP rivals + mined incumbent wrong winners & Mandate #2 failed writer rollouts.
  4. **K-shift (`K=16` train -> `K=96` eval) + shrunk `alpha_lik = 0.20`:** allowed arbiter residuals to overpower likelihood at `K=96` (hurting H1 `0.1715 -> 0.1627`). v2 should train variable `K in [16, 48]`, anchor `alpha_lik >= 1.0`, add antisymmetric atom/bond-difference pairwise comparison + orthogonal C1 reference-spectrum channel, and train Stage 3b (`rearr_on`) with matched mass-interval normalization on a self-owned `forward_v6_libopen2_epoch_v1` pack.
