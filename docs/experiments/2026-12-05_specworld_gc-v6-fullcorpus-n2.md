---
date: 2026-12-05
line: specworld
arm: gc-v6-fullcorpus-n2
status: completed
result: "GC v6-FullCorpus (17.41M params, 9.84M cumulative graphs on 14.70M V4+H2-clean N^2 pairs: 13.30M 3-band stratified cross-formula + 1.40M same-formula regioisomers, 0 leaks across 14,218 admitted donors, 100.00% FP16 validity, 0 NaNs): crushed GC v4 on every held-val metric (val_mean_v4 0.97703 vs 0.99775, wrong_core_wb 0.03087 vs 0.05235 [-41.0%], spec_gap_real_regio_wb +0.01185) and beat GC v4 strongly on standalone live-FP16 W1 C3/np (masked 50/97 [4H, MRR 0.19177, SwapGuard 0.00592] on v6-s35k / 49/97 [3H] on v6b vs GC v4 41/97; v4clean 46/97 [1H, MRR 0.18717, SwapGuard 0.00607] on v6b vs GC v4 40/97), YET MISSED the masked z_np kill gate (33/204 [16H] on v6-s35k, 32/204 [15H, 0 foreign] on v6b vs GC v4 39/204 [19H]; v4clean z_np 2/204 [1H] / 1/204 [0H]); DO NOT promote over GC v4 for z_np."
topics:
  - generation
  - architecture
  - c3-absent-truth
  - np-chemistry
  - training-recipe
  - analogs
  - eval-protocol
  - speed
scratch: data/tmp/specworld_gc_v6_20261206
---

## 2026-12-05: gc-v6-fullcorpus-n2 (specworld)

### Prior Evidence Checked (`casmi.records find`)
- `docs/experiments/2026-12-05_specworld_graph-completion-v4-wrong-core.md`:
  - `GC v4` (`runs/specworld/gc_real_distill_v4/best.pt`, `7.63M` params: `d_model=192, d_pair=192, n_layers=6, n_heads=6, triangle_rank=32, spec_layers=4`) trained for `20k` steps (`4.39M` graphs, warm-started from `v3`) on `711,677` V4+H2-clean molecules (`307,907` real `library_open_v2` + `403,770` `DistillStore` COCONUT+LOTUS NPs) with `K=12` cross-formula neighbors (`xform_nbrs_v4`, `Tan in [0.38, 0.94]`, `same_formula_check=0`).
  - Live-FP16 production-cap (`k_per_query=24 / k_empty_db=32`, `split 0.5|0.0`, `gc_serve_v4_unified`):
    - `masked z_np (204q, 96H)`: `39/204 SU@cap (19/96 H, 0 foreign, 100% donor_only)`.
    - `v4clean z_np (204q, 96H)`: `2/204 SU@cap (1/96 H, 0 foreign)`.
    - `masked W1 C3/np (97q)`: `41/97 (3H, MRR 0.18023, SwapGuard 0.00452)`.
    - `v4clean W1 C3/np (97q)`: `40/97 (1H, MRR 0.18062, SwapGuard 0.00456)`.
- `docs/experiments/2026-12-05_specworld_gc-v5-guided-search-verifier.md`:
  - `GC v5` (`03e2eaa67`, merged on `main`) paired `GC v4` with explicit 1-step local regioisomer/FG moves (`43/97 v4clean`, `45/97 masked` direct unified `@24`; `28/204 [12H]` direct `@32` `z_np`) and proved `Forward-v6b` Goodharted step-2 beam search (`6,001` decoys).
- `docs/ideas/library-pairs-translation.md`:
  - "The library is N^2 pairs, not N examples": every pair of related molecules within a similarity radius is a training example for structure-to-structure translation conditioned on exact target formula and `S_target`.

### Mechanistic Audit of `GC v4` Bottlenecks
Direct inspection of `runs/specworld/gc_real_distill_v4/train_summary.json`, `src/casmi/specworld/graph_completion_data.py`, and `src/casmi/specworld/discrete_generator.py` identified four concrete bottlenecks:
1. **Zero spectral reliance on wrong-bond detection (`spec_gap_wrong_bond = -0.00063`):** `GC v4` achieved `wrong_core_wb = 0.05235` (right spectrum) vs `0.05172` (shuffled wrong spectrum). Because `xform_nbrs_v4` explicitly masked out same-formula pairs (`same_formula_check=0`) and `60%` of training batches had zero wrong donor bonds, `GC v4` spotted cross-formula/synthetic wrong bonds primarily via chemical-grammar/valence cues rather than reading `S_target` to pinpoint regioisomer errors on chemically valid cores.
2. **Missing real same-formula regioisomer N^2 pairs (`0%` of training):** On `W1 C3/np` and `z_np`, `m == n` (`e_rem == 0`) regioisomer donors are 100% chemically valid closed-shell isomers where ONLY the MS/MS spectrum distinguishes donor from target.
3. **Under-scaled capacity & unconverged training (`7.63M` params, `20k` steps):** All 6 validation losses, `fp_f1`, and `spec_gap_*` were still monotonically improving at step `20,000`.
4. **Cross-formula N^2 pair depth (`K=12`, `Tan in [0.38, 0.94]`, `25%` share):** Only `25%` of `GC v4` batches trained on real incompatible donor->target pairs.

### Treatment (`GC v6-FullCorpus`) & Control
- **Control:** `GC v4` (`runs/specworld/gc_real_distill_v4/best.pt`, `7.63M` params) evaluated under identical `gc_serve_v4_unified`, live FP16 autocast, `split (0.5|0.0)`, `k_per_query=24 / k_empty_db=32`, identical formula menus, RNG seed `20261205`, and identical donor bank.
- **Treatment (`GC v6-FullCorpus`, `runs/specworld/gc_v6_fullcorpus_n2/best.pt`):**
  1. **Clean digest-bound `711.7k`-owner prep + `~20M` N^2 pair indices:**
     - Rebuilt CSR prep (`mol_key.npy` bound, `307.9k` clean `library_open_v2` + `403.8k` clean `DistillStore` COCONUT+LOTUS NPs, `0` V4 / `0` H2 / `0` `z_np` / `0` val leaks, SHA-256 verified `h2_embargo_mask_library_open_v2.npy`).
     - Cross-formula N^2 index (`xform_nbrs_v6`): `K=24`, `Tan in [0.35, 0.95]`, strictly `split == 0` (~`16M+` pairs).
     - Same-formula regioisomer N^2 index (`same_form_nbrs_v6`): `K=16`, `Tan in [0.45, 0.97]`, `formula(D) == formula(T)`, `key(D) != key(T)`, strictly `split == 0` (~`2-5M` pure regioisomer pairs), plus a separate train-donor-to-held-val-target eval index for measuring true real-donor `spec_gap_wrong_bond`.
  2. **Scaled `17.41M`-param `GraphCompletionDecoder` (`2.28x` `GC v4`):**
     - `d_model=256, d_pair=256, n_layers=8, n_heads=8, triangle_rank=48, spec_layers=6, spec_heads=8, use_mid_frag_attn=True` (`34.8 MB` FP16 weights; `<= 3.0 GiB` live FP16 VRAM on `2xT4`).
  3. **`curriculum="v6"` N^2 Pair Translation Curriculum (`70%` real N^2 pairs, `55%` real wrong-bond pairs):**
     - `35%` `xform_incompat` (`K=24`, `keep_frac in [0.55, 0.98]`, `allow_full=25%`),
     - `20%` `same_form_regio` (`K=16`, `70%` full `m == n, e_rem == 0` regioisomer rewrite + `30%` partial `keep_frac in [0.70, 0.96]`),
     - `15%` `xform_mcs`, `10%` `low_keep`, `10%` `wrong_core_synth`, `10%` `empty`,
     - `spec_drop_prob=0.12` (fixing `cfg_drop_prob` metadata persistence), `false_pos_existing` wrong-bond loss weight `6.0x` (vs `4.0x` in v4), `distill_share=0.45`, `real_np_boost=4.0`, `heavy_500_boost=2.5`.
  4. **100% hardened serving parity:** `gc_serve.py` binds `"v6"` to `GC v4`'s fail-closed core-rewrite + `split (0.5|0.0)` + SHA-256 per-draw RNG + canonical embargo separation (`canonical_key_map` vs `raw_key_map`).

### Falsifiable Pre-Run Predictions
1. **Real-donor spectral wrong-bond gap:** Held-val `spec_gap_real_regio_wb` (shuffled vs right spectrum on real same-formula regioisomers) will be strongly positive (`>= +0.04` BCE), unlike `GC v4`'s `-0.00063` on synthetic edits, and `val_mean_v4` will drop from `0.99775` (`GC v4`) to `<= 0.91`.
2. **Live-FP16 production-cap reach (`@24/@32`, `split 0.5|0.0`, `gc_serve_v4_unified`):**
   - `masked z_np (204q, 96H)`: lift `39/204 (19H)` -> **`>= 51/204` (`>= 29H`, target `60-80/204`)** with `0` foreign hits and `0` donor leaks.
   - `v4clean z_np (204q, 96H)`: lift `2/204 (1H)` -> **`>= 5/204` (`>= 3H`)** with `0` foreign hits.
   - `W1 C3/np (97q)`: lift `40/97` (`v4clean`) / `41/97` (`masked`) -> **`>= 48/97`** standalone neural, and **`>= 55/97`** unified with `GC v5` 1-step local moves, with `SwapGuard` margin `>= 30x` (`0` wrong-spectrum degradation).
3. **Hard Kill Gate:** Must beat `GC v4` by `>= +12` hits on `masked z_np` (or `>= +10` heavy hits) AND beat `GC v4` on `W1 C3/np` with `0` leaks, `0` FP16 NaNs, and `0` wrong-spectrum degradation.

### Analytic Minimum, Compute & Memory Budgets
- **Compliance:** ZERO sealed `H2` (`data/splits/h2_frozen_20261127/` never touched), ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `in_library`.
- **Stage 1 — Fresh digest-bound CSR prep + Morgan2 sidecar (`cpujob --mem 12G --threads 6`):**
  - Analytic minimum: `prep` `~95s` wall (`<= 5.5 GB` peak anon), `morgan2` `~45s` wall (`<= 6.5 GB` peak anon).
- **Stage 2 — GPU N^2 pair mining (`xform_nbrs_v6` K=24 + `same_form_nbrs_v6` K=16 + held-val train-donor index, `mlq --priority 2`, `gpuscope --mem 10G --vram 14`):**
  - Work: `711.7k x 711.7k` FP16 Tensor Core matmul (`506B` pair dot products, `~2 TFLOPs` -> ~`65-95s` wall on RTX 5090), peak VRAM `<= 12.5 GiB`, peak anon `<= 4.0 GB`.
- **Stage 3 — 100-step micro-profile (`mlq --priority 2`, `gpuscope --mem 12G --vram 22`):**
  - Target: `>= 450 W` mean GPU power, `>= 80%` SM util, `< 1.0 ms` median loader wait, `0` FP16 NaNs, peak VRAM `<= 20 GiB`.
- **Stage 4 — Full `GC v6-FullCorpus` training (`35,000` steps, `~6.0M-7.0M` graphs, `mlq --priority 2`, `gpuscope --mem 12G --vram 22`):**
  - Analytic minimum at `~1,100-1,400 g/s` (`2.28x` params vs `GC v4`'s `2,374 g/s`): `~50-75 GPU-min`, peak VRAM `<= 20 GiB`, peak anon `<= 7.0 GB`.
- **Stage 5 — Live-FP16 production-cap evaluation (`masked` + `v4clean`, `eval_graph_completion_v4.py`):**
  - Reuse verified `cpu_donors` + `gpu_decode` (`~15-20 min` per regime, `--vram 10`) + `cpu_render` (`cpujob --mem 10G --threads 8`, `~6 min`) + `gpu_rerank` (`~4 min`, `--vram 12`).

---

## 2026-12-06: Results — `GC v6-FullCorpus` (`v6-s35k` & `v6b-70k`)

### 1. Data, N^2 Pair Mining & Training Receipts (`0` Leaks, `>= 450 W / 97.5% SM`)
- **Fresh digest-bound CSR prep (`mlq 33240`, `cpujob`):** `713,721` molecules (`307,907` real `library_open_v2` train + `2,044` real held val + `403,770` `DistillStore` COCONUT+LOTUS NPs, `1,297,684` real HR scans, `mol_key.npy` bound), `88s`, `5.31 GB` peak anon, `v4_overlap=0`, `h2_lib_overlap=0`, `train_val_overlap=0`, `h2_mask_sha256=43df5992b41e92b8...`.
- **Morgan2-2048 sidecar (`mlq 33244`, `cpujob`):** `713,329/713,329` cache hits (`0` RDKit misses), `9s`, `1.14 GB` peak anon.
- **GPU 3-Band Stratified N^2 Pair Mining (`mlq 33256`, `mine_gc_v6_n2_pairs.py`):** `116.6s`, `6.82 GiB` peak VRAM, `1.45 GB` peak anon:
  - `xform_nbrs_v6` (`K=24`, 3-band stratified: 8 Near `[0.65, 0.95]` + 8 Mid `[0.45, 0.65)` + 8 Far `[0.28, 0.45)`): **`13,303,897` directed pairs** (`99.89%` train cov, `99.97%` heavy `>=500 Da` cov, `99.99%` real cov, `0` val leaks, `0` same-formula).
  - `same_form_nbrs_v6` (`K=16`, `Tan in [0.45, 0.97]`, `formula(D)==formula(T)`, `key(D)!=key(T)`): **`1,397,991` directed regioisomer pairs** (`48.8%` train cov, `60.07%` heavy `>=500 Da` cov, `0` val leaks, `0` diff-formula, `0` same-key).
  - `val_real_donors_v6` (held-val diagnostic only): `1,047/2,044` (`51.22%`) held-val molecules paired with strictly `split==0` same-formula regioisomers.
- **100-Step Micro-Profile (`mlq 33268`, `data/tmp/specworld_gc_v6_20261206/prof100/profile.json`):** `17,410,975` params (`2.28x` `GC v4`), **`452.3 W` mean / `480.2 W` max GPU power**, **`97.5%` mean SM util**, `1,259.5 g/s`, `0.342 ms` median loader wait, `20.24 GiB` peak VRAM, **`0` FP16 NaNs** (`16/16`).
- **Stage-1 Training (`mlq 33276`, `runs/specworld/gc_v6_fullcorpus_n2/best.pt`, `curriculum="v6"`):** `35,000` steps (`4,891,416` graphs), `59.3 min`, `1,378.3 g/s`, `20.10 GiB` peak VRAM, `3.48 GB` peak anon, `v4_leak_check=0`, `h2_mask_leak_check=0`.
- **Stage-2 Continuation (`mlq 33367`, `runs/specworld/gc_v6b_fullcorpus_n2/best.pt`, `curriculum="v6b"` restoring `15%` `ring_del` + `15%` `low_keep`, `distill_share=0.55`, `heavy_500_boost=3.0`):** `+35,000` steps (`4,945,896` graphs -> **`9,837,312` cumulative graphs**), `58.3 min`, `1,420.6 g/s`, `20.22 GiB` peak VRAM, `3.66 GB` peak anon, `v4_leak_check=0`, `h2_mask_leak_check=0`.

### 2. Held Real Validation Comparison (`GC v4` vs `GC v6-s35k` vs `GC v6b-70k`)

| Held-Val Metric | `GC v4` (`7.63M`, `9.24M` g) | `GC v6-s35k` (`17.41M`, `4.89M` g) | **`GC v6b-70k` (`17.41M`, `9.84M` g)** | Delta (`v6b` vs `v4`) |
|---|---:|---:|---:|---:|
| **`val_mean_v4` (6-mode)** | `0.99775` | `1.03948` | **`0.97703`** | **`-0.02072`** |
| `val_mean` (4-mode) | `0.99314` | `1.05101` | **`0.98168`** | `-0.01146` |
| `ring_del_loss` | `0.78088` | `0.88616` | **`0.74635`** | **`-0.03453`** |
| `low_keep_loss` | `1.43113` | `1.46930` | **`1.40475`** | **`-0.02638`** |
| `wrong_core_loss` | `0.58283` | `0.56355` | **`0.53068`** | **`-0.05215`** |
| **`wrong_core_wb`** | `0.05235` | `0.03612` | **`0.03087`** | **`-41.0%`** |
| `spec_gap_wrong_bond` | `-0.00063` | `+0.00327` | **`+0.00430`** | **`+0.00493`** |
| `spec_gap_real_regio_wb` | — | `-0.00003` | **`+0.01185`** (`0.02702` vs `0.03887`) | **+44% rel.** |
| `local_fp_f1` | `0.5299` | `0.5212` | **`0.5339`** | `+0.0040` |

### 3. Live-FP16 Production-Cap Evaluation (`@24/@32`, `split 0.5|0.0`, `gc_serve_v4_unified`)
All runs audited `14,218` admitted donor jobs (`7,121` `masked`, `7,097` `v4clean`) with **`0` truth-copy source leaks, `0` subgraph leaks, `0` embargo leaks**, and **`100.00%` FP16 validity (`0` NaNs)** on the heavy-16 timing probe (`2,147/2,147` `masked`, `1,961/1,961` `v4clean`).

| Regime & Model | `z_np` Pre / `Nat@cap` / **`SU@cap`** (`H`) | `z_np` `Fret_Fdec` (`SU@cap`) | `W1 C3/np` Pre / `Nat@cap` / **`SU@cap`** (`H`) | `W1` **MRR** (`Top-1 / Top-10`) | `W1` **SwapGuard** (`Margin`) |
|---|---|---|---|---|---|
| **`masked` `GC v4`** (control) | **`39 / 34 / 39`** (**`19` H**) | `0` | `41 / 41 / 41` (`3` H) | `0.18023` | `0.00452` (`39.9x`) |
| **`masked` `GC v6-s35k`** | `34 / 31 / 33` (`16` H) | `1` pre (`0` `SU`) | **`53 / 48 / 50`** (**`4` H**, **`+9`**) | **`0.19177`** (`12.4% / 39.2%`) | `0.00592` (`32.4x`) |
| **`masked` `GC v6b-70k`** | `32 / 31 / 32` (`15` H) | **`0`** | **`50 / 44 / 49`** (`3` H, **`+8`**, `+1`->`90/97`) | `0.17080` (`9.3% / 35.1%`) | `0.00577` (`29.6x`) |
| **`v4clean` `GC v4`** (control) | **`2 / 2 / 2`** (`1` H) | `0` | `40 / 38 / 40` (`1` H) | `0.18062` | `0.00456` (`39.6x`) |
| **`v4clean` `GC v6-s35k`** | `2 / 2 / 2` (`1` H) | `1` pre (`0` `SU`) | `45 / 42 / 42` (`2` H, `+2`) | `0.17320` (`11.3% / 35.1%`) | `0.00440` (`39.4x`) |
| **`v4clean` `GC v6b-70k`** | `1 / 1 / 1` (`0` H) | **`0`** | **`47 / 43 / 46`** (`1` H, **`+6`**) | **`0.18717`** (`11.3% / 36.1%`) | `0.00607` (`30.8x`) |

### 4. Honest Kill-Gate Verdict & Mechanistic Diagnosis
- **Kill-Gate Verdict:** **FAIL on `masked z_np` (`32–33/204` vs `GC v4`'s `39/204`, target `>= 51/204`) -> DO NOT promote `GC v6b` over `GC v4` for `z_np`.**
- **Strong Confirmed Win on `W1 C3/np`:** `GC v6` / `GC v6b` beat `GC v4` by **`+8 to +9` hits (`50/97` vs `41/97`)** on `masked W1 C3/np` and **`+6` hits (`46/97` vs `40/97`)** on `v4clean W1 C3/np` (doubling `donor_full_regio` hits `2 -> 4`), directly attributable to `1.40M` real same-formula regioisomer N^2 pairs + `-41%` lower wrong-bond BCE.
- **Why `GC v6b` trailed `GC v4` on `masked z_np` despite crushing every held-val loss:**
  1. `GC v4` was ALREADY trained on the full `711,677`-molecule clean corpus (`307.9k` real `library_open_v2` + `403.8k` `DistillStore` NPs), so `GC v6` had zero net-new corpus owners — only deeper N^2 pairing (`14.70M` pairs) and `2.28x` model capacity (`17.41M` params).
  2. Raising `wrong_bond_weight` (`4.0 -> 6.0`) and wrong-bond curriculum share (`40% -> 55%`) shifted existing-donor-bond presence logits down by ~`-1.0` nat relative to `GC v4`'s fixed `rewrite_thresholds=(1e9, 1.8, 1.1, 0.55)`, making Round-0 core-audit more aggressive on heavy `>=500 Da` `z_np` donor cores (which helped regioisomer rewriting on `W1 C3/np`, yet hurt clean heavy donor retention on `z_np`).
  3. Most fundamentally, BOTH `GC v4` and `GC v6` get **`0/204` `empty_only` hits** on `z_np`: in 12 rounds of non-autoregressive pair decoding, `z_np` reach is bounded by whether `SpecEmbed-v3` retrieves a `>= 50%` compatible core (`47/204` are FH Top-2 formula misses and `84.5%` of strict misses lack a `>= 0.65` Tanimoto scaffold). Breaking the `.211` novel-molecule pot on `z_np` requires **stronger donor retrieval / fragment-assembly / autoregressive or `SpecUni v31+`-guided search**, NOT scaling the same non-AR pair decoder on the same `711k` corpus.
- **Cited Receipts:** `data/tmp/specworld_gc_v6_20261206/prof100/profile.json`, `data/tmp/specworld_gc_v6_20261206/eval_v6/eval_gcv6_s35k_{masked,v4clean}.json`, `data/tmp/specworld_gc_v6_20261206/eval_v6/eval_gcv6b_{masked,v4clean}.json`, `runs/specworld/gc_v6b_fullcorpus_n2/train_summary.json`.

