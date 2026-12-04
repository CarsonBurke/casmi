---
date: 2026-12-04
line: modular-np
arm: v2-clean-and-donor-retriever
status: completed
topics:
  - generation
  - c3-absent-truth
  - np-chemistry
  - retrieval-recall
  - shortcut-leakage
  - metric-key
  - speed
  - architecture
result: "PART 1 (All 8 Codex-Retainer 394d22ad bugs fixed in src/casmi/generate/modular_np.py: 2 P1 + 6 P2, 12/12 pytest, ruff clean; mlq 32171): Strictly leak-free V4-clean (95,539-key embargo, tautomer-safe, hydro-parent-safe) blind @32 baseline = envnp_250 33/250 (13.2%, heavy 13/46=28.3%), W1 C3/np 12/97 (12.4%, heavy 3/15=20.0%), z_np 3/204 (1.5%, heavy 1/96); masked-truth Kaggle-DB regime = envnp_250 46/250 (18.4%, heavy 17/46=37.0%, 0.63m/400q), W1 C3/np 16/97 (16.5%, heavy 4/15=26.7%), z_np 3/204 (1.5%, heavy 0/96). PART 2 (Self-supervised V4-clean Conjugate-MS2 -> Free-Donor Retriever, 8.18M PeakTransformer+ResMLP, 470,441 V4-clean pairs from 171k real lib_v2 + 241k distill_coconut_lotus_fwd5_v4clean timsTOF, v4_overlap=0, step 12.5k EMA best.pt [86.7% real_nuc R@64 on 255k gallery]; mlq 32166/32176/32228): GO-GATE CLEAR PASS — Gate-1 free-donor recall jumps vs SpecEmbed-v2 (0/12 L1, 1/36 L2 on z_np) to envnp_250 L1 R@128=49.3% (v4clean) / 54.5% (masked), FC@4=65.7%/69.3%, L2 any@128=87.5%, FC_N@4=89.6%/86.3%, and z_np L2 FC_N@4=16/36 (44.4% v4clean) / 20/41 (48.8% masked); Gate-2 blind @32 jumps +48.5% rel on v4clean envnp_250 (33->49/250 [19.6%], heavy 13->17/46 [37.0%]), +58.3% rel on v4clean W1 C3/np (12->19/97 [19.6%], heavy 3->4/15 [26.7%]), +37.0% rel on masked envnp_250 (46->63/250 [25.2%], heavy 17->20/46 [43.5%]), +37.5% rel on masked W1 C3/np (16->22/97 [22.7%], heavy 4->5/15 [33.3%]), and masked z_np 3->4/204 (k8: 1->3, heavy 0->1/96; v4clean z_np k8: 0->2, k32: 3/204) at 1.046 GiB peak VRAM and 0.55-0.93 min/400q serving (gpu+asm)."
---

## 2026-12-04: v2-clean-and-donor-retriever (modular-np)

### Prior Evidence Checked (`casmi.records find modular`)
- `docs/experiments/2026-12-03_c3_modular-np-assembler.md` & `docs/ideas/parts-not-wholes.md`: Initial `src/casmi/generate/modular_np.py` proved real `timsTOF` NPs (`envnp_250`) have a `43.6%` (`69.6%` `>= 500 Da`) modular ceiling and blind CPU assembly hit `48/250` (`19.2%`), `17/97` (`17.5%`) on `W1 C3/np`, and `3/204` (`1.5%`) on `z_np`, while `SpecEmbed-v2` recalled only `0/12` L1 free cores and `1/36` L2 halves on `z_np`.
- Codex-Retainer audit (`394d22ad`) identified 8 concrete bugs (2 P1 + 6 P2) in `src/casmi/generate/modular_np.py` requiring remediation and an honest re-measurement before advancing to learned donor retrieval.

### Question & Design
1. **Part 1 (Audit Remediation & Honest Leak-Free Baseline):**
   - Fix all 8 verified bugs in `src/casmi/generate/modular_np.py`:
     - **P1-1:** Require verified V4 embargo (`load_v4_embargo_keys`, `95,539` keys, zero H2) for `v4_clean=True` and enforce it against BOTH raw `ik14` AND cached canonical `metric_key` BEFORE indexing library/DB structures or deriving hydrolysis parts.
     - **P1-2:** Filter donors by canonical `metric_key` (catching keto-enol tautomers) and retain distinct parent `metric_key` sets on hydrolysis parts (`hydro_min_parents=2`), dropping parts whose remaining non-excluded parents fall below 2 and recomputing effective priors dynamically.
     - **P2-1:** Use shared `casmi.aligned.analog_store` carrier mapping so CSR slot 2 (`pos_K`) stays positive and only slot 3 (`neg_H`) enters negative retrieval/cosine.
     - **P2-2:** Track `(score, polarity, matched_mz)` in `_cleavage_evidence_peaks` / `_resolve_pair_cleavage_support` and require distinct observed peaks before awarding the two-piece complementary bonus (and never double-count one shared peak).
     - **P2-3:** Separate lane-quota accounting from global max-score representative selection per admitted `metric_key` in `_merge_lane_candidates`.
     - **P2-4:** Replace shared `SpectralDonorIndex._score_buf` with `threading.local()` buffers and lock-guard lazy caches.
     - **P2-5:** Sort hydrolysis parts deterministically by `(-n_parents, psmi)` before applying the 20,000-part cutoff.
     - **P2-6:** Fail fast (`FileNotFoundError`) on missing required assets unless explicit `allow_degraded=True`.
   - Add targeted unit tests for all 8 fixes in `tests/test_modular_np.py` and re-measure strictly leak-free blind (`FormulaHead ±20ppm`) and oracle baselines under BOTH `v4_clean=True` and masked-truth `v4_clean=False` (production Kaggle DB regime).
2. **Part 2 (Self-Supervised Conjugate-MS2 -> Free-Donor Retriever):**
   - `80%` of valid free NP donors have no reference MS/MS spectrum, so whole-spectrum retrieval (`SpecEmbed-v2`) cannot reach them. Build a strictly V4-clean self-supervised cross-modal dataset (`scripts/modular_np/build_retriever_dataset.py`, `v4_overlap=0` on every parent, electrophile, and nucleophile) from real HR `library_open_v2` conjugates (`171,365` owners, `129,162` conjugates, `578,252` real HR scans) PLUS simulated dual-pol `20/40/60 eV` `timsTOF` spectra from `data/cache/distill_coconut_lotus_fwd5_v4clean/` (`240,516` owners, `185,387` conjugates), totaling `470,441` strictly V4-clean `(conjugate_spectrum -> free_E, free_N)` pairs (`465,809` 1-step hydrolysis, `1,489` 2-step cascade, `3,143` O-demethylation/desulfation) with `5,028` disjoint validation owners.
   - Train `ConjugateDonorRetriever` (`src/casmi/generate/donor_retriever.py`, `8.18M` params): 4-layer Pre-Norm PeakTransformer (`d=256`, `8` heads, sinusoidal `m/z` + neutral-loss + intensity + polarity encoding) with 3-query PMA producing role-separated unit embeddings `(z_whole, z_elec, z_nuc)` paired with a 3-block ResMLP `DonorMolEncoder` over packed Morgan2-2048 + formula + mass + reactive role bitmask, trained with multi-positive InfoNCE over static-padded `pool=2560` including hard same-formula isomer negatives (`scripts/modular_np/train_donor_retriever.py`).
   - Integrate `DonorEmbeddingBank` (FP16 precomputed over all `1.6M` donors, `889–900 MB`, GPU encode `< 2s`) into Lane 1 (`lane1_retriever` + core reranking) and Lane 2 (`lane2_retriever` + symmetric zero-double-counting pair scoring + cleavage/partner reranking), plus fast deferred `metric_key` batching (`finalize_batch_candidates`) and `O(1)` `complement_target_vec` pre-filtering in `lookup_mass_window`.

### Pre-Run Predictions & Compute / Memory Accounting
- **Part-1 baseline (`mlq 32171`):** Predicted `~5–6 GB` peak anon, `~10–12m` across both regimes; `v4_clean=True` expected lower than old un-embargoed numbers (`~30–38/250` on `envnp_250`), `masked` close to `~45–48/250`. Measured: `anon_peak=5.70 GB`, `cpu_s=729.8s`, exit 0.
- **Part-2 dataset build (`mlq 32166`):** Predicted `< 4 GB` anon, `~2–3 min`. Measured: `129.3s` wall, `400.4s` CPU, `anon_peak=3.52 GB`, `v4_overlap=0`.
- **Part-2 retriever training (`mlq 32176`, RTX 5090):** Predicted `~15 min` GPU, `< 4 GB` anon, `< 5 GiB` VRAM, real-val `R@64 >= 0.80`. Measured: `12,500` EMA best checkpoint (`runs/modular_np/donor_retriever_v1/best.pt`, `63 MB`), `anon_peak=2.9 GB`, `~448 W` co-scheduled on 5090; disjoint 255k-gallery validation hit `real_nuc R@1/16/32/64 = 0.285/0.720/0.796/0.867`, `real_elec R@64 = 0.889`, `distill_nuc R@64 = 0.901`, `distill_elec R@64 = 0.938` (hit 15m wall cap around step 13.5k while still climbing).
- **Part-2 full GO-gate eval (`mlq 32228`, RTX 5090 + 4 CPUs):** Predicted `~15–20 min` across both regimes, `~5–7 GB` anon, `< 3 GiB` VRAM; target clear jump on `envnp_250` & `W1 C3/np`, non-regression / gain on `z_np`, serving `<= 1.5 min / 400q`. Measured: exit 0 in `21m 48s`, `anon_peak=6.91 GB`, `peak_vram=1.046 GiB`, `cpu_s=2869.6s`.

### Compliance
ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO sealed `H2` access, verified `95,539`-key V4 embargo (`v4_overlap=0` on dataset and `v4_clean=True` index), canonical tautomer `metric_key` & hydrolysis-parent exclusion on every query.

### Measured Results (2026-12-04)

Cited receipts:
- `data/tmp/modular_np_v2_20261204/part1_baseline.json` (`mlq 32171`)
- `data/tmp/modular_np_v2_20261204/retriever_data/manifest.json` (`mlq 32166`)
- `runs/modular_np/donor_retriever_v1/best.pt` (`mlq 32176`, step `12,500` EMA)
- `data/tmp/modular_np_v2_20261204/part2_retriever_eval.json` (`mlq 32228`)

#### 1. Gate-1 Blind Free-Donor Recall Over Full `1.6M` Donor Index (vs `SpecEmbed-v2` baseline `0/12` L1, `1/36` L2 on `z_np`)

| Regime | Panel | L1 Present | L1 Global `R@16/@32/@64/@128` | L1 Formula-Constrained `@1 / @4` | L2 Present | L2 Any `R@16/@32/@64/@128` | L2 Both `@64` | L2 `FC_N @1 / @4` |
|---|---|---:|---|---:|---:|---|---:|---:|
| `v4clean` | `envnp_250` | `67` | `21 / 28 / 30 / 33` (`49.3%`) | `23 / 44` (`65.7%`) | `48` | `34 / 37 / 40 / 42` (`87.5%`) | `24` (`50.0%`) | `32 / 43` (`89.6%`) |
| `v4clean` | `W1 C3/np` | `31` | `9 / 12 / 14 / 16` (`51.6%`) | `12 / 19` (`61.3%`) | `21` | `15 / 16 / 17 / 18` (`85.7%`) | `10` (`47.6%`) | `13 / 18` (`85.7%`) |
| `v4clean` | `z_np` | `3` | `0 / 0 / 0 / 0` | `1 / 2` (`66.7%`) | `36` | `0 / 0 / 0 / 2` (`5.6%`) | `0` | **`6 / 16` (`44.4%`)** |
| `masked` | `envnp_250` | `101` | `42 / 50 / 53 / 55` (`54.5%`) | `39 / 70` (`69.3%`) | `80` | `61 / 65 / 67 / 70` (`87.5%`) | `46` (`57.5%`) | `51 / 69` (`86.3%`) |
| `masked` | `W1 C3/np` | `41` | `16 / 20 / 23 / 24` (`58.5%`) | `17 / 29` (`70.7%`) | `29` | `22 / 23 / 24 / 25` (`86.2%`) | `18` (`62.1%`) | `18 / 26` (`89.7%`) |
| `masked` | `z_np` | `4` | `0 / 0 / 0 / 0` | `1 / 2` (`50.0%`) | `41` | `0 / 0 / 0 / 3` (`7.3%`) | `0` | **`8 / 20` (`48.8%`)** |

#### 2. Gate-2 End-to-End Strictly Blind (`FormulaHead ±20ppm`) Assembly Hit Rate (`<= 32` Unique `metric_key`s)

| Regime | Panel | Part-1 Fixed Baseline (`@8 / @16 / @32`, heavy) | **Part-2 + Retriever (`@8 / @16 / @32`, heavy)** | Net Delta (`@32`, heavy) | Gained / Lost | Oracle `@32` |
|---|---|---|---:|---:|---:|---:|
| **`v4clean`** | `envnp_250` (`250q`, `46` heavy) | `18 / 22 / 33` (`13.2%`), `13/46` (`28.3%`) | **`23 / 31 / 49` (`19.6%`), `17/46` (`37.0%`)** | **`+16` (`+48.5%` rel), `+4` heavy** | `+18 / -2` | `49/250` (`19.6%`) |
| **`v4clean`** | `W1 C3/np` (`97q`, `15` heavy) | `7 / 8 / 12` (`12.4%`), `3/15` (`20.0%`) | **`8 / 13 / 19` (`19.6%`), `4/15` (`26.7%`)** | **`+7` (`+58.3%` rel), `+1` heavy** | `+9 / -2` | `19/97` (`19.6%`) |
| **`v4clean`** | `z_np` (`204q`, `96` heavy) | `0 / 2 / 3` (`1.5%`), `1/96` (`1.0%`) | **`2 / 3 / 3` (`1.5%`), `1/96` (`1.0%`)** | `0` (`k8: 0->2, k16: 2->3`) | `+0 / -0` | `3/204` (`1.5%`) |
| **`masked`** | `envnp_250` (`250q`, `46` heavy) | `26 / 31 / 46` (`18.4%`), `17/46` (`37.0%`) | **`35 / 43 / 63` (`25.2%`), `20/46` (`43.5%`)** | **`+17` (`+37.0%` rel), `+3` heavy** | `+20 / -3` | `64/250` (`25.6%`) |
| **`masked`** | `W1 C3/np` (`97q`, `15` heavy) | `9 / 11 / 16` (`16.5%`), `4/15` (`26.7%`) | **`11 / 16 / 22` (`22.7%`), `5/15` (`33.3%`)** | **`+6` (`+37.5%` rel), `+1` heavy** | `+8 / -2` | `22/97` (`22.7%`) |
| **`masked`** | `z_np` (`204q`, `96` heavy) | `1 / 3 / 3` (`1.5%`), `0/96` (`0.0%`) | **`3 / 4 / 4` (`2.0%`), `1/96` (`1.0%`)** | **`+1` (`+33.3%` rel), `+1` heavy** | `+1 / -0` | `4/204` (`2.0%`) |

- Lane hit attribution on `v4clean envnp_250` (`49` blind hits): `lane1_retriever=16`, `lane2_retriever=11` (**`27/49 = 55.1%` directly from the new cross-modal retriever**), `lane2_cleavage=11`, `lane2_analog=7`, `lane1_analog=3`, `lane1_nl=1`. On `masked envnp_250` (`63` blind hits): `lane1_retriever=19`, `lane2_retriever=15` (**`34/63 = 54.0%`**), `lane2_cleavage=17`, `lane2_analog=9`, `lane1_analog=3`.

#### 3. Gate-3 Serving Latency & Speed Findings (4 CPUs + GPU, Production `masked` Regime)
- **Root-cause profiling (`cProfile` + GIL test):** RDKit `TautomerEnumerator.Canonicalize()` costs `46.8 ms/mol` on heavy NPs (`>= 500 Da`) and **holds the Python GIL** (`0.98x` scaling on 4 threads), whereas `MolToInchiKey` is `0.27 ms/mol` (`173x` faster). Moving `metric_key` out of inner `couple_donors`/`enumerate_tailoring_products` into lazy `_merge_lane_candidates` + `forkserver` `finalize_batch_candidates` (checking `MetricKeys().held` first) plus `O(1)` `complement_target_vec` pre-filtering in `lookup_mass_window` (eliminating `~98.5%` of dead-end PubChem rows) dropped serving latency (`gpu + asm`, without offline eval `metric_key` canonicalization) to:
  - `masked envnp_250`: `gpu=0.39s + asm=20.19s = 20.58s` -> **`0.55 min / 400q`** (`82 ms/q`); full with offline `metric_key`: `66.71s` (`1.78 min / 400q`).
  - `masked z_np` (heavy NPs): `gpu=0.30s + asm=28.21s = 28.51s` -> **`0.93 min / 400q`** (`140 ms/q`); full with offline `metric_key`: `128.42s` (`4.20 min / 400q`).
  - Peak GPU VRAM: **`1.046 GiB`** (`FP16` bank `889–900 MB` chunked `262k` rows/step -> trivially fits `2xT4`).

### Analysis & Open Bottlenecks
1. **Why `envnp_250` and `W1 C3/np` jumped +37% to +58% relative:** `ConjugateDonorRetriever` unlocks the `~80%` of free NP cores and building blocks that have NO reference MS/MS spectrum (`49–59%` global L1 `R@128`, `86–88%` global L2 `any@128`, `86–90%` formula-constrained `FC_N@4`).
2. **Why `z_np` remains capped at `3–4/204` despite `44–49%` `FC_N@4`:**
   - First, fixing P1-1/P1-2 revealed only `3` (`v4clean`) / `4` (`masked`) `z_np` L1 cores exist in the `1.6M` donor index (the remaining `~80%` of `z_np` are novel multi-ring/peptide/lipopeptide scaffolds absent from open NP catalogues).
   - Second, among the `36–41` present `z_np` L2 pairs, global `R@128` is `2–3/36–41` because `z_np` fragments are out-of-distribution relative to `library_open_v2 + COCONUT/LOTUS`, yet once a cleavage anchor fixes the complementary formula, the retriever already ranks the true `N` half top-4 in `44.4–48.8%` of cases — meaning improving `z_np` cleavage-peak anchor recall and/or extending training to full 25k steps with cosine annealing + `z_np`-like oligopeptide/lipopeptide synthetic conjugates is the next clean lever.
3. **Why `best.pt` is not yet fully converged:** Training hit the 15m wall cap at step ~13.5k (`best.pt` at 12.5k, `select_score` still monotonically rising `0.638 -> 0.753 -> 0.791 -> 0.818 -> 0.827`); a short cosine-annealed finish (25k steps) plus wiring the `<= 32` retriever-guided modular candidates into the `v13` downstream ranker/judge are immediate follow-ups.
