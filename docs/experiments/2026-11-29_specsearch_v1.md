---
date: 2026-11-29
line: specsearch
arm: v1
status: completed
result: "Phase 1 z_np diagnosis (193 clean V5 K48 misses): (Q1) full V4-embargoed COCONUT+LOTUS (437,759) reaches med Tanimoto .463 (>=.50 40.9%, >=.65 6.7%, >=.80 0.5%, med MCS .448, med rem 16 atoms; union w/ 236k lib + SF PubChem >=.65 only 15.5%); (Q2) top-32 spectral analogs recover 11/13 of lib >=.65 ceiling & V4-embargoed SF DB recovers 12/12 of SF PubChem >=.65 ceiling, while cross-formula Spec2FP v2 Morgan-2 over 437k COCONUT+LOTUS gets only 1.9-3.1% >=.50; (Q3) 43.7% of V5 512 draws fail syntax/formula, but truth suffers -18.49 nats teacher-forced log q collapse vs best decoy (0% top-1), while Forward-v4.0+absent-peak (bilat_log) lifts MRR@17 .4707->.5001 (top-1 33.3%, decoy Tanimoto Spearman rho +.290..+.389) yet 66.7% of misses still have a top-16 decoy beating truth, confirming Goodhart risk. Phase 2 GPU training held per priority update."
topics: c3-absent-truth, generation, retrieval-recall, forward-model, writer, np-chemistry, editsearch-guided
scratch: data/tmp/specsearch_20261129
---

## 2026-11-29 · Phase 1 Diagnostic Registration (Before Running)

### Context & Prior Findings Checked (`casmi.records find`)
- `2026-11-29_absent-coverage_local-catalogues.md`: 0/467 timsTOF PubChem-absent truths exist in any allowed catalogue (COCONUT/LOTUS/ChEBI/MassSpecGym/etc.); genuinely absent truths must be constructed/generated.
- `2026-11-28_ideate-reach_raw-draw-frontier.md` & `2026-11-28_ideate-reach_far-loss-attribution.md`: Clean Writer V5 on `z_np` (204 queries) gets exact formula in prompt routes for ~81%, but raw exact reach is only 7/9/14/15 at 64/128/256/512 draws (11/204 issued at K48, 6/204 at K16).
- `2026-11-28_ideate-reach_admitted-np-support.md`: Excluded shared Murcko scaffolds from 320k measured-free NP prior rows and checked top-4 Morgan donors (only 2/193 within <=6 edits). Does NOT measure the full admitted COCONUT/LOTUS/PubChem scaffold ceiling (keeping non-embargoed shared scaffolds!) or bi-encoder retrieval recall into top-32 seeds or `Forward-v4.0` fitness ranking over Writer V5 decoys.
- `2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md`: Zero-exposure `Forward-v4.0` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`) is the flagship forward model (W1 NP 63.64%, NP500 K128 .5965, perm .0959).

### Scope & Strict Zero-Exposure Contract
- Panel: 204 `z_np` queries (`data/tmp/c3_search_20261124/inputs/truths.parquet` + `queries.parquet`) and clean Writer V5 `offers-512.parquet` / raw draws (`data/tmp/np_denovo_20261128/{issue,clean-decode}-clean-grouped/z_np/`).
- Strict V4 zero-exposure copy closure: H2 (`data/splits/h2_frozen_20261127/`) strictly sealed. Exclude all V4 forbidden keys (`data/tmp/writer_v5_v4_20261128/roles-fit/forbidden_keys.npy`, plus all `z_np`, `NP500`, `H1`, `W1` truth keys) from every admitted catalogue bank before measuring ceilings or retrieval.

### Phase 1 Questions & Falsifiable Predictions
1. **Q1 — Nearest Admitted Catalogue Scaffold Ceiling (193 clean V5 K48 misses & all 204 `z_np`):**
   - Measure max Morgan-2 (2048-bit) Tanimoto and exact RDKit MCS heavy-atom fraction (`n_mcs / n_truth`) against:
     (a) Admitted COCONUT+LOTUS (`IsomerStore` `(flags & 6) != 0`, excluding V4 forbidden keys);
     (b) Admitted clean measured library donors (`roles-fit/analog`, 236,187 donors);
     (c) Writer V5's 4 actually-retrieved spectral-cosine donors (`donors.parquet`);
     (d) Admitted annotated PubChem (`(flags & 30) != 0`, excluding V4 forbidden keys) and same-formula PubChem isomers;
     (e) Writer V5's own top-48 offers (`offers-512.parquet`).
   - **Prediction Q1:** Admitted COCONUT+LOTUS holds close scaffolds (`Tanimoto >= 0.50` on 55–75% of 193 misses, `>= 0.65` on 30–45%, `>= 0.80` on 10–20%, and `MCS_frac >= 0.70` on >=50%), whereas Writer V5's 4 spectral-cosine donors reach `Tanimoto >= 0.65` on <15% of misses (large retrieval gap).
2. **Q2 — Retrieval Recall into Top-32 Seeds on `z_np`:**
   - Measure max Morgan-2 Tanimoto and MCS fraction in top-32 seeds retrieved by:
     (a) Spectral-cosine library search (`roles-fit/analog`, top-4 vs top-32);
     (b) `Spec2FP v2` (`data/tmp/spec2fp_20261124/v2-fit/model.pt`) scoring admitted COCONUT/LOTUS via `spec2fp-morgan1-1024-maccs167`;
     (c) `Stage1-BiEnc-v1` (`runs/treecross/stage1-bienc-v1/ema_fixed.pt`) encoding `z_np` spectra vs admitted COCONUT/LOTUS (within ±100 Da / full NP bank).
   - **Prediction Q2:** Top-32 spectral-cosine adds +5–10 pp at `Tanimoto >= 0.65` over top-4; `Spec2FP v2` / `Stage1-BiEnc-v1` over full COCONUT+LOTUS lifts `Tanimoto >= 0.50` recall by +10–25 pp over Writer V5's 4 spectral analogs by accessing unmeasured NPs.
3. **Q3 — Writer V5 512-Draw Anatomy, Teacher-Forced `log q(truth | S, f)`, and `Forward-v4.0` + Absent-Peak Oracle Check:**
   - **Q3A (512-draw breakdown):** Mutually exclusive audit of all 103,936 completed `z_np` draws: syntax/valence fail, valid SMILES wrong formula vs prompt, wrong prompt formula route, duplicate metric key on truth formula, unique right-formula miss, exact truth hit.
     - *Prediction Q3A:* 25–35% syntax/valence fail, 20–30% wrong formula vs prompt, 15–25% wrong prompt route, 15–25% duplicate key on right formula, leaving 10–20% unique right-formula draws.
   - **Q3B (Teacher-forced `log q`):** On `z_np` queries with spectra, evaluate clean `Writer V5` (`data/tmp/writer_v5_v4_20261128/fit/best.pt`) teacher-forced conditional `log q(truth | S, f)`, formula-prior `log p(truth | f)`, and PMI vs top-16 generated decoys.
     - *Prediction Q3B:* Median `log q(truth) - max(decoy) <= -8 nats` on misses (probability mass collapse, not mere sampling tail noise).
   - **Q3C (`Forward-v4.0` + Absent-Peak Oracle Check):** Run frozen `Forward-v4.0` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`) on all 203 spectral `z_np` queries x `(1 truth + top-16 Writer V5 offers)` (~3,400 `(mol, query)` pairs). Measure truth rank / MRR@17 / Top-1 win rate under raw `spec_ll`, `explained_tic`, and absent-peak bilateral score (penalizing bright predicted peaks absent from measured spectrum), PLUS per-query `Spearman rho(fwd_score, tanimoto_to_truth)` across Writer V5's decoys.
     - *Prediction Q3C:* `Forward-v4.0` (+ absent-peak) ranks `z_np` truth #1 over top-16 Writer V5 decoys on 45–65% of misses (MRR@17 >= 0.60) and shows positive Tanimoto gradient (`median Spearman rho >= +0.20`) across generated decoys, qualifying it as a fast GPU search oracle.

### Analytic Compute Minimums & Resource Declarations (Phase 1)
- **Step 1A (CPU, Q1 + Q3A):**
  - Minimum work: read ~550k COCONUT+LOTUS + 236k donor packed uint64 FPs (~200 MB) from `IsomerStore`, run parallel popcount Tanimoto for 204 queries (~1.5e8 uint64 dot ops -> <3 CPU-s), run RDKit MCS on 204x4 nearest pairs (~5 CPU-s), parse/formula-check ~40k unique raw Writer V5 SMILES (~15 CPU-s).
  - Floor: ~25 CPU-s, ~1.0 GiB anon.
  - Forecast: 40–120 CPU-s, 1.5–2.5 GiB anon. Declaration: `cpujob --mem 4G --threads 4 --name specsearch-p1-cpu` (zero GPU).
- **Step 1B (GPU, Q2 + Q3B + Q3C):**
  - Minimum work:
    - Q3C (`Forward-v4.0` on ~3,450 `(mol, query)` pairs, ~4,800 `(mol, scan)` pairs): ~50 batches of ~100 mols -> ~3–6 GPU-s warm.
    - Q3B (`Writer V5` teacher-forced on 203 queries x 17 SMILES = 3,451 sequences): ~30 batches -> ~2–4 GPU-s warm.
    - Q2 (`Spec2FP v2` on 203 queries -> 1,191-bit dot against ~391k COCONUT/LOTUS FPs; `Stage1-BiEnc-v1` on 203 queries + candidate NP pool): ~5–20 GPU-s warm.
  - Floor: ~20 GPU-s, ~2.5 GiB host, ~4 GiB VRAM.
  - Forecast: 60–180 wall-s including graph/fragment lookup & eager/compiled forward passes, 3–5 GiB anon, 5–8 GiB VRAM. Declaration: `mlq submit --priority 2 ... gpuscope --mem 7G --vram 10 --time-limit 600`.


## 2026-11-29 · Phase 1 Diagnostic Results (Phase 2 GPU Training Held per Priority Update)

### Execution & Resource Receipts
- **CPU Q1 + Q3A (`scripts/specsearch/p1_cpu_diag.py`, mlq job `30587`):** succeeded in `250.4 s` wall (`248.48` scoped CPU-s, `1.69 GiB` peak anon / `4.76 GiB` w/ page cache of `5 GiB` declared, zero GPU). Initial run `30580` populated shared `metric_keys` cache and caught an `IsomerStore.rows_of` -> `IsomerStore.group(formula)` bug (fixed before `30587`). Receipts: `data/tmp/specsearch_20261129/p1_q1_q3a.json`, `p1_q1_per_query.parquet`.
- **GPU Q3C Forward-v4.0 (`scripts/specsearch/p1_gpu_diag.py`, mlq job `30585`/`30586`):** Forward-v4.0 scored `3,236` valid `(mol, query)` units (`3,404` distinct SMILES across 195 scorable queries; 190 with both truth and decoys) in `65.63 s` GPU (`2.3 GiB` peak anon, `2.9 GiB` VRAM), writing `p1_q3c_forward_scores.parquet`. Job `30586` was cancelled after GPU scoring finished when its CPU RDKit MCS atom-loop stalled; MCS was removed from the GPU lease.
- **GPU Q3B Writer V5 TF + Q2 Spec2FP v2 (`scripts/specsearch/p1_gpu_diag.py`, mlq job `30599`):** succeeded in `~24 s` wall (`18.78` CPU-s, `2.23 GiB` peak anon, `1.69 GiB` peak CUDA of `4 GiB / 4 GiB` declared). Caught and fixed a byte-endianness mismatch when unpacking `IsomerStore.fp` (`bitorder="big"` verified 100/100 bit match vs `spec2fp` `fingerprint.npy`). Receipts: `data/tmp/specsearch_20261129/p1_gpu_diag.json`, `p1_q3b_writer_tf.parquet`, `p1_q2_spec2fp_top32_coconut.npz`.

### Q1 — Nearest Admitted Catalogue Scaffold Ceiling (193 Clean V5 K48 Misses; Strict V4 Embargo = 80,833 Forbidden Keys)

| Admitted Bank (strict V4 zero-exposure) | Med Tan | Mean Tan | >=0.50 | >=0.65 | >=0.80 | Med MCS | MCS >=0.70 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Writer V5 4 spectral donors (`donors[:4]`) | 0.256 | 0.281 | 18 (9.3%) | 5 (2.6%) | 2 (1.0%) | 0.368 | 27 (14.0%) |
| Spectral top-16 donors (`donors[:16]`) | 0.301 | 0.317 | 28 (14.5%) | 7 (3.6%) | 2 (1.0%) | — | — |
| Admitted PubChem same-formula (`IsomerStore.group`) | 0.329 | 0.359 | 35 (18.1%) | 12 (6.2%) | 3 (1.6%) | — | — |
| Clean measured library (236,187 donors) | 0.452 | 0.459 | 65 (33.7%) | 13 (6.7%) | 3 (1.6%) | 0.463 | 40 (20.7%) |
| Admitted COCONUT+LOTUS (437,759 rows) | 0.463 | 0.476 | 79 (40.9%) | 13 (6.7%) | 1 (0.5%) | 0.448 | 41 (21.2%) |
| **Union of all 3 admitted catalogues** | **0.500** | **0.525** | **102 (52.8%)** | **30 (15.5%)** | **6 (3.1%)** | — | — |
| Writer V5 own K16 offers | 0.326 | 0.356 | 36 (18.7%) | 10 (5.2%) | 3 (1.6%) | — | — |
| Writer V5 own K48 offers | 0.370 | 0.389 | 45 (23.3%) | 16 (8.3%) | 4 (2.1%) | 0.424 | 39 (20.2%) |

- **Prediction Q1 falsified on closeness ceiling:** Even without excluding shared Murcko scaffolds, 84.5% of `z_np` misses have NO scaffold >=0.65 Tanimoto across ALL admitted catalogues combined (96.9% have none >=0.80). Median remaining atoms outside the COCONUT+LOTUS MCS is **16.0 heavy atoms** (`<=6` on only `31/193 = 16.1%`, `<=10` on `54/193 = 28.0%`). Writer V5's own K48 offers already surpass the COCONUT+LOTUS oracle ceiling at `>=0.65` (`16` vs `13`) and `>=0.80` (`4` vs `1`). A retrieval gap exists at `>=0.50` (`63/193` misses have COCONUT+LOTUS `>=0.50` while `w4 < 0.50`), but local decoration of retrieved scaffolds faces a hard ~15–20% ceiling even with an oracle retriever.

### Q2 — Retrieval Recall into Top-32 Seeds on `z_np` Misses
- **Top-32 spectral analogs (`c3_search/inputs/analogs.parquet`):** `analog_any` top-32 gets med `0.302`, `>=0.50`: **37/193 (19.2%)**, `>=0.65`: **11/193 (5.7%)** (recovering 11/13 of the 236k measured-library `>=0.65` ceiling); `analog_delta` (mass-shifted) top-32 gets med `0.306`, `>=0.50`: **35/193 (18.1%)**, `>=0.65`: **9/193 (4.7%)**.
- **Top-32 same-formula DB (`c3_search/inputs/db.parquet`, V4-embargoed):** med `0.259`, `>=0.50`: **33/193 (17.1%)**, `>=0.65`: **12/193 (6.2%)** — recovering **12/12 (100%)** of the same-formula PubChem `>=0.65` ceiling.
- **Cross-formula `Spec2FP v2` over ALL 437,759 admitted COCONUT+LOTUS (Morgan-2 2048-bit block, `3.35 ms/query`, `n=160` matched misses):**
  - Unrestricted `post_tanimoto` top-32: med `0.195`, `>=0.50`: **3/160 (1.9%)**, `>=0.65`: **1/160 (0.6%)** (`top-128`: `7/160 = 4.4%`).
  - Mass-windowed `±30 Da` `post_tanimoto` top-32: med `0.206`, `>=0.50`: **5/160 (3.1%)**, `>=0.65`: **1/160 (0.6%)** — far below matched spectral `w16` (`22/160 = 13.8% >=0.50`) and Writer V5 K48 (`41/160 = 25.6%`).
  - **Prediction Q2 falsified:** `Spec2FP v2` (trained on same-formula contrastive lists) does not transfer to cross-formula scaffold retrieval over unmeasured COCONUT+LOTUS.

### Q3 — Writer V5 512-Draw Anatomy, Teacher-Forced `log q`, and `Forward-v4.0` + Absent-Peak Oracle Check

- **Q3A — Exact 512-Draw Breakdown (`103,936` completed draws, `95,312` distinct decoded SMILES, `0` incomplete):**
  - Invalid SMILES (parse/valence fail): **21,888 (21.06%)**
  - Valid SMILES, wrong formula vs prompt: **23,576 (22.68%)** -> **43.74% wasted on syntax + formula violations**
  - Wrong prompt formula route (routes 2/3 != truth formula): **28,123 (27.06%)** (`26,749` unique + `1,374` dup; truth formula present in prompts for **166/204 = 81.4%**)
  - Right formula, duplicate metric key: **6,908 (6.65%)**
  - Right formula, unique miss: **23,426 (22.54%)** (median **138.5** unique right-formula keys per routed query)
  - Right formula, exact truth hit: **15 (0.01%)** (`15/204` raw -> `11/204` K48 -> `8/204` K16).
- **Q3B — Clean Writer V5 Teacher-Forced `log q(truth | S, f)` & PMI (`154` misses & `11` hits with right-formula decoys; `0/203` truths exceed `max_len=162`):**
  - On `154` misses: median `truth log q` = **-23.76 nats** vs best generated decoy **-4.27 nats** (**median gap = -18.49 nats**, IQR `[-32.83, -12.04]`, **0.0% top-1**, MRR@17 = `0.1037`). Under `PMI = log q - log p`: median truth PMI = `+4.63` vs best decoy gap `-9.55 nats` (top-1 = `11.7%`, MRR = `0.2517`).
  - On `11` hits: median `truth log q` = `-6.42 nats`, `truth PMI` = `+19.67 nats`.
  - Parity check on `1,884` decoys vs served `gen_score`: `median(log_q - gen_score) = -0.240 nats` (confirming canonicalization/similarity alignment is two orders of magnitude smaller than the `-18.49 nat` deficit).
  - **Takeaway:** Grammar/formula masking alone (at most `~1.8x` valid draws) cannot close an `18.5-nat` (`~10^-8`) probability deficit.
- **Q3C — `Forward-v4.0` + Absent-Peak Oracle Check (`179` scorable misses vs all top-16 decoys; `147` misses vs same-formula top-16 decoys):**

| Scorer | Misses All Top-16 (`n=179`) Top-1 / Top-3 / MRR@17 | Misses Same-Formula Top-16 (`n=147`) Top-1 / Top-3 / MRR@17 | Decoy Tanimoto `Spearman rho` med (pos%) |
|---|---:|---:|---:|
| Writer V5 `log q` | — | 0.0% / 1.4% / 0.1041 | — |
| Writer V5 `PMI` | — | 12.2% / 19.7% / 0.2578 | — |
| `Forward-v4.0` `spec_ll` | 31.3% / 46.9% / 0.4439 | 30.6% / 53.1% / 0.4707 | +0.379 (78.1%) / SF +0.267 (67.1%) |
| `Forward-v4.0` `pred_matched_mass` | 24.6% / 45.8% / 0.4077 | 25.9% / 49.7% / 0.4361 | +0.318 (73.6%) / SF +0.165 (62.1%) |
| `Forward-v4.0` `bilat_05` (`ll - 0.5*absent`) | 32.4% / 48.0% / 0.4518 | 32.0% / 53.7% / 0.4800 | +0.386 (77.5%) / SF +0.278 (67.1%) |
| **`Forward-v4.0` `bilat_log` (`ll + log matched_mass`)** | **32.4% / 52.0% / 0.4673** | **33.3% / 58.5% / 0.5001** | **+0.372 (75.8%) / SF +0.290 (72.1%)** |
| Naive blend `bilat_log + 0.1*log_q` | — | 6.1% / 12.9% / 0.1893 | — |
| Naive blend `z(bilat_log) + 0.5*z(pmi)` | — | 23.8% / 44.2% / 0.4111 | — |

- **Prediction Q3C & Red-Team Synthesis:**
  1. `Forward-v4.0` + absent-peak (`bilat_log`) beats Writer V5 `log q` by **+0.396 MRR@17** (`0.5001` vs `0.1041`) and has a strong positive structural gradient across decoys (`Spearman rho = +0.290..+0.389`, positive on 72–79% of misses).
  2. **However**, prediction Q3C's 45–65% Top-1 target was **falsified**: even among just 16 Writer V5 decoys, **66.7% of same-formula `z_np` misses (98/147)** already have a decoy outscoring the ground truth under `Forward-v4.0 + absent-peak` (median margin `-0.191 nats`). And blending with Writer V5 `log_q`/`PMI` hurts because `log_q` is `-18.5 nats` off on misses.
  3. This quantitatively validates the red-team warning: unregularized test-time evolutionary/RL search directly maximizing `Forward-v4.0` would heavily Goodhart-hack non-truth isomers.
  4. **Zero-training ordering side-finding:** Adding the zero-parameter absent-peak penalty `log(pred_matched_mass)` to `Forward-v4.0` `spec_ll` (`bilat_log`) gives **+0.0294 MRR@17** (`+5.4 pp` Top-3) on same-formula `z_np` misses with zero extra FLOPs (already inside `mixture_likelihood`'s `log_item` + `e_item`), directly relevant to Stage-2 ordering.

### Status
Phase 1 complete; **Phase 2 GPU training HELD** pending lead decision alongside Kaggle probe `59109045`. H2 remained strictly sealed throughout.
