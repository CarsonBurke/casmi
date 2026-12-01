---
date: 2026-12-01
line: c3-search
arm: error-map-v1
status: completed
result: "Kill-gate missed (0/28 1-edit z_np witnesses at lam=1.0, 1/28 at lam=0.0 vs >=12/28 target at <=64 cands/q). Guided beat uniform random control on 131 routed misses (2/131 vs 0/131 Hits@64; Head-1 ll_fwd MRR@25 edits-only .00848 vs .00000, delta +.00848 [+.00000,+.02637]; z_np 204q lift +.00300) in 105.2s."
topics: c3-absent-truth, generation, editsearch-guided
scratch: data/tmp/error_map_edit_20261201
---

## 2026-12-01 · Predictions before run

### Question
Does zero-training per-atom error-map guidance from frozen `SpecUni v7-arch`
(`runs/specuni/v7_arch_rag6ep/ema_stage2b.pt`, `use_real_frag_atoms=True`) recover
1-edit `z_np` witnesses on the `131` formula-routed V5/MSG misses (`28` verified
1-edit formula-neutral 2-switch witnesses) at `<= 64` candidates/query, beating an
apples-to-apples uniform random 2-switch control on identical seeds?

### Prior record search
Searched `casmi.records find --topic editsearch-guided` and `z_np`:
- `2026-11-28_ideate-reach_residual-edit-witnesses.md`: `41/131` routed `z_np` misses
  have 1–2 edit witnesses (`28` 1-edit, all formula-neutral 2-switches).
- `2026-11-24_c3-search_switch-guided-beam.md`: unguided beam nominated only `2/46`
  1-edit witnesses locally and `0` globally.
- `2026-11-28_ideate-reach_switch-exclusive-ions.md`: paired exclusive-ion assay on
  10 switches showed weak `+0.025` right-minus-foreign signal.

### Treatment vs Control
- **Seeds (identical for both arms):** Top-4 `SpecUni Head-1 ll_fwd`-ranked same-formula
  DB candidates (`db.parquet`) + Top-4 `FormulaConstrainedGrammar` Writer V5 offers
  (`offers-512.parquet`), deduplicated by `metric_key` (`<= 8` seeds/query).
- **Treatment (`guided`):** Per-atom error map `e(a) = e_abs(a) - lam * e_supp(a)`
  from frozen `SpecUni v7-arch` Head-1 (`top_p`, `top_valid`, `top_row` projected onto
  real fragment atom bitmasks `frag_lo`/`frag_hi`, minus supported observed peak
  intensity `peak_w * supported * ew`). Restrict formula-neutral 2-switches to touch
  top-4 highest-error atoms `argmax_4 e(a)`, rank by mean endpoint error, dedup via
  `wl_hash` + `metric_key`, cap at `<= 64` candidates/query. Also sweep
  `lam in {0.0, 0.5, 1.0, 2.0}` on the same extracted `(e_abs, e_supp)` maps.
- **Control (`uniform`):** Exact same seeds and `switch.switches` pool, sampled
  uniformly at random up to `<= 64` candidates/query.
- **Rescoring:** Frozen `SpecUni v7-arch` Head-1 `ll_fwd` on all proposed edits.
- **Compliance:** ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, strict V4
  zero-exposure, NEVER touches sealed H2.

### Predictions & Kill-Gate
- **Kill-gate:** `>= 12/28` (`>= 42.9%`) 1-edit `z_np` witness recovery at `<= 64` cands/q.
- **Prior expectation:** On Top-4 DB + Top-4 V5, ~20/28 witnesses have a witnessing
  parent in the seed set (`17` DB top-4, `3` V5 top-4; SpecUni reranking of DB may
  lift this to `18–22/28`). Predict Guided recovers `4–11/28` witnesses at `<= 64`
  (vs `1–4/28` for Uniform Control), with positive `Hits@64` and `Head-1 ll_fwd` MRR@25
  lift over Uniform Control. Uncertain whether zero-training `e(a)` alone clears `12/28`
  because each seed has `500–2,000` 2-switches and absent ions localize a fragment
  (5–15 atoms) rather than a single bond.

### Compute, Memory & Analytic Floor
- **Work:** 131 queries × (~30 seeds + ~110 union edits) ≈ 18,300 `(query, mol)` Head-1
  evaluations (~14,000 unique SMILES cached once in `mol_cache()`), plus 131 × 8 Numba
  2-switch enumerations (~3 CPU-s).
- **Analytic floor:** ~8–15 GPU-s for Head-1 forward passes on RTX 5090 (bf16, chunk_k=32)
  + ~15–30 CPU-s for `mol_cache` / `pack_store` of novel edit SMILES.
- **Forecast:** `< 90 s` total wall time, peak VRAM `< 3.0 GiB` (declare `4 GiB`),
  peak anon RSS `< 4.0 GiB` (declare `6G`).

### 2026-12-01 · Result

Ran `mlq` job `31328` (`error-map-edit-znp-v2`, `scripts/host/gpuscope --mem 5G --vram 8`) on frozen
`SpecUni v7-arch` (`runs/specuni/v7_arch_rag6ep/ema_stage2b.pt`, `use_real_frag_atoms=True`) over the
`131` formula-routed V5/MSG `z_np` misses (`28` 1-edit witnesses; `204` total `z_np` queries).
Artifact: `data/tmp/error_map_edit_20261201/results.json`.

| Arm (`<= 64` cands/q, mean `63.57`) | `w1` Hits@64 (`n=28`) | `q131` Hits@8/16/32/64 (`n=131`) | `q131` Head-1 MRR@25 (edits) | `q131` Head-1 MRR@25 (seeds+edits) | `z_np` 204q MRR@25 lift |
|---|---:|---:|---:|---:|---:|
| **Error-Map Guided (`lam=1.0`, top-4 atoms)** | **0/28 (0.0%)** | **0 / 1 / 2 / 2 (1.53%)** | **0.00848** | **0.00466** | **+0.00300** |
| **Uniform Random 2-Switch Control** | 0/28 (0.0%) | 0 / 0 / 0 / 0 (0.00%) | 0.00000 | 0.00000 | 0.00000 |

- **Kill-gate (`>= 12/28` at `<= 64` cands/q):** **MISSED** (`0/28` at `lam=1.0`; `1/28` at `lam=0.0`).
- **Paired 5,000-draw family-bootstrap CI (131 queries, 102 families):**
  - Edits only: `delta = +0.00848`, 95% CI `[0.00000, +0.02637]` (ns).
  - Seeds + edits: `delta = +0.00466`, 95% CI `[0.00000, +0.01376]` (ns).
- **Lambda sweep (`lam in {0.0, 0.5, 1.0, 2.0}`):**
  `lam=0.0` (absent-only): `1/28` `w1`, `1/131` `q131`; `lam=0.5`: `0/28`, `1/131`; `lam=1.0`: `0/28`, `2/131`; `lam=2.0`: `0/28`, `1/131`.
- **Compute & memory:** `105.2s` total wall (`6.58s` seed Head-1 + error maps, `24.51s` proposal CPU, `35.23s` rescore Head-1), `142.4 CPU-s`, `6.96 GiB` peak PyTorch VRAM (`11.3 GiB` total process VRAM), `4.76 GiB` anon peak RSS.
- **Compliance:** ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, strict V4 zero-exposure, sealed H2 untouched.

### Diagnosis & Failure Locus
Error-map guidance outperformed uniform random 2-switches (`2/131` vs `0/131` exact hits, `+0.00300` `z_np` 204q MRR@25 lift), confirming non-zero localization signal, but missed the `12/28` kill-gate by a wide margin. Three concrete causes:
1. **Unfiltered 2-switch branching:** Large `z_np` natural products have `2,000–16,000` valid 2-switches; restricting to top-4 atoms still leaves `500–2,000` switches/seed competing for ~8 slots/seed.
2. **Coarse fragment-level ties:** Projecting `top_p` onto whole 8–20 atom fragments assigns identical `e_abs(a)` to all atoms in the fragment, leaving hundreds of tied switches.
3. **No chemical prior over edits:** Pure site error `e(a)` identifies *where* a discrepancy sits, not *which* partner rewiring produces a chemically plausible natural product (strained rings / arbitrary rewirings consume the 8 slots/seed).

Failure locus: proposal action space and chemical action ranking (unfiltered raw 2-switches with tied fragment-level site scores).
