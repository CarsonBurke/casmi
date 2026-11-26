---
date: 2026-11-26
line: writer-analog
arm: core-decorator-v1
status: planned
result: unknown
topics: writer, analogs, generation, c3-absent-truth
---

## 2026-11-26: core-decorator-v1 (writer-analog)

### Question
Does **hard donor-core locking + atom-indexed monotonic core-decoration decoding** (`CoreDecorator`, `analog_v5_edit`, Ceiling Rewrite #1) break the heavy-molecule C3 de novo length cliff on `z_np` (`n=204`, where `analog_v4_24k` reaches `25/204 = 12.3%` and misses have median `37.0` heavy atoms / `68.0` SMILES tokens) and `np500` (`n=500`, `205/500 = 41.0%`) at matched `512`-draw budget (`8` strictly non-oracle cores x `64` draws/core) and core-size-agnostic `analog_v4_24k` canonical rescoring?

### Prior Evidence & Gate 0 Audit
- Hard `z_np` autopsy (`179` missed vs `25` hit): misses are `1.6x` larger (`37.0` vs `23.0` heavy atoms, `p90 = 52.2`; `61` vs `39` SMILES chars) while `valid_share` stays identical (`0.447`).
- Gate 0 strictly non-oracle deduplicated Two-Family Core Bank (`16+16` donors from `clean_lib` top-16 + non-truth DB top-16, filtered by `atoms <= F_q, RDBE <= RDBE_q + 0.5, nh >= 0.40 * nh_q`):
  - `z_np` misses (`n=179`): Top-8 contains exact pure single-anchor tree core for **`41/179` (`22.9%`)** (`45/179 = 25.1%` total subgraph, `med_rem = 17.0` heavy atoms vs `37.0`).
  - `np500` misses (`n=295`): Top-8 contains exact pure single-anchor tree core for **`88/295` (`29.8%`)** (`109/295 = 36.9%` total, `med_rem = 11.5` heavy atoms).
- Round-trip compression on `100` real `z_np` NPs: `118/118 (100.0%)` exact `metric_key` round-trip, token length compressed `3.40x` (median `68.0` -> `20.0` tokens, `p90 103.0` -> `37.3`).

### Predictions (before GPU launch)
- **Training (`6,000` steps WSD, `2 x 3,000`-step slices, `B=192`, warm-started from `analog_v4_24k/best.pt`):**
  - S1 dev `dev/ptr_acc` (top-1 exact core attachment-atom accuracy) rises from near-random (`~5%`) to **`>= 40–55%`**, and `dev/edit_nll` drops below `0.55 nats/tok`.
- **Non-Oracle `z_np` (`n=204`, `8 cores x 64 draws = 512`):**
  - Rescues **`>= 15–25`** of `analog_v4_24k`'s `179` `z_np` misses, lifting union `z_np` reach from **`25/204 (12.3%)` -> `40–50/204 (19.6–24.5%)`** and lifting canonical C3 MRR@25 (rescored on identical `analog_v4_24k` `slot_kind=0` footing) by `>= +0.025` over `analog_v4_24k` alone.
- **Non-Oracle `np500` (`n=500`, `8 cores x 64 draws = 512`):**
  - Rescues **`>= 30–50`** of `analog_v4_24k`'s `295` `np500` misses, lifting union `np500` reach from **`205/500 (41.0%)` -> `235–255/500 (47.0–51.0%)`** and lifting canonical C3 MRR@25 over `0.1622`.
- **Falsification:** If `CoreDecorator` rescues `< 5` `z_np` misses AND `< 10` `np500` misses despite high S1 `ptr_acc`, then the bottleneck is core-bank mismatch (training self-cores vs donor-derived test cores) rather than edit-program modeling.

### Treatment, Control & Data Hygiene
- **Architecture:** `CoreDecorator` (`src/casmi/aligned/decorator.py`): wraps `analog_v4_24k` `Writer`, adds 3-layer 2D graph-distance biased `CoreGraphBlock` (`N_c <= 64` -> `[spec_mem (192), core_mem (64)] = 256` memory tokens), and equivariant atom-pointer output head (`q(h) . k(core_mem)` for `<@0..63>`).
- **Grammar & Decoding:** Monotonic `<bos> <@a1> [bond1] <R1> <@a2> ... <eos>` (`src/casmi/aligned/core_edit.py`), decoded with exact remaining-formula + monotonic-anchor + `free_valence` + paren + ring-closure GPU masking (`sample_batch`).
- **Store (`core_edit_v1_clean`):** Strictly V3 copy-closed (`wpack2_p128_guarded` `cohort_sha256: 9d905f2a...`, `0` `guard_keys` overlap, `0` `prior_held` overlap, `0` `s1` overlap): `75,000` measured `ROLE_TRAIN` molecules (`50/50` e180/other, heavy-prioritized) + `125,000` unheld `synth_v4_clean` NPs (heavy-prioritized) + `777` `S1` dev queries.
- **Control:** `analog_v4_24k` `preset v2` C3 portfolio (`data/tmp/writer_analog_20261124/c3_portfolio_v4_24k/portfolio/`).
- **Scoring fairness:** Completed full molecules are NEVER ranked across cores by edit-program log-prob; every unique candidate is rescored on identical canonical footing by `analog_v4_24k` (`slot_kind=0`, `clean_lib` top-4 analogs).

### Compute & Memory Budget (Pre-Run)
- **CPU store build (`cpujob --mem 4G --threads 4`, job `26959`):** predicted `~6–7m` wall (`~0.45 CPU-h`), peak RSS `< 1.5 GB`, disk `~1.0 GB`.
- **GPU training (`2 x 3,000`-step WSD slices, `B=192`, `L=96`, `bf16` + `torch.compile`):** predicted `~8–10m` per slice (`~18m` GPU total), `~14–16 GiB` VRAM, `~4.5 GiB` anon host RAM, `>= 85%` GPU busy (`--memory-max 6000M --vram 18 --time-limit 15m`).
- **GPU non-oracle eval (`z_np` + `np500`, `q_batch=16`, `64` draws/core + `analog_v4_24k` rescore):** predicted `~3–5m` GPU, `~10 GiB` VRAM, `~3.5 GiB` anon host RAM.
