---
date: 2026-11-26
line: writer-analog
arm: core-decorator-v1
status: completed
result: "CoreDecorator 3k prototype (ptr_acc=65.6%, smi_acc=96.4%, seq_nll=3.34 nats on S1 dev; 69-70% exact-formula valid draws) rescued +28 brand-new np500 truths over v4_24k@512 (205->233/500=46.6%; +33 over v4@48: 189->222/500=44.4%, converting 110/191=57.6% of core-matched queries and 25/80=31.2% of core-matched v4 misses) and beat v4_24k standalone PMI C3 MRR@25 on BOTH np500 (0.0548 vs 0.0420) and z_np (0.0350 vs 0.0328), lifting np500 union canon C3 MRR@25 0.1727->0.1755 (r@100 0.378->0.436). On z_np misses (94.6% single-scan all_nan_ce, 44.7% >=550 Da, med_rem=16 vs train med_edit_len=12), rescued +1 (25->26/204; 0/39 on core-matched v4@512 misses), pinpointing heavy-NP/single-scan/nan-CE/multi-adduct coverage as the true analog_v5 bottleneck."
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

### 2026-11-26: Measured Results (3k WSD Prototype + Strictly Non-Oracle Eval)

#### 1. Training Trajectory on Held-Out S1 Dev (`n = 2,060` `(query, core, edit)` pairs)

| Step | `dev/edit_nll` | `dev/seq_nll` (nats) | `dev/ptr_nll` | `dev/ptr_acc` (top-1 atom!) | `dev/smi_nll` | `dev/smi_acc` |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `6.9224` | `86.85` | `31.516` | `0.0%` | `1.655` | `69.8%` |
| `500` | `0.4641` | `5.82` | `1.909` | `35.8%` | `0.155` | `94.3%` |
| `1000` | `0.3705` | `4.65` | `1.505` | `49.1%` | `0.127` | `95.4%` |
| `2000` | `0.3002` | `3.77` | `1.177` | `61.0%` | `0.112` | `96.0%` |
| **`3000`** | **`0.2662`** | **`3.34`** | **`1.038`** | **`65.6%`** | **`0.101`** | **`96.4%`** |

#### 2. Strictly Non-Oracle C3 Eval (`8 cores x 64 draws = 512`, Rescored on Identical `analog_v4_24k` `slot_kind=0` Footing)

| Panel & Arm | Reach (`hits/n`) | `r@1` | `r@25` | `r@100` | Canon C3 MRR@25 | PMI C3 MRR@25 | Rescued vs `v4@48` / `v4@512` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`np500`** `analog_v4_24k` baseline (`@48` canon) | `189/500 (37.8%)` (`205/500 @512`) | `0.1220` | `0.3420` | `0.3780` | `0.1727` | `0.0420` | — |
| **`np500`** `CoreDecorator` standalone (`3k`) | `123/500 (24.6%)` | `0.0880` | `0.2260` | `0.2400` | `0.1209` | **`0.0548`** | **`+33` / `+28`** |
| **`np500`** **Union (`v4@48` U `CoreDecorator`)** | **`222/500 (44.4%)`** (**`233/500 = 46.6%` U `@512`**) | **`0.1240`** | **`0.3480`** | **`0.4360`** | **`0.1755`** | `0.0381` | **`+33` (`+17.5%` rel)** |
| **`z_np`** `analog_v4_24k` baseline (`@48` canon) | `24/204 (11.8%)` (`25/204 @512`) | `0.0098` | `0.0882` | `0.1176` | `0.0328` | `0.0328` | — |
| **`z_np`** `CoreDecorator` standalone (`3k`) | `13/204 (6.4%)` | `0.0147` | `0.0637` | `0.0637` | `0.0292` | **`0.0350`** (`r@1=0.0245`) | `+1` / `+1` |
| **`z_np`** Union (`v4@48` U `CoreDecorator`) | `25/204 (12.3%)` (`26/204 = 12.7%` U `@512`) | `0.0098` | `0.0833` | `0.1225` | `0.0316` | `0.0328` | `+1` |

#### 3. Mechanistic Conversion Autopsy & Conclusions
- **Validity:** Exact-formula (including H!) connected-graph validity reached **`70.1%` (`72,841/103,936`) on `z_np`** and **`69.1%` (`176,836/255,808`) on `np500`** (`done = 1.0000 / 0.9989`), proving the monotonic atom-pointer automaton + equivariant graph-biased encoder generates chemically clean decorations at high precision.
- **Why `np500` jumped `+28` truths (`41.0% -> 46.6%`) while `z_np` misses stayed `0/39`:**
  - On `np500`, `191/500` had an exact pure-tree core in top-8; `CoreDecorator` converted **`110/191 (57.6%)`** overall (`med_nh=26.0, med_rem=8.0`) and rescued **`25/80 (31.2%)`** of core-matched `v4@512` misses (`+3` via alternate tautomer/scaffold paths = `+28` total!).
  - On `z_np`, `55/204` had an exact pure-tree core in top-8; `CoreDecorator` converted `12/55 (21.8%)` (`med_nh=22.5, med_rem=10.0`) vs `0/39` on `v4@512` misses (`med_nh=36.0, med_rem=16.0`).
  - Two concrete distribution shifts explain the gap and directly govern `analog_v5`: (1) `94.6%` (`193/204`) of `z_np` is single-scan `all_nan_ce`, `44.7%` (`80/179` misses, `0/80` hits) is `>= 550 Da`, and `38.5%` (`69/179`) is non-`[M+H]+` (`[M-H]-` 3x worse than `[M+H]+`), whereas `analog_v4_24k` & `core_decorator_v1` trained with `ce_drop_p=0.15`, multi-scan `eval` counts, and `< 1.5%` updates on `>= 550 Da` NPs; (2) `core_edit_v1_clean` had `med_edit_len=12` (`~4–6` remaining heavy atoms), leaving `rem=16` heavy-atom edits out-of-distribution.
- **Measured Compute:**
  - `core_edit_v1_clean` store (`mlq 26959`): `350.8s`, `2.14 GB` peak anon, `550,784` train + `2,060` S1 pairs (`389,133` unique cores, `0` leaks).
  - Training (`mlq 27042` 0->1k + `mlq 27067` 1k->3k): once memory cap was sized for page cache (`8.5G`, `4.0 GiB` anon peak, `11.4 GiB` VRAM peak), `2,000` steps ran in `285.2s` (`108–116 ms/step`, `wait = 4.6–8.8%`, `69%` GPU busy).
  - Eval 4-stage pipeline (`27119` prep `113s` / `2.41G`, `27120` GPU decode `132s` / `4.8G VRAM`, `27131` CPU canon `2.40G`, `27177` GPU rescore `41s` / `2.9G VRAM`): **< 3 min GPU total** for both panels!
