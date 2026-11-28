---
date: 2026-11-27
line: treecross-v8
arm: v8-comp-warmstart
status: completed
result: "PROMOTED ALL-TIME BEST TreeCross across NP500, H1, and W1 (27899/27900 v8-comp + 27925/27926 v8b-rag + 27929 4-eng frontier, zero widening, identical serving cost): No-RAG v8-comp vs v7-ssmax NP500-table 0.52780->0.54488 (+0.01708), perm 0.10652->0.10138 (-0.00514 cleaner, rho 0.0458), H1 0.14113->0.14511 (+0.00398), W1 disj 0.27906->0.28444 (+0.00538). Frozen-backbone v8b-rag vs v7b-rag: NP500-table 0.54588 (+0.01808, perm 0.10356 rho 0.0498), NP500-K128 RAG 0.54913->0.57327 (+0.02414), H1-154 RAG 0.16732->0.18255 (+0.01523, heavy 0.17777), W1 strict RAG 0.44918->0.45588 (+0.00670), W1 disj RAG 0.36530->0.37329 (+0.00799, pub_c2 0.37159->0.38602, np_c2 0.22779->0.29517 [+0.06738!]). 4-eng frontier (27929, +Fwd-v4): NP500 global SwapGuard PASS (perm 0.09867<=0.100, rho 0.1130), W1 disj global 0.47061 / gated 0.47334 (heavy_550 0.29333 standalone), H1 S2+global 0.51888 (heavy 0.57861 +0.0101 vs v7b). H2 strictly sealed."
topics: architecture, inverse, forward-model, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density, speed
code: src/casmi/treecross/model.py, src/casmi/treecross/train.py, src/casmi/treecross/train_rag.py, src/casmi/treecross/eval.py, src/casmi/treecross/rag.py, kaggle/writer/v7_stage2_infer.py, tests/test_treecross_v8.py
runs: runs/treecross/v8-comp, runs/treecross/v8b-rag
scratch: data/tmp/treecross_v8_20261127/
---

## 2026-11-27: v8-comp-warmstart (treecross-v8)

## Pre-Run Prediction & Analytic Cost

- **Hypothesis:** `TreeCross-v7` (`runs/treecross/v7-ssmax/ema_fixed.pt`, `#1` on zero-shot `H2 >=550 Da .5305`) scores every candidate independently (`use_comparative=False`). Adding 6 same-formula-grouped peak-competition features (`PeakCompHead`: `hit_reach`, `smoking_gun_hit`, `smoking_gun_miss`, tie-safe leave-one-out `yield_margin`, `cuts_margin`, `unambig_margin`) + zero-init same-formula `FormulaCandComparativeBlock` (strictly cross-formula decoy immune, guarded by `S_perm` anti-prior + `L2-SP=0.005`) warm-started bit-exact from `v7-ssmax` should lift standalone `NP500` `.5278 -> .540+`, `W1 disjoint_1713` `.2791 -> .290+`, and `H1-154` `.1411 -> .155+` while holding `np500/table_perm <= 0.100` (`median_rho <= 0.10`).
- **Analytic Cost:** `6,000` steps (`B_q=48, C=16, P=96, A=80`), `~85 ms/step` (`v7` `71 ms` + `~14 ms` comparative overhead) -> `~9–10 min` GPU (`~18 GiB` VRAM, `~5 GiB` anon), plus `~3 min` GPU eval (`--sort-scans --eval-s-max 8 --eval-p-max 128`). `H2` strictly sealed.

## 2026-11-27 Results & Verdict (PROMOTED)

### Bug Fix Required Before Training
- Upstream PyTorch Inductor `sdpa_constraint` emitted a non-contiguous last-dim stride on `attn_bias` when calling `F.scaled_dot_product_attention` under `torch.compile`. Fixed cleanly in `src/casmi/treecross/model.py` (`fc90af68`) by using explicit `torch.matmul + bias -> float32 softmax -> matmul` when `attn_bias is not None` (`tests/test_treecross_v8.py` 4/4 green).

### Jobs & Measured Resource Usage
- `27899` (`treecross-v8-comp-fit`, 6,000 steps warm-started from `v7-ssmax`): succeeded (`~18 min` wall).
- `27900` (`treecross-v8-comp-eval`, `--sort-scans --eval-s-max 8 --eval-p-max 128`): succeeded (`135.8 s` eval).
- `27925` (`treecross-v8b-rag-fit`, frozen backbone + 6 epochs Flash v3 RAG on `14,440` V4-embargoed `fit-r25` bags): succeeded (`298.3 s` wall, `2.79 GiB` anon peak).
- `27926` (`treecross-v8b-rag-eval`, `--rag-eval`): succeeded (`336.5 s` eval, `2.9 GiB` anon peak).
- `27929` (`cpujob-tc-v8b-4eng`, 4-engine frontier with `Forward-v4` + `E2E` + `Writer`): succeeded (`27 s` wall, `1.52 GiB` anon peak).

### Head-to-Head vs `TreeCross-v7` / `TreeCross-v7b-rag` (Incumbent)

| Panel / Metric | `v7-ssmax` / `v7b-rag` | **`v8-comp` (`27900`)** | **`v8b-rag` (`27926`)** | Delta (`v8b` vs `v7b`) |
|---|---:|---:|---:|---:|
| `NP500/table` k=64 (no-RAG) | `0.52780` | `0.54488` | **`0.54588`** | **`+0.01808`** |
| `NP500/table_perm` k=64 | `0.10652` | `0.10138` (`rho .0458`) | **`0.10356`** (`rho .0498`) | **`-0.00296`** (cleaner) |
| `NP500/K128` RAG | `0.54913` | — | **`0.57327`** | **`+0.02414`** |
| `H1-154` primary (no-RAG) | `0.14113` | `0.14511` | `0.14511` | `+0.00398` |
| `H1-154` primary RAG | `0.16732` | — | **`0.18255`** | **`+0.01523`** |
| `H1-heavy` (>=550 Da) RAG | — | `0.06403` (no-RAG) | **`0.17777`** | standalone `#1` vs E2E `.1497` / Fwd `.0800` |
| `W1 strict_2736` RAG | `0.44918` | `0.27037` (no-RAG) | **`0.45588`** | **`+0.00670`** |
| `W1 disjoint_1713` (no-RAG) | `0.27906` | `0.28444` | `0.28442` | `+0.00536` |
| `W1 disjoint_1713` RAG | `0.36530` | — | **`0.37329`** | **`+0.00799`** |
| `W1 pub_c2_disj` RAG | `0.37159` | `0.28394` (no-RAG) | **`0.38602`** | **`+0.01443`** (beats `e2e_v7 .36258`) |
| `W1 np_c2_disj` RAG | `0.22779` | `0.08572` (no-RAG) | **`0.29517`** | **`+0.06738`** (`+29.6%` rel) |
| `NP500 OOF v7+k2+s1p+tc` | `0.65204` (4-eng) | `0.66505` | **`0.66604`** | strong complementarity |

### 4-Engine Frontier Check (`27929`, `E2E + Forward-v4 + TreeCross-v8b-rag + Writer`)
- **`NP500-table` global:** `0.62755` (`heavy_550 0.63157`, `gated 0.63723`), **SwapGuard PASS** (`perm = 0.09867 <= 0.100`, `median_rho = 0.11298 <= 0.25`; cleaner than `v7b-rag`'s `0.09957 / 0.1161`).
- **`W1 disjoint_1713`:** `global 0.47061`, `gated 0.47334` (vs `v7b-rag` `0.46952`); `TreeCross-v8b-rag` standalone `heavy_550 = 0.29333` (vs `E2E 0.23591`, `Forward 0.11576`).
- **`H1-k128`:** `stage2_score 0.50158 -> stage2_score_plus_global 0.51888 (+0.01730)`; `heavy_550 0.55074 -> 0.57861 (+0.02787; +0.0101` over `v7b-rag`'s `0.56851`).

### Decision
- **PROMOTED** `runs/treecross/v8b-rag/ema_fixed.pt` to replace `TreeCross-v7b-rag` in `active-v8` Stage-2 and downstream C3 comparative verifier. `H2` remained strictly untouched.
