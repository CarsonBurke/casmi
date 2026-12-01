---
date: 2026-11-30
line: specuni
arm: v8-recycle
status: running
result: unknown
topics: architecture, forward-model, neural-ranker, c3-absent-truth, shortcut-leakage, speed, kaggle-serving
---

## 2026-11-30: v8-recycle (specuni) — 1-Step Analysis-by-Synthesis Recycling (`RecycleCrossBlock`) Stacked on `v7-arch` + `MakeFast v2`

### Question
Does adding **1-Step Analysis-by-Synthesis Recycling** (`docs/ideas/recycling-explain-away.md`: detached Pass-0 posterior consensus & 6-dim unexplained/rival peak residual `R_rec` fed into one comparative `TreeCrossAxialLayer` between Head 2 and Head 3, with AF2/AF3 stop-grad on `score_0, x_last, a_last, pair_bias`, aux `r_cross_0` supervision `0.25`, and top-`K_rec=16` finalist slicing at eval) on top of **`SpecUni v7-arch`** (`d=256`, `4L/3L`, `LayerScale=0.28`, `use_real_frag_atoms=True, use_nl_pair_bias=True, use_nl_triangle=True, use_attn_pooling=True`, `34.74M` params, `+1.59M` vs `v7-arch`) + **`MakeFast v2`** (`16,000` steps, `B=8, K=24` + 6-ep cached RAG + `SpecUni-TTA`) improve standalone near-rival discrimination across the 5-panel benchmark (`SwapGuard`, `NP500-k128`, `H1-k128`, `W1 strict`, `W1 disj`, `EnvNP`) and ensemble ceiling while keeping training overhead `<12%` and `K=128` eval overhead `~1.4%`?

### Prior Findings Checked
`python -m casmi.records find recycle` (none) and `python -m casmi.records find v7-arch`:
- `docs/ideas/recycling-explain-away.md`: open idea from 2026-11-11 AF3 mapping; never implemented before (only a 2026-11-11 read-only review).
- `2026-11-30_specuni_v7-arch.md`: `33.14M`, `4L/3L`, `12k` steps + 6-ep RAG: `H1-k128 .32514` (solo record), `NP500-k128 .65652` stock / `.65695` TTA, `SwapGuard .64166/.09500/rho=.10214` PASS (step-4k kill gate `.64774/.09071/rho=.12474`), `W1 strict .46779`, `W1 disj .41749` (`Fwd .31533` record), `EnvNP .61012`; `v23467` SG `.66635`, NP500 `.67860`, H1 `.32425`, W1 strict `.49694`, EnvNP `.67840`.
- `2026-11-30_specuni-makefast_v2.md`: `1.59x` speedup on `6L/4L d=256` (`323.9 -> 203.8 ms/step`, `28.85 -> 26.02 GiB` VRAM, `453 W`).

### Falsifiable Pre-Run Predictions
1. **Gate 0 — Unit Tests & Backward Compatibility:** 100% bit-identical when `use_recycle=False`; exact step-0 parity (`r_cross_1 == r_cross_0 == 0`, `s_duel == 0`, `score == ll_fwd`); full gradient flow into `recycle_in/recycle_layer/recycle_ln/recycle_head` with strict zero-grad leak into Pass-0 trunk from `r_rec`; exact candidate-permutation equivariance (both `C <= K_rec` and `C > K_rec`) and FP16/BF16 finiteness; top-`K_rec` eval slicing matches full-`C` when `K_rec >= C` and leaves non-finalists at exact `r_rec == 0` when `C > K_rec` (`P = 0.99`, **PASSED 20/20**).
2. **Mandatory Step-4,000 SwapGuard Kill Gate:** `right >= .648`, `perm <= .096`, `median_rho <= .14` (`P = 0.80`).
3. **Final 5-Panel Standalone (16k steps + 6-ep RAG):** Beats `v7-arch` (`12k`) on `NP500-k128 >= .662`, `H1-k128 >= .327`, `W1 strict >= .475`, `W1 disj >= .424`, `EnvNP >= .625`, `SwapGuard PASS` (`perm <= .100, rho <= .25`) (`P = 0.70`).
4. **Ensemble:** Adding `v8-recycle` to `v2+v3+v4+v6+v7` improves `NP500-k128` and `H1-k128` (`P = 0.85`).

### Analytic Compute & Memory Budget (Predicted)
- **Model size:** `34,735,510` (`34.74M`) params (`+1.59M` vs `v7-arch`).
- **Stage 2a (`16,000` steps, `B=8, K=24, S=6`, `MakeFast v2`):** Predicted `~210-240 ms/step` (`~0.95-1.10 GPU-h` total across 4 chunks of 4k steps), peak anon RSS `~4.2G` (declare `--memory 7G`), peak VRAM `~27-28G` (declare `--vram 28G`). Analytic minimum per step ~175 ms on RTX 5090 (Head-1 + 4L+1L cross + 3L duel + perm half-batch).
- **Step-4,000 Kill Gate:** `~70s` (`0.02 GPU-h`), peak anon `~3.0G`, VRAM `~24G` (declare `--memory 6G --vram 24G`).
- **Stage 2b (6-ep cached RAG):** `~450s` (`0.125 GPU-h`), peak anon `~5.8G`, VRAM `~26G` (declare `--memory 9G --vram 26G`).
- **Full 5-Panel Eval + TTA + Export:** `~550s` (`0.15 GPU-h`), peak anon `~3.8G`, VRAM `~28G` (declare `--memory 7G --vram 28G`), `~132 ms/q` on 5090 (`~1.4%` overhead from `K_rec=16` slicing).
