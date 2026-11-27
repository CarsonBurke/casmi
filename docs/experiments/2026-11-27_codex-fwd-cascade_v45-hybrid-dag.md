---
date: 2026-11-27
line: codex-fwd-cascade
arm: v45-hybrid-dag
status: planned
result: pending
topics: forward-model, architecture, training-recipe, eval-protocol, speed
code: src/casmi/forward/cascade.py, src/casmi/forward/model.py, src/casmi/omni/structure.py, scripts/fwd_cascade/train.py, tests/test_forward_cascade.py
scratch: data/tmp/codex_fwd_v45_hybrid_dag_20261127
---

# Forward-v4.5-hybrid-dag: 2+2 Hybrid Exact 128-bit DAG + Continuous Geo Routing

## Prior Findings Cited

- `2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md` (`96a851d7`, flagship): Native BF16 `FragmentCascadeBlock` (`geo_q`/`geo_k` continuous overlap on all 4 heads, absolute `struct8`) + `NorMuon/AdamW`, strict zero-exposure V4 copy closure, 12 passes unweighted. W1 clean `67.93%` (`1,051.5/1,548`), W1 NP `63.64%`, NP500 K128 `.59651` (table `.59727`, `perm .0959`, `rho .2014`), H1 `.21624` (heavy `.08001`, Na `.12937`, Cl `.04050`), W1 `disjoint_1713` `.31537`, 4-eng OOF H1 `.25859` / W1 `.45122` / NP500 `.64336`.
- `2026-11-27_codex-fwd-cascade_heavy-audit.md` (`mlq 27622`): Proved V4 embargo removed `41.28%` of `>=650 Da` training owners; at equal nearest-train Morgan Tanimoto, `v4.0` already ties legacy `Fwd-v2` on `73%` of W1 clean (`70.99%` vs `71.74%`). Isolated the one genuine zero-exposure physics defect: `FragmentCascadeBlock`'s dense `geo_q`/`geo_k` degraded `>=550 Da` vs `v3.1`.
- `2026-11-27_codex-fwd-cascade_v44-exact-dag.md` (`8260e414`): Zero-atomic 4-head exact 128-bit DAG `mask_mod` (`score_mod=None`, `geo_q`/`geo_k` removed) broke the zero-exposure `W1 >=650 Da` wall (`52.78%`, `+4.76 pp` vs `v4.0`, `+3.97 pp` vs `v3.1`), hit best cascade `H1 heavy = .09439` (`+.0144`), all-time best `H1 Na+ = .15476` (`2.0x Fwd-v2`), restored `H1 Cl- = .05435` & `NP500 Cl- = .8143`, achieved zero heavy `n_frags` bias (`med_rho = -0.0008`), and ran in `708.5 s` (`68.2 ms/step`, `94%` GPU busy, `11.7 GiB` VRAM). However, removing continuous `geo_q`/`geo_k` dropped `<550 Da` / `H1 <350` (`H1 .18029`, `W1 100-256 frags -10.22 pp`). Crucially, a 50/50 blend of `v4.0 + v4.4` jumped `+.0185` on NP500 raw ik14 MRR@25 (`.5299`/`.5306` -> `.5484`) and `68.28%` on W1 clean, proving genuine structural complementarity between exact DAG ancestry routing and continuous partial-overlap routing.

## Hypothesis & Treatment

Splitting the 4 cascade attention heads inside each `FragmentCascadeBlock` (`frag_cascade_dag="hybrid"`, 2 layers, `d_model=256`, `d_pair=128`, `frag_heads=4`, `7,590,288` params) combines both orthogonal mechanisms in one `~68 ms/step` single-model forward pass without ensembling:

- **Heads 0 & 1 (exact 128-bit DAG, zero `geo_q`/`geo_k`):**
  - `Head 0`: exact subgraph children (`k <= q`, downward fragmentation cascade) + self.
  - `Head 1`: exact subgraph parents (`q <= k`, upward precursor cascade, including 2-cut ring cleavages) + self.
  - Strictly `N_mol`-invariant `mask_mod` (`score_mod=None`, zero atomics), completely isolated from `u * 0.25` `sqrt(n_in)` blowup.
- **Heads 2 & 3 (continuous `v4.0` overlap routing):**
  - Full-molecule `same_run` attention with `v4.0`'s exact `geo_q`/`geo_k` (`Linear(72, 64, bias=False)` -> `Q, K` of Heads 2 & 3 only, routed to NorMuon), preserving `<550 Da`, `H1 <350`, `W1 100-256`, and `W1 NP` partial-overlap/shared-substructure routing.
- **Unchanged controls (exact `v4.0` baseline):**
  - Absolute `v4.0` `struct8`, NO `SSMax`, `frag_cascade_modes=0`, 12 passes unweighted V4 positive epoch (strict zero-exposure copy closure), `NorMuon + AdamW`, `PeakNoise`, `library=False`, `ce_missing=0.35`.
  - Exact deterministic Kaggle T4 SM75 / CPU fallback `_packed_dag_sdpa` (packs `L <= 512` runs and loops `L > 512` individually to bound mask memory `<= ~225 MB`).

## Falsifiable Predictions (Pre-Run)

1. **Speed & VRAM gate:** Warm 64-step profile `<= 75 ms/step` (gate `<= 90 ms/step`), VRAM `<= 12.2 GiB` (`12.5 GiB` declared), host anon RSS `<= 5.2 GB` (`6.5G` declared). 12-pass fit analytic minimum `~690–740 s` (`11.5–12.3 GPU-min`) at `>= 90%` GPU busy (`450–500 W`).
2. **Small/medium retention (vs `v4.0` flagship):** Recovers `v4.4`'s `<550 Da` / `H1 <350` regression:
   - `H1 >= .215` (vs `v4.0 .21624`, `v4.4 .18029`),
   - `W1 clean >= 68.3%` (matching or beating the `v4.0 + v4.4` blend `68.28%`, vs `v4.0 67.93%`),
   - `W1 NP >= 63.5%` (vs `v4.0 63.64%`, `v4.4 58.74%`),
   - `W1 t_nf 100-256 >= 65%` (recovering `v4.4`'s `-10.22 pp` drop).
3. **Heavy / adduct retention (vs `v4.0` flagship & `v4.4`):**
   - `W1 >=650 Da >= 51.0%` (`+3.0 pp` over `v4.0 48.02%`),
   - `H1 heavy >= .090` (`+.010` over `v4.0 .08001`),
   - `H1 Na+ >= .142` (`+.013` over `v4.0 .12937`) and `H1 Cl- >= .050` (`+.010` over `v4.0 .04050`),
   - `NP500 K128 >= .602` / table `>= .605` (new zero-exposure high, passing `perm <= .100` & `Spearman <= .25`),
   - `W1 disjoint_1713 >= .318`,
   - 4-engine OOF improves on `v4.0` across H1, W1, and NP500 simultaneously.
4. **Falsification criterion:** If `v4.5-hybrid-dag` still drops `H1 < .205` (indicating two global geo heads are insufficient or that exact DAG masking interferes with global calibration) OR fails to beat `v4.0` on `>=550/650 Da` (`W1 >=650 < 50.0%` and `H1 heavy < .085`), do not replace `v4.0` as flagship.

## Compute & Memory Forecast

- Profile (`fwd-v45-hybrid-profile`, 64 steps): `~45 s` wall (`~1.5 min` with compile check), `~11.8 GiB` VRAM (`--vram 12.5`), `~4.8 GB` anon RSS (`--memory-max 6.5G`), `--time-limit 8m`.
- Fit (`fwd-v45-hybrid-fit`, 12 passes, `10,368` steps): `~710–740 s` (`~12.0 min`) GPU wall (analytic minimum at `68.5–71.0 ms/step`), `~11.8 GiB` VRAM (`--vram 12.5`), `~4.9 GB` anon RSS (`--memory-max 6.5G`), `--time-limit 28m`.
- Score (`fwd-v45-hybrid-score`, 5 panels): `~4.5 min` GPU wall, `~5.0 GiB` VRAM (`--vram 6.0`), `~4.8 GB` anon RSS (`--memory-max 6.5G`), `--time-limit 16m`.
- Report + Frontier (CPU): `~1.0 min` + `~2.5 min` wall, `3.5G` / `6.5G` caps.
