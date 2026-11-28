---
date: 2026-11-28
line: specworld
arm: physics-v6-lattice
status: planned
result: unknown
topics: forward-model, architecture, shortcut-leakage, eval-protocol, formula-adduct, speed
code: src/casmi/specworld/physics_lattice.py, src/casmi/specworld/lattice_geometry.py
scratch: data/tmp/specworld_physics_v6_20261128
---

## 2026-11-28: Fully normalized count lattice

[Physics v5](2026-11-27_specworld_physics-v5.md) reaches NP500 table .58418, W1 .26997 and H1 .18006 after three packed passes. It passes both null gates. A [mass-null audit](2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from.md) found only .05 excess lattice agreement at 10 ppm on W1 unexplained peaks. Formula-level coverage alone provides no same-formula discrimination. The companion [coverage assay](2026-11-28_specworld_physics-v6-ceiling.md) compares exact measured TIC support and a mass-shift control independent of this score.

Learn a probability distribution over all in-budget elemental count vectors and charge-carrier states, including partial carrier compositions. The carrier prior and per-element conditional count distributions read candidate graph states. Each count prefix queries learned atom and bond pools. The ordered conditionals form an exact probability distribution over the full count lattice. Their normalization uses bounded discretized logistic mixtures with endpoint tails. Sparse geometry evaluates only observed-compatible prefixes and includes natural order M/M+1/M+2 centroids. Unmatched nodes remain in the normalization. A calibrated Gaussian supplies the continuous within-window likelihood, combined with candidate-blind peak noise. One candidate-independent CE posterior inferred from measured peaks supplies its effective mean and a learned posterior-vector correction when metadata is absent. Keep the measured CE ordinals when available, with complete-vector training dropout and metadata-only CE supervision. A learned candidate-blind scan-level mixture combines the weighted signal likelihood with a uniform baseline. The spectral objective is an intensity-weighted composite likelihood with an additional .25 informative-arm term so the scan gate cannot remove graph gradients and a .05 CE supervision term. The old candidate/cut archive certifies physical sampling but cut or fragment arrays are never inputs to the model.

Predict gains over v5 in heavy and retained-sodium chemistry. Held decisions compare to Forward-v4.0 on W1 disjoint, NP500 table/K128 and H1 K128. Report paired formula-bootstrap intervals and SwapGuard (perm ≤ .090 and median rho ≤ .15). Measure E2E v10.2 with fixed within-bag z(E2E) + .5 z(physics) on the identical signed drawing support, separating the E2E top-1 hits, misses and reachable misses. Do not tune with these outcomes. H2 stays sealed.

Reuse the signed V4 physical scan order and native molecular features, with an independent formula/copy-disjoint probe checked before selection. Profile the dense-prefix tail and the warm training geometry before fitting. The epoch target is at most 720 s, or 887 ms per nominal 812 updates. For comparison v5 covered the full inventory in 104 ms per warm step including fragment work, with 11.45 GiB peak Torch reserve. The v6 floor adds one sparse program per distinct measured formula and acquisition plus one conditional read per unique count prefix and per matched count transition. Final shape counts and resource admission will be measured before submission.

### 2026-11-28 compact-tape cost assay

Count and project four signed physical fit tiles stratified by the two native shapes (about 8,000 scans). The question is the heavy support tail, reuse of formula residue indexes, and prefix and transition sizes that determine loader, host and device budgets. Use four controlled CPU slots, 4.5 GiB cap and no GPU. Predict 120–360 CPU-s including Numba compilation and compression, with a floor of one residue index per distinct precursor formula, one sparse match per physical scan (~8,000) and a projection of each useful graph/peak byte. Expect up to 3.5 GiB anon with at most one decoded tile per worker. No checkpoint is fit on this subset.

CPU profile job 28499 uses the signed V4 device-rebind receipt. It is queued accordingly. The full projection will use the measured live-prefix and transition distributions to keep the heavy tail uncapped while avoiding padding in ordinary tiles.

### 2026-11-28 independent convergence probe

Start from the prior signed independent selection roster. Require formula, corrected identity, owner and acquisition-copy disjointness from the fitted tape and run the archived outer guards before using a scan for selection. The fit reuses all 1,601,698 positive acquisitions. No selection row contributes a gradient. Read the exact guard once and stage at most 63 eligible cached graphs and at most 167 acquisitions in a compact probe tape. Forecast 45–100 CPU-s (floor one copy-component pass and one sparse lattice match per eligible acquisition), 2–3 GiB anon including the guard gathers and imports, and 0 GPU-s. Use two CPU slots and a 4G cap. The early stop requires two successive full passes without .003 nats of probe improvement, with at least three full passes. The epoch cap is a hard resource limit. An unfinished probe does not release an endpoint.
