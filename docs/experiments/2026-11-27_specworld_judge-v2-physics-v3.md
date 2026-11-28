---
date: 2026-11-27
line: specworld
arm: judge-v2-physics-v3
status: running
result: unknown
topics: neural-ranker, shortcut-leakage, forward-model, eval-protocol
---

## 2026-11-27 · Catalogue Judge v2 on Physics v3

[Judge v1](2026-11-27_specworld_judge-v1.md) left IsoDiff near zero and failed
median SwapGuard rho at .465. [Physics v3](2026-11-27_specworld_physics-v3.md)
held job 28102 reports NP500-table .51261, perm .08605, rho .18257, W1
.17290 and H1 .11863. Freeze the released Physics v3 checkpoint and use
signed V4 catalogue bags with matched physical wrong spectra. Use exact-key
confidence, 30% DB truth deletion, direct IsoDiff and rank covariance, both
at unit weight. Use zero analog context for the two NP500 views and the
same model and source policy on all panels.

Compare five signed DB-only lanes against Physics v3 on the same candidate
rows, with direct paired differences and Stage A deltas. Predict lower
matched NP500 rho and modest improvement on right-spectrum same-formula
rivals if IsoDiff receives enough finalist truth edges. Apply perm MRR
.090 and median rho .12 to the locked blend and read the exact head
independently. H2 stays sealed.

For B4 K16, one molecule and cut cascade encode on at most 64 draws, two
physical likelihood and judge passes and one judge gradient step are the
minimum. Physics v3's B8 K4 profile measured 38 ms GPU and 4.0 GiB anon.
Predict B4 K16 at around 60–140 ms GPU per update, 40–160 MiB of candidate
fragment latent storage per layer depending on native fragment width,
6 GiB anon and 6–9 GiB reserved. Profile 25 actual updates before launching
6,000 updates. Expect 360–840 GPU seconds for the fit before compilation.

### 2026-11-27 · Admitted profile and fit

Job 28159 measured 7.17 ms per Judge update and 113.39 ms end to end
(medians over 20), with 3.54 GiB reserved VRAM, 3.22 GB peak anonymous
host memory and four compiled graphs. The signed sampler found 79,054
owners with matched controls. Job 28166 uses the same B4 K16 path for
6,000 updates. Its memory declarations include wider native fit tiles
and cold compiler processes. Held input preflight 28163 verified
218,896 W1 disjoint, 24,787 per NP500-table lane, 43,359 NP500-K128 and
19,703 H1 candidate rows. W1's paired baseline uses those 1,713
disjoint queries. Physics v3's published .17290 covers 2,750 queries.

Held job 28173 is queued after fit success. It scores all 331,532 signed
catalogue rows with candidate-local physics tiled at K16, a reused spectrum
trunk per eight-scan view, and one Judge pass after restoring the signed
candidate order. The largest signed spectral peak union has 10,029 peaks.
The Physics v3 replay used 766 wall seconds for 464,268 drawings. Budget
250–550 GPU seconds plus cold shape compilation for the smaller held read.
The direct comparator is the published Physics v3 score projected onto
the identical nominated drawings.

Same-slate baseline reproduction job 28179 matched the published NP500 and
H1 aggregates, including Physics v3 perm .086050 and rho .182573 on 426
usable queries. For W1 disjoint the matched baseline is .191462 for
Physics v3 and .315368 for Forward-v4. The W1 comparison uses these
disjoint metrics. Focused tests passed 45/45 in job 28175.
