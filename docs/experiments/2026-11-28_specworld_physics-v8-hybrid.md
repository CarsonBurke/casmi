---
date: 2026-11-28
line: specworld
arm: physics-v8-hybrid
status: planned
result: unknown
---

## 2026-11-28: physics-v8-hybrid (specworld)


The [reachable-lattice fit](2026-11-28_specworld_physics-v7-reachable-listwise.md)
improved W1 same-formula MRR by .03920 [CI .02327, .05461] but lagged
the explicit fragment likelihood. Test one hybrid fit. Freeze every
Physics-v5 tensor and preserve its full native score. For peaks with
no valid Physics-v5 mass match, add an intensity-weighted likelihood
ratio from a normalized full-lattice residual and an acquisition-only
noise gate. Use original TIC weights and retain absence cost on
grammar-uncovered peaks with no lattice match. Preserve the reachable
fragment support and full count-lattice escape route from v7.
Train the residual jointly with its reconstruction and same-formula
listwise losses over the frozen v5-plus-residual likelihood. Reuse the
full signed V4 roster, its approved rival lists, and the independent
probe. Freeze all inputs before reading held labels.

Predict a small positive gain over Physics-v5 both on the original
38,814-offer H1 K512 slate (v5 .57580) and competitive W1 same-formula
bags. Require permutation MRR at most .090 and median rho at most .15.
An assay that misses any gate leaves the lattice parked with failure
locus structure specificity. Record directional paired intervals,
right-panel scores, and the frozen E2E blend separately.

The exact frozen W1 same-formula control is .4122919614 on 1,181
competitive bags and 1,122 formula groups. The control is the archived
Physics-v5 endpoint on exactly the same W1 disjoint roster, using the
canonical metric-key and tie policy. The v5 SwapGuard anchors are
.089652 permutation MRR and .139394 median Spearman.

Profile the frozen extraction kernel on six representative fit tiles
per lattice capacity. The floor is a forward v5 evaluation and one
grammar-edge flag scatter per native tile plus a paired coverage mask
lookup per lattice observation. Based on the previous v5 native fit
and replay, expect 4–20 CUDA-s and 30–200 cold setup seconds. Declare
6 GiB VRAM, 5 GiB scope and 6 GiB mlq host, two CPUs, 250 s.

Build full frozen v5 companions with exact scores, grammar-uncovered
TIC, and corresponding sparse lattice observation masks. Reuse signed
v6/v7 positive, rank, probe, held and fixed-H1 geometry. Forecast
positive 120–270 CUDA-s plus up to 140 s setup, rank and probe
30–130 CUDA-s plus up to 90 s setup apiece, full held 40–170 CUDA-s
plus up to 180 s setup, and H1 K512 35–100 CUDA-s plus up to 100 s setup.
Use the profile's 6 GiB VRAM and 5/6 GiB host caps unless it measures
a different floor, two CPUs per lane, and separate queue scopes.

The residual matches the native uniform mass density range
`precursor_mz + 2`. The route's normalized mixture assigns a noise-only
cost when a grammar-uncovered peak has no matching lattice ion.
The full hybrid is an additive forward scoring law on signed draws.
At held replay, sum residuals directly and add the archived v5 drawing
scores exactly. Verify the native companion against those same scores
as a separate parity check so kernel rounding cannot decide the
replacement gate.

Profile the initialized residual against the measured frozen native
companions on twelve median-work tiles per live shape. V7's comparable
profile used 224 s wall including setup, 11.8 GiB measured VRAM and
5.27 GiB host anon. V8 adds native arrays and replaces the peak
reduction. Predict 20–65 CUDA-s, with up to 420 s for remaining cold
compilation and CUDA capture. Declare 13 GiB VRAM, 8 GiB scope and
9 GiB mlq host, four CPUs with two compiler workers, and 510 s admitted
wall. No sampled checkpoint is eligible for held replay.

The first 28943 attempt stopped before CUDA work because blocking
synchronization was set after the device opened. Initialize allocator
and scheduling flags before selecting the device, and retry the
same profile. Its dependent jobs were skipped by the queue.

Retain the full-lane frozen replay dependencies on the corrected
profile. The historical five-panel isotope replay used up to 5.02 GiB
host anon and 691 s including first-use compiles, so give that lane
7 GiB mlq host, 6 GiB scope and 590 s wall. The output dimensions and
checkpoint stay fixed.
