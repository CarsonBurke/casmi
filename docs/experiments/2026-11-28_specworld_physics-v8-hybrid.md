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

The corrected extraction profile 28943 read 36,556 signed
acquisitions in 18 tiles. It visited 10.48M native edges without
overflow, found .14647 mean uncovered sqrt-weighted TIC, and took
83.90 s including cold setup. Torch reserved 3.72 GiB and host
anon peaked at 3.07 GiB. The H1 K512 lane uses its original, smaller
frozen scoring shape. Its historical device peak was 1.39 GiB.
Budget 3 GiB for H1 to include CUDA context and the new coverage
buffers, retaining its host cap and time limit.

K512 job 28971 sealed 576,125 physical pairs and 123.21M native
edges with no overflow. The maximum v5 drawing-score parity error
was 0.00000602, mean uncovered TIC .29863, elapsed 55.78 s,
and peak Torch reserve .684 GiB. The same 375k native item-pair
budget applies to rank and probe, compared with 1.25M for the
larger positive profile. Declare 3.5 GiB device for rank and
3 GiB for the 635-instance probe. Keep their host caps.

Probe lane 28973 scored 635 instances with 1.012 GiB Torch reserve
and 2.29 GiB host anon. Its mean uncovered TIC was .20130. The native
rank capacity uses the same 375k pair bound as probe and fixed H1, so
round rank's reservation to 3 GiB after these reads. Keep the
complete positive native job at the higher profiled capacity.

Extend native rank job 28978 to 465 s. It is streaming valid aligned
rows and had allocated about 13 of 30 MB of output after 219 s, at
5–6 MB per minute under shared load. The remaining stream plus flush
exceeds the predicted cold-plus-replay budget. No objective or scope
change.

Positive native job 28967 sealed all 1,601,698 acquisitions and
459,071,351 valid edges in 45.42 s. Mean uncovered TIC was .14811,
Torch reserve 3.60 GiB, and host anon 2.73 GiB.

Use one GPU lease for the residual profile and the subsequent
registered fit. The profile process exits before the fit starts so
their graph pools are disjoint and the fit can reuse kernel compiles.
The shell starts the fit only after successful profiling with a
weighted pass estimate below the permitted 720 s. V7 warm passes
took roughly 100–120 s on an otherwise free card. Forecast 100–260 s
warm wall for v8 with shared-load variance and up to 510 s profile
startup. Run one initialization and at most 14 complete passes.
Declare 14 GiB device and 8 GiB scope/9 GiB mlq host, four CPUs and
4,560 s for profile plus fit. The per-pass minimum is one update for
each of the 812 positive and 924 comparative tiles. Keep the registered
two-stale independent plateau gate and require its signed endpoint
before any challenger replay.

For qualified replay, reuse v7's measured five-panel and fixed-H1
likelihood tape schedules. The analytic work is one masked residual
forward per live candidate and one exact stock-score sum per drawing.
Forecast 15–90 CUDA-s plus up to 190 s cold setup for held, and
7–25 CUDA-s plus up to 150 s setup for K512. Use 6 GiB device and
6/7 GiB scope/mlq host for held, and 3 GiB device and 5/6 GiB host
for K512. Late joins reuse the fixed signed labels and run within
30 CPU-s and 2 GiB anon for panels, and 5 CPU-s/1.25 GiB for each
K512 or gate report. No trained result enters these reads before
the combined job releases its independent plateau endpoint.

Rank job 28978 reached 320,212 of 353,423 physical instances before
its extended lease expired. Its 2.5 GiB anon and 486,425 memory-high
events indicate random file pages were reclaimed under the host cap.
Discard the unsealed partial. Repack bounded blocks by exact packed
drawing and physical scan and undo the packing order before writing
the signed lattice companion. Keep every rank target, drawing and scan.

The rank retry packs repeated exact drawings and acquisitions in
bounded 32,768-pair blocks, then scatters scores and masks back into
certified lattice order. This reduces cold graph reads while retaining
the same 353,423 instances and every observation. Forecast 40–180 s
warm plus 180 s cold and file-page variance. Declare 420 s, 3 GiB
device, 6/7 GiB scope/mlq host and four CPUs. The extra host cap
covers measured file reclaim while preserving the 2.5 GiB anon floor.

Locality retry 28990 sealed all 353,423 rank instances and
28,520,793 lattice observations in 96.04 s. It used 542 native
tiles, verified 122,836,871 native edges with zero overflow, and
measured .15996 uncovered TIC, 1.25 GiB Torch reserve and 3.72 GiB
host anon. The combined preflight and fit is 28991. Held native
coverage and challenger-label reads use separate signed outputs.

Native held job 28966 finished the W1 tiles and stopped on a
recomputed score parity error (maximum absolute .04084 and scaled
relative .03668). The sealed stage, peak features, isotope matcher
source, and v5 checkpoint match the archive. The coverage reader
compiles a different graph to emit peak hits. The discrepancy's
numeric cause has not been isolated. The replacement 29008 checks
isotope edge totals against the signed staged inventory on every
tile, checks panel totals against the original score release, and
requires zero overflow. It reports recomputed likelihood deviations
without using them in the held hybrid. The hybrid adds the original
archived v5 likelihood verbatim. The fixed K512 lane retains the
strict score parity requirement and already passed. The 750 s
replay allowance covers the prior W1 stream, the remaining four
panels, and compilation. Shared host grant rises to four CPUs
for bounded tile ingress. These changes do not enter the fit.

The residual preflight completed in 407.76 s at 9.875 GiB Torch
reserve and 5.18 GiB host anon. Its median work by shape projects
52.99 CUDA-s per full pass. The sampled warm tail took 86.70 ms
wall and 86.69 ms CUDA per step. GPU-busy sampling over the brief
warm tail was 25%. The profile emitted no trainable endpoint.
Job 28991 started the registered fit after passing preflight.

### One-fit outcome

Job 28991 reached the registered independent plateau in four passes.
Probe losses were .87950, .87053, .86975, and .86984 over 157 groups.
Passes 3 and 4 each improved by less than the registered .003 minimum
relative to the selected pass 2. The released EMA digest starts
`c6590b922f9c0`. No continuation was run.

All four passes visited 6,406,792 positive scan draws and 354,516
same-formula lists (1,413,692 candidate evaluations). AdamW and EMA
both advanced exactly 6,944 updates. Fit wall time was 474.67 s after
the separate profile, with 168.87 s for the cold first pass and
84.33–98.80 s for the three warm passes. Over 6,784 captured steps,
warm wall time was 55.27 ms per step, CUDA-event intervals were
55.24 ms per step, and GPU-busy samples averaged 64.85% (55.08%
overall). The warm event intervals cover nearly all warm wall time.
Shared-run throughput exceeded the 52.99 CUDA-s per-pass floor
estimated from isolated tile medians. Peak Torch reserve was
9.74 GiB and host anon 4.94 GiB. The focused 18 tests, Ruff, and
record validation passed.
