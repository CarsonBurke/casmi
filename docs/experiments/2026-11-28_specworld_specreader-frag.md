---
date: 2026-11-28
line: specworld
arm: specreader-frag
status: planned
result: "Native preflight reaches 11.24 ms/update and 70.72% warm GPU activity. Sealed fold 0 passes three-source CUDA mining and updates on 32 owners at 16.13 ms/update. Zero V4 fit epochs, held gates pending."
topics: architecture, forward-model, neural-ranker, shortcut-leakage, eval-protocol, speed
code: src/casmi/specworld/fragment_reader.py, scripts/specworld/profile_fragment_reader.py, scripts/specworld/read_fragment_reader.py
scratch: data/tmp/specreader_frag_20261128
---

## 2026-11-28: Fragment-peak reader

Predict W1-disjoint conditional MRR@25 of at least .5574, with positive
paired gains on NP500 and H1, and SwapGuard perm at most .090 and rho at
most .12. The [W1 structure spread audit](2026-11-28_specworld_physics-v6-structure-spread.md)
measured the .4574 Forward-v4.0 reference on 1,181 competitive bags. The
[reachable listwise arm](2026-11-28_specworld_physics-v7-reachable-listwise.md)
improved v6 with only a small same-formula loss on top of positive
generative training and missed the permutation gate. Train the reader
directly on exact same-formula identity with the signed family and copy
routes, independently selected plateau, and current-model hard-negative
refreshes across catalogue, Writer V5 and formula-preserving edits.

Reuse the v5 native graph, fragment-bitmask pooling and oriented cut
features. Factor attention through formula groups so all fragment origins
contribute to a mass match without duplicating a peak edge for each
origin. Give the peak a separate soft path over the entire candidate's
fragment set and include missing expected ion mass in the readout.
Withhold route, library and candidate provenance from the score. A
candidate-only readout is structurally excluded. Candidate-dependent
agreement across unrelated real spectra is still possible, so read the
signed SwapGuard before transfer. Keep H2 sealed.

The compute floor is one graph and fragment encoding per distinct
drawing in a tile, one observed peak encoding per acquisition, one
lookup per native mass-window edge, and per-formula variant reductions.
Multiplying peaks by fragments is unnecessary. Set the actual staging
and GPU budgets from admitted input counts and a representative
native-path profile before queueing the fit. Qualify warm wall seconds
per complete V4 epoch and independently sampled GPU activity. Select
only at the independent held-loss plateau.

### Native-path profile registration

Profile two fixed V4 legacy-rival windows with four keys per owner and
all their measured peaks and acquisitions, plus recipient-conditioned
signed swaps. This measures matched reader forward and backward,
independent of completion of the three-source mining tape. Use AdamW
with zero learning rate and publish no endpoint. The useful staging
floor is one read of each native drawing, one full-peak copy and lattice
search per virtual acquisition, and exact candidate–acquisition mass
window counts. Forecast 30–120 CPU-s, 1.5–4 GiB anon and a 6G cap with
four CPU slots and 180 s admitted wall. Plan GPU memory and update rates
from the staged shapes before GPU admission.

CPU staging 29236 admitted 64 four-key owners and all 344 of their
right acquisitions. The maximum was 512 peaks. No selected drawing had
a two-cut fallback. The shared static shape has 75,904 fragment rows,
292,416 candidate ion rows, 236,544 candidate peak rows and at most
706,834 widened mass windows. Staging required 8.37 CPU-s and 1.43 GiB
peak anon. Computing raw window counts by variant kept the trim
workspace off the host. Each of the two profile tiles is 15.51 MB.

Profile 128 captured updates. One update needs the six graph blocks at
128 channels, native fragment pooling, 706,834 bounded window slots,
and roughly 12 million candidate-peak by variant binary searches in
the shared native matcher. The fragment MLP alone needs about 15
GFLOP forward per tile. Moving 15.51 MB across the host link takes
roughly 0.6 ms at 25 GB/s before the graph's reads. Forecast 20–85 ms
warm per update, or 2.6–10.9 device seconds for the 128 timed updates,
with 2–4 GiB Torch reserve, 1.5–4.5 GiB host anon plus compiler
variance. Declare 6G host scope, 7G mlq memory, 6 GiB device and three
CPU slots. Admit 300 s including cold compile and capture.

Read the frozen comparator rows from the v5 and v6 releases to pin the
numerical target before scoring Arm A. The signed key joins, conditional
ranks and family resamples have a floor of the projected comparator
tables plus one exact rank per competitive bag. Reserve 3–15 CPU-s,
under 1 GiB anon and a 2.5G cap with two CPUs. The report covers both
NP500 lanes and the signed table permutation.

### Fixed comparator read

CPU job 29238 reproduced both comparators from signed identical drawing
and acquisition records. Conditional MRR@25 uses expected ties and
one best-scored drawing per exact metric key. Intervals resample
precursor formulas, pairing the arms within each bag.

| Panel | Bags | Forward-v4.0 | Physics v5 | v5 minus v4.0, 95% CI |
| --- | ---: | ---: | ---: | --- |
| W1 disjoint | 1,181 | .45740 | .41229 | −.04510 [−.06169, −.02854] |
| NP500 table | 470 | .62475 | .61083 | −.01392 [−.03495, +.00716] |
| NP500 K128 | 475 | .61737 | .60274 | −.01464 [−.03509, +.00592] |
| H1 K128 | 126 | .26429 | .22011 | −.04418 [−.08865, +.00109] |

The strict permutation and rho gates fail for both comparators.
Forward-v4.0 scores .09589 and .20140, and Physics v5 scores .08965
and .13939. [Comparator receipt](../../data/tmp/specreader_frag_20261128/comparators.json).

### Fit inventory gaps

The signed V4 archive has 583,032 acquisitions above 128 peaks out of
1,601,698. It has 2,480 distinct drawings with a two-cut fallback,
accounting for 10,722 acquisitions. Full-peak staging can use the raw
scan ordinals. Three-cut fallback records need an exact overflow path.
The switch archive intersects the V4 roster at 234,654 owners with
1,407,918 existing edits. Its older split leaves 1,391,108 of those
without explicit metric keys and requires V4 veto and duplicate checks.
The signed Writer V5 checkpoint is available. Its released sample
archive is outer data, which cannot furnish V4 fit proposals. The
completed matched-formula K40 nomination archive covers fold 0 only.

Cold profile 29237 reached the 300 s execution cap during GEMM
autotuning and emitted no timing. Host anon peaked at 3.9 GiB. Reuse
compiled and autotuned cache entries for one retry on the same geometry.
Use zero-filled packed host slots for the retained profile inputs.
Budget 4.5–5.5 GiB host with a 6G scope and 7G mlq cap, 6 GiB device,
three CPUs and 150 s admitted wall. The timed device-work floor and
update count are the same as the first attempt.

CPU job 29242 reused the existing full-peak `kmine2512` spectra pack and
reproduced both clean tile hashes. The signed draws retain all 1,601,698
raw peak counts in that pack. The profile tiles contain 42,431 and
56,698 three-cut fragment rows, respectively.

The cache-assisted retry 29241 reached 150 s during Inductor
compilation. It had spent 3.3 GiB peak anon. Switch the profile to the
default Inductor GEMM selection and keep the model, BF16 update,
capture and 128 timed steps fixed. Declare the same host/device
capacities and four CPUs for compilation. Allow 250 s admitted wall
for compilation, capture and the fixed measurement.

Default-compiler profile 29243 completed 128 captured updates at
7.81 ms wall and 7.81 ms CUDA per update, with 0.93 GiB Torch reserve
and 2.49 GiB host anon. The warm window lasted one second and returned
only three process-utilization samples (36.33% mean). Repeat the same
real tile pair for 4,096 timed updates to measure sustained activity.
The replay floor is 32.0 GPU-s at the measured rate, including about
2.5 s of host copy work at 25 GB/s. Forecast 30–45 s warmed replay and
3–12 s cached startup, 2–3 GiB host anon and up to 1.7 GiB device
including context. Declare 4G host, 5G mlq, 3 GiB device, three CPUs
and 75 s admitted wall. Both profiles perform zero fit epochs.

### Sustained throughput read

Job 29246 replayed 4,096 updates at 11.238 ms wall and 11.237 ms CUDA
per update. Warm process activity averaged 70.72% over 165 NVML
samples. Activity including startup was 55.86% over 210 samples. The
run used 2.16 GiB peak host anon and 0.93 GiB peak Torch reserve.
The profile used zero-learning-rate AdamW and completed zero fit
epochs. Scaling 32 owners per step to 240,400 gives about 84 GPU-s
of replay at this shape. Live loading, larger fragment geometries,
three-source candidate refresh and epoch coverage have separate costs.

The full signed fit remains unadmitted. It needs the complete
same-formula proposal and mining path for all four folds, a V4 Writer
issuance and edit admission, and an exact path for the native
three-cut overflow drawings. A plateau checkpoint, held ranking,
strict SwapGuard result and Stage-2 feature remain pending.
H2 stayed sealed.

[64-owner input receipt](../../data/tmp/specreader_frag_20261128/profile-input-packed/manifest.json) ·
[128-update profile](../../data/tmp/specreader_frag_20261128/profile.json) ·
[4,096-update profile](../../data/tmp/specreader_frag_20261128/sustained.json).

### Fold 0 optimizer and mining debug

The lead assigned the common three-source roster to ranker-union.
Use the two signed fold 0 legacy-rival tiles to debug live updates
while the roster is assembled. The current model rescores each slate
and admits its two highest-scoring legacy negatives. Verify that all
eight planned AdamW and EMA updates occur, CUDA capture succeeds,
and model weights and EMA remain finite. Publish a technical receipt
only. The development replay has zero full V4 epochs and produces no
checkpoint or accuracy evidence.

The floor is eight native updates over the existing two geometries,
about 0.09 GPU-s at the sustained preflight rate before adding
optimizer and EMA overhead. Forecast under 0.5 GPU-s for warm replay,
plus a fresh compiler graph for the mining and EMA operations. Use
three CPUs, 4G host scope, 5G mlq memory and 3 GiB device based on prior
capture. Allow 105 s admitted wall for compilation and verification.

### Fold 0 exact fragment overflow preparation

Prepare the 562 distinct native truth drawings in fold 0 whose original
three-cut enumeration overflowed. Use their cached exact atom hydrogen
counts, verify atom and bond order against the native pack, and rerun
the same enumerator with its internally derived capacity. Write only
the replacement rows and a native-row bridge. The floor is one drawn
graph lookup and exact enumeration per fallback drawing. Predict
15–60 CPU-s, 0.1–0.4 GB packed output and 1–2 GiB peak anon. Use two
CPU slots, a 3.5G cap and 120 s admitted wall.

The first update exercise reached capture and all eight update
counters. Repeat the same two tiles with weight decay disabled and
require both the weights and EMA to change. This rules out accepting
weight-decay-only movement. Keep the same GPU and memory declarations
with a 75 s admitted limit. This remains a numerical check.

CPU job 29270 restored all 562 signed fold 0 overflow truths. The
replacement geometry contains 7,372,913 fragments and at most 54,729
per drawing. Packing took 5.93 CPU-s and 1.02 GiB peak anon and produced
227 MiB. [Fold 0 overflow receipt](../../data/tmp/specreader_frag_20261128/fold0-overflow/manifest.json).

The weight-decay-free CUDA exercise (29281) verified eight updates
of all 122 parameter tensors and EMA, with both sets of weights
changing and remaining finite. The five captured calls averaged
8.28 ms wall. The brief replay had no warm process-utilization sample
and covered zero V4 epochs. [Technical receipt](../../data/tmp/specreader_frag_20261128/fold0-gradient-debug.json).

Check the overlay through the native collator on two four-owner
fold 0 tiles, each with repaired truths. Preserve all raw acquisitions
and exact-key legacy rivals. The floor is one bounded copy of the
native and repaired drawing records used by the tiles, one raw peak
and formula annotation pass per virtual acquisition, and exact
widened-window counts. Budget 5–20 CPU-s and 1–2 GiB anon, with two
CPUs, a 4G cap and 65 s admitted wall.

The four-key archive did not provide eight competitive repaired truth
bags. Switch the compatibility check to pairs and keep eight distinct
owners. CPU job 29294 staged 67 right acquisitions with eight repaired
truths and no two-cut fallback. It used 4.33 CPU-s and 1.18 GiB peak
anon. The pair tiles carry 44,414 and 48,935 three-cut fragments.

Run the finite-update check on these two repaired tiles. The candidate
fragment capacity is 59,776 and the ion-row capacity is 189,248.
Budget eight native updates and under 0.5 GPU-s for warm replay.
Use the earlier update-debug declaration of 4G host, 5G mlq memory,
3 GiB device and three CPUs, with 105 s admitted wall for a new shape.

CUDA job 29300 verified all eight AdamW and EMA updates on the
repaired tiles, with finite and changed weights. Five captured calls
averaged 11.60 ms wall and 9.28 ms CUDA. Job-wide activity was 9.06%
including compilation, with no warm NVML sample. The earlier
weight-decay-free run was 1.03% job-wide including startup. Both
checks completed zero full V4 epochs. [Overflow update receipt](../../data/tmp/specreader_frag_20261128/fold0-overflow-debug.json).

The shared-roster reader validates the sealed owner ranges, exact
target and veto keys, same-formula identity, and the source bit counts.
It accepts partial source coverage for fold 0 development and requires
all three sources in each fold for fit admission. The completed
development checks leave full-roster refresh and compact fit staging
pending. There was no held or SwapGuard read.

### Shared fold 0 edit-stage debug

Ranker-union released 182,343 edit negatives on the signed 60,941
owners. Use a deterministic 32-owner slice with three admitted
negatives per owner, keeping complete right acquisitions. Verify exact
formula parity in packed geometry and current-model bit-4 negative
selection in CUDA. Heat and loss statistics from this development
path have no evaluation role.

The preparation floor is one shared graph/fragment-cache lookup per
selected edit drawing, 128 packed drawing references, and one
annotation pass per virtual acquisition. Forecast 6–24 CPU-s and
1–2 GiB anon, with two CPUs, 4G cap and 65 s admitted wall. The GPU
check keeps eight updates, up to 0.5 useful GPU-s and a fresh static
shape. Declare three CPUs, 4G host scope, 5G mlq memory, 3 GiB device
and 105 s admitted wall.

CPU job 29321 admitted the shared release and packed 96 edit
negatives for 32 owners with 191 right acquisitions. Peak anon was
0.99 GiB over 4.58 CPU-s. The independent source join recovered the
exact truth and the first three sorted edit keys for all 32 owners.
CUDA job 29325 asserted two admitted bit-4 rivals per bag and
verified all eight finite AdamW and EMA updates. The five captured
calls averaged 4.70 ms wall. Job-wide GPU activity was 10.97% with
startup, with no warm activity sample and zero full V4 epochs.
[CUDA check](../../data/tmp/specreader_frag_20261128/fold0-edit-debug.json).

Restage with the exact edit producer's receipts and the molecule
cache's namespace/generation recorded. Verify the packed tile hashes
stay identical. The expected floor and budget match the measured CPU
check, with two CPUs, a 3G cap and 45 s admitted wall.

CPU job 29341 verified both stage inputs against the exact-edit
producer and sealed the drawing stores and generation. Its two tiles
were byte-identical to the update inputs. [Bound input receipt](../../data/tmp/specreader_frag_20261128/fold0-edit-bound/manifest.json).

### Shared fold 0 V7 stage debug

Use ranker-union's uniform catalogue stage after its producer
completes. Stage 32 routed owners with one truth, the two highest
eligible catalogue ranks and one eligible scored-tail candidate per
owner. Preserve canonical key order for mining tie breaks and all
right acquisitions. The development update checks the same capture,
finite weights, EMA, and two-source-eligible-rivals assertion as the
edit test, using catalogue bit 1. It supplies no held or fit evidence.

The CPU floor is one receipt and owner-range admission pass over
the shared stage, 128 drawing lookups and copies, and one annotation
pass per virtual acquisition. Forecast 8–35 CPU-s and 1.5–3 GiB anon.
Use two CPUs, 5G cap and 90 s admitted wall. Budget eight CUDA
updates and under 0.5 warm GPU-s. Allow 105 s for fresh compilation
and execution, with three CPUs, 4G host scope, 5G mlq and 3 GiB device.

The source audit reproduced 2,400,686 catalogue negatives across
60,889 owners, with no wrong-fold, wrong-formula, self-key or blocked
key rows. Maximum dense and physical ranks are 40 and 512.
The bounded CPU stage (29355) depends on ranker-union's uniform
stage (29316), and the CUDA check (29356) depends on 29355.

CPU staging admitted 32 owners, all 266 right acquisitions, and no
two-cut fallbacks in 6.62 CPU-s at 1.71 GiB peak anon. CUDA job 29356
verified two bit-1 rivals per bag and eight finite AdamW and EMA
updates. Five captured calls averaged 11.93 ms wall and 9.65 ms CUDA.
GPU activity including startup averaged 15.28% with no warm activity
sample. The check completed zero V4 epochs.
[CUDA receipt](../../data/tmp/specreader_frag_20261128/fold0-catalogue-debug.json).

### Shared fold 0 three-source debug

The exact Writer release reproduces 280,918 unique negatives across
57,892 routed owners. The complete recipient list matches all 60,941
fold 0 owners. The audit found no wrong-fold, wrong-formula, truth-key
or V4-veto rows.

Use the combined stage for the next numerical check so the same
capture exercises every source. Choose two exclusive rivals from each
of the catalogue, Writer and edit pools for 32 owners, preserving
canonical key order and all right acquisitions. CPU intake binds all
three producer receipts. The device sees proposal bits only in mining
and uses a separate current-model quota of one per source. Assert
three distinct active rivals per bag and eight finite AdamW and EMA
updates. No endpoint or held read is issued.

The CPU floor is one owner-range scan and 224 drawing references,
plus one exact annotation pass per virtual acquisition. Forecast
10–40 CPU-s and 1.5–3.5 GiB anon. Use two CPUs, 5G cap and 105 s
admitted wall. Budget eight updates and under 0.5 warm GPU-s, with
three CPUs, 4G host scope, 5G mlq memory, 3 GiB device and 105 s
admitted wall for compilation and execution.

Source flags are packed with the candidate cells in the sealed tile,
so graph replay receives the flags and geometric inputs together.
The CPU stage (29361) depends on the combined producer (29329), and
the CUDA check (29362) depends on 29361. The Writer-only stage is
covered by the combined check's Writer quota.

The combined seal contains 2,836,988 distinct owner/key pairs across
all 60,941 routed owners, each with at least one rival. It admits
2,400,686 catalogue, 280,918 Writer and 182,343 edit source memberships.
CPU job 29361 staged 32 owners with 192 rivals and 158 right
acquisitions in 7.11 CPU-s at 1.84 GiB peak anon. An independent key
join verified the exact truth in every bag, six sorted distinct rival
keys, two exclusive rivals per source, and the flags in every packed
candidate cell. All staged drawings used three-cut geometry.
[Combined roster seal](../../data/tmp/ranker_union_20261128/specreader-hard-negatives/packed/fold-0/manifest.json),
[tile manifest](../../data/tmp/specreader_frag_20261128/fold0-mixed-tiles/manifest.json).

CUDA job 29362 verified three distinct current-model rivals per bag
and eight finite AdamW and EMA updates. The five captured calls
averaged 16.13 ms wall and 13.86 ms CUDA. GPU activity including
startup averaged 10.62%. The captured window returned no warm GPU
activity samples. Peak host anon was 2.45 GiB. The check completed
zero V4 epochs and issued no held or SwapGuard scores.
[CUDA receipt](../../data/tmp/specreader_frag_20261128/fold0-mixed-debug.json).

### Sealed full V4 intake and preparation

Ranker-union sealed all four folds with 11,190,696 exact negative
owner/key pairs and 240,400 owners. The independent Arm A roster
reader admitted each fold, including every source flag, target
formula, owner offset and veto key. The root SHA-256 is
`5ca2e6ab882f144d214c5eb04fe20c93d76c0363a3e73db43d74cf3ceaaf1c63`.
[Shared manifest](../../data/tmp/ranker_union_20261128/specreader-hard-negatives/packed/manifest.json).

Reuse the qualified quarter treatment on all four signed routes.
The 1,200 component-closed fold 0 owners remain the fixed selection
set. Veto their exact keys from gradient proposal cells on every
fold. All 240,400 owners enter either the update or selection path
with their complete signed acquisitions. Bind the full endpoint to
the root seal and all eight drawing and acquisition receipts. Keep the
quarter checkpoint and read separate.

Reuse the physically sealed fold 0 banks. Prepare folds 1–3 once
with compact acquisition banks and exact three-cut drawings. The
drawing floor is one cache lookup per unique selected drawing, one
exact enumeration for each new overflow graph, and one packed
record copy per reused draw. The 1,918 additional truth repairs and
proposal pack forecast 1,380–2,450 CPU-s, 3–4 GiB peak anon and
48–64 GiB of packed drawings, with four CPUs and 6G cap. The
acquisition floor is one feature pass per physical scan and one
formula-matching pass per distinct right or conditioned wrong slot.
Fold 0 cost 340.74 CPU-s and 1.19 GiB peak anon. Forecast 850–1,400
CPU-s across the three additional folds on four CPUs, 7G cap
including reclaimable mapped pages, and 48–58 GiB of mapped banks.
Stream folds one at a time in the producers.

Reuse the sealed quarter held banks for W1 and both SwapGuard
views. The NP500 and H1 K128 lanes add 546,196 candidate/acquisition
terms. Their preparation forecast is 25–100 CPU-s and .9–2.5 GiB
peak anon under four CPUs, 5G cap and 180 s admitted wall. Full held
scoring covers 1,213,070 physical candidate/acquisition terms.
Budget 25–120 useful GPU-s and compiler/IO variance, three CPUs,
5G host scope, 6G mlq cap, 5 GiB device and 360 s admitted wall.

### Folds 1–3 bank receipts and hold

Drawing preparation reuses fold 0's exact proposal repairs by SMILES. It
then enumerates only the repairs it still lacks. All three folds were
written to uncompressed extents.

| Fold | Drawings job | Wall | CPU-s | Peak anon | Repairs reused / new | Acquisitions job | Wall | CPU-s | Peak anon |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 29622 | 334 s | 384 | 4.59 GiB | 263 / 5,637 | 29623 | 199 s | 378 | 1.17 GiB |
| 2 | 29624 | 556 s | 371 | 4.85 GiB | 267 / 6,565 | 29625 | 144 s | 377 | 1.07 GiB |
| 3 | 29626 | 525 s | 360 | 4.71 GiB | 237 / 5,942 | 29627 | — | 349 | 1.16 GiB |

Each drawing bank holds 19–21 GB and each acquisition bank about 18 GB.
All four folds open through `open_drawings` and `open_acquisitions`.
The full fit is on hold. The
[quarter read](2026-11-28_specworld_specreader-frag-quarter.md#rosterw1-gap-diagnosis)
found that the bank under-samples same-formula catalogue rivals, and
these banks share that bounded challenger design.
