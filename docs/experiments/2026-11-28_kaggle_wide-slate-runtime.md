---
date: 2026-11-28
line: kaggle
arm: wide-slate-runtime
status: completed
result: 'Private dual T4 Stage 2 replay scored 204,728 rows across 400 W1 queries at K512 and up to five formulas. Cold wall 2,172.11 s, peak Torch reserve 11.049 GiB, 400/400 final top-1 agreement with the 5090 replay.'
topics: speed, kaggle-serving, forward-model, shortlist
scratch: data/tmp/kaggle_v8_20261128/runtime
---

## 2026-11-28: wide-slate-runtime (kaggle)

Qualify an exact 512-candidate inference path over 400 queries with at most five formulas per query.

Baseline and prediction

- The archived 400-query, dual-T4 v7-fix run spent 9,796 s from Stage 1 start through guided retrieval and 841 s on legacy Stage 2. The 16-query physical T4 active-v7 run spent 270 s on the seven new Stage 2 engines. Local FP16 on the frozen H1 parent did not finish Forward-v4.0 within the 16-minute replay limit after E2E completed. See the active-v7 autopsy and the historical kernel profile.
- Profile the archived Forward on a fixed H1 sample stratified by scan count. Carry each immutable candidate key and its ordered scan IDs into both executions. Score parity is same finite support, per-candidate log-likelihood and explained-fraction differences, and same within-query ordering within numerical ties. Use FP16 in both. Hold H2 sealed.
- Forward baseline profile prediction: 60–300 GPU s, under 3 CPU minutes, 2.1 GiB anon minimum for Python/Torch and mapped stores, 3.5 GiB predicted peak, 5 GiB cap. The minimum GPU work is one graph encoding per packed molecule unit and one fragment/scan decode per real pair. Time input packing and GPU execution separately on this same sample. Physical T4 is unavailable on the local host.

Ragged attention qualification

- The Forward-v4.0 cascade can split only query positions into at most 64-slot tiles and continue to read each query's whole key run. The native CUDA CUTLASS path uses the same full within-run softmax and has shape-static offsets. The packed SDPA path is the reference on identical slots. Direct Triton `tl.dot` was dropped from this path after offline SM75 codegen showed FP32 scalar FMA in place of tensor cores.
- The differential fixture uses unequal runs, a 549-slot long run, query-tile boundaries and padding. The gate is exact zeros on padding and `atol=.001`, `rtol=.002` on FP16 attention. Verify cold Inductor and CUDA graph replay on the 5090. Predicted cold CPU cost 5–45 s, GPU active time under 3 s, anon minimum 1.1 GiB for the test/runtime, estimated peak 1.7 GiB, and 2 GiB GPU cap. The kernel's minimum work is one QK and PV per attended pair and linear slot-state storage (approximately 1.2 MiB for the fixture's inputs and result).

The native FP16 attention pass uses GPU-built run boundaries and CUTLASS
variable-length attention. Compare eager and full-graph compiled model scores
on the same H1 rows. Predict 30–65 s eager and 30–120 s with a cold compiler on
the RTX 5090. Announce cold-start cost separately from packed inference once
measured. Expected anon peak 3.5 GiB and VRAM peak 3 GiB. Single graph
encoding and within-run attention over each real fragment remain the GPU floor.

Prepare a 400-query W1 capacity roster from the existing timsTOF cell
ledger, served formula order and immutable legacy rank. Use five formulas at
most, up to 512 native candidates per query, no truth fields. Price the roster
selection at 24–100 CPU s and 2.5 GiB anon, against one projected scan through
the three candidate tables. Before building graph packs, measure exact
candidate and scan counts and cache coverage. This cohort tests capacity.
H1 on the archived parent tests implementation parity.

- Job 28626 passed the FP16 differential, exact padding zeros and bitwise CUDA graph replay with Inductor fullgraph on the RTX 5090. Pytest took 8.05 s and job peak anon was 1.2 GiB. The pinned PyTorch 2.14.1+cu130 binary contains the `fmha_cutlassF_f16_aligned_64x64_rf_sm75` kernel with `HMMA.1688.F32` instructions. This verifies SM75 tensor-core code is present in the wheel. Physical T4 timing remains unmeasured.

### Bounded Forward resident collation

The native-order device matcher already has field-level parity in the guarded refit path. Test the live adapter with repeated molecule rows, overlapping scan groups across bounded pages and peak features enabled. Predict exact discrete fields and Float32 fields within 1e-7 of native collation. The analytic minimum is one shared scan table, three unique graph and scan tiles and one exact expansion/match per tile. The fixture needs under 2 GPU-s and under 2.5 GiB anon including compilation, with the first compile dominating wall and CPU time. Give a 4 GiB host cap and 2 GiB VRAM. Keep candidate scoring admission separate pending fixed-slate FP16 parity and a representative T4 benchmark.

Compare the resident packed preprocessing route on the same 24 H1 queries.
It gathers bounded pages of structure records, shares one scan table and runs
exact peak matching in a compiled GPU graph. Predict 25–100 s including cold
compile, 3.5 GiB anon and 4 GiB VRAM. The minimum stages each distinct graph
once per page, each requested scan once across the roster and matches each
real fragment/formula instance within its mass window. T4 FP64 throughput
can reverse the local preprocessing benefit.

The lazy whole-archive join exceeded the 4 GiB job limit (28629). Retain only
per-query top-K winners per 65,536-row archive batch, verify keyed alignment
before transferring scores by offset, and reduce those winners once. Updated
prediction 30–110 CPU s and 2.4 GiB peak, with the same one-scan minimum.

Repeat the existing 24-query, 39,808-pair Forward compilation with Inductor's
`TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1`. The default compilation can remove
intermediate FP16 roundings. Predict this switch brings maximum absolute
per-candidate log-likelihood error below .01 while holding all 24 top-four lists,
from .02496 with default compilation. Preserve candidate order, model and batch
shape. Expected cold cost 40–95 s wall, 2.5 GiB host anon and 1.5 GiB VRAM.
The analytic floor is the same 372 packed-buffer transfers and one model read
per real pair. This profile only addresses compile arithmetic on the RTX 5090.

The first streamed attempt (28639) retained Arrow backing buffers for winners
until concatenation and approached the same memory cap. Flush completed query
groups to a temporary Parquet stream, retain only the tail query, and reopen the
compacted winners. This bounds retained archive batch data to the overlapping
query. The scratch file is removed on exit.

28642 froze 400 W1 timsTOF queries at exactly 512 candidates each,
1084 acquisitions, 555,008 candidate–scan pairs and 200,601 distinct drawings.
322 queries use five formulas, and 78 use fewer. It peaked at 2.5 GiB anon.
The roster is for capacity only and does not consume truth or H2. Build the
matching graph/scan pack by gathering existing molecule records from the
shared cache and preparing only missing drawings. The graph gathering has a
floor of one read and one packed write per selected structure, plus one
spectrum preparation per acquisition. Predict 1–6 CPU minutes (conditional
on at least 95% cache hits), 2.5 GiB anon peak, and 0 GPU s. The store
copy streams directly into disk mmaps.

### Paired Forward read

| Implementation | Wall s | Reserved GiB | Max absolute log-likelihood delta | Rank changes |
|---|---:|---:|---:|---:|
| Archived packed SDPA | 61.13 | 1.508 | Reference | Reference |
| Shared scan cache and flat transfer, packed SDPA | 62.24 | 1.516 | 8.58e-6 | Top four identical |
| Shared scan cache and CUTLASS ragged FP16 | 31.67 | 1.516 | 1.10e-5 | All ranks identical |
| Full Forward Inductor, cold | 46.88 | 0.742 | .02496 | 102 rows moved by up to two ranks |

The 24 H1 queries had 3,072 candidate keys and 39,808 candidate–scan pairs.
All four ran FP16 on the RTX 5090 with the same ordered candidates and scans.
All 24 top-four lists and the entire finite support were preserved. CUTLASS
max explained-intensity delta was 1.79e-7. Separate jobs shared the GPU, so
the wall comparison measures these runs and has no controlled timing interval.
The CUDA stream intervals on the current packed fallback were 54.40 s for
model/aggregation and 0.70 s for transfer. CPU packing took 8.07 s.
The one-buffer change alone showed no clear wall-time gain.
Profiles and scores are in `data/tmp/kaggle_v8_20261128/runtime/`.

### Stage 1 and E2E changes

The C3 launcher admits an inverse catalogue only when the overlay pins it
and the database receipt matches. It mirrors candidate mass windows into
local storage before the frozen handoff. Existing native and sparse cache
fixtures, mirror failure tests, and six launcher admission checks passed in
CPU job 28621. The expected 400-query mirror wall is 211–267 s, estimated
from 54 of 92 shards under the archived mount I/O model. Stage 1 timings
above are from the archived physical runs.

The E2E reader admits intact 512-candidate lists. On the T4 fallback,
candidate-axis attention reads the context candidates plus self using
the existing mask. Peak-axis attention broadcasts the same per-query
scan bias, avoiding a 512 MiB repeat at 512 candidates, eight heads and
256 peaks. These changes preserve the full list in the comparative heads.

- Job 28640 preserved 24 top-four lists, but fell short of the predicted .01
  likelihood tolerance. The archive comparison had maximum absolute deltas
  .02187 log-likelihood and .00012202 explained fraction, with 116 of 3,072
  candidates moving by up to two ranks. Default whole-model compilation moved
  102, with maxima .02496 and .00014896. Eager Forward with compiled CUTLASS
  attention preserved all 3,072 ranks with .00001097 max likelihood error.
  Precision-cast emulation took 32.07 s, 2.1 GiB job peak anon and .857 GiB
  Torch reserved VRAM. The fused kernel remains the better-supported FP16 path
  for fixed-slate parity.

Test the resident preprocessing path with an eager model and native ragged
attention so whole-model compile drift cannot mask preprocessing parity.
The input, checkpoint, and batch shape are the same 24-query H1 witness.
With the GPU collation compile warmed, predict 20–55 s, under 3 GiB anon and
2 GiB VRAM. The work floor remains one shared scan table and one exact
matching pass per packed unit.

Resident CUDA fixture 28635 passed all three focused cases. The live fixture covered three graph pages with repeated molecule slots, six scan requests mapping to exactly three scan reads, non-contiguous source scan IDs, and the Forward peak features. All discrete packed fields agreed exactly and floating-point fields agreed at absolute tolerance 1e-7. The process reached 944 MiB anon. The cold CUDA fixture consumed 12.38 CPU-s.

The resident local model replay (28636) scored all 3,072 H1 candidates and 39,808 candidate-scan pairs in 28.86 s wall and 0.631 GiB PyTorch reserved VRAM. Against compiled Forward with the cached host collator, the maximum absolute differences were 1.0e-5 nats in summed candidate log-likelihood and 1.79e-7 in explained fraction. Against archived eager FP16 the corresponding maxima were .02496 nats and .000149, with all 24 top candidates unchanged. The separate jobs included different compile and contention conditions. Physical T4 uses a different FP64 rate for exact matching, so this is a parity receipt and a local wall measurement.

### Comparative E2E block read

28624 used released v10.2 axial weights and SM75-style dispatch on an RTX
5090. At K512/P256/H8, the context-plus-self path took median 17.08 ms vs
25.04 ms for dense masked attention. The block allocated 1.55 GiB vs
3.85 GiB. The same-slate tolerance passed (.002 absolute, .0005 relative).
Maximum absolute output difference was .003906 and mean absolute difference
was 1.58e-5. Broadcasting the scan bias saved a further 512 MiB with the
same attention outputs. Receipt:
`data/tmp/kaggle_v8_20261128/runtime-iso-attention/results.json`.

Combined CPU gate covers existing Forward, bundle, catalogue, resident and
E2E interfaces. Expect 20–55 CPU s and 1.5 GiB anon based on the component
suites. The minimum is one process importing Torch/RDKit and one execution
per fixed fixture.

The W1 pack build reused 194,929 of 200,601 drawings in the shared cache.
Next count exact Omni matches for each unique readable candidate–scan pair.
Predict 30–180 GPU s, 2.5 GiB anon and 5 GiB VRAM for one counted pass through
555,008 or fewer pairs, against a floor of gathering each registered graph
and counting its mass windows once. This count is reusable by the wide read.

Resident collation passed same-slate parity with whole-model compilation
disabled (28648). It scored all 3,072 rows in 25.03 s on the RTX 5090,
reserved 1.564 GiB and preserved all ranks. The largest differences from
archived eager FP16 were 1.05e-5 nats and 2.38e-7 explained fraction.
Enabling eager precision-cast emulation inside whole-model Inductor still
moved 116 ranks, so the wide qualification uses eager model orchestration
and the compiled matching and attention kernels. The GPU resident path is
opt-in pending physical SM75 timing.

The prepared W1 pack has 204,728 readable rows and 554,827 readable
candidate–scan pairs. Sixty-five unsupported drawings account for the 72
rows omitted by the existing scorer. The Stage 2 capacity replay uses the
released engine checkpoints on this fixed pack. Its W1 arm has no live RAG
sidecar and cannot establish a whole-recipe timing. Keep separate E2E,
Forward, TreeCross, writer and Stage 2 ranker receipts. Predict 450–1,800
GPU s on the local 5090, plus 60–300 CPU s for shared feature setup, 5 GiB
anon and 12 GiB GPU reserve. The work floor is one shared Omni read and
one per-model encoder wherever their weights differ, one decode per real
pair and one ranker row evaluation per readable candidate.

The combined CPU gate passed 112 tests and skipped 10 CUDA tests. The
unchanged fork-after-Polars kpack test hung in its 60 s deadline in job 28649.
Check the identical fixture on main to separate a pre-existing fork issue
from the serving changes. This fixture runs one graph gather on each side
of one pipe and should take under 12 CPU s and 1.2 GiB anon without the
hang. Keep the test's own deadline unchanged.

Reduce the queued count declaration from 7 to 4 GiB VRAM. CountShape
transfers only formulas, scan conditions and peaks. It allocates neither
fragment tensors nor model activations. The 1M-pair packing target caps the
per-step arrays, and the result vector is 2.2 MB. Revised peak estimate is
2–3 GiB including context, compiled workspace and graph pool. This replaces
the unadmitted oversized declaration.

The unmodified main fixture also hung (28655). The old test waited for the
child before draining an 8,192-byte pipe. The result contains 57,830 bytes.
Writing the result into the fixture's temporary directory preserves the
fork check and removes the pipe deadlock. The combined CPU rerun passed
113 tests with 10 CUDA skips (28656). Dedicated CUDA fixtures cover the
new attention and resident paths.

### Exercise the signed RAG path at K512

28657 counted 554,827 pairs and 317,777,974 fragment instances in 23.31 s
after setup. Query acquisitions exactly match their signed W1 RAG roster.
Rebind the 1,594 already guarded W1 donors and the same separate physical
reference store to the new candidate pack. Verify the archived input
digests and acquisition rows, then build the active v3 library and topology
companion at the served capacity of 25 donor slots. There are four archived
eligible donors per supported query, so this is representative of W1's
evidence density. It provides a measured lower bound for a full 25-donor
live search. Factory test covers all 512 signed candidate keys in order.
The unadmitted no-library job 28659 was superseded.

Predict 2–8 CPU minutes, 4 GiB anon for the one-pass signed library build
and no GPU work. Required work is one descriptor gather per candidate and
one reference spectral projection per donor. Preserve only the sidecar and
parent receipts.

The W1 E2E shape audit shows why the narrow default is wasteful at K512.
Three buckets pad 317.78 million real fragment pairs to 683.10 million.
Sixteen eager wide buckets reduce that to 486.60 million (−28.8% vs three).
Padded edges fall from 829.42 million to 566.07 million (−31.8%).
The maximum whole-query bucket still holds 6.35 million pairs. This change
keeps complete query batches and applies to wide eager reads. Compiled and
CUDA graph callers retain three shapes.

The replay sets a 13 GiB Torch allocator limit in addition to declaring
its host GPU lease. An RTX 5090 run can test the width and memory cap under
SM75-style dispatch. Its timings remain local, with no physical T4 claim.

### 13 GiB cap failure and fragment encoder fix

28670 failed during the shared Omni backbone at 187.7 s, with 11.74 GiB
allocated and a further 2.14 GiB requested by the fragment MLP's GELU.
The archived FP16 fallback had tiled the cut gathers while retaining the
whole-slot FP32 sum and full-size hidden activations. Tile the first affine,
the FP32 sum, the FP16 cast and the pointwise MLP tail together, retaining a
single final output and at most a 64 MiB FP16 hidden tile. Training,
compiled callers and the other precision kernels take their existing paths.

Predict a bounded tile drops more than 4 GiB of peak activations at the
former failing shape. First measure FP16 score parity with strongly
different tile widths in the fixture, then replay the 24-query H1 witness.
Fixture minimum is one pair of three-graph reads and resident buffers.
Predict under 3 GPU s and 1.5 GiB anon. Fixed H1 replay minimum is the
original 39,808 candidate–scan pairs, with 20–60 s wall and 3 GiB VRAM.
Repeat the 400-query capped run with the same pack, roster and sidecar.

The forced-small-tile FP16 CUDA fixture passed (28698). The H1 archived
comparison (28697) preserved all 3,072 candidate ranks. Maximum absolute
differences were .00284 nats and 1.23e-5 explained fraction. The reshape can
change the cuBLAS algorithm while retaining each mathematical operation and
FP16 cast boundary. The capped 400-query retry is 28699.

A second fixed-slate witness reads the released H1 E2E checkpoints on the
same 24 scan-stratified queries. Reuse the archived counted graphs,
fingerprint sidecar and signed RAG donors. Compare RAG and no-RAG scores,
absent probabilities and top-four order to the completed archived E2E
tape. No Stage 1 rebuild or additional screening is needed. Predict 25–150
GPU s, 4 GiB anon and 11 GiB maximum GPU reserve. The minimum is a shared
Omni read over exactly 39,808 candidate–scan pairs and the two existing
Iso heads. This is a parity probe on the RTX 5090 and preserves the
archived Iso device dispatch.

The tiled retry 28699 passed the first memory fault and then hit the
cascade geometry update at 268.9 s, with 12.61 GiB allocated and a further
550 MiB requested. The caller's right-hand-side expression kept the full
unprojected fragment tensor live until the cascade returned. Release it
immediately after projection. Keep the already-rounded FP16 geometry
across the ragged attention layers, apply the two geometry projections
serially, and drop completed intermediates before the next stage. The
large no-grad FFN can add each row-wise tile into its own residual buffer
in place. These changes preserve the order and precision of additions.
Predict at least 1.5 GiB less live memory at the former failure and re-run
the unchanged 400-query capacity pack at the 13 GiB cap.

The signed RAG route planner now groups native fragment slots and counts
core/modified hits in one compiled CPU pass per batch. It preserves every
signed guard and native formula order. The bitwise parity fixture covers
alias bags, both 64-bit mask words, missing formulas and null fragments.
Existing route feature and vector-Jacobian tests passed (11 tests, 28720).

The H1 E2E 24-query probe (28714) scored every row. Compared with the
corresponding rows from the archived 154-query run, it moved 131 RAG ranks
and 126 no-RAG ranks. The top-four sets were unchanged, with ordering
changes on two RAG queries and one no-RAG query. Maximum score changes
were .01329 and .01114. Sixty RAG and 83 no-RAG rows exceeded the
existing .002 absolute plus .0005 relative comparison. The archived
control fitted its batch shapes on all 154 queries. Re-run its exact
release code and weights on the same 24-query cohort to match shape and
isolate numerical drift. Predict 100–250 GPU s, 4 GiB anon and 11 GiB
reserve. The GPU floor remains 39,808 paired candidate–scan reads shared
by both heads. Neither test uses answer labels.

### Bound the Omni edge readout

28723 passed both earlier memory faults and hit the 13 GiB cap in the
Omni readout. A dense edge gather requested 1,024 MiB with 12.57 GiB
allocated (173.6 s). Tile the edge MLP and reduce complete peak groups
with the original reduction block alignment. The real edge, candidate and
peak supports stay intact. Padding edges never reach the reduction.
Train/compiled execution retains its existing dense route. Predict a
reduction of more than 2 GiB on the peak read, owing to the bounded
gathers and one-hot edge input. CPU fixture minimum is three paired
small edge reductions and 0 GPU s. Predict under 12 CPU s and 1 GiB anon.

The readout CPU suite passed 27 tests (28747). Check the tiled and
dense routes under actual FP16 CUDA with a deliberately small tile
crossing peak and reduction boundaries. Predict under 2 GPU s,
under 1.5 GiB anon and 1 GiB GPU use including the context. The minimum
is two reads of one small edge table.

The release-code rerun (28733) on the identical 24-query batch plan
passed the E2E numerical gate. All 3,072 candidate ranks and all
top-four orders were identical in RAG and no-RAG. Maximum absolute
changes were .001435 and .001485, respectively. No scores exceeded
the existing .002 absolute plus .0005 relative tolerance. Maximum
absent probability change was 3.22e-6. The earlier wider-control
comparison mixed different fitted shapes. The matched release took
159.51 s and the tiled reader took 150.34 s on the shared 5090.
These separate leases do not establish a speed ratio.

The FP16 CUDA readout fixture passed its same-shape numerical tolerance
(28754). The full 400-query retry with the tiled edge read is 28750.

28750 cleared the Omni readout and reached the IsoFormer head, whose
edge MLP tried a 3.71 GiB one-hot conversion with 10.81 GiB allocated.
Share the peak-aligned streaming reduction across Omni and IsoFormer.
Both retain their respective MLPs, dtype conversions and responsibilities.
Validate against the native joint reader and the dense readout fixtures.
Expected under 20 CPU s and 1.4 GiB anon. Before repeating the full slate,
qualify the highest counted edge tail of the actual W1 workload at the
same 13 GiB cap. No modeled candidate or acquisition is added.

Tail rehearsal uses the union of the eight highest observed W1 fragment
counts and the eight highest observed edge counts. It shares the bound
materialized table, spectra, edge counts and library sidecar with the
400-query roster. Query filtering leaves whole 512-candidate groups.
It is a peak-memory benchmark, not a throughput estimator. Expect
40–240 GPU s plus cold model setup, 4 GiB anon and at most the 13 GiB
allocator claim. Work floor is one graph and peak read per observed pair
for each exact released scorer. Run the full set after the tail gate.

The shared tiled reduction passed the combined CPU gate (28772). The
existing dense end-to-end parity remains bitwise. Forcing single-edge
tiles on the same mixed RAG/no-RAG fixture introduced FP32 differences
below 1e-6 and passed the separate tiled comparison. The actual 13 GiB
capacity tail is job 28773.

The 14-query tail (28773) completed E2E in 106.41 s, resident
Forward in 217.09 s and TreeCross in 9.48 s at the 13 GiB cap.
It included 7,910,466 edges in one query and 5,561,577 fragment–scan
pairs in another. Writer setup failed before scoring because the scratch
launcher omitted the checkout root from the Python path. Fix that
launcher and profile the remaining writer phase on the same fixed tail.
The quality gate also compares host-cached and resident Forward on the
tail so the choice of packer is driven by measured work. Each comparison
reads the same 48 scans and 7,168 or fewer admitted candidate rows.
Predict 30–260 s per phase, 4 GiB anon and 6 GiB VRAM. The analytic
minimum is one shared scan encoding per acquisition and one read per
released model on the frozen slate.

On the same dense tail, the cache-backed host Forward (28789) scored
all 7,168 candidates in 58.01 s and 1.082 GiB reserved. It used 371
batches, 19.27 s of host packing and 48.55 s of model stream time.
The earlier 217.09 s resident phase included its cold graph kernels
and the preceding E2E step's allocator state. This comparison does
not isolate the two effects. Use the faster observed host packer for
the local 400-query runtime bookend, with the same exact CUTLASS
reader, and profile the resident tail separately. This keeps the
physical T4 packer choice open.

The corrected writer tail replay (28788) scored all 7,168 candidates
on all four channels in 134.04 s, with 1.949 GiB reserved. Approximate
subphases were 7.89 s analog retrieval, 6.35 s spelling pack, 82.60 s
writer-v5 and 37.20 s writer-v4. The 400-query joint replay is 28795.
The separately profiled resident tail is 28797. These diagnostics
preserve the frozen table and use released weights.

The separate resident Forward tail (28797) took 231.00 s and 1.248 GiB
reserved. Its output matched the 58.01 s host-packed tail bitwise on
both channels across all 7,168 rows. One shared scan upload took 0.04 s
and four graph pages took 3.43 s. The first expansion took 2.09 s.
The resident path attempted 519 expansions for 371 returned batches.
All 148 extra attempts reported edge overflow and 47 also reported a
raw-window overflow. Expansion and the synchronous status check
accounted for 212.83 s of wall time including waits for the shared GPU.
The dense tail therefore exposes a serving-shape and synchronization
problem after numerical parity. The full timing arm uses host packing.

### 400-query capped replay result

28795 completed Stage 2 in 1,898.70 s on the RTX 5090 with SM75-style
FP16 dispatch and a 13 GiB Torch allocator cap. The peak torch reserve
was 10.857 GiB and peak anonymous host memory was 5.184 GiB. All
204,728 readable candidates from 400 queries were scored, with a
maximum width of 512 candidates and five formulas. The output digest
verifies 204,728 distinct keys and finite LightGBM scores. All strict
engine channels were finite. The four writer channels were each
finite on 204,677 rows (99.9751%).

| Stage | Wall seconds |
|---|---:|
| Shared Omni and E2E RAG/no-RAG | 1,082.16 |
| Forward-v4.0 with host packer and ragged CUTLASS | 619.09 |
| TreeCross with library evidence | 78.12 |
| Both writer DB readers | 83.20 |
| Stage2-v5.3 LightGBM | 0.88 |
| Total including feature setup and output | 1,898.70 |

E2E stream intervals were 959.83 s for the shared Omni pass and
119.29 s for its two heads. Forward used 1,744 batches, with 538.50 s
of host packing, 6.27 s of transfer and 233.60 s in the timed model
stream. Intervals overlap. Shared GPU activity and file-cache reclaim
affected wall time. The replay used an existing candidate roster and
1,594 guarded W1 donors across 399 queries, placed in the served
25-slot layout. It did not run a fresh Stage 1 or live donor search.
The active-v7 physical 16-query run logged E2E 57.64 s, Forward
15.99 s, TreeCross 25.49 s and writer DB 146.20 s. The archived .518
400-query v7-fix run logged 9,796 s for Stage 1 plus guided retrieval
and 12,668 s through publication. These physical receipts use
different rosters from the W1 capacity replay.

Output: `data/tmp/kaggle_v8_20261128/runtime/w1-wide-stage2/`.
The 17,282,048-byte scored Parquet SHA-256 is
`1dd190818a97c465381f9a9eabcf33ae0ef28fe41d0959769c934d9cf898a9aa`.
Candidate metadata absent from the historical capacity roster follows
the existing neutral defaults. This is a capacity qualification, with
no board-quality read. The physical T4 timing gate and the faster
host-free Forward path remain open. Active-v8 remains held and .518
v7-fix is the control.

### Physical two-T4 benchmark prediction

Run the frozen 400-query W1 slate with two query-disjoint shards on
private Kaggle T4s. Each device gets at most 13 GiB reserved by Torch.
Expect a reprised Stage 2 wall time of 1,600–5,800 s after localizing the
runtime and fixture, with native Forward and fingerprint cache misses
included. The low end assumes overlap of the two GPU workers. The high
end allows for older GPU throughput and a cold shared host. Leave time
for final keyed comparison and receipts within the 7,200 s notebook cap.
The previous physical 9,796 s Stage 1-plus-guided receipt is the Stage 1
reference. The benchmark uses the W1 capacity roster's frozen
nominations and donor sidecar.

Verify row keys and missing-score masks and report absolute differences
and rank agreement per channel relative to replay 28795. Report scope
and timings separately from numerical parity. The analytic floor is
one sequential read of the fixture and one model evaluation per
released reader for each admitted graph and scan. Local staging
predicts under 3 CPU-min and under 1 GiB anonymous memory, with one
sequential read and compression of roughly 5.6 GiB.

The fixed fixture was staged in private Kaggle dataset
`marvintmb/casmi-wide-w1-t4-fixture` v1. The 518.47 MiB archive has
SHA-256 `c02ec1c3ec432cf67638b05ed25abe334d314ee651c66496a15690e3605d7261`.
Payload staging job 28887 used 57 MiB peak anonymous memory. The
archived-output preflight (28892, 0.71 GiB peak anon) verified that
the two 200-query shards recombine every keyed row and rank across
13 channels. Their counted loads are 112,762,236 and 112,749,540
edges. The benchmark has a 13 GiB per-device Torch cap.

Kaggle accepted private notebook
`marvintmb/casmi-w1-wide-slate-runtime-benchmark` v1 with a 7,200 s
session limit and a 7,100 s in-process alarm. The server returned
private metadata with T4, internet disabled and zero competition
sources. The source, upload receipt, accepted metadata and
logs are under `data/tmp/kaggle_v8_20261128/runtime/t4-private/`.

Version 1 verified both Tesla T4s (SM75) and the pinned Torch
2.14.1+cu130 runtime. Setup took 294.34 s. Both shards stopped before
scoring because the notebook wrapper queried device properties before
configuring the allocator. It exited after 361.57 s. Version 2
moves allocator setup before any CUDA probe. It preserves the model
code, data, roster, offline/private settings and 7,200 s cap.

Version 2 completed the cold 400-query benchmark in 2,172.11 s
including 225.69 s setup and 1,944.84 s from setup to scored output.
Stage 2 itself took 1,882.05 and 1,887.92 s on the two T4s. The peak
Torch reserve was 11.049 GiB on the larger shard. All 204,728 keys
and all score finiteness masks matched the RTX 5090 reference. Final
ranker top-1 matched on all 400 queries and 153,750 candidate ranks
were unchanged. The same 25 keys were selected for 366 queries. Their
order matched for 199 queries and the mean top-25 set overlap was
99.66%. The timings qualify fixed-slate capacity. The raw score
differences include both hardware and batch-plan effects.

| Stage | T4 shard 0, s | T4 shard 1, s |
| --- | ---: | ---: |
| Shared Omni and E2E | 785.30 | 798.18 |
| Forward-v4.0 | 369.10 | 359.77 |
| TreeCross | 197.04 | 195.83 |
| Both writer DB readers | 465.90 | 469.84 |
| LightGBM | 1.63 | 1.15 |
| Total Stage 2 | 1,882.05 | 1,887.92 |

Forward used FP16 ragged CUTLASS on both cards. Cold candidate
preparation took 74.16 and 65.40 s. Host packing took 175.29 and
172.32 s and overlapped 251.91 and 256.53 s of model-stream intervals.
This is the cached host packer qualified on the 5090. The result
leaves the resident packer's dense-tail timing gate open.

### Physical implementation parity prediction

Use the last approved benchmark version to pair the archived release
and wide-serving implementation on identical Tesla T4 hardware with
the previously qualified H1 24-query, 3,072-drawing cohort. Preserve the
query batch plan, acquisition IDs, signed donors, frozen weights and
13 GiB cap. The pair includes E2E, Forward, TreeCross, both writer DB
readers and the final ranker. Expect unchanged support and E2E scores
within .002 absolute plus .0005 relative, as on the matched 5090
comparison. Forward should preserve the top candidate and stay within
.003 nats and .0001 explained fraction. Final ranker ranks are measured
with exact key ties. Predict 200–750 s per shard, excluding cold setup.
The analytic floor is one evaluation of each reader per drawing and
38–40k candidate–scan reads in each arm. Prepare the private fixture
with one sequential read of the 1.2 GiB archived pack and sidecars,
under 1 CPU-min and 1 GiB peak anonymous memory.

The matched slate contains 39,808 candidate–scan pairs, with up to
seven formula groups on H1. Its private fixture dataset
`marvintmb/casmi-h1-matched-t4-fixture` v1 contains the hashed
pack, acquired scans and existing guarded donors. The packed truth
flags are all false. SHA-256
`4ad1531991baccab8ed35581b9845c01c8c7942d355fa9073e5be6db15596eaa`.
Notebook v3 runs both arms on separate Tesla T4s of the same model
with the 7,200 s cap.

### Physical H1 implementation parity

Private v3 completed on two Tesla T4s in 926.85 s,
including 179.79 s of setup. On the same 24 owners,
3,072 drawings and 39,808 candidate–scan pairs, the
Forward wall time was 173.54 s for the stock FP16
reader and 119.35 s for ragged FP16. Reserved Torch
memory peaked at 9.082 GiB. Both arms scored every
reader channel on every drawing.

E2E, Forward and both Writer DB channels matched
bit for bit. TreeCross RAG and no-RAG differed by at
most .00342. Final Stage 2 preserved 3,052 of 3,072
candidate positions and all 24 first answers. The largest
final score difference was .06690. This receipt binds
the fixed H1 Stage-2 slate on matching physical cards.
[T4 runtime](../../data/tmp/kaggle_v8_20261128/runtime/v5-issuance/h1-output-3/wide-t4-benchmark.json)
[T4 parity](../../data/tmp/kaggle_v8_20261128/runtime/v5-issuance/h1-output-3/wide-t4-parity.json)
