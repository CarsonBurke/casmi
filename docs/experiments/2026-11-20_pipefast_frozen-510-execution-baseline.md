---
date: 2026-11-20
line: pipefast
arm: frozen-510-execution-baseline
status: completed
result: frozen .510 40-query replay baseline: 462 wall-s, 890 CPU-s, 7.2 GiB anon; writer cache restore cuts writer serve 66.5 to 17.7 s with exact parity; threaded inverse loader saves CPU, no clear wall gain
topics: speed, kaggle-serving
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16258 at b2b89c7b
---
### Pipefast · Frozen .510 execution baseline (2026-11-20, registered)

Run the v4 W1 overlay and c2-interleave release with the full v4 scoring budgets on 40
competition-placeholder queries. Select sorted positions 5, 15, …, 395 by scan count,
median precursor m/z and molecule ID, then retain every acquisition. Compare optimized
arms to the frozen release on the same ordered sample and device. The writer advances
one RNG stream across queries, so the full Kaggle run is a timing reference. Record
the exact issued SMILES in order and keep keyed scores at each changed stage. Use the
shared RDKit cache, as in local replays. The v4 T4 run had a cold cache.

Predictions before preparation. Conversion reads under 5 MiB and writes under 1 MiB
of test inputs. Its data payload floor is under 10 MiB plus the converter runtime.
Expect 3–12 CPU-s, 4–18 wall-s and 0.4–1.0 GiB peak anonymous memory including imports
and Numba compilation. Allow 35 s for a cold compile and concurrent I/O.

Predictions before scoring. Expect roughly 0.45M catalogue rows, 0.55–0.7M stage-1
pool rows, 1.6–2.3M inverse pairs, 3–4M guided seed-window memberships, 20k stage-2
slots, and up to 20,480 writer trajectories. Budget 0.35–0.9 CPU-h, 75–200 device-s
and 350–740 wall-s on RTX 5090, including cold analog index generation, local
cache lookup and shape compilation. Peak anonymous RSS prediction 8–14 GiB,
dominated by the corpus analog index build. A streamed index needs at least about
1.9 GiB of output arrays if held in memory, plus spectrum and sort workspace. Online
working data should be sub-GiB per bounded stage before runtime and workers. Expect
under 12 GiB GPU allocation. Use six workers and an eight-core affinity set, leaving
two cores for compilation. Cap the GPU attempt at 870 s.

Initial arithmetic floor, to refine from stage counters. The inverse cross head alone
does about 172 MFLOP/pair of projections at 65 query tokens and width 256. True query
lengths and graph lengths determine attention and fragment pooling work. At 1.6–2.3M
pairs, the unpadded projection term at 65 tokens would be 275–396 TFLOP. The frozen
padded gather also moves up to 330 kB of BF16 graph states and cross keys per pair
before attention, a logical payload of 528–759 GB. The optimized roofline must price
unique state reads and compulsory outputs separately from these repeated gathers.
Exact guided search needs up to five 2048-bit intersections per admitted seed,
followed by a bounded top-20 per window. It can stream packed rows from the existing
isomer store. Library search requires the score reductions and traversal of matched
spectral postings. Stage 2 requires the forward graph, fragment and condition work
for usable shortlist pairs and the peak-density reduction. The writer requires
autoregressive steps for each active trajectory plus likelihood reads for placement.
Apply dtype-specific tensor throughput and memory-bandwidth bounds and keep shape
compilation, caches, host work and copy overlap visible in the measured comparison.

[Profiler](scripts/pipefast/benchmark.py) · [Frozen T4 log](data/tmp/insert_20261119/v4_out/casmi-w1-writer.log)

Preparation measured 3.90 wall-s, 3.34 CPU-s and .178 GiB peak anonymous memory
in the dedicated conversion scope. All 122 acquisitions survived. The exact
window census reads only mass on intersecting row groups. Predict ≤3 CPU-s,
≤5 wall-s and <.4 GiB anonymous peak for Arrow, Polars, bounded row groups and
runtime imports. It does no fingerprint or candidate scoring work.

The sample has 501,645 raw catalogue rows, 1,543,872 initial catalogue/scan
pairs, and 3,481,829 guided window memberships. The guided comparison bound is
17,409,145 reference pairs, or 557,092,640 64-bit intersections before grouping,
assuming five distinct references. Reading one 256-byte fingerprint per window
membership would be 0.89 GB before reuse. The mass census reads 2.90 MB across 55
row groups in .227 wall-s, .194 CPU-s and .101 GiB peak anonymous memory. There
are at most 61,000 stage-2 candidate/scan slots. [Sample and scope receipts](data/tmp/pipefast_20261120/baseline/stages.jsonl)

The v4 T4 timestamp differences give the following wall reference. Cache construction
is estimated from the full fp and graph progress timers inside initial inverse.
The library interval's cause is still open. A previous local cold-file replay of the
same corpus and full visible population finished its library feature interval in
12 s, including JIT (perf-integrate, mlq 19123).

| Frozen v4 stage | Wall-s on 400 placeholder queries |
|---|---:|
| Process setup, release mount, conversion and retrieval | 83 |
| Initial edits and pool merge | 392 |
| Initial inverse, including about 2,978 s in fingerprint and graph cache fills | 4,288 |
| Library features | 765 |
| Analog index, search and features | 881 |
| Stage-1 ranker | 725 |
| Guided seed search, edits and merge | 2,303 |
| Guided inverse and other evidence | 404 |
| Guided ranker | 817 |
| Forward, peak readout and Stage-2 ranking | 380 |
| Plain-selection, writer handoff and issued list, including a 794 s writer stage | 923 |

The library projector and compiled guided ranker on `perf-integrate` have useful
component measurements on a later source/data binding. The full-pool prebuilt
inverse replay also shows that changing cache row order can change all six score
columns. Preserving row order restored bit parity over 5,596,466 rows. Each reused
optimization needs same-source parity on this sample before being adopted.

Local baseline queued as mlq 21968 through `scripts/e2s/submit.sh`. The run uses
the default allocator in place of expandable CUDA segments because the loaded
615.71.09 kernel module and 620.70.06 NVML library disagree. The stage durations
describe this local configuration.

H1's first successful inverse slice motivated separating the CPU producer.
For the same 40-query population, time frozen catalogue retrieval and initial edits,
full `JointBlocks` mapping and formula setup, then 16 spaced blocks in cache order.
A block holds about 8,000 candidate rows. Expect about 129,000 chosen candidate rows
and 0.4M scan pairs. Predict 120–470 CPU-s and 55–220 wall-s with warm shared
fingerprint/graph rows. A cold append is visible as a separate cache phase. Peak
anonymous RSS prediction 3–7 GiB due to the old index joins. A block needs its packed
tower input plus 29 bytes per pair/peak for fragment evidence, about 45–60 MB
at 24,000 pairs, plus graphs, arrays, and the process runtime. RSS is sampled inside
a dedicated scope. Cap at 290 s. GPU cost is zero.

The first CPU launch (21981) stopped at import because the harness filename
`profile.py` shadowed Python's standard-library module. It made no measurements.
The renamed harness uses 21984 for CPU preparation and 21985 for the GPU baseline.
The superseded GPU job 21968 was canceled before admission.

CPU attempt 21984 reached 501,836 retrieved rows in 1.81 wall-s and 5.37 CPU-s.
It then hit a cgroup OOM during legacy generation after edit products, with
12.0 GiB anonymous RSS at the kill and 49.92 CPU-s charged. The frozen value-cache
join materializes the modern shared identity cache. The local measurement now
uses the project's bounded reader for the same shared cache records in both
release processes. It leaves checkpoint, chemistry producers, scoring and
ranking source frozen. This is a local store adaptation. Cold Kaggle figures
above come from the untouched kernel.

The local baseline reuses Astra's receipt-bound legacy-layout entropy reference
for the same frozen corpus. The cold index build remains in the T4 timing above
and in the earlier full-corpus CPU replay (87.97 s, mlq 19220 on perf-integrate).
The shared projection consumes the frozen index and verifies exact layout and
search on a fixture. [Index receipt](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/w1/entropy_reference/complete.json)

CPU preparation succeeded on 21984 attempt 2 after the reader adaptation. The
dedicated scope used 232.46 CPU-s in about 90 wall-s and sampled 3.72 GiB peak
anonymous memory. The cgroup lifetime peak reached 12 GiB including file pages.
Initial pool has 604,024 rows. Both cache fills commit to the shared stores.

| CPU producer | Wall-s | CPU-s | Sampled anon peak GiB |
|---|---:|---:|---:|
| Catalogue and library-window retrieval | 1.95 | 6.33 | .81 |
| Initial generation | 16.70 | 22.74 | 1.24 |
| Initial merge | .15 | .37 | 1.41 |
| Fingerprint lookup and append | 17.32 | 84.12 | 3.72 |
| Graph lookup and append | 20.28 | 95.32 | 3.04 |
| Complete inverse-block setup, including both lookups | 40.24 | 182.23 | 3.72 |
| 16 of 75 inverse blocks, one host process | 30.55 | 20.64 | 1.41 |
| 15 blocks after first-use preparation | 11.86 | 7.56 | 1.41 |

The 16 blocks contain 127,599 structures and 392,014 pairs. Across the last 15,
tower packing uses 3.67 CPU-s, fragment enumeration 1.88 CPU-s and fragment matching
1.33 CPU-s. The first block alone uses 13.07 CPU-s including JIT. The complete
mapping and partial-cold record build dominate this read. This supports reading the
existing canonical graph store before changing the cross head. It does not price a
different cache population or explain the T4 library interval.

[CPU breakdown and counts](data/tmp/pipefast_20261120/baseline/cpu/stages.jsonl)

Read-only canonical coverage/byte audit prediction. Compare both existing drawn
record encodings for the same sample's distinct raw DB SMILES, using keyed
lookups and memory maps. Peak memory floor is the active row-group decode plus
two matched key vectors. Predict 10–40 CPU-s, 10–55 wall-s, and 1–2.5 GiB
anonymous peak including lookup and Numba compile. Use at most four cores,
zero GPU, and a 95 s limit. Missing records count toward coverage. The audit
does no RDKit featurization.

The read-only audit (21993) found 501,636 canonical records for 501,645 distinct
raw database drawings. All paired records match the legacy inverse layout byte
for byte after hydrogen and charge clipping, preserving atom and bond order.
The other nine exist in the legacy cache. Pool-generated drawings and resulting
scores are outside this audit. It used 24.50 CPU-s, 64.12 wall-s and 2.43 GiB
peak anonymous memory. Wall time exceeded the 55 s upper prediction. Mapped
file pages also brought the cgroup lifetime peak to its 8 GiB cap.
[Audit script and receipt](data/tmp/pipefast_20261120/audit_graphs.py) · [Counts](data/tmp/pipefast_20261120/graph-audit.json)

Canonical repacking benchmark prediction. Use the legacy graph append published
by 21984 and restrict the timed arm to drawings already in the canonical store.
Compare every byte and offset against that append in 4,096-row chunks. The
minimum work is reading canonical arrays and writing the legacy representation
once in the release's order. Expect about 60–130 MB of graph bytes, depending on
matched coverage. Predict 6–30 CPU-s, 6–70 wall-s including cold read variance,
under 2.5 GiB anonymous peak, six workers, zero GPU and a 100 s time limit.
The comparison does no RDKit work and writes only to experiment scratch.

#### Complete 40-query local replay

Job 21985 issued all 40 ordered submissions with zero fallbacks. The dedicated
scope records 462 wall-s, 890 CPU-s and 7.2 GiB peak anonymous memory. Activity
tracking started before scoring. An uninitialized record pointer invalidated all
activity counters in the W1 process. The writer subprocess loaded the fixed
collector and reported no dropped records. The GPU entries below are CUDA kernel
duration sums. CPU and memory are scope measurements. Within the writer subprocess
the scope also contains the waiting W1 process. Nested stage rows overlap.

| Stage | Wall-s | CPU-s | Peak anon GiB | CUDA kernel-s |
|---|---:|---:|---:|---:|
| Initial retrieval | 2.85 | 7.42 | .85 | 0 |
| Initial edits and merge | 30.54 | 33.93 | 1.39 | 0 |
| First inverse, 1,856,344 pairs | 44.61 | 95.28 | 4.03 | pending |
| Library features, 58,716 pairs | 7.37 | 9.16 | 3.41 | 0 |
| Analog search and initial features, shared index | 21.83 | 74.60 | 4.86 | 0 |
| First ranker | 32.65 | 33.43 | 4.15 | 0 |
| Guided seed search | 66.34 | 272.48 | 6.23 | 0 |
| Guided fingerprints within seed search | 44.59 | 244.81 | 6.11 | 0 |
| Guided inverse, 111,539 pairs | 22.43 | 54.03 | 6.08 | pending |
| Guided ranker | 43.30 | 44.50 | 4.28 | 0 |
| Forward, at most 61,000 pair slots | 36.41 | 66.87 | 4.27 | pending |
| Stage-2 peak readout and ranker | 1.95 | 1.85 | 3.08 | pending |
| Writer seam, including ranking exchange | 107.68 | 134.82 | 7.16 | 10.86 |
| Writer incumbent likelihood within seam | 43.02 | 53.65 | 4.73 | 2.97 |
| Writer generation and its likelihood within seam | 55.88 | 72.56 | 7.16 | 7.90 |
| Final metric-key deduplication | 3.06 | 11.64 | 3.41 | 0 |

The inverse counter gives 302.27 and 18.23 TFLOP for pair-specific
cross projections. Those projections alone take at least 1.44 and .087 s at
209.5 dense half-precision FP32-accumulate tensor TFLOP/s. The full floor is higher
after adding attention, fragment reductions and the towers. Copying the old
129-token state/key layout per pair would expose about 650 GB of logical traffic
across both passes. Peak-bandwidth time for one traversal at 1,792 GB/s is about
.36 s. This is a traffic estimate for that layout. The fused plan need only read
each compact graph state where consumed. [RTX 5090 architecture](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf)

The guided fingerprint term is the first large warm CPU cost. The exact mapped
plan replaces RDKit and the large dense seed gather with the existing isomer-store
rows, the original mass boundaries, and top-k with the original tie breakers.
The ranker ran effectively single-threaded under the benchmark's OMP limit, so its
wall time prices that local configuration. Compiled boosters are a separate A/B.
The writer spent 10.86 kernel-s and .16 summed copy-s. Its own incumbent-likelihood
timer reports 33.56 s, including cold compilation and host work outside kernels.
Prioritize persistent compilation and overlapping setup before changing writer
computation. The exact T4 policy and budget stay fixed.

[Stage receipt](data/tmp/pipefast_20261120/baseline/stages.jsonl) · [Issued lists](data/tmp/pipefast_20261120/baseline/submission.csv) · [Writer receipt](data/tmp/pipefast_20261120/baseline/writer/report.json)

Predict 35–125 wall-s, 15–65 summed device kernel-s, 100–260 CPU-s and 3–8 GiB
anonymous peak to repair the W1 counters. Replay the three neural stages on
their saved keyed populations under the same versions and BF16 device selection.
Compile cache and stage-1 molecule records are already populated. Analytic cross
projection minimum remains 1.53 s across both inverse passes, and this replay
loads the same forward records/slot inputs as the full job. Limit to 170 s.

Graph packing finished (21999). Of 252,839 legacy misses appended in 21984,
217,243 already have canonical records. Repacking those records in a private
legacy cache preserved every row position, offset and byte against the old
append. It produced 69.62 MB in 9.88 CPU-s inside the fill scope, followed by
the comparison. The total was 4.85 wall-s, 11.06 CPU-s and 2.52 GiB peak anon.
The older 20.28 wall-s and 95.32 CPU-s included the other 35,596 rows and a
different cache state, so the times do not define a paired speedup. The
component test covers signed charges, clipped hydrogens, the empty graph,
128 atoms, existing records, drawn-cache misses and repeated SMILES.
The two structure-store fixture suites passed (64 tests). [Pack receipt](data/tmp/pipefast_20261120/graph-pack.json) · [Replay script](data/tmp/pipefast_20261120/pack_graphs.py)

The local change reads the existing canonical store and fills the existing
legacy cache. A Kaggle release needs a staged canonical snapshot and a writable
miss path before it can benefit. Full issued-list parity remains a separate gate.

Mapped guided selection prediction. Rehydrate first-stage references from the
40-query inverse scores and analog hits with the exact frozen ranker and CPU
producers, then compare every selected seed column against job 21985. The
recorded baseline stage took 66.34 wall-s, 272.48 CPU-s and 6.23 GiB anon.
The mapped variant reads the existing packed store and performs at most
557M word intersections, plus a lookup and literature/key tie resolution.
Budget 12–45 wall-s, 10–60 CPU-s, and 1–4 GiB anon for selection. The preceding
reference rehydration may add 35–85 wall-s, 50–120 CPU-s and 4–6 GiB anon.
Cap the linked phases at 175 s, six workers and zero GPU.

The corrected collector (22003) measured 13.00 kernel-s and 1.28 copy-s for
initial inverse, .768 kernel-s and .064 copy-s for guided inverse, and .808
kernel-s and .218 copy-s for forward. Respective phase wall times were 27.96,
5.54 and 18.29 s on warm saved rosters. No activity records were dropped.
The dedicated job took 58 wall-s, 144 CPU-s, and 3.6 GiB peak anonymous memory.
The stage outputs were unequal on bitwise repeat. This qualifies device timing
on the selected rosters and provides a repeat control for the parity gate.
The peak readout uses CUDA and its original 0.25 s wall measurement remains. The LightGBM stage runs on CPU. [Corrected counters](data/tmp/pipefast_20261120/baseline/gpu-activity/stages.jsonl)

Predictions for same-sample end-to-end parity. Keep the frozen runtime, corpus,
neural checkpoints, rankers, writer policy, query order and both shared lookup
adaptations. Replace only the graph fill and guided selection implementation.
Mount the existing drawn and packed Morgan stores. Stage graph and inverse
records are warm, so the dedicated cold-graph replay is the graph fill cost
comparison. Expect the 3.48M-member guided stage to remove most of its 272
baseline CPU-s. Budget 220–430 wall-s, 430–680 CPU-s, 22–45 kernel-s and 4–8
GiB anonymous peak. The work floor is bounded packed selection plus the same
exact neural and ranker work inventoried above. Cap the lease at 550 s.
Gate on identical ordered issued SMILES for all 40 queries, preserving all
reported score differences and candidate memberships.

Stage arithmetic checks on the same frozen sample. The ranker ensembles have
3,000 trees each. Initial Stage 1, guided Stage 1 and Stage 2 perform 1.812B,
1.922B and .060B tree evaluations respectively. Each evaluation traverses the
chosen path. Feature construction requires query and formula reductions, with
roughly one pass over the consumed columns per reduction. A compiled tree
runtime can reduce branch and instruction overhead while preserving the folds.

The forward device reports 6,883,815 peak-density layout slots and 61,000
acquisition/candidate slots before structural eligibility. Exact work includes
one graph encoding per distinct encoded structure, its fragment reductions,
and a likelihood reduction per peak after candidate/ion matching. The current
packing schedules graph encodings per acquisition group of up to four, so
a candidate with more views can pay repeated graph work. The lower bound on
the density payload alone is 13.8 MB in FP16, before the graph, fragment and
ion tensors.

The c2 writer's packed spellings contain 762,683 incumbent and 158,988 written
teacher-forcing positions after dropping BOS. It reads written positions
with their own spectra and under the prior. The eight width-512 decoder
layers require roughly 58.72 MFLOP per position in self/cross projections and
feed-forward linears. This term alone prices the two likelihood phases at
.214 + .089 s on the 5090 or .689 + .287 s on a T4 at dense FP16 peak rates.
Attention, masking, evidence encoders, vocabulary heads and memory traffic
add to that bound. Generation schedules 512 paths on each of 40 queries
with 23 positions per graph replay. The schedule therefore uses between
0.47M and 3.30M path/position slots. The variable count of replay launches
and active positions was not saved. Preserving the draw stream rules out
changing query order or the random-consumption schedule by default.
[Format and profile](data/tmp/pipefast_20261120/baseline/writer/report.json) · [T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)

The first guided parity reconstruction (22010) stopped on a pool-key mismatch
before selection. The retry reuses archived keys only for exact matches on
(qid, SMILES, formula), after checking that every unmatched row has one match
in the archived population. This handles the frozen library lookup's alternate
connectivity keys on the same drawing while preserving the original scorer
inputs. The dependent job 22013 was skipped. The replacement full replay is
22014. All 71 focused cache, guided and pool tests passed. The current forward
cache's mounted-snapshot handling was also tested against every cache column
on a fixture with one covered and one uncovered drawing.

Guided seed parity passed on 22010 attempt 2. One alternate library key was
rebound to the archived key on an identical drawing. Reconstructed
references reproduced all 8,800 frozen seed rows with exact scores and
provenance. Selection used 12.01 wall-s and 16.99 CPU-s, versus 66.34 and
272.48 in the full baseline. The mapped selection phase reached 1.34 GiB
sampled anonymous memory in its process scope, versus 6.23 GiB with the W1
baseline process retaining upstream state. Reference reconstruction ran
separately at 76.02 wall-s and 98.46 CPU-s and is outside selection timing.
[Guided measurements](data/tmp/pipefast_20261120/guided-indexed.json) · [Reconstruction receipt](data/tmp/pipefast_20261120/guided-references.json)

The frozen-overlay staging fixture preserved every checkpoint and fold file
and matched the unchanged entry point. The Kaggle asset and writer seam suite
passed (51 tests). It uses local fixtures. No Kaggle/T4 execution of the new
overlay is recorded.

Combined issued-list gate passed (22014). All 40 submitted CSV rows match
baseline bytes, including the order of all issued SMILES. Both inverse rosters,
all 20,000 Stage-2 keys and all 640,566 W1 ranking keys match. Inverse maxima
match bit for bit. The largest inverse mean shift is 7.63e-6, with unchanged
null masks. Forward likelihood and explained fraction differed by up to
.015162 and .000460, and 181 W1 rank scores differed (max .18295). The
unchanged-source 22003 repeat also had score differences. The acceptance
gate is the ordered issued lists, and the recorded forward/rank differences
are not declared a general numerical tolerance.

| Same-sample measurement | Frozen baseline | Optimized |
|---|---:|---:|
| Full wall-s | 462 | 272 |
| Full CPU-s | 890 | 431 |
| Peak sampled anon GiB | 7.2 | 6.8 |
| Guided selection wall-s | 66.34 | 10.72 |
| Guided selection CPU-s | 272.48 | 14.23 |
| Writer seam wall-s | 107.68 | 26.69 |

The writer source, cache identity and sampling policy were identical. The
optimized process reused compilation artifacts and more chemistry cache
rows. The aggregate reduction cannot be attributed to the graph and guided
patches alone. The guided interval and the separate graph experiment price
those changes directly. The optimized forward peak readout used .032 kernel-s
inside .13 wall-s. No new T4 timing has been run.
[Issued-list and score parity](data/tmp/pipefast_20261120/parity.json) · [Optimized scope and stages](data/tmp/pipefast_20261120/optimized/stages.jsonl) · [Optimized issued lists](data/tmp/pipefast_20261120/optimized/submission.csv)

Ranker thread-budget prediction. Compare 1 and 6 native LightGBM prediction
threads on the same matrix reconstructed for the 604,024-row base pass. Use
the frozen five boosters and exact fold-mean bits as the gate. The workload
is about 1.81B tree evaluations. Expect 25–42 CPU-s per arm, 30–40 wall-s at
one thread and 7–18 s at six. Preparation adds 30–75 wall-s, 45–105 CPU-s
and up to 5 GiB sampled anonymous memory. The matrix and score-vector
payload floor is roughly one dense feature matrix plus five vectors.
Cap the scope at 170 s, six workers and zero GPU.

Job 22023 reproduced all 604,024 Stage-1 fold means bit for bit. One thread
took 50.04 wall-s and 44.20 CPU-s. Six threads took 7.93 wall-s and 44.36
CPU-s, within 1.08× of the one-thread CPU work divided by six. The complete
job took 99.68 wall-s, 163.78 CPU-s and 3.03 GiB peak sampled anonymous
memory. The current W1 submit entry point passes the explicit CPU budget to
all three LightGBM passes. These measurements use the frozen base-pass
booster and matrix. The frozen Kaggle overlay retains its own ranker source.
[Ranker thread-budget receipt](data/tmp/pipefast_20261120/guided-rank-threads.json)

Inverse fragment reuse audit prediction. The frozen v3_frag checkpoint uses
two cuts and 64 cross peaks. Count exact-SMILES coverage of the existing
forward molstore on the frozen 640,566-row W1 roster. Compare legacy masses,
cuts and both mask words bit for bit for up to 8,192 ordinary and 512
capped draws distributed across the matching store rows. Read only the
needed shared records. For usable k3 records the candidate depth-two view
is the prefix in cut order, summed using the legacy clipped-H atom masses
and stable mass sort. Status 2 requires a separate fallback because the
inverse retries at one cut when two cuts overflow. The floor is the two
key lookups, the sampled fragment masks and graph inputs, and one clipped
mass reduction plus ordered output per sampled fragment. At 150–300
fragments per draw, anticipate roughly 22–45 MB of mask payload. Predict
8–35 CPU-s, 15–100 wall-s and 0.45–1.2 GiB sampled anonymous memory. The
resident payload floor is the roster's SMILES/key arrays and one expanded
molecule record, with random store pages file-backed. Cap at 120 wall-s,
two affinity cores and zero GPU. The audit performs no shared cache writes.

Job 22027 succeeded on attempt 2. The first attempt stopped before comparison
on NumPy's uint8 promotion in a diagnostic graph-feature slice. The retry
casts the atom count to an integer before computing the offset. The archived
640,566 W1 rows contained 640,566 distinct drawings. Exact joins found 168,416
molstore rows with a legacy graph. Of those, 168,404 (26.29% of the roster)
held a usable fragment prefix and 12 had status 2. The 8,192 sampled usable
records contained 1,086,869 depth-two fragments. Every mass bit, cut count and
mask word matched the frozen inverse implementation after stable sorting.
Three fixtures exercised clipped H, a capped depth-three row with both mask
words, and a ring whose depth-two overflow requires the inverse's depth-one
fallback. The three controls passed.

The retry took 11.78 wall-s, 5.35 scoped CPU-s and .72 GiB sampled peak
anonymous memory. Its cgroup peak reached the 5 GiB cap including file pages.
The two key joins, roster read and status check took 1.84 wall-s. With first-use
compilation excluded, the per-record frozen fragment producer took .189
wall-s and .182 CPU-s on sampled hits. The projected path took 5.36 wall-s
including individual shared-record reads and .570 CPU-s inside the
projection calls. This is a serial, unprefetched read of the big shared
store after the first attempt had loaded the indices. It does not price a
compact mmap or pipelined batches. Reuse the molstore prefix as an input to
a persistent inverse projection when available. The projection needs the
legacy clipped-H mass arithmetic, cut fallback and stable order. Direct
molstore reads do not improve this scoring interval, and extending the full
depth-three store for all W1 misses would build records the inverse cannot
use. No scoring source or shared cache changed.
[Audit source](data/tmp/pipefast_20261120/audit_inverse_fragments.py) · [Audit receipt](data/tmp/pipefast_20261120/inverse-fragment-audit.json)

Writer compiler archive prediction. Replay the frozen c2-interleave writer
on the same archived 640,566 W1 rows and 40 placeholder queries. Start each
arm with distinct empty compiler directories. The first arm exports the
compiler cache after the real writer, and the second imports it before the
same writer entry point. Both use the released step-3000 checkpoint, native
query order, top 500, 512 draws, weight 2, insert 50 and bias -.5. Check the
ordered output rows, exact written structures and numeric columns. The
previous writer seam measured 10.87 CUDA kernel-s and 0.16 copy-s. Predict
10–16 kernel-s per arm for the same work, cold wall 65–135 s and restored
wall 20–55 s if the archive covers the used graphs, CPU 55–190 s cold and
14–55 s restored, and 2–5 GiB anonymous peak including workers and compiler
setup. The model's loaded weights, the current GPU graph/static buffers and
one bounded host batch are the memory floor. Use six workers, eight affinity
cores and one GPU lease below six minutes. The same-device transfer does
not qualify a T4 archive or change the writer's precision.

Inverse host-handoff prediction. Compare the frozen process DataLoader and
ordered thread prefetch on 16 cache-order strata of the same 604,024-row
base-key population, using the final archived W1 drawings joined to those
keys. Both use the frozen block packer, graph cache order and matching inputs.
The thread trial releases the GIL on the outer Numba producer calls. Compare
SHA-256 of every handed-off tensor, dtype, shape and block order, without
keeping either arm's payloads. Exclude the digest interval from accumulated
synchronous wait and report whole producer/consumer wall and scoped CPU.
Expect about 7.5 CPU-s of packing/matching and roughly 1.6 GB output per arm.
Process transfer adds a read and write of that payload. No timing gap can be
attributed to device scoring in this CPU-only trial. Predict 10–25 CPU-s
and 3–15 wall-s per arm after warm-up, plus up to 20 CPU-s of JIT and lookup.
Predict 1.5–4 GiB scope anonymous peak, with output floor of one produced
block plus the consumer and the fixed shared metadata. Bound lookahead to
six futures in the thread arm and one prefetched item per process in the
control. Use six workers for each arm, up to eight pinned cores, no GPU and
a 120 s time limit.

Host-handoff job 22035 matched all 16 payload digests. Each arm produced
1,689,449,366 tensor bytes. The process DataLoader used 7.16 wall-s,
5.61 s of synchronous producer wait and 19.83 CPU-s. The ordered thread
arm used 3.30 wall-s, 2.44 s of wait and 10.66 CPU-s, with sampled
anonymous peak .54 GiB higher in its interval (1.71 vs 1.17 GiB).
The first attempt stopped in the diagnostic on a NumPy scalar. The
retry hashes scalar indices and counts by integer value because the
process DataLoader converts those scalar values to zero-dimensional
tensors. Tensor payloads still require identical dtypes, shapes and
bytes. This compares CPU handoff to a digest consumer, process first.
It does not measure overlap with real inference or establish a
production choice of thread and lookahead counts.
[Handoff source](data/tmp/pipefast_20261120/inverse_host_handoff.py) · [Handoff receipt](data/tmp/pipefast_20261120/inverse-host-handoff.json)

Writer cache replay 22032 passed exact parity. The cold and restored writer
tables matched on all 642,260 answers, all 4,055 writes and all 19,715
incumbent likelihood rows. All ordered top-25 SMILES lists matched.

| Writer on the same 40-query ranking | Cold | Restored |
|---|---:|---:|
| Serve wall-s | 66.53 | 17.72 |
| Restore wall-s | — | .79 |
| Scoped CPU-s | 99.74 | 36.61 |
| Peak sampled anon GiB | 4.05 | 3.91 |

The restored arm began with an empty compiler directory and imported a
94,030,032-byte archive from the first arm. Export took .08 s. The restored
writer recorded 6.98 CUDA kernel-s and .017 copy-s. The cold arm includes
compiler tuning and capture work. The outcome qualifies the archive on
RTX 5090 with Torch 2.14.1+cu130. T4 needs a separate archive from its own
writer-only rehearsal on the release image.
[Archive measurements](data/tmp/pipefast_20261120/writer-cache/) · [Exact parity](data/tmp/pipefast_20261120/writer-cache/parity.json)

Production launcher qualification. Clone the frozen writer release with
the new launcher and hardware binding. Stage 208 MiB of source and
checkpoint with reflinks and receipt hashes. Budget ≤4 CPU-s, ≤12 wall-s,
and .5 GiB anon with a floor of the payload digest pass. Run the new
writer launcher on the same sample with a new empty cache and the archive
from 22032. Budget 10–16 kernel-s, 18–38 wall-s, 28–60 CPU-s and 2–5 GiB
anon, at most six workers and an 80 s GPU slice. Require the explicit
restore message and exact cold-arm output tables.

Launcher qualification 22039 imported the archive from 22032 after moving
the frozen writer source to the staged release path. The run exceeded its
80 s cap, and the new Inductor directory held 16 FX cache entries against
nine in each unchanged-source arm. The check produced no completed parity
report. Bind the archive to the runtime source path as well as the writer
and device. Retry with the staged launcher, the byte-identical scorer at
the original runtime path, fresh compiler directories and the same
checkpoint. Keep the 10–16 CUDA kernel-s, 18–38 wall-s, 28–60 CPU-s,
2–5 GiB anon and six-worker predictions for the writer interval. Allow
85 s for the runtime probe and variance before and after scoring.

Job 22044 also hit its 85 s cap with the original source path and post-load
archive restore. It again wrote 16 FX cache entries, so a source move alone
does not explain the miss. Restore before importing the scorer or loading
models, as in 22032. A separate short process checks the visible GPU
without initialising CUDA in the scorer. Qualify the uninstrumented
deployed entry point with the same archived ranking and a new empty
compiler directory. Expect 20–41 s wall including the probe, 28–62 CPU-s,
under 5 GiB anonymous memory and the same model work. Use an 85 s cap.

Staged writer launcher 22045 passed after early restore. It imported the
94 MB archive before loading the scorer and ran the same frozen inputs
from an empty compiler directory in 27.52 wall-s, including process
startup and the GPU identity probe. All archived answer, write and
likelihood tables matched the cold baseline exactly. Scope CPU was 37.53
s and sampled anon peak 3.72 GiB. No T4 run or upload occurred.
[Staged launcher parity](data/tmp/pipefast_20261120/writer-cache/qualified-early/parity.json)

Current inverse serving parity prediction. Score the 604,024 archived
base-key rows with current serving code and the released v3_frag
checkpoint. Use the same model and compiled kernels in both arms.
Force the old process DataLoader for the first arm and the new bounded
thread loader for the second. Report device-only kernels/copies and
scoped wall, CPU and anonymous memory. Tensor gate from 22035 is
byte-identical payloads. Expect matching keys, inverse max bits and
up to 8e-6 variation in scatter-reduced means, the earlier frozen
replay bound. The cross projection floor is about 1.44 s at dense
5090 peak; observed same-roster kernel work was 13 s plus 1.28 s copy.
Expect 12–24 kernel-s and 30–65 warm wall-s per arm, plus 25–110 s
compilation for the first arm. Budget 90–220 total CPU-s (loader and
compiler), 3–7 GiB peak anon, and one 390 s GPU lease. Use six workers
and eight affinity cores. Read mapped cache rows only.

The paired live serving run 22048 kept all 604,024 keys in order. All
per-candidate maximum scores matched bit for bit. Every mean differed
by at most 3.815e-6. Ordering the inverse-only scores independently
preserved every top-25 list. The cross mean showed lower-list order
changes on five queries and the joint mean on one. The thread arm took
32.06 wall-s, 91.14 CPU-s, 14.14 kernel-s, .64 copy-s and 3.86 GiB
sampled peak anon. The process-first arm took 38.20 wall-s, 111.77 CPU-s,
15.47 kernel-s, 1.29 copy-s and 3.93 GiB anon. The thread arm reused
compilation from the first arm, so the wall result includes warm setup.
This replay measures the inverse feature producer. The threaded loader
remains opt-in pending full ordered-list parity.
[Paired inverse measurements](data/tmp/pipefast_20261120/inverse-serving-parity/parity.json)

Final inverse opt-in gate. Run the updated public loader path on the
same base roster with early scheduling and explicit shutdown. Reuse the
22048 process outputs as reference so no extra control inference is
needed. Predict 12–24 kernel-s, 26–70 wall-s, 35–115 CPU-s and 3–6 GiB
peak anon. Compare keys, maxima, mean tolerance and top-25 inverse
lists. Run one 125 s GPU slice with six collators.

Job 22050 passed the final opt-in gate. All 604,024 keys kept their order,
all maxima matched exactly, means differed by at most 3.815e-6, and all
six inverse feature columns preserved top-25 order on all 40 queries.
The fresh process took 37.63 wall-s, 98.41 CPU-s, 14.73 kernel-s,
.87 copy-s and 4.07 GiB sampled peak anonymous memory. Compared with
the 38.20 s process control, this qualification shows a CPU saving.
It does not establish a meaningful end-to-end wall gain. The current
inverse CLI exposes `--threaded-prefetch`. The deployed `.510` writer
overlay and its W1 ranker still use their frozen input path.
[Final opt-in parity](data/tmp/pipefast_20261120/inverse-serving-opt-in/parity.json)
