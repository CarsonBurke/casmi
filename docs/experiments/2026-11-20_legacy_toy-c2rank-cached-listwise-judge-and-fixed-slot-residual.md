---
date: 2026-11-20
line: legacy
arm: toy-c2rank-cached-listwise-judge-and-fixed-slot-residual
status: legacy
result: unknown
parent: c2 token-table reader latency
moved_from: ABLATIONS.md line 17415 at b2b89c7b
---
### toy-c2rank · cached listwise judge and fixed-slot residual (2026-11-20)

**Status.** Base, analog, writer-free archive, exact-slot residual and threshold F0 comparisons completed.
Placement uses the replay of the public .510 submission.

**Question.** Can a judge distinguish held-out truths from serving rivals and improve their actual ranks? The
first comparison learns over truth-formula lists that include writes. The residual comparison learns on the
exact movable listed set, with the .510 order as its starting point. Writer-free corrections use canonical
spelling tokens and permitted evidence channels. In the residual comparison, the incumbent itself still carries
the evidence that produced .510.

**Placement protocol.** Astra's [fixed-slot contract](data/tmp/toys_20261119/astra/challenge_c2_510/placement/CONTRACT.md)
binds all 2,750 queries, deduplicated metric keys, physical representatives and frozen formula folds. Eligible,
compatible scored identities of the W1-selected formula permute over their original listed slots. Ties retain
incumbent order. The primary outcome is paired MRR@25 delta over .510, with the native judge weights and
formula-cluster intervals. Rank-one locked, source-uniform, truth-formula RR, T1 and S2 reads are diagnostics.
Provenance inputs are confined to labeled diagnostic arms. No fitting on the fresh panel.

**Reference.** The native C2 baseline is .70899 across 892 positive-weight queries. Replacement by raw q, PMI
or W1 changes C2 MRR@25 by −.35558, −.58955 and −.000004. With rank one locked, their changes are −.03667,
−.07447 and +.00340. All-class changes are −.19461, −.48291 and −.02959. The [reference replay](data/tmp/toys_20261119/astra/challenge_c2_510/placement/RESULT.md)
includes coverage, losses from first place and leave-top-ten-out sensitivity.

**Residual treatment.** On registered exact-slot rows, add the judge's correction to −ln(incumbent absolute rank).
A zero correction preserves the permutation. Train on four of the five signed query-formula folds with the same
eight-epoch schedule across arms. The logistic loss weights comparisons to the truth by their exact incumbent
RR@25 swap utility, normalized per actionable query, plus a squared score correction penalty. Score the fifth
fold, including queries with no movable truth. Compare spelling only, spelling plus the conditioned analog bank
and the same analog arm with the archived q and PMI summaries. The input audit bound 922,852 movable rows across
2,744 queries and 2,175 movable truths before excluding zero-utility lists. Spelling and analog corrections use
the spelling store independently of c2's token likelihood table. The treatment is supervised by truth labels
only inside its training folds.

**Artifacts.** Frozen rows and folds are documented in [data.md](docs/data.md). Original jobs are 21816, 21863,
21864–21867, 21952, 21990 and 21991. Run receipts, pre-run cost and outcome predictions, and the handoff are in
[data/tmp/c2rank_20261119](data/tmp/c2rank_20261119/NOTES.md). The placement trainer is
[scripts/c2rank/placement_train.py](scripts/c2rank/placement_train.py). No trained-arm placement outcome is
available at this entry.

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
[scripts/c2rank/placement_train.py](scripts/c2rank/placement_train.py). Residual job 22019 ran from snapshot
`f01263b04dd6` at `656b36c`. Lead2 merged c2-rank at `dbe5e94` into the trunk as `487ebf2`.

**Fixed-slot outcomes.** Native C2 has 892 positive-weight queries, and the all-class native judge has 1,750.
Values are paired MRR@25 deltas against the .510 replay. Intervals are 95% formula-cluster bootstrap.

| Score over movable listed slots | Native C2 Δ [95% interval] | C2 Δ, rank one held | Native all-class Δ |
|---|---:|---:|---:|
| Token head | −.35580 [−.44503, −.26721] | −.04070 | −.19412 |
| Base judge | −.36365 [−.45234, −.27650] | −.04007 | −.20036 |
| Column-only kgroups | −.37115 [−.46074, −.28223] | −.03784 | −.21952 |
| Judge + analog | −.35770 [−.44901, −.26785] | −.03674 | −.18818 |
| Judge + analog, acquisition conditions zeroed | −.35768 [−.44899, −.26766] | −.03675 | −.18079 |
| Anchored spelling-only q0 | −.001234 [−.002407, −.000332] | −.001234 | −.001075 |
| Anchored analog q0 | −.001260 [−.002411, −.000343] | −.001260 | −.001115 |
| Anchored analog + archived q/PMI | −.000903 [−.001962, −.000085] | −.000903 | −.000815 |

All thirteen base and analog arms lose on native C2 and all classes. The base judge gained 30 and lost 274
correct first places in native C2. Analog minus base judge adds +.00595 [−.00361, +.01839] on native C2.
Analog minus zero acquisition conditions gives −.000024 [−.00309, +.00296]. On the anchored comparison the
analog q0 increment over spelling q0 is −.000026 [−.000554, +.000477] on native C2. The three residuals leave
the first-place truth status of every positive-weight query unchanged. Every residual changes the issued
top-25 prefix on more than 2,300 queries, chiefly below the head.
[Archive replacement results](data/tmp/c2rank_20261119/head1/slot_results) ·
[Residual results](data/tmp/c2rank_20261119/exact_slots_v1/slot_results) ·
[Paired arm contrasts](data/tmp/c2rank_20261119/slot_contrasts.json)

**Distance diagnostic.** In the retrospective true-nearest-library band below .7, the best residual's
within-cell native deltas are −.000972 in C2 (690 queries, 336 with weight) and −.000437 in C3 (524, 252 with
weight). Using observed maximum donor spectral similarity below .7, C2 contributes −.000172 and C3 +.000041
to the full native judge. The two strata are diagnostics, and the positive C3 contribution under the
observable proxy is smaller than the C2 debit. Neither comparison used a distance signal as a learned input.
[Crossed placement cells](data/tmp/c2rank_20261119/crossed_distance.tsv)

**Standalone.** On the full truth-formula roster, C3 with nearest-library similarity below .7 is 524 queries.
Uniform / native-weighted expected RR@25 is .408 / .207 for c2 q, .128 / .026 for PMI, .396 / .219 for the
base judge, .393 / .210 for kg-col, .403 / .227 for analog and .217 / .265 for W1+2c2. The native-weighted
effective sample size is 87.3. These scores use different candidate access from the listed-slot placement.
[Base diagnostics](data/tmp/c2rank_20261119/head1/diagnostics/base)

**Compute and decision.** Base attempt 1 stopped after 187 wall-s at an unsigned kgroups index. Attempt 2
replayed the 20 signed fold checkpoints and trained the other 18, taking 228 wall-s, 228 CPU-s, 3.277 GiB
anonymous peak and 7.981 GiB allocated GPU peak. The analog comparison took 236 wall-s and 222 CPU-s.
The residual fit took 92 wall-s, 91 CPU-s, 1.602 GiB anonymous and 2.004 GiB allocated GPU peak.
The observed time fell below the predicted occupancy range. Keep .510 for listed-slot ordering. The
curve, analog peak-cap and f0 replacement jobs were cancelled before start. The hard-negative job
21952 remains held because its training bags lack .510 incumbent ranks. A q0 comparison of own writes
has a separate purpose because listed-slot placement holds every written candidate fixed.

**Writer-free archive.** With q and provenance removed, native C2 replacement delta is −.6902 for structure
and −.6828 with analog. Holding rank one gives −.0752 and −.0761. Among own-write rivals of Tanimoto at
least .7, the fraction beating the truth is .4402 for structure q0 and .4356 with analog, compared with .1160
for c2 q and .0961 for the base judge (1,312 queries, 10,489 rivals, query-weighted). The outcome reverses the
pre-run prediction for own writes. On clean public T1, structure q0 has .523 row-A accuracy and .563
interaction accuracy. The raw writer has .800 and .932 on the same 144 queries. The archive token table has
no unread eval rows. The inputs mask writer likelihoods, and the underlying spellings and wrappers are
still shared with the writer-based experiments. These arms lack enough rival-discriminating evidence to
serve as independent verifiers for writes. [Own-write and T1 readouts](data/tmp/c2rank_20261119/head1/diagnostics/q0)

**Threshold F0 comparison.** The next residual compares the truth to each current rival score it must beat
to reach a paying absolute slot. The adjacent reciprocal-rank drop weights each threshold, with softplus
temperature .25 and the same correction penalty as above. The fold assignments and incumbent remain fixed.
The raw feature is the full signed step-4737 ledger per native view, available on all 922,852 movable rows.
The centred diagnostic adds a published background estimate on 826,645 rows. Its upstream centre
construction used a writer-selected frontier. No frontier flag, source label or writer likelihood enters
the structure or raw F0 model. The structure control receives zeros in both feature blocks with identical
parameter shapes. The final order still uses the incumbent anchor.

| Threshold comparison | Native C2 Δ [95% interval] | C2 Δ, rank one held | Native all-class Δ [95% interval] |
|---|---:|---:|---:|
| Spelling only | −.000120 [−.002234, +.002321] | +.000269 | +.000696 [−.001145, +.002769] |
| Raw F0 | −.001508 [−.005464, +.001904] | +.000463 | −.002158 [−.004867, +.000283] |
| Raw F0 + centred background | +.000315 [−.001616, +.002703] | +.000703 | +.000304 [−.001214, +.001964] |

Raw F0 loses five native C2 first places and gains two. Queries starting at first contribute −.000906
to the full native judge. C2 queries starting at ranks 2–5 and 6–25 contribute +.000096 and +.000132.
The centre arm loses two native C2 first places and gains none. Centre minus raw is +.001823
[−.000292, +.005518] on native C2 under this historical centre selection. Raw minus spelling-only is
−.001388 [−.004871, +.000636]. The best all-class point estimate is the spelling-only control. Keep .510.
[Placement](data/tmp/c2rank_20261119/exact_slots_f0_v2/slot_results) ·
[Initial truth rank](data/tmp/c2rank_20261119/initial_rank.tsv)

Job 22034 ran from `294766e`, snapshot `ab1a538e1397`. It used 69.7 wall-s, 70.4 CPU-s, 1.616 GiB anonymous
peak, 2.236 GiB process RSS and 2.006 GiB allocated GPU peak. The new objective made more head changes
with raw F0, and those changes cost score in this replay. This tests F0's scalar likelihood at the
fixed incumbent slots. Testing candidate-specific fragment evidence requires the corresponding signed
physics bank on that roster.

**All-peak fragment coverage.** Job 22042 tests eight candidate-level coverage features over every stored peak on
the same 922,852 movable rows. They measure unweighted and intensity-rank-weighted coverage by any compatible
ion, intact fragments, hydrogen transfer and water loss. Physics2's signed table covers every row. The
same-width control gets zeros. Both use the threshold objective, five formula folds and eight epochs, with
neither writer scores nor provenance in the learned correction. The .510 anchor stays fixed across fits.

| Placement arm | Native C2 Δ vs .510 | C2 Δ, rank one held | Native all-class Δ |
|---|---:|---:|---:|
| Zero contact features | −.001669 | +.000299 | −.000026 |
| All-peak contact features | −.000959 | +.001412 | −.000848 |

Coverage versus control adds +.000710 native C2 [−.000725, +.002155] with rank one movable and
+.001114 [+.000083, +.002457] with rank one fixed. The locked coverage arm's C2 gain over .510 still spans
zero [−.000600, +.004006]. The all-class paired delta is −.000822 [−.002625, +.000629]. Coverage wins no
native C2 first places and loses five. Its C2 rank 2–5 and rank 6–25 cells contribute +.000307 and +.000329
to the full native judge, against −.001067 from incumbent firsts. Keep .510. The pooled coverage result
does not measure the learnable peak-to-fragment channel. Lead2 parked the 64/128 pooled attention trial,
whose full-roster sparse edge streams are still pending.

The fit ran from `ac466e3` snapshot `ca09aa2681b5`, using 62.8 wall-s, 62.5 CPU-s, 1.555 GiB anonymous
peak, 2.270 GiB process RSS, and 2.024 GiB allocated GPU peak.
[Signed physical input](data/tmp/physics_20261119/slot_peak_contacts/usage.json) ·
[Fixed-slot outputs](data/tmp/c2rank_20261119/exact_slots_contacts_v1/slot_results) ·
[Paired contrasts](data/tmp/c2rank_20261119/slot_contrasts.json) ·
[Starting truth ranks](data/tmp/c2rank_20261119/initial_rank.tsv)

