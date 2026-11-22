---
date: 2026-10-10
line: legacy
arm: inverse-architecture-critique-execution
status: legacy
result: no quality result: execution log for inverse tied-fragment and acquisition-set arms; 70.8% of sampled peaks unmatched; RL-lens mined8x stage 1 ties (.4810 vs .4813); popularity shortcut concentrated in C3
topics: inverse, architecture, compute-infra
moved_from: ABLATIONS.md line 4058 at b2b89c7b
---
### Inverse architecture critique execution (2026-10-10)

ID: inverse-architecture-20261010. Status: implementation and input audit in progress; no decisive training yet.
User authorized full execution of [the protocol](docs/history/inverse-architecture-critique-plan.md).

- Mechanisms: preserve individual tied fragment explanations before pooling; frozen-state acquisition-set reasoning with exactly like-input independent-acquisition control. Later pooling/peak/energy contrasts remain conditional on audits and preceding decisions.
- Baseline: selected v3_frag config/checkpoint; exact historical training source remains unknown. Fresh matched union/alternative arms will use frozen executing source and common tensor initialization.
- Preparation: reuse corrected FCP development/outer identities, exclusions and metric; freeze inverse candidate populations separately. Audit includes total alternative counts and capacity coverage, ambiguity/union inflation, CE/acquisition/peak coverage. Sampled fragment diagnostics retain their sampling scope.
- Queue: 12584 input audit; 12585 alternative matcher/head correctness. Shared-resource jobs are queued through mlq; unrelated jobs remain untouched.
- Evidence limitations: existing W1 guided lists retain historical upstream dependence; historical baseline MRR sampling SD is not paired treatment uncertainty. Full-chain adoption requires declared nesting or an explicit inconclusive result.
- Artifacts: data/tmp/inverse_architecture/; source additions src/casmi/inverse/{fragments,model,data,score,ranking,acquisitions}.py and scripts/inverse_architecture/. Failures, feasibility and outcomes will be appended below.

**Implementation/audit review:** Superseded unstarted audit submissions 12584, 12590 and
12591 were canceled; dependent 12592 skipped. Current immutable audit submission is 12594
(`data/tmp/inverse_architecture_submission_v3/submission.json`), followed by full first-256
training-plan capacity audit 12595. Correctness jobs 12585/12589/12593 and acquisition population
preparation 12586 remain queued; there is no CUDA, feasibility or ranking-quality observation yet.
The CPU matcher/collation/audit subset passed 11 tests. Initial Numba compilation failed on
untyped empty lists; explicit typed lists resolved that implementation failure. Review also fixed
BF16 complement subtraction (whole-fragment complements now pool an explicitly empty mask),
deployment library conditioning in real-shortlist selection, and the held-out negative audit's
formula prefilter: protonation-equivalent metric identities can differ in hydrogen count, so
prefiltering uses heavy-element composition and conservative handling of unknown formulas.

**Concrete representation contract:** Alternative buffers pack explanations across the selected
condition/peak queries, ordered round-robin by query and then absolute mass error with stable
enumeration ties. Counts retain uncapped support; padding has query index -1. The first contrast
replaces union atom-state summaries while retaining the control's selected-code/union-statistic
inputs and ordinary full-molecule attention. Capacity is selected prospectively from 128/256/512
only if both the sampled development and full 256-plan training populations retain at least
99.5% of explanations and fully represent at least 99% of pairs; full-shape collator coverage is
checked again before training. This is not a claim about later-epoch tail coverage.

**Execution controls:** Both fragment arms retain the saved complete seven-epoch recipe and share
exact initial tensors, corrected identity exclusions, real-list development selection and resume
state. Compiled/captured full-shape feasibility must pass the 1.5× training/scoring cost bound.
The acquisition experiment freezes the baseline and compares set interaction against an
independent MLP using the same scores, cross state and metadata, with scalar mean/max calibration
as a separate practical reference. Its full-population extraction uses disk-backed CSR evidence;
normalized cross states are quantized to float16 identically for all arms. A review found GPU
spectrum-state retention could exceed memory despite bounded output storage; bounded query-group
extraction is being corrected before the source snapshot is frozen. No adoption decision exists.

**Frozen execution started:** Forty CPU contracts pass (eleven CUDA cases deselected), with scoped
Ruff and whitespace checks clean. Reviewed source is pinned in
`data/tmp/inverse_architecture/ready_snapshot/` and the acquisition snapshot named by
`data/inverse_architecture/acquisition_pipeline.json`. Both journaled coordinators are running;
their process/log record is `data/tmp/inverse_architecture/coordinators.json`.
Acquisition extraction bounds complete query groups to 2,048 spectra/16,384 candidates, reuses
compiled BF16 CUDA execution, preserves real spectrum states across graph replays, and persists
query-level progress for development/outer/duplication/single-acquisition diagnostics. The fragment
cost gate measures production data loading as well as resident GPU replay; realized training cost
later sums execution-attempt wall time, including startup/verification/evaluation/checkpointing and
excluding queue wait. Unequal realized exposures cannot establish its equal-exposure cost gate.
All CUDA, capacity, cost and ranking conclusions remain pending. Priority 3/4 follow-ups and
full-system continuation still depend on the declared measured gates, not on implementation checks.

**Alternative correctness result:** mlq 12585 / attempt 10042 succeeded: all seven matcher,
collation and CUDA contracts passed in 60.93 seconds. Coverage includes alternative membership
against an independent oracle, round-robin overflow counts, unmatched/unknown ions, actual slot
collation, atom/alternative permutation, padding, BF16 gradients and zero-initialized branch
learnability, compiled/captured head parity, and training-versus-scoring/state-sink parity with
both default and CUDA-graph scoring. This was live-source validation; the coordinator additionally
requires a test pass on its immutable executing snapshot before profiling. Full captured optimizer
step validation (12593), full population/capacity audits, feasibility and ranking remain pending.
Warnings were Polars explode default deprecations and conversion of a read-only NumPy spectrum-ID
array for a CUDA copy; these contracts found no numerical or masking failure.

**Frozen-baseline audit scope:** Independent review of the saved v3_frag recipe found
15 ordinary same-formula training decoys, zero foreign negatives and no hard negatives.
The acquisition population's baseline key audit checks eligible positive owners; it
does not establish metric-equivalence separation for historical decoy supervision.
The pending negative audit can identify potentially admitted equivalent rows, but
actual exposure additionally depends on reachable usable rows and deterministic
training plans. Historical negative exposure is unresolved, alongside the already
declared W1 upstream dependence. Treat this readout as a fixed-state engineering
contrast, not clean generalization evidence. Corrected readout exclusions cannot
undo historical tower gradients; a clean contrast requires a fresh baseline with
corrected exclusions and regeneration of all frozen evidence. No executing snapshot
or candidate population was altered by this scope clarification.

**Population preparation failure:** mlq 12586 / attempt 10043 failed after all
corpus, selected-negative, development and outer metric-key batches completed.
Final candidate concatenation rejected UInt32 held-out query IDs against Int64
training query IDs (`acquisitions.py`, `prepare`). No population artifact was
published. The acquisition coordinator stopped and preserved its failed journal;
the fragment coordinator remains live. The completed identity-cache parts are
durable. Recovery will normalize candidate schemas, cover the mixed-ID case with
a CPU regression check, and create a new source snapshot/journal and population
job. This failure provides no architecture or ranking-quality evidence.

**Population recovery:** Strictly normalize both query and candidate tables to
the supervised population schema before stable concatenation. The focused CPU
regression passes, including the maximum UInt32 query ID and preserved equal-query
candidate order. Replacement preparation 12606 targets a fresh population directory;
`data/inverse_architecture/acquisition_pipeline_v2.json` binds corrected immutable
snapshot `acquisition_snapshot_d4c4237bbe82`. Its coordinator is live (process/log
record `data/tmp/inverse_architecture/acquisition_coordinator_v2.json`); the failed
journal, population directory and snapshot remain preserved. The new manifest also
explicitly records the positive-owner audit scope and unresolved historical decoy
supervision. Acquisition CUDA correctness 12589 is now running. No feasibility or
ranking-quality result exists yet.

**CUDA failures under diagnosis:** Acquisition correctness 12589 / attempt10045
passed 12 cases and failed its spectrum-tail fixture before model execution: it
requested a cross head while leaving the fingerprint molecule-tower default.
The fixture now explicitly selects the graph tower and uses inference-only gradient
handling. CPU checks pass; full CUDA rerun 12608 is queued. Coordinator v2 was
stopped because its required job12589 is terminally failed; a successor journal
will bind12608, preserving prior snapshots and failure records. Separately,
captured-step12593 / attempt10047 terminated with signal6 after a CUDA index
assert in the NorMuon fingerprint case; later failures used the poisoned CUDA
context and are not independent findings. The Muon fingerprint case passed.
Root cause is under focused review; no compiled/captured optimizer-step claim or
fragment training is authorized by these failed checks. Input audit12594 is running.

**Stream-lifetime investigation:** Toy-buffer CPU inspection found no invalid
indices. `StaticBatch` lacked allocation-stream ordering before its first copy on
a new stream and copy-stream lifetime tracking for staging. Both are now explicit;
this corrects a stream contract but does not yet prove the cause of12593. A byte-only
CUDA regression forces allocator reuse with pending writes, clearing unrelated
unused cache blocks first. Static checks and25 infrastructure CPU tests pass.
Original-source diagnostics12610 compare a synchronized isolated case against
asynchronous sequential cases using the preserved original snapshot. Fixed full
captured-step/allocator-reuse proof12611 uses immutable
`data/tmp/inverse_architecture_stream_v2/ready_snapshot/`. A new fragment coordinator
binds12611 and links the unchanged audited inputs; its process/log record is
`data/tmp/inverse_architecture_stream_v2/coordinator.json`. The former coordinator
was stopped because its prerequisite12593 terminally failed; all old source and
journal artifacts are preserved. Acquisition successor journalv3 is live and binds
population12606/correctness12608. All CUDA causality, feasibility and quality
conclusions remain pending.

**Partial input-audit observation:** While12594 remains live, its written query
tables contain415 development C2/C3 queries (npC2=46,npC3=40,pubC2=235,pubC3=94)
and1248 outer queries including C1 (npC2=67,npC3=57,pubC2=544,pubC3=491;
npC1=24,pubC1=65). `corrected_additional_heldout_mols.parquet` and
`e180_possible_supervised_overlap.parquet` each contain zero rows. These are
positive-owner identity observations, not completed protocol certification or
proof of historical negative-supervision separation. Negative and fragment-support
audits, capacity coverage, CUDA validation and all ranking outcomes remain pending.

**Partial negative-audit observation:** The completed ordinary-decoy conflict table
contains one row admitted by the historical stored-key filter: row1951194,
formulaC27H38O3, storedkeyRSQJGCLXNWSOAD, correctedmetricQPMSXPMLTYTHGM.
This is potential supervision exposure, not proof of a sampled or collated
historical training negative. A focused replay audit is being prepared to check
eligible owners, graph support, deterministic draws and packing, while preserving
uncertainty about unavailable exact historical source/RNG/data provenance.
Foreign/hard audits and complete protocol certification remain in progress.

**Completed input audit:** mlq12594 / attempt10048 succeeded in approximately
11.6minutes; `data/tmp/inverse_architecture/protocol.json` is ready and binds
the scientific inputs and executing audit source. Diagnostics sampled four incoming
W1 candidates plus an existing truth per development query, across all acquisitions:
2245 candidate rows,2219 unique molecules,5061 spectrum/candidate pairs. Among
204272 selected peak/candidate pairs,70.80% were unmatched,10.41% had ambiguous
best-penalty explanations, and10.20% had a union that was not an individual
explanation; ambiguous evidence held12.18% of square-root intensity. No sampled
two-cut overflow or unsupported molecule occurred. These support the planned
representation test, not a ranking-effect claim.

The sampled capacity128 retained97.95% of explanations and fully represented98.46%
of pairs, failing the preregistered gate;256/512 retained all sampled explanations.
Full first256 training-plan audit12595 remains required before selecting capacity.
Among sampled candidate-support disagreement peaks,3786 of14819 were outside
the strongest64 cross queries; this justifies a later equal-token diverse-selection
contrast after the representation decision, while contextual tower states may
already carry those peaks' evidence. Across6559 recorded spectra/2663 groups,
mean raw intensity discarded by128/64 strongest peaks was1.51%/3.41%;1680 spectra
had unknown energy and1184 recorded multiple energies. There were zero distinct
recorded energy sets sharing mean/range, so defer the separate energy-set embedding
contrast on this audit's population. No broader sufficiency claim follows.

Corrected negative masks exclude3460 ordinary,225 foreign and3745 hard equivalent
rows. Historical stored-key filters admitted1/1/2 of those respectively; selected
v3_frag used ordinary negatives only. Conditional exposure replay remains pending.
Fixed-list historical baseline macro MRR@25 is0.15094 development/0.18687 outer,
including missing truths; these are references, not fresh matched-control results.
W1 upstream dependence remains explicit; full-chain adoption is unproven.

**Stream-ordering review:** PyTorch documents that a side stream must wait for
the allocation stream even for a write-only destination, because cached memory may
still have pending writes from its previous allocation. `StaticBatch` now performs
that initial wait and records the staging tensor on the copy stream. This establishes
a concrete missing synchronization in the previous implementation; attribution of
mlq12593's device assertion still awaits the original-source diagnostic12610 and
frozen regression12611. Primary reference: [PyTorch CUDA stream semantics](https://docs.pytorch.org/docs/2.14/notes/cuda.html#cuda-streams).

Independent read-only review found no defect in the initial copy-stream wait,
staging lifetime recording, or subsequent staging-free/H2D/D2D event ordering.
The allocator regression requires actual pointer reuse, but its pre-fix failure
still depends on timing; a passing fixed run alone is not a proven reproducer
of the historical assertion. Preserve that distinction in interpreting12610/12611.

**Historical negative exposure execution:** froze the current replay/source and
small immutable recipe/conflict/query inputs at
`data/tmp/inverse_architecture_historical_replay_snapshot_v1/submission.json`;
queued mlq12613 with a two-hour CPU-only lease and concurrency cap2. Five CPU
loss-mask/reachability tests and Ruff passed. Each full epoch owner order is covered;
batches without a reachable conflict owner are proven irrelevant, independent
batch RNG is retained for all reachable batches, and real collators run for
conflict-hit draws. Reports separately count drawn, packed and loss-visible
negatives, bounded by last/selected checkpoint steps when available. Complete
input/cache-prefix hashes are recorded and rechecked inside the lease. This is
a conditional replay of current bound bytes, not recovered historical gradients.

**Paired uncertainty population check:** the bound development query table has
415 rows/415 qids/415 metric-equivalence keys; outer has1248/1248/1248. Thus
query resampling in the acquisition report also resamples molecule identities
for these fixed populations. Fragment reporting already clusters by metric key.
This validates the resampling unit here, without asserting sufficient precision
for the adoption gate before paired fitted predictions exist.

**Conflict reporting scope check:** the historically admitted ordinary-decoy
conflict table contains exactly row1951194, corrected identityQPMSXPMLTYTHGM.
It matches outer query1711 (PUB C2) and no query in the bound development C2/C3
table. The replay's bound outer table therefore includes the affected evaluation
query; reachability/draw/packing/loss visibility remain pending mlq12613.

**Acquisition population complete / storage amendment gate:** mlq12606
(attempt10055) succeeded after the schema fix, retaining262351 training groups,
415 development groups and1159 outer C2/C3 groups. There are9052292 candidate
rows and30848740 acquisition pairs; training negatives range1–31 (median31),
429 otherwise eligible groups have no retained negative. All comparison arms
share this frozen population and existing feature precision.

The reported20514412100-byte pair-array estimate (~19.1GiB) exceeds the
provisional12GiB budget and omits offsets, headers and final identity/formula
arrays. Independent review identified this incomplete accounting and sparse-file
resume/initialization gaps. Terminated only owner coordinator793700 and marked
v3 journal superseded; preserve all existing jobs/snapshots/population. Implement
exact all-artifact planning, frozen byte budget/reserve, sparse remaining-allocation
checks and resumable initialization before a new coordinator. A24GiB budget with
8GiB reserve is a prospective candidate, not yet certified by the incomplete
estimate. Preserve all rows/acquisitions/feature dtypes; no shortened evidence
exposure is justified by the storage gate.

**CUDA reruns:** acquisition correctness12608 (attempt10057) passed all13
tests in23.29s. Original-source stream diagnostic12610 (attempt10058) preserved
two fresh subprocesses: synchronized isolated NorMuon FP passed in33.54s;
asynchronous sequential Muon/NorMuon FP aborted withsignal6 in28.30s. This
reproduces the asynchronous failure and shows the isolated synchronized case
passes; frozen stream-fixed suite12611 (attempt10059) is running. Await its full
result before claiming the streaming repair resolves captured training.

**Stream-fixed CUDA proof complete:** mlq12611 (attempt10059) succeeded,
6 passed/28 deselected in50.52s: byte-buffer allocator-reuse regression plus
five eager-vs-captured optimizer/precision/joint cases. Original asynchronous
reproduction failed in the same NorMuon FP case withindexSelectSmallIndex
assertions, while isolated launch-blocking passed. The repaired snapshot passes
the reproduced sequence and allocator contract regression; this supports
resolution of the observed stream-ordering failure, without proving every
possible asynchronous lifetime pattern. Fragment coordinator806880 remains
active awaiting full training-capacity12595 before frozen full correctness/cost.

**Excluded validation mistake:** during storage implementation, a pytest `-k`
filter unintentionally selected an existing GPU permutation/gradient test in
an unqueued CPU-check invocation. The worker interrupted the run; exclude that
invocation as CUDA evidence. Subsequent CPU checks must use explicit CPU node
IDs with `CUDA_VISIBLE_DEVICES=` to prevent GPU allocation despite selection
errors. The queued13-test acquisition and6-test stream proofs remain the valid
CUDA evidence; preserve the mistaken command/terminal details when supplied.


**Full fragment capacity and historical replay complete (2026-10-10):**
Capacity job12595 succeeded. Across 1,038,931 pairs /15,447,019 explanations
in the full first256 planned training batches, cap128 retained99.1199% of
explanations (fails99.5% gate); cap256 retained99.9379%, with99.9858% fully
represented pairs. Sampled development cap256 retained100% of both. Selected
256; later training tails remain unmeasured and real-collation coverage remains
required. Evidence: `data/tmp/inverse_architecture_stream_v2/capacity_choice.json`.
Coordinator806880 queued frozen full correctness12628; no training-quality result.

Historical ordinary-negative replay12613 succeeded (attempt10062), covering
all7,182 planned steps using owner-reachability proofs to skip7,175 batches,
exactly planning7 and collating3. The sole stored/corrected held-out conflict
(row1951194, outer PUB C2 qid1711) was drawn/collated3 times in the full recipe;
2 precede the selected best checkpoint step5,130. These imply512 retrieval
negative-query and2 cross-negative-query mask exposures before selection in
this replay. This is conditional on current bound code/data and saved recipe/
shape, not proof of historical draws or gradients; original historical source/
input bytes were not recovered. Foreign/hard were disabled. Evidence:
`data/tmp/inverse_architecture/historical_negative_exposure_v1/report.json`.
Historical acquisition engineering comparisons therefore retain their explicit
upstream-contamination limitation; fresh corrected fragment runs use new masks.

Excluded unqueued pytest details preserved in
`data/tmp/inverse_architecture/excluded_unqueued_acquisition_pytest.json`:
exit2/interrupted and process closed; no selected GPU test completed, but whether
any GPU operation completed is uncertain. Root independently reran only storage
CPU tests with CUDA hidden:14 passed1.94s. Independent review caught a storage
restart race (space check unlinked initializing arrays of a live worker); fix
required before new acquisition freeze.


**Acquisition storage v4 frozen (2026-10-10):** exact all-array sizing, lossless
Unicode/null exports and block-rounded outstanding allocation now use a frozen
24GiB total allowance including1GiB fit and256MiB control artifacts, plus8GiB
free-space reserve. Full-population fit remains unconfirmed; all rows/acquisitions
and feature precisions are preserved. Restart review defects repaired: space
checks never unlink worker temp files; exclusive evidence lock spans extraction;
completion/profiles and readout checkpoints publish atomically. Independent
review confirmed both blockers resolved; worker21 CPU tests and root16 storage
CPU tests passed with CUDA hidden. Source snapshot`b39f29a7dc1c`, journal
`data/inverse_architecture/acquisition_pipeline_v4.json`, coordinator1028010.
It awaits/queues exact frozen correctness and full population plan before cost/
extraction/training; historical adoption scope remains explicitly inconclusive.

Superseded acquisition-v3 frozen correctness12620 was cancelled while queued
(attemptCount0), after verified v4 replacement12630 was queued. Snapshot/journal
remain preserved; avoiding obsolete compute/global proof overwrite. No active
lease was interrupted. Fragment12628 and acquisition12630 remain livequeued.


**Fragment frozen full correctness passed:** mlq12628/attempt10071 succeeded:
54 passed,1 deselected (`dropout_masks` excluded per prior frozen protocol),
41 warnings,58.98s. This exact stream-fixed feasibility snapshot includes
alternatives, session/ranking/provenance, CUDA stream regression and inverse
model tests. The coordinator has advanced to full-shape resident/production
loader plus raw/EMA evaluation profiling. Full exposure/cost feasibility is
unproven until those artifacts complete; no quality/adoption claim yet.
Evidence: `/home/marvin/.local/state/mlqueue/attempts/10071/stdout.log` and
`data/tmp/inverse_architecture_stream_v2/coordinator.log`.


**Acquisition frozen correctness passed:** mlq12630/attempt10076 succeeded: 29 passed in20.92s, covering the exact b39f29a7dc1c acquisition and storage test snapshot. Evidence: `/home/marvin/.local/state/mlqueue/attempts/10076/stdout.log`. Coordinator1028010 advanced to frozen population preparation (mlq12647); full storage feasibility, extraction cost, training and ranking results remain unproven. Historical acquisition adoption scope remains inconclusive.


**2026-10-10 — inverse performance preflight after user stop.** Coordinators806880/1028010 terminated; queued12641 control profile and12647 population preparation cancelled before start. No inverse matched training had started. Goal paused; no replacement training or GPU jobs submitted during this performance work. Screenshot alone does not attribute low GPU utilization to an inverse phase; current active lease belonged to another repository.

Concrete regression: inverse train/evaluation/scoring and new benchmark had reinstated worker-wide pinning, contrary to the measured host-memory fix recorded above under joint training (11434/11455). Removed bulk pinning and changed prefetch4 to2 for train/evaluation; scoring uses pageable prefetch2. Static shape calculation against the saved v3 shape: control81,679,040 bytes/batch, alternatives224,301,760 bytes/batch. With12 workers, old48 queued buffers imply3.65/10.03 GiB of payload; new24 imply1.83/5.01 GiB, pageable. These are queue payload estimates, not measured RSS or total host memory. No current GPU throughput improvement is claimed.

Training now bounds each iterator at the next evaluation/epoch/final boundary and exhausts it before raw/EMA evaluation, releasing training workers before the evaluation pool starts. Steps, per-batch NumPy sampling, negatives, raw/EMA selection and resume boundaries remain intact. For frozen-shortlist runs only, MoleculeData skips foreign/hard table/FP/hash/formula/cache-row work when those negative sources are disabled; historical IsomerEval retains all sources. Provenance hashes only active source dependencies plus required common cache/split/manifest bindings.

Benchmark now emits durable progress by input preparation, real collation, provenance, compilation/capture, ranking, resident steps and production steps, and records loader wait, process CPU/RSS/major faults, reaped-worker CPU/faults and explicitly machine-wide memory pressure. Production timing includes exhausting the bounded measured iterator and worker teardown. Full-recipe extrapolation conservatively repeats this short measured loader lifecycle more often than long training intervals; realized cost remains necessary. Enumeration of immutable graph fragments remains a candidate for caching after phase measurements identify its cost.

Validation with CUDA hidden:26 CPU tests passed in2.16s across test_inverse_loader, test_inverse_sessions, test_inverse_driver and test_inverse_provenance; Ruff and compileall passed on changed files. Tests compare full/source-pruned sampling plans over4 epochs and audited negative masks, and verify that a2-worker bounded iterator exits before evaluation and resumes at the same next index. Independent review found no correctness blocker; loader-lifecycle extrapolation caveat retained. New loader tests are included in the next frozen correctness suite. Previous frozen CUDA proofs cover old snapshots, not these performance changes; a new full-shape queued performance/correctness pass is required before any new training.


**Optimized execution reauthorized (2026-10-10):** user authorized proceeding with runs after the make-fast changes. Acquisition v5 freezes optimized source `d6f2edb066a5`; exact frozen CUDA/storage correctness job12675 is queued at normal priority, max-parallel-runs1,15m limit. Detached coordinator3459735 journals `data/inverse_architecture/acquisition_pipeline_v5.json` and queues the full population only after correctness succeeds. Extraction retains24GiB total budget,8GiB filesystem reserve and1GiB fit allowance. Restart filesystem had5.6GiB free, subsequently~4.2GiB; no safely disposable acquisition-owned artifacts can recover the required storage. No extraction/training launched, no previous evidence deleted, and no new throughput or ranking result claimed. Fragment execution refreshes support audits because optimized data.py differs from old audit bindings; full-shape profiling and checkpoint-space checks precede full matched training.

Fresh optimized fragment execution: immutable snapshots and launch journal `data/tmp/inverse_architecture_fast_v1/`; frozen CUDA correctness12676 (29m), fresh sampled-development support audit12677 (4h), and full256-plan capacity12678 (8h, after-success12677) queued at normal priority/max1. Both support audits run with CUDA hidden; previous input/source evidence stays immutable. The coordinator reuses the exact queued correctness journal entry, then runs full-shape control/alternatives profiles and cost/coverage gates before full matched recipes.

Checkpoint storage checks now precede freeze, every session submission and worker startup after queue wait. Conservative allowances are1GiB retained artifacts per arm,1GiB additional atomic replacement space,2GiB filesystem reserve and256MiB prospective common initialization; existing retained allocations are credited, stale temporary files never fund future replacement headroom. Fresh-arm gate therefore requires5.25GiB available; storage refusal is resumable and propagated to the parent coordinator. Independent review repaired stale-temp and pending-refusal restart cases;23 CPU tests, Ruff and compile checks passed, with the targeted storage regression independently rerun with CUDA hidden. Disk shortage currently prevents full training; no new numerical/performance/ranking result exists yet.

Detached fragment coordinator3507136 independently verified live; frozen command/log/IDs in `data/tmp/inverse_architecture_fast_v1/launch.json` and `coordinator.log`, state waiting_for_audit_and_correctness. Queued jobs12675–12678 each still have attemptCount0 at launch verification; shared GPU lease belongs to another project.


**Acquisition extraction stopped for make-fast (2026-10-11):** user requested stopping acquisition-extract-0 and optimizing before continuation. Coordinator3459735 terminated; mlq12707/attempt10123 confirmed cancelled bySIGTERM, final logged completed query chunk77/555. Completed evidence remains under `data/inverse_architecture/acquisition_evidence_d6f2edb066a5`; no replacement extraction queued at cancellation verification. Old largest-chunk profile12705 measured46.688s cold (1844spectra/16384candidates),14.067s warm (1880/16377); these include prior extraction setup/write behavior and are not a new optimized benchmark. Inspection identifies perchunk fingerprint/cache mapping, new worker pools, repeated molecule/spectrum encoding and perblock four-array flushes. Optimized execution requires matched full-shape output parity, durable-write performance evidence and explicit migration validation before reusing existing source-bound rows or resuming full extraction.

Profiling constraint updated by user: each profiling job must take at most1–2 minutes. Use2m hard queue limits with shorter cooperative budgets and atomic phase/progress records; compare a few real full-shape chunks without reducing model precision or acquisition/candidate exposure within those chunks. Full-population cache preparation is a separate resumable preprocessing stage and its cost must be recorded, never hidden as free setup or bundled into a long profiling run. Full extraction remains stopped until parity and meaningful end-to-end performance evidence pass.

User2m profiling limit also applied to remaining fragment profile: coordinator3507136 terminated and mlq12708/attempt10127 cancelled. Progress phases: loading→collation9.007s, collation→provenance26.891s cumulative, provenance→compile59.408s cumulative, compile→ranking116.997s cumulative. Full ranking plus resident/loader steps had not finished. This is incomplete feasibility evidence; no profile ratio or training gate is established. Future CPU preparation, short GPU profiles and full evaluation must be separate jobs; no long profile is authorized.

**Persistent scorer correctness diagnosis:** independent frozen CUDA context job12715/attempt10129 failed in22.54s with score differences up to4.7975. CUDA-hidden parent/worker buffer comparison subsequently isolated private test-cache roots being lost by forkserver initializer: equal integer rows addressed different cache molecules. This is a confirmed custom-cache API defect, not evidence that production default-cache outputs were corrupted. Fix serializes exact parent cache descriptors and batch capacities;9 CPU tests passed, including real forkserver byte-for-byte collation with forced multi-batch shape; reviewer independently passed that regression. Diagnostic12722 cancelled before start after CPU isolation. Corrected frozen CUDA proof12723 is queued with2m hard limit under `data/tmp/acquisition_context_fast_v3`; no GPU parity or speedup claim yet.

Acquisition/writer frozen correctness12716 passed, but v6 coordinator1166676 was terminated after the context failure; no payload migration/full extraction occurred. Its raced CPU cache preparation12718 retained524,288/9,052,292 mappings and76.6s measured work. Inspection found repeated subset lookup scanned the complete SMILES index, projecting roughly22min full mapping; revised preparation performs one full-population join per FP/graph table and preserves per-table/fsync checkpoints and cache-prefix/index provenance. Preprocessing cost remains separate from short GPU profiles and must be included in amortized end-to-end interpretation.

**Optimization launch v7:** source snapshot4079b0a8d404, journal `data/inverse_architecture/acquisition_pipeline_v7.json`, detached coordinator1238181 independently verifiedlive, first awaiting correctedcontextjob12723. Allsource/scoring-test hashes match its independent frozen manifest before any preparation/profile. Reuses original d6 population/evidence and ffe partialcache. Persistentpool2/current+lookahead, parent-cache/capacity propagation, reusableFP32 buffers, sink-only scoring, precomputed/vectorized metadata and page-bounded payloadfsync followed by written-bit durability preserve feature scope. Acquisition-side27 CPU checks passed; context9 CPU checks passed; independent reviews passed. Separate old/new profiles have90s cooperative/120s hard budgets, followed by read-only three-chunk committed-payload migration validation and largest-chunk profile. Full extraction may resume only after bitwise parity and at least20% steady end-to-end gain; preparation/setup costs remain explicitly reported. No such speed/parity result exists at this launch,12723 stillqueued.

Future fragment profile submissions in live run.py now explicitly use2m hard limits as well; full preparation/evaluation must be split before accepting their feasibility evidence. The old frozen coordinator remains stopped. Ruffpassed the cap change.

User authorized prioritizing this pipeline: correctedcontext12723 raised topriority11, above currently queued priorities. Currentlease remainsuninterrupted. v7 coordinator stopped for a fresh execution snapshot/journal carryingpriority11 at submission for subsequent optimization/preflight stages; two-minute profiling limits and all parity/performance gates remain unchanged.

Priority policy bound in fresh v8 journal/snapshota008beb37e12: every pipeline submission usespriority11 directly, coordinator1368629 verifiedlive. Contextprerequisite12723 and its exact numericalsrc/scoringtest binding retained; originalpopulation/evidence/cache retained. SourcechangesonlyschedulingCLI and fragmentprofile2mcap, no model/feature/precision changes. Profiling120s hard limits unchanged.

**2026-10-11 check-in / resume:** Control reached step 3,552 / 8,910
(24 evaluations, selected development macro MRR@25 0.243763); query reached
step 2,368 (16 evaluations, selected macro MRR@25 0.237685). Query session
12636 was explicitly cancelled according to mlq (`cancelled by request`, SIGTERM,
exit 143), rather than ending at its graceful session boundary; the coordinator
stopped as designed. User requested resume. Restarted the unchanged frozen
coordinator; continuation 12735 (`fcp_ctl-s4`) submitted, with query continuation
following. Saved optimizer/EMA/RNG state and frozen protocol remain in use.
Budgets are still unequal; these selected development scores are interim diagnostics,
not a completed treatment comparison or leaderboard estimate.


**2026-10-11 v13 takeover / root execution:** Recovered the prior Claude transcript and incomplete generator implementation. Verified the public CASMI task and retained the permitted-source rules. Corrected the recent time-split population to 2,802; measured B1 remains 682 queries (97 natural-product, 585 PubChem). Implemented the formula/shared-embedding/retrieved-relative encoder-decoder, compiled BF16 training and cached decoding, empirical calibration residuals, global query-relative training exclusions, metric-identity and validation holdouts, and paired comparison against the existing pruned edit baseline. These are implementation choices and test evidence, not generation-quality evidence. Frozen protocol: `docs/history/v13-generator-plan.md`.

CPU-only v13 verification: 29 passed, 7 GPU checks skipped; Ruff passed. Queued CUDA correctness must pass before embeddings/conditions/training. Frozen root source SHA 2c3df68ddc3bc72e1299e3aaa97aac6f396db47ed0d4a43b35aa855e9e286818; source manifest, command journal and coordinator log: `data/tmp/v13/execution_root_v1/`. Initial jobs: correctness=12749, identities=12750, repair=12751, benchmark=12752, baseline=12753, arrays=12754, keys=12755, embeddings=12756, conditions=12757. Coordinator user unit `casmi-v13-root-v1` is active, normal queue priority/max1. Full preprocessing is separate from model profiling; embedding, training and generation use cooperative 25-minute sessions with 29-minute hard limits. The coordinator resumes durable checkpoints/shards, retains failures, and sends its result to the supervising session. No GPU correctness, training loss, reach improvement, integration gate or leaderboard result exists at this launch.

Old omni-only embedding job 12736 cancelled before start after root frozen replacement 12756 was submitted and inspected. Superseded worktrees are archived under `data/organization/v13-20261011/` with byte-verified ordinary files, git diffs and retained branches; see `docs/history/v13-organization.md`. Independent implementation/benchmark/coordinator reviews identified and repaired identity leakage, row alignment, CUDA capture update counting, queue timeout and experiment-idempotency issues. Adoption still requires the frozen all-query paired B1 comparison, then full ranking/posterior validation; proposal reach alone does not establish leaderboard improvement.

Coordinator recovery correction: already-submitted sessions can finish while the coordinator is offline; on recovery, their existing completed artifacts are not mistaken for fresh-session lack of progress. Fresh sessions retain the no-progress stop. The restarted coordinator journals its own control-source SHA separately from the unchanged frozen worker/source SHA. No queued commands or experiment artifacts were replaced. Final organization check: repo root is the sole registered worktree, all four historical branch refs and verified archives remain.

Independent follow-up review verified the recovery repair and added four targeted coordinator restart/no-progress regressions: all six coordinator tests and lint passed. These control-only tests postdate the frozen worker snapshot; queued worker commands remain unchanged. CUDA proof12749 remains queued behind shared compute; no quality evidence is inferred from that state.

**2026-10-11 stage-2 transfer clarification (during training):** User requires
checking whether pooling gains transfer to the full stage-2 score. Added an explicit
requirement to the frozen plan: after both arms finish/cull, run matched nested W1
replacement/addition comparisons, including current production forward evidence,
even if the standalone development continuation screen is missed. Complementarity
can differ from standalone ranking. Training/checkpoint selection and deployment
gates remain unchanged. This expands evaluation scope during training, rather than
being a preregistered original unconditional continuation rule. Current coordinator
ends at development summary; stage-2 fits require a separate frozen execution manifest.


**2026-10-11 v13 requested sub-review and re-launch:** Fresh read-only reviewer found no confirmed training/generation blocker or existing GPU failure. Accepted two gaps: edit baseline now certifies baseline_products.parquet SHA and comparator verifies it before inverse loading (changed/missing-provenance regression passes); full-recipe queued CUDA correctness now exercises real batch128/162token/4relative/4encoder/8decoder512dim TrainStep with Normuon, fused capturable AdamW and EMA through warmup/capture/replay, then restored state through warmup/recapture/replay with exact declared counters1–8 and finite states. This test is correctness evidence only once it actually runs. Independent review verified both repairs. CPU suite34passed/8CUDA-skipped; Ruffpassed.

Prior frozen execution_root_v1 preserved and marked superseded_before_execution:12749/12750cancelled before start;12751–12757dependency-skipped, all0attempts. Fresh immutable snapshot 5ae2eb9345e843796f202922cb6172381f2cfb9ee030e372997f02a7899700af and journal `data/tmp/v13/execution_root_v2/`; active user unit `casmi-v13-root-v2`. Jobs: correctness=12799, identities=12800, repair=12801, benchmark=12802, baseline=12803, arrays=12804, keys=12805, embeddings=12806, conditions=12807. Same normalpriority/max1, resumable full recipe and proposal gates. CUDA proof, training and quality remain unmeasured at submission; currently waiting for shared compute. No unrelated jobs interrupted.


**2026-10-11 UTC v13 CUDA gate failure and recovery:** correctness12799/attempt10177 failed4of42tests in72.58s (38passed), not a time/resource limit. CounterStep and fullrecipe EMA both remainedat2afterdeclaredcall3: CUDAcapture records kernels; firstreplay is required. Earlier takeover assumption thatcapturealreadyexecutedtheGPUupdate was wrong. RemovedlocalTrainStepoverride,usingevidence-backed shared GraphedStep behavior. Runtimecompiledadapter failedon np.prod(layoutshape)->nonTensorinsidefullgraph; moved view/layoutconstructionoutsidecompiledconditiontowerandmatchedruntimeproof.

CacheddecoderBF16weight/eagerreference test differed2/96values,maxabsolute0.0390625 vs0.025tolerance. Independentdtypeaudit identifiedanadditionalproductionfailurehiddenbyall-BF16testweights: relativeembeddingspromoteencodermemorytoFP32,andmemory-derivedcachethenconflictswithBF16qkvindex_copy_. AllocateeachselfKVcachefromprojectedattentiondtype. ParityproofnowmatchesproductionFP32parameters+BF16autocast,withbothabsent/presentrelatives,compiledfullandcompiledcachedidenticalmemory,unchanged0.025tolerances,positionassertionandloggedmax/RMS/argmaxdiagnostics. Thisfixturecorrectionisnotyetproofthatnumericalparitypasses; V2failureevidencepreserved. Allfixesreceivedfocusedindependentreview.

RootCPUchecks34passed/9CUDA-skipped,Ruffpassed. V2identities12800succeeded; repair12801cancelledbeforestart,anddependentbaseline/arrayjobs12802–12805skipped; GPUembeddings/conditions12806/12807skippedfailedcorrectnessdependency. No generatortrainingoccurred. Freshsource 05cec960c05aaad88f91c7523c80d80166a68d18862b5edc8b5a351c13bd4630 andjournal `data/tmp/v13/execution_root_v3/`; activeunit `casmi-v13-root-v3`, normalpriority/max1. Jobs correctness=12849, identities=12850, repair=12851, benchmark=12852, baseline=12853, arrays=12854, keys=12855, embeddings=12856, conditions=12857. CorrectnessmustpassbeforeCUDApreparation/training; fullrecipe/measurementgatesunchanged.


**2026-10-11 UTC v13 second CUDA gate / fixture correction:** Job12849/attempt10185 completed with42passed/1failed in42.08s. Real full-recipe Normuon/AdamW/EMA warmup, capture, replay and restored-state recapture all passed. Molecule adapter and both production cached-decoder cases passed; reported max/RMS errors0 and argmax agreement1. The remaining failure was the legacy all-BF16-weight eager decode vs compiled teacher forward:1/27outputs differed,max0.037109375 vs0.025tolerance. No training/generation job ran.

Corrected that remaining-count/padding test to match production FP32parameters withBF16autocast and compiledpaths; tolerancesunchanged. Manual reference now supplies explicit[BOS,C,C]remainingcounts (initial,minusonecarbon,minustwocarbons) to independentcompiled encode→decode, rather than reproducing forward cumsum. Additional same-shape padding check changes all-PADrelative metadata and requires exact unchanged encoderprefix and false masks. Fresh read-only reviewer proposed/validated the structuraloracle; GPU validation is pending. Root model testcollection:2passed/5CUDA-skipped; Ruffpassed.

V3preparation12850cancelledbeforestart;12851–12857skipped. Historical failed proof and immutable snapshot preserved. Fresh frozen source 73ca536d513e0b30909dcf70bc5864fa4aa84442eb47d78c2a302b5039b32307; journal `data/tmp/v13/execution_root_v4/`, activeunit `casmi-v13-root-v4`. Jobs correctness=12867, identities=12868, repair=12869, benchmark=12870, baseline=12871, arrays=12872, keys=12873, embeddings=12874, conditions=12875. Normalpriority/max1; same fullrecipe and gates.


**2026-10-12 UTC v13 queue transport recovery:** V4 CUDA correctness 12867 passed all 43 tests in 46.59 seconds; corpus embedding job 12874 succeeded and the coordinator reached baseline waiting. The next stop was a client transport failure: mlqd closed the subscription, followed by connection refusal during `mlq show 12871`. On inspection the daemon was reachable again and baseline 12871 remained queued with zero attempts. No baseline/model failure was reported by that event.

Control-only repair adds bounded queue-client calls and retries explicit daemon transport failures/timeouts, retaining the exact submission argv and idempotency key. Job completion is determined from authoritative status, so a disconnected follow client does not imply experiment failure. Permanent CLI errors, malformed JSON, unknown states and real failed/cancelled/skipped jobs still stop progression. Ten coordinator tests passed; Ruff passed; independent read-only review confirmed the repair and identical frozen denovo worker hashes. Prediction: a transient daemon restart produces retry messages, without duplicate submissions or stopping a healthy experiment; this is covered with injected transport failures, not yet observed under a second real outage.

Resumed `casmi-v13-root-v4` using the same `data/tmp/v13/execution_root_v4/` journal and frozen worker source 73ca536d513e0b30909dcf70bc5864fa4aa84442eb47d78c2a302b5039b32307. Live control SHA f8a0da16952132b78db8f5bcbc14808c9d3425c68cf647ee6296628a72a6387c is recorded separately; prior transport error is retained in recovery history. Existing job IDs, completed GPU correctness and embeddings are reused. No generator training or reach result exists at this recovery; current journal status is waiting:baseline.


**2026-10-12 UTC v13 conditions recovery:** Conditions job 12875/attempt 10207 failed after approximately 36 seconds during spectrum embedding. Dynamo reported eight static recompilations of SpectrumEncoder.forward and a ninth packed token-row shape (525 versus 321 rows), then refused further full-graph compilation. All benchmark, baseline, arrays, keys and corpus embedding jobs were checked as succeeded; no training had started.

Changed only condition preparation to compile the variable compact spectrum batches with dynamic=True/fullgraph=True; checkpoint, eligibility, all spectra/peaks and the default compiler limit remain unchanged. Preparation provenance now includes its own source hash. Prediction: symbolic packed-row/spectrum dimensions avoid the observed per-batch specialization failure; size-one dimensions may still require a separate compiled graph. New queued regression uses ten real eligible-validation batch sizes, checks finite unit embeddings and ordered-prefix packing invariance, and verifies restoration of the original model.spec. CPU collection: two CUDA tests skipped; Ruff passed. Independent review checked dynamic-shape compatibility and verified that the isolated repair snapshot changes only prepare.py and its runtime test. This is not yet a completed CUDA proof.

Retained V4 workers/artifacts; immutable repair manifest `data/tmp/v13/execution_root_v4/repairs/conditions_dynamic_v1/source.json` (SHA 91ca5ca3a0e1bfa4df0ac3c90980b585be3f062b932c44cb5cf4db42eee3b1f9). Queued proof 12915, replacement conditions 12916 after proof, and replacement certification 12917 with a fresh idempotency key after conditions. Original failed 12875 and skipped 12887 are preserved in journal history. Resumed active `casmi-v13-root-v4`, current status waiting:conditions. Same full training recipe and proposal gates; conditions/certification must succeed before training.

Repair CUDA proof 12915 succeeded: both real molecule-adapter and ten-shape spectrum-condition regressions passed in 25.97 seconds. Full conditions 12916 subsequently started. This establishes the tested compact-batch shape and packing invariance checks; full-population preparation completion and its manifest still remain to be verified.


**2026-10-12 UTC v13 subsequent conditions index failure:** Full conditions retry 12916 passed spectral embedding but failed query aggregation: UInt32 spectrum counts produced UInt64 cumulative offsets, which NumPy reduceat rejects under safe casting. The dynamic-shape regression had passed, but it did not exercise this aggregation boundary. Added a separate query_conditions helper converting counts/offsets to int64 before reduction, enforcing positive counts and complete embedding coverage, and preserving the existing ordered group mean plus unit normalization. An unsigned-count regression verifies exact 2+1 grouping and rejects zero/mismatched counts. Independent review accepted the fix; CPU test passed, two CUDA tests skipped, Ruff passed.

Immutable repair `data/tmp/v13/execution_root_v4/repairs/conditions_dynamic_v2/` changes only preparation and its runtime tests relative to V4; failed 12916, successful proof12915 and skipped certification12917 retained in journal history. Replacement proof12918, conditions12919 and certification12920 have fresh idempotency keys. Resumed same V4 coordinator, retaining succeeded benchmark/baseline/arrays/keys/embeddings. Full-population conditions completion remains pending; no generator training or reach claim at this recovery.

Conditions recovery completed: proof12918, full preparation12919 and certification12920 all succeeded. Verified every declared condition output SHA against its manifest. Preparation contains18,190 eligible validation spectra,900 validation molecule identities,436 development-half identities and2,802 recent structures. These are preparation counts; empirical spectrum–molecule cosine quantiles are0.4204/0.6243/0.7597 at10/50/90 percent, not generator quality measurements. Coordinator submitted first full-recipe resumable training session12921 (current queue state queued). No training outcome or learned reach claim yet.


**2026-10-12 UTC v13 training startup recovery:** First training job12921/attempt10229 failed at allocator setup after roughly45seconds, before model updates/checkpoint creation; directory held only recipe.json. CUDA had initialized before use_expandable_segments. Dependency audit identified module-level CUDA BF16 autocast constructors in sample.py; moved both contexts into sampling/beam function bodies without changing inference mode or runtime precision. Fresh GPU-visible subprocess regression now proves training import leaves CUDA uninitialized and allocator setup possible. Training binding also records sample.py/tokens.py source hashes.

Independent read-only review accepted the lazy autocast change and verified worker-override consistency. Added verified override-manifest and required-proof control gates (including prepare-only path), with tampering and pre-submission gate regressions. Twelve coordinator tests and Ruff passed. Immutable repair `data/tmp/v13/execution_root_v4/repairs/training_startup_v1/` is used consistently by all future training/evaluation sessions. Failed12921 and its startup recipe retained; no checkpoint was present or overwritten. Completed preparation/conditions/certification remain reused.

Full queued repair proof12922 succeeded:52tests passed in34.65seconds, including fresh import/allocator, native compiled-BF16 decoder, spectrum dynamic batches, and real optimizer/EMA capture/replay/resume. Coordinator submitted replacement full-recipe session12923, observed running at recovery. This proves the tested startup and update paths; no training-loss trajectory, quality improvement or completed training session is claimed here.

Replacement12923 has now reported actual updates32and64/195,007 (finite batch losses303.225and295.174). This confirms execution beyond the previous allocator failure. These early batch diagnostics are not a development result or generation-quality claim; full resumable training continues.


**2026-10-12 v13 TensorBoard and development-first iteration:** User requested TensorBoard exclusively for future experiment metrics. Canonical train.py now emits native events, closes/flushed writers on all exits/checkpoints, and purges non-durable events at completed+1 on resume, including first-session restarts without last.pt. Numeric train/validation JSONL/stdout metric streams removed for future workers; operational status and checkpoint selection metadata remain. Existing immutable numerical training workers were not edited. A legacy-only sidecar backfilled current metrics and streams future completed logs into training/tb; runs/denovo/v13 links to this run. TensorBoard API at localhost6109 verified denovo/v13/tb. Future coordinators register run symlinks automatically. Native resume regressions passed; legacy delayed-point regression passed after replacing per-tag highest-step skipping with exact(tag,step)dedup.

Measured curve: best EMA teacher loss0.561735 at12288, later window means worsened from0.5658(10–15k) to0.5824(30–32.8k); latest values roughly0.585. Independent review recommends a reversible hold to obtain autoregressive evidence, not declaring generation convergence. Finished active session12926 normally at33542/195007 updates (validated33536; about0.516corpus-equivalentepochs of the maximum3). Coordinator held before submitting another training session; best/last/checkpoints retained. Replayed frozen plateau rule would otherwise wait until roughly77312 if no subsequent improvement; this is computed from logs, not a prediction of model behavior.

Queued development diagnostic12928 on immutable EMA checkpointstep12288 (metadata checked via FakeTensorMode, no CPU model execution). New module dev_generation.py evaluates both measured first-spectrum and clean g(M) conditions over428supported/436all development identities, no retrieved relatives, known formula,256draws+beam32, union128. All identities/unsupported failures count; B1/B2 unused for selection. TensorBoard-only scalar outcomes, bound parquet predictions/readouts, atomic resumable shards and source/checkpoint/input SHA; independent review passed, four CPU helpers passed. Shared queue is currently paused, so no generation result yet. Diagnostic source/checkpoint snapshot at data/tmp/v13/execution_root_v4/development_generation_best_12288; supervised resumes via standalone user unit casmi-v13-development-generation, and run is registered as runs/denovo/v13-development-best-12288. This is a no-relative development diagnostic, not production reach or a score-uplift estimate.

Paper comparison checked against primary sources: https://arxiv.org/html/2502.09571v2 (DiffMS) and https://arxiv.org/html/2604.16648v1 (FRIGID). DiffMS uses supervised graph-denoising CE, not RL; published known-formula MassSpecGym top1/top10 are2.30%/4.25% with100samples and frequency ranking. Its2.8M pretraining corpus includes HMDB, so released weights/data are incompatible with this repository source policy. FRIGID reports18.29%/22.00% on that benchmark; neither benchmark predicts CASMI uplift. Fair methodological comparison requires matched allowed training data/priors, holdouts/formula information, identity metric, output and inference-cost budgets, plus CASMI ranking/full-chain validation. No competitor datasets/checkpoints imported.

**2026-10-12 v13 performance repair and baseline request:** User explicitly requested stopping the poorly utilized generation and establishing C3 effectiveness, paired full-stack MRR and predicted leaderboard uplift for the current selected checkpoint. Stopped `casmi-v13-development-generation`; queue12929 verified cancelled by request/SIGTERM, not a quality failure. Retained completed diagnostic shards, selected checkpoint12288 and last training checkpoint33542. No further training session submitted. The competing-paper measurement scope is separate from the decision to obtain our own baseline now.

Prediction before measurement: Python orchestration across162 cached-decoder token positions, repeated encoding across16 draw batches and full beam KV ancestry allocation/copy cause substantial launch/transfer overhead. These are code-inspection hypotheses, not measured causes. Full-budget original inference profile12933 is queued at normal priority/max1 with110s internal and120s queue hard limits; actual development condition,4096draws/batch256 plusbeam512, compiled native BF16, no reduced quality budget. Frozen profile script and retained report path: `data/tmp/v13/generation_profile_baseline/`; immutable original diagnostic source is its PYTHONPATH. Compilation/preparation is reported separately and an incomplete profile cannot establish speedup. An unrelated cleanrl job currently owns the GPU lease and remains untouched.

Concurrent authorized work: reusable CUDA-graph decoding plus independent correctness/performance review; executable full W1 paired baseline using the actual `data/eval_v2g` production pool and archived compatible scoring dependencies. Existing `data/tmp/v12/judge.sh` hardcodes the removed omni worktree and cannot currently run as written. Preserve the hard-C3 known-formula proposal comparison separately from formula-driven whole-system comparison; include C1/C2 displacement and the existing posterior calibration limitations. Scalar experiment metrics go to TensorBoard; candidate/readout parquets and operational/provenance manifests remain retained. No speedup, completed generation recall, MRR delta or predicted leaderboard delta exists at this scheduling point.

Fast inference snapshot `data/tmp/v13/generation_fast_v2/source.json` SHA60327019fe24c56897103659f651c66cdbe946851e9e46355877b802211f113a derives from the immutable numerical diagnostic source; model.py/tokens.py remain byte-identical. Captures compiled BF16 decoder, constraints, sampling/beam selection and ancestry in persistent CUDA buffers. Owns a registered RNG per sampling workspace with caller-state import/export; bounded workspace lifecycle avoids retaining a graph per query. No-relative memory remains short; present relative contexts pad to configured capacity. Review added A/B/A state-reset tests and found/fixed missing fast_decode.py generation provenance. CPU checks11passed/8GPU-skipped; lintpassed. Sourcev1/proof12935 preserved and cancelled before start after the stronger fixture was added. Queued correctness12936 must pass before full actual4096draw/beam512 compilation preparation12937, then bounded110s/120s profile12938. Matching original preparation12939 and bounded prepared profile12940 use a separate explicit compilation cache; cold original profile12933 is retained for startup diagnosis, not compared unfairly to prepared fast inference. All normalpriority/max1; no performance or quality result exists yet.

**2026-10-12 v13 retained performance evidence and prerequisite recovery:** Original prepared profile12940 completed sampling15.686s (RDKit4.060s) and beam45.944s (RDKit41.934s), then timed out during profile summarization. This revises the initial launch-overhead hypothesis: repeated CPU chemistry validation dominated the measured beam phase. Fast-v3 profile12946 completed sampling16.443s and beam9.177s with the same4096draw/beam512 budget, but batch4096 versus original256 and first-process graph capture; these timings are not a full-relative steady-state speedup or quality result. Old v3 kernel sums include CUDA annotation ranges and must not be interpreted as kernel-only time. Retained reports are generation_profile_original_prepared/progress.json and generation_profile_fast_v3/result.json; valid phase scalars exported to runs/denovo/v13-performance.

Cached RMS normalization produced FP32 keys under autocast; inspected generated code showed repeated full-cache casts. Narrow inference-only BF16 key storage and exact chemistry top-N pruning are implemented; teacher training remains unchanged. Frozen-v4 correctness12953 failed on an incorrect arrays path; corrected-path12956 passed24 checks but actual-checkpoint test failed before decoding because its fixture preserved float64 measured conditions. Certificate12961 and preparation12957 skipped due that prerequisite, not a measured generation failure. Preserved failed logs and launch journal at baseline_full_v1/launcher_history/launch_failed_certificate_12961.json. Fixture now matches production float32 normalization and formula-derived mass, retaining zero-tolerance checkpoint parity checks. Immutable generation_fast_v5/source.json queues full correctness12962, actual B1 full-relative4096draw/beam512 preparation12963, then certificate12964; casmi-v13-baseline restarted against those proofs. Full learned C3 recall and paired MRR/LB estimates remain unmeasured. Other GPU owners were asked to retain their agreed holds through the replacement gates; no unrelated jobs stopped.

Recovery refinement: v5 correctness12962 passed25 checks and exact no-relative checkpoint decoding, but its full-relative cross-key check compared compiled reference projections against eager new projections and differed at one BF16 element. Fixture now uses the production compiled projection on both sides; no tolerances weakened and inference code unchanged from v4. Immutable-v6 correctness12965 passed all26 checks in49.32s; selected checkpoint SHAcd5fa83e414ada04a758c8465b3577c2209083f635056a180d004a20216fc9f3 has zero maximum/RMS logit error and100% argmax agreement across all161 positions at both0/4relatives (memory5/657 tokens). Full-budget actual B1 preparation12966 and certificate12967 follow. Root chemistry/baseline CPU checks18passed. Failed v5 launch journal retained alongside v4.

**RL-lens Phase 0 audits (2026-10-12, CPU, existing artifacts; plan `docs/history/rl-lens-plan-2026-10-12.md`).** Three desk audits, no training:
- *Checkpoint selection (0.1):* 14 inverse run series (raw+EMA) with both `val_mrr` and `val_hard_mrr` in TensorBoard; the two argmax steps differ in 3/14, sacrificing at most 0.0038 `val_hard_mrr` (median correlation 0.992). Selecting on `val_hard_mrr` instead of the default `val_mrr` is not supported; no default change.
- *Forward nulls (0.2):* `fwd_v2_on_v3frag_npvq` nulls are 582/1,366,123 scored rows (0.043%), flat by class (C1 0.039%, C2 0.042%, C3 0.043%) and mass tercile; 0 of 2,470 true rows and 0 of 2,319 shortlisted truths are null. MolStore-unusable demotion is negligible on eval_v2; no reporting/fill-in change.
- *Popularity dose-response (0.3):* on `ranked_v3_frag_s2_rerun`, 806 outranked truths, 96.7% same-formula winners (consistent with the loss budget). Winner-more-popular share is 46% at rank 2 rising to 80% at rank 26+; by class it is C3 91% (median prior gap +3.98, largely mechanical for generated truths) against C1 40% / C2 36% (median gaps negative). The popularity shortcut is concentrated in C3 and deep misses, not in C1/C2 near-misses.
- Desk-rejected before measurement: forward sum-vs-mean spectrum aggregation cannot change any within-query ranking (same spectra per query), and FiLM centring was already run and closed (metrics did not follow the gradient fix).

Full-budget actual B1 preparation12966 succeeded with4retrieved relatives,4096draws/batch4096,beam512 and all BF16 self/cross cache tensors. Certificate12967 stalled on queue transport: workers lacked XDG_RUNTIME_DIR and searched the nonexistent home-relative daemon socket. Cancelled that certificate only; operational read diagnostic12968 reproduced the missing socket and12969 succeeded after explicit XDG_RUNTIME_DIR inheritance. Queue-submitting baseline/launcher code now preserves daemon-discovery environment; transport retries log reasons, certificate retry retains prior job ID/history and uses a fresh idempotency attempt. No numerical code or thresholds changed. Replacement certificate12970 and frozen binding preparation12971 succeeded. Full-budget B1 generation12972 now running under casmi-v13-baseline;25min graceful query-boundary sessions/29min queue hard limits, followed by proposal inverse gate and full-stack paired arms. CPU baseline/coordinator checks24passed; Ruffpassed. TensorBoard events exposed through runs/denovo/v13-baseline/b1 and other stage links at http://127.0.0.1:6109. Scores still pending; queue start is not quality evidence.

B1 first candidate shards committed and scalar event file is growing. TensorBoard discovery repair: Rust disk_logdir walker follows links and aborts a scan on any traversal error. Three baseline stage links pointed to nonexistent future event directories; created their empty targets. Replaced development's whole-output symlink (which exposed frozen source/data/runs traversal) with an ordinary run directory containing only a tb symlink, preserving denovo/v13-development-best-12288/tb naming. Waiting for60s server reload to verify discovery; no server restart or other project run touched.

TensorBoard discovery verified through its live scalar API: denovo/v13-baseline/b1, development-best-12288/tb and v13-performance/tb now visible alongside training. Baseline progress scalar served successfully; full C3/MRR/LB readouts remain pending.

**RL-lens Phase 2a queued (2026-10-12): `v3_mined8x` through the chain.** Frozen protocol in `docs/history/rl-lens-plan-2026-10-12.md` (Phase 2, Step 2a). No training: the cross-only mined checkpoint (best validation of the mined family, never chained) against `v3_frag`, both stage-1 rankers refitted with current `casmi.rank` (`--hard-neg 500`; inverse + library + analogs on `data/eval_v2/pool.parquet`), stage 2 = fwd-v2 on the union of both top-500 shortlists scored once, paired headline bootstrap per stage. Jobs: 12974 inverse scoring → 12975 stage 1 → 12976 forward union → 12977 stage 2 + comparison (`data/tmp/p2_mined8x/`), all max-parallel-runs 1 at normal priority behind the running v13 baseline lease. Checkpoints verified to load under the current tree (0 missing/unexpected keys). Status: queued; no result yet. Adoption gate and falsifier are in the plan; Step 2b (restoring mined trainer support at larger cross groups) runs only if 2a passes.

Baseline first generation session12972 succeeded at its query boundary; continuation12978 queued. Live TensorBoard latest served progress29/682. Agreed bounded parameter-golfRL12973 waits for12972; its owner will queueRL2 after12978. Concurrent CASMIP2inverse12974 took a backfill lease ahead of protected12973; requested duration/following-stage fairness from its owners, without altering those jobs. Handoff watcher supervises12978 and notifies stage transitions. Full quality aggregates still pending.

Baseline continuation12978 succeeded; third generation session12982 queued. Live TensorBoard served88/682 completed B1 queries. Protected bounded parameter-golfRL12979 waits behind CASMIP2stage1 backfill12980. Persistent scripts/v13/watch_handoffs.py supervisor now reports every future generation job ID to the cooperating RL owner/root and signals baseline completion/failure; unit casmi-v13-gpu-handoffs active. CLI/lint checked; numerical worker source remains frozen and unchanged. Full C3/MRR/LB aggregates pending.

User preference correction: cease GPU coordination/status messages to parameter-golf session ea0ebb70; rely on mlq queue order. Stopped our persistent handoff notification unit and removed its now-unneeded watcher source. No reply sent to that session; no queue priorities/dependencies/jobs changed. Baseline coordinator remains active and retains its own completion/failure notifications.

**RL-lens Phase 2a stage 1 (2026-10-12): tie.** `ranked_p2_mined8x_s1` against the refitted control `ranked_p2_frag_s1` (identical current ranker code, `--hard-neg 500`): headline 0.4810 against 0.4813, paired difference −0.0003 (90% CI −0.018..+0.016, p_better 0.52). Per class the arm is better on C3 (np weighted MRR 0.150→0.170, pub 0.072→0.084) and worse on C1 (np 0.890→0.874, pub 0.792→0.773), netting to zero. This does not repeat `v3_mined8`'s stage-1 +0.011 (that pairing was against the older `ranked_v3_frag_hn_cur`). Stage 2 (jobs 12988–12991) decides under the plan's gate; the falsifier is stage 2 ≤ control + 0.005. Readout in TensorBoard `p2_mined8x_chain/tb` step 1. Hardware note (user, 2026-10-12): GPU utilisation of the scoring runs was poor; the inverse scoring (12974, ~19 min) was CPU/collation-bound for much of its progress bar — remaining forward scoring should be watched for the same pattern before any larger scoring is queued.


**2026-10-12 — multi-agent two-day run audit (read-only).** Domain reviewers and independent critics inspected rolling48h queue/artifact/TensorBoard evidence; report and119-job inventory: `docs/history/run-review-2026-10-12/review.md`. Queue entries include skipped/cancelled/prerequisite/engineering work, not119 quality experiments. No models, training or queue mutations performed by this audit. Corrections: FCP actually completed selected development comparison (query minus control macroMRR25−0.002934; diagnostic90%CI[−0.026234,+0.020767]), both culled, required stage2transfer still missing. Query culled at its best2960step observation; architecture plateau unsupported. Acquisitionv8 failed12784 on reporting KeyError:oracle_sha256 after referencechunk, before quality fits; alternatives cost/training unmeasured. Mined8xstage1 remains tie, stage2pending at18:30PDT. Shared original-world shortlist is a documented approximation: cleared-only candidate differences are small here, affected control truths contribute zeroMRR25; total fit effects unbounded.

Generation review freezes a321-identity B1partial snapshot: learned77, unrankedlarger editpool156, both50, learned-only27; no equal-budget gate/full-chain/uplift conclusion. Retained83paireddevelopment identities have measured8vs clean30known-formula/no-relative hits@128, not full436outcome. CPU calibration/training-target geometry demonstrates normalized residual transplantation makes conditions cleaner than donor measured embeddings (12kidentity-uniform scan cosineq10/50/90 measured.462/.693/.801 versus synthetic.629/.763/.849); causal contribution to reach remains unresolved. Critics reject treating tangent transport as an established fix because directional/chemistry/acquisition covariance matters. No-relative teacher selection and full-relative production also differ; generator-logp truncation precedes inverse selection. Research proposals, counterarguments and discriminating tests are recorded in report, none launched. Historical sum-versus-mean invariance claim only applies direct score order/percentiles: learned ranker retains raw/gap/mean features, so its fused decisions can change under query-specific scaling.

Final synthesis red-team qualification: the current v13 proposal gate uses the same inverse checkpoint as measured conditioning; "independent" means separate from generatorlogp, not independent learnedrepresentation. Learned proposals are already capped512, so reranking cannot increase learnedrecall@512. Fixed-context measured/clean×empty/sameproductionrelatives and actualpruned-world formulaaccuracy are the recommended missing diagnostics, not measured results.


**2026-10-12 — intellectually optimized implementation/execution (authorized, running).** User authorized ambitious team work, then emphasized saturated-GPU intellectual optimization including actual code. Three implementation tracks plus independent science/code review; protocol `docs/history/ambitious-execution-2026-10-12.md`. Implemented raw proposal API/accounting and fixed-context development measured/clean diagnostic; analytic multimodal power-spherical posterior prototype; FCP gate-free export, static compiledBF16 nested readout, resumable fits, single-outer ranker and TensorBoard reporting. No new training-quality or transfer result. Root verification with CUDA hidden:46passed/1GPUskipped; Ruff, compileall and diffcheck passed.

Review corrections before execution: actual beam API returns finite EOS continuations archived across positions, including some unselectedEOS continuations—not final512frontier. Raw retention can therefore include up to512×161beam hypotheses/query, raising chemistry/storage cost; discardednonEOS branches stay unobserved. Preserve allsamplemultiplicities, exactstring mass without repeated-draw doublecounting, and legacyselectionparity. Fixed-context condition diagnostic uses firsteligibleacquisition and full declareddevelopment retrieval universe, not B1 perquerynovelty pruning or productionmultispectrummean. Posterior likelihood now supports batch×draw axes; fullconfigured CUDA proof uses512D/hidden512/batch128/8modes with BF16neural heads and FP32probability arithmetic. It remains untrained and requires audited measuredtraining pairs before fit.

FCP reviewer caught a new implementation merge bug beforelaunch: nonouter−inf OOF placeholders made legacy stage1 lifting infinite; sliceouter beforemerge, validated fallback ordering. Singleouter fitting avoids1000redundantfoldmodels:200boosters across5systems×8jitterindices×5outerfolds. Packet `data/tmp/fcp_transfer/manifest.json` freezes141sourcefiles, full dependencies/folds, twoexports/45nestedreadoutfits/3predictionstages/200rankfits/report (251basestages, possible readoutcontinuations). GPU exportparity/fullshapeprice readiness still required; no FCP jobs submitted. Scalar report keeps inspectedconditionaltransfer, pairedjittermeanRR and querybootstrap separate from complete traininguncertainty; historical composition-posterior/cost adoption gate remains pending.

Normalpriority/max1 queued correctness/preparation jobs:13016fullshapeposteriorproof(2m),13017actualselectedcheckpointcacheddecodeparity(3m),13018CPUimmutable diagnosticbindings(after-success13017,10m),13019fullbudgettwo-cellfirstqueryraw/CUDAcertificate(after-success13018,15m). Source/execution records under `data/tmp/intellectual_execution_20261012/`; atfinalcheckallqueued, no newGPUresult. Full436development sessions are prepared but await certificate/cost review; existing frozenbaseline unchanged. Native TensorBoard targets registered at denovo/v13-condition-factorial/tb and forward/fcp-transfer/tb; emptytargets createdbeforelinking.

Baseline recovery after cancellation: b1-0009job13012 was cancelled by request/SIGTERM after~77s; preserved stdout/stderr contain no model traceback.409B1candidate shards retained. Global queue was paused at inspection, then resumed externally; this recovery did not unpause/reprioritize/cancel any other workload. Launcher now forwards explicit --retry-stage to coordinator and clears stale error on restart. Restarted casmi-v13-baseline with --retry-stage b1-0009; retired13012 retained in journal, fresh binding verification13028queued before regeneration.24baseline/coordinator CPUtests passed, Ruffpassed. Generatorcheckpoint/source/budgets unchanged. Full quality readouts pending.

Cross-project owner clarified cancellation13012: user-authorized priority MC-DG recovery after reported systemd-oomd termination ofmlqd/inherited processes; compiler-worker fanout suspected, not proven soleRAMcause. ConfirmedCASMIownership and alreadyrecovered409shards; requested no duplicate requeue. Allmodel work remainsmlq/max1 and otherpriorityrecovery untouched. Baseline futurejob environments now explicitly limitTORCHINDUCTOR_COMPILE_THREADS=2. Restartedonlyourpendingcoordinator toloadpolicy; cancelledourunusedbinding13028beforestart, recordedoutcome, freshverification13031queued withlimit2. No checkpoint/generationbudget/numericalworker changes.


**2026-10-12 22:27PDT — v13 marginal utility check (CPU, existing artifacts).** Verified409committed B1 productSHAs against shardJSON; full682gate and fullchain stillpending. At this fixedprefix learnedtruthsupport@51293/409, unrankedlargereditpool197/409; both60, learned-only33, edit-only137, neither179. All33learned-onlyhits are PUB (85learned/156edit/350queries); NP8learned/41edit/59queries with0new-to-edit. Unsupported4count in409denominator. Orderedprefix and unequalpool/selectionbudget limitations apply. Generator-logp retainedcap128 reaches75truths/25new-to-edit; cap25686/29; cap51293/33. Thus128→512adds18truths/eightnew-to-edit at this same decodedbudget, not evidence for moredraws or widerbeam. Sample/beam winner labels48/45;91truths have retained sample-rank and68beam-rank, conditional on finalunion survival; cannotinfer rawmethodexclusive reach from these censoredproducts.

Successful B1sessioncommand runtime≈3.88h; committedquery durations13825s, median21.65s,p9060.85s. Remaining273atobservedaverage projects≈2.56hquerywork, excludingstartup/queue/populationshift. Four training sessions continueone recipe; nine successful B1sessions evaluateonecheckpoint/budget, notnine scientifictreatments. Bestteachercheckpoint12288 remainsselected atheld33542updates; marginaltraining-generation benefit unmeasured, teachertrajectoryonlydiscouragesunchanged continuation. Independent reviewer recommendsholdunchangedtraining, finish frozenB1+inversegate and prioritize learned-only shortlist/fullchainrescues before costlynewall-query expansion; this is judgment/valueofinformation, not an executedprotocolchange. No queue/model/source mutations in this check.


**2026-10-12 23:13PDT — user-authorized v13 spend policy applied.** User granted discretion over currentrun. Added tested operational --stop-after proposal-gate/diagnostic/deployment boundaries to coordinator+launcher; defaultfullscope retained and stopafterexcluded from certificate/numericalbindings. Selected policy:finish full682B1+fixedinversereplacementcomparison+knownformula control/augmentation fullchain, then held_after_diagnostic before automatic2750formula-driven generation. Negative replacementgate alone doesnotruleout unionutility. No new unchangedtraining; existing33542holdretained.28CPUbaseline/coordinator tests passed withCUDAhidden; Ruff/diffpassed. Amendment in docs/history/v13-baseline-protocol.md.

Verified livegeneration13032 runs undermlqd cgroup, separate from coordinator service. Restarted only casmi-v13-baseline supervisor with --stop-after diagnostic;13032remainedrunning, allcheckpoints/numericalrecipes/IDs/budgets unchanged. New supervisorPID1355081/journalwaiting:bindings-0003; schedulingrecord data/tmp/v13/baseline_full_v1/scheduling_policy.json. Removed unsolicited sessionnotification option. No unrelated leases, queuepriorities or dependencies changed.

Read queuedproof evidence:13016 succeeded full512D/128batch/8component compiledBF16posterior forward/backward/masked-input contract;13017 succeeded actualselectedcheckpointcacheparity;13018 succeeded frozen436identitydevelopment bindings. These are correctness/preparation, not trainedposterior/generation quality. Own rawfullbudgetcertificate13019 cancelledbeforestart(attempt0) and replaced13034 withsamefrozennumericalsource/checkpoint/recipe plus TORCHINDUCTOR_COMPILE_THREADS=2 toboundcompilerfanout; priorjob preserved in generation_proof_v1/jobs.json history. New13034queued; no certificate or fullfactorialoutcome yet.

**2026-10-12 — user stopped baseline continuation; next-method implementation.** Explicit user instruction supersedes earlier finish-B1/diagnostic policy. Stopped casmi-v13-baseline service and cancelled its active generation13035 (attempt10313); retained all partial outputs. Persistent stop_requested.json blocks launcher/coordinator recovery and submissions; journal/launch now stopped_by_user. No new complete682 gate, augmentation/fullchain result or population uplift claim. New work: deterministic measured-spectrum residual alignment and method-neutral DiffMS comparison contracts with independent red-team review; no new training or external generator inference result yet. Released DiffMS HMDB-pretrained weights remain disallowed; corrected older local note suggesting DSSTox/MOSES retraining, which also falls outside the project allowlist.

Development raw-certificate13034 failed before decoding: BF16 capability inspection initialized CUDA before allocator configuration. Reordered allocator setup first and added a startup-order regression check. Failed immutable snapshot retained; no certificate/fullfactorial quality observation and no automatic full436 continuation queued.

**Next-method implementation validation and CPU preparation.** Three agents implemented/reviewed deterministic measured alignment, comparison accounting and the clean DiffMS input boundary. Root combined CUDA-hidden suite:86passed/1GPUskip; Ruff and diffcheck passed. This verifies CPU math/chemistry/contracts, not CUDA trainer optimization or quality. Native DiffMS full-InChI frequency is distinct from metric-key-collapsed frequency; formula-only heavy-atom construction rejects labelled bonds and retains unsupported outcomes. Actual upstream sampler parity/clean retraining/common independent scorer remain unmeasured.

Queued13036 `casmi-measured-alignment-supervision-plan`, normalpriority/max1/20m, CUDAhidden. Frozen100Python-source packet `data/tmp/intellectual_execution_20261012/measured_alignment_v1`; complete dependency snapshot checked before/after preparation. CPU-only full competition lineage, eligibility, metric-key/global masks and retention-count planning; no automatic GPU embedding or training dependencies. Actual retained population unknown at submission. Adapter development identities are adapter-heldout but inverse-initializer-exposed; latent cosine selection alone is not decoded improvement. Trainer emits unadapted and formula-matched spectrum-swap latent diagnostics; formula-only training control and decoded-utility protocol remain required before decisive training.


**2026-10-13 — acquisition extraction preflight report repair, bounded rerun.** Failed v8 reference12784 and its snapshot/journal retained. Repaired missing `oracle_sha256` initialization; old/new handoff now requires the same selected chunk order, exact source/input bindings, all six oracle exports and complete positive finite timings. Seven CPU reporting regressions passed; Ruff/compilation passed. New immutable packet `data/inverse_architecture/acquisition_preflight_repair_20261013_v1` clones v8 `a008beb37e12`; full source binding differs only in `extraction_preflight.py` (SHA420c446d0c5508b645bbb76851e8109406d02b889ace7395ccbc0dc4dd4dd1f1). Numeric dependencies/model/config preserved; prepared row mappings reused with cache-prefix verification. Scratch/oracles use a fresh output directory; original extracted evidence is read only.

Queued reference13054 and optimized13055(after-success13054), priority11/max1, each hard2m/soft90s with TORCHINDUCTOR_COMPILE_THREADS=2. Prediction before execution: initialized report should remove the observed KeyError, and two real chunks may fit the cap if startup/cache checks remain comparable to the prior~44s first-chunk failure. Completion and speed remain unmeasured at submission. No coordinator/full extraction/training continuation queued. Exact bindings/jobs in packet repair_manifest.json/jobs.json; results pending.


**2026-10-13 — bounded repaired acquisition preflight completed.** Reference13054 and optimized13055 both succeeded within their120s leases. Exact exported parity passed for all six score/state/metadata comparisons on frozen real chunks110 and179 (57,856/59,458pairs). Old measured chunk times27.747s/7.464s; optimized10.206s/1.168s. Combined chunk scoring+writer times35.211s→11.374s (~3.10x). Warm ratio0.156496 (~6.39x) passes the preregistered<=0.8 gate, but lookahead moves preparation into the preceding cold chunk; this warm comparison is not whole-population throughput evidence. Phase progress totals37.656s old/15.360s new omit subsequent teardown; separate full-population cache preparation133.251s remains part of operational cost. Two selected committed chunks are not consecutive population chunks.

This validates the repaired report initialization/handoff and the bounded optimized execution path against the frozen old oracle. Original evidence remains read only and old-bound; no migration, full extraction, readout fit or additional jobs launched. Exact source/input hashes, six oracle hashes, GPU/RSS and timing records: `data/inverse_architecture/acquisition_preflight_repair_20261013_v1/result.old.json`, `result.json`, `repair_manifest.json`, updated terminal `jobs.json`. Failedv8 artifacts preserved.


**2026-10-13 — acquisition execution promoted; learning pipeline resumed.** Persistent context/lookahead/cachedmetadata/bounded durable writer already was the extraction default; no numerical scoring switch made. Read-only migration13056 succeeded in31.7s lease walltime:194,814 committed pairs across chunks0/39/179 matched exported FP32 scores/metadata and FP16 states bitwise; errors0. Source remains the reviewed420c446… numerical envelope. Approved largest-shape13057 succeeded on both pressure-selected chunks under2m, applying an explicit old/new binding transition with original binding and complete independent-proof history retained.

Operational coordinator isolated and independently hashed outside that numerical source envelope: `data/inverse_architecture/acquisition_learning_execution_20261013_v1/coordinator.py` SHA10dcf4f8d3cd2e7f24ba0a0bb1aecd281d7531d1f2e51df4b8f5d3642fe6c071; corresponding journal/log in parent directory. Root review corrected migrated-restart endpoint handling and rejects missing/nonfinite cost ratios or real shape/arm records. Numerical source+coordinator+reviewed proof hashes verified before every submission. CoordinatorPID179080 launched extract0/job13058(priority11/max1,25m session/29m hard lease,TORCHINDUCTOR_COMPILE_THREADS=2), reusing every frozen candidate/acquisition and prior committed payload.

Neural readout learning has not started at this launch: full evidence coverage first, then a2m real training/evaluation shape cost profile, then full frozen30-epoch maximum/cull recipes for set transformer, independent matched-input MLP and scalar reference. No reduced exposure/candidate budget. Historical upstream W1 and uncertified historical negative-supervision limitations remain; no learned-architecture quality/default-adoption claim. All subsequent extraction/fit sessions retain priority11/compiler2 and exact journaled resume state.


**Acquisition full evidence coverage completed.** Extract13058 succeeded; command lease walltime808.3s. All555 chunks/30,848,740 candidate–acquisition pairs committed;9,052,292 candidate rows, actual padded feature shape[N,7,294],23,700,820,428 planned array bytes. Final manifest at `data/inverse_architecture/acquisition_evidence_d6f2edb066a5/manifest.json`; original/source migration history preserved. Coordinator submitted real readout cost profile13059(priority11/max1/hard2m/compiler2). Neural fitting remains gated on complete finite matched-arm train/evaluation measurements and time ratios<=1.5; no learning quality result at this point.


**Real readout cost gate blocked fitting.** Profile13059 completed successfully under2m. Real train shape[512,4,294]:set0.7776ms,independent0.5992ms,ratio1.29764; real evaluation shape[500,7,294]:set0.2174ms,independent0.0970ms,ratio2.24025. Scalar0.5359ms train/0.0552ms evaluation. Complete finite measurements passed validation, but the preregistered1.5 ratio gate failed evaluation; coordinator stopped before submitting any neural fit. These are GPU-only model-step timings; feature packing/transfer/metric costs are excluded, and the set-versus-independent evaluation difference is0.1204ms/query. The full evidence remains committed. Root notified for cost-policy review; no unapproved threshold/recipe/source change made. Profile: `runs/inverse/acquisition_execution_20261013_v1/profile.json`; failed coordinator journal and logs retained.


**Cost timing scope clarified after independent review.** The13059 CUDA-event interval covers50 host-issued iterations and includes GPU idle gaps between host launches; it is not a sum of GPU kernel busy times. Feature packing/H2D, prediction D2H and ranking are omitted. The2.24025 evaluation ratio still fails the frozen gate as written. Independent code review identified an unexecuted, mathematically equivalent dropout0 optimization: retain full earlier blocks and prune unused final-block token outputs by querying only the learned token, preserving all-token K/V and tokenwise residual/FFN. BF16 kernel/gradient equivalence and the same real-shape profile would need testing before any execution or gate/adoption claim. No source edit, new job or cost-policy change made from this review.

**2026-10-14 upgrade recovery audit:** Baseline was intentionally stopped by later explicit user instruction, not interrupted by upgrade; stop_requested remains intact,444partialB1shards retained, no B1/proposal/fullchain/deployment continuation submitted. Replacement measured-alignment preparation13036 succeeded(exit0,~14.9min lease) before upgrade. Verified manifest retains260,145metricidentities/structures and1,845,775eligiblecompetitionacquisitions, with26,326adapterdevelopmentidentities; origin/holdout/global-mask lineage preserved. Operational jobs record updated with authoritative terminal outcome. CPU preparation is complete; paired GPUembedding, justified fulltraining/control recipe, decodedutility protocol and cleanly retrained externalmethod runtime remain subsequent unexecuted work. No model quality/uplift claim or new GPU job from this recovery audit.

**2026-10-14 — measured-alignment supervision audit (CPU, no jobs).** Re-verified 13036 artifacts: 260,145 structures = metric identities, 1,845,775 acquisitions (one structure per identity, all owned); adapter dev 26,326/187,246, train 233,819/1,658,529; spectra/identity median 4, q99 59. Zero overlap with inverse validation/excluded molecules and spectra, 2,750 eval queries, recent table, B1, B2 and generator global mask; no prohibited library label (raw rows joined by meta spec_id). Coverage: enveda-180 is 68.6% of identities and the only timsTOF source (100% N, 0% CHO-only), so instrument and chemistry are aliased; train CHO-only 5% vs B1 44%, np C3 55%. Adapter dev is an interpolative hash split (nearest-train Tanimoto median 0.65 vs recent NPs 0.44). New leak: 238/682 B1 truths have 3,355 adapter identities at/above their cap (343 are in the generator corpus under a tautomer spelling below cap, so the generator is not cap-clean for those). Existing held-out unadapted cosine: validation identity-mean median 0.68; eval multi-acquisition e180 0.80, np 0.66–0.68, pub 0.69. Inverse-train vs held-out residual cleanliness is unmeasured until GPU embedding. Visible test.parquet matches e180 because it is the placeholder. Proposal (not frozen, independent review applied): `docs/history/measured-alignment-protocol-2026-10-14.md` — cap/validation-neighbour pruning, 50/50 e180 stratification, calibration-half selection, aggregated U/C/A/F(f+MLP(formula)) decoded on G2 dev436 with relatives frozen, ≈18 h GPU extrapolated from B1 33.8 s/query. Audit scripts/outputs: `data/tmp/intellectual_execution_20261012/measured_alignment_v1/audit/`. No quality claim.

**2026-10-14 resumed FCP transfer obligation after cagents upgrade:** Inspected
completed neural/development artifacts; no repeat training. Existing October 12
transfer packet was prepared but never launched. CPU transfer algebra/report tests:
14 passed. Audit confirmed missing posterior/cost completion and missing GPU bridge
correctness/full-shape evidence. Full W1 shortlist is 1,371,319 rows and 1,252,264
unique SMILES; the existing eval_v2_shortlist molecule cache lacks 560,256 required
SMILES. New CPU sharded/cache-reuse preparation and GPU export/readout contracts are
being prepared; reuse compatibility is not yet established. Prior packet remains
immutable; corrections will be frozen into a new execution packet before quality
fits. Coordinator compiler concurrency is capped at two workers; GPU work stays
in bounded normal-priority mlq leases. Exact historical 14-observation composition
posterior reconstruction queued as CPU job 13517, with historical numerical checks.
No stage-2 transfer result yet.


**2026-10-14 — final-query acquisition readout optimization scheduled.** The declared1.5 cost gate remains unchanged after13059 blocked fitting. At dropout0, final block retains the original full-shape QKV projection and all-token K/V, but computes attention/output/residual/LN2/FFN only for learned token0; all earlier blocks stay unchanged. Active dropout follows each block.training flag and retains the full path. Parameters/state-dict layout and complete30-epoch maximum/cull recipe unchanged. Prediction before GPU evidence: evaluation should improve most by eliminating discarded final token outputs;~33% set latency reduction needed to pass prior evaluation ratio2.24. No speed/parity claim yet.

Queued train-shape proof13522([512,4,294],16×32 grouped CE), evaluation proof13523([500,7,294],random-logit VJP), and dropout/independent-child-mode proof13524; real cost profile13525 depends on success of all three. Allpriority11/max1/hard2m/compilerthreads2. Declared logits atol.002/rtol.01; every parameter/input gradient maxabs<=2e-5+.02×oracle peak and relativeL2<=.015(normfloor1e-6), with raw max/RMS/relative reporting. Mixed masks cover empty, A-1 and A counts; A/B/A compiled reduce-overhead replay checks storage/value stability, not independently observed capture. CPU parameter-layout test passed; model execution remains CUDAqueued.

Immutable packet `data/inverse_architecture/acquisition_query_execution_20261014_v1` clones reviewed420c446…source and changes only `src/casmi/inverse/acquisitions.py`; numerical sourceSHA c8169180eaf668a7e2cb659b722008131b524729b5176e110194e21ef265c951. New testSHA/bounds/recipe/completed evidence manifest hashes in execution_manifest.json. Complete30,848,740-pair evidence untouched; no re-extraction. Standalone learn.py/learning.json supervisor waits bound proofs and complete finite matched-arm/shape ratios<=1.5 before25m/29m full-recipe sessions atpriority11/compiler2. It verifies immutable source/test/recipe/evidence/proof/profile hashes before fitting; failures persist held/error without relaxing the gate. No fit submitted at this launch.


**Learning supervisor operational review completed.** Persisted prediction cursors use JSON-native lists across restarts; cost gates reject boolean/nonpositive/nonfinite values and independently recompute matched timing ratios. Existing recorded proof/profile hashes remain bound before every fit submission. Ruff and syntax checks passed. Supervisor PID1372474, operationalSHA bf761e59e8b9f8237e026b85f00a6e04370c00b69356f7c34e683b2bfded5652, verified alive with frozen-packet PYTHONPATH and journal state proof_train waiting13522. Only supervisor restarted; immutable numerical packet and jobs13522–13525 unchanged. No fit submitted.


**Final-query train proof13522 failed the declared numerical gate.** Attempt10777 exited1 after26.90s: compiled BF16 logits differed in31/512elements, greatestabsoluteerror0.0069167614 versusatol.002(maxrelative8.171 nearzero). Failure occurred before parameter/input gradient assertions, so gradient parity is unestablished. The real-valued equivalence argument did not predict these numerical differences after changing SDPA query length. Immutable failed packet/logs preserved. Supervisor persistedheld/error job13522:failed; no neural fit submitted and costprofile13525 cannot satisfy its prerequisite. No tolerance/cost-gate relaxation. A prospective safer variant would retain full SDPA Q shape and prune only its unused output rows before final projection/FFN, but has not been implemented or queued at this result.


**Remaining proof outcomes:** evaluation13523 also failed16.50s before gradient checks:10/500logits mismatched,maxabsolute0.0038476288 versusatol.002,maxrelative3.2169. Dropout/independent-child-mode13524 succeeded. Profile13525 remains unable to satisfy all-success dependencies. These tests establish the dropout fallback contract but reject this query-length optimization under the declared numerical bounds; no speed or quality inference.

**FCP transfer preparation checks, October 14:** Historical posterior reconstruction
13526 succeeded and reproduced the declared fourteen-observation posterior rounded
means (C1/C1n/C2/C2n/U/C3/Z: .131/.009/.275/.098/.055/.136/.296,
mean obscurity .890). Targets were not used to recalibrate the posterior. Readout
check 13521 failed while serializing a padding-loss tensor after subsequent compiled
CUDA-graph invocations had invalidated that tensor; no complete profile artifact was
published, so this job cannot supply readiness evidence. Preserve the diagnostic
immediately and rerun the native compiled check; do not disable graphs or change the
readout recipe. Independent preflight review additionally required acquisition-
normalized cost comparisons and complete old/new source/input/runtime proof binding.
Those checks were added to the driver before launch. The original matched-control
1.5× forward cost budget is distinct from diagnostic spectral cost relative to v2;
no post-hoc total-W1 threshold has been introduced.


**Safer final-output-only variant scheduled prospectively.** After13522/13523 failed, v2 retains full QKV and full Q/SDPA dimensions, then slices token0 attention output before final projection/LN2/FFN. Previous failures do not isolate SDPA as cause: narrower output/FFN GEMMs also remain numerical-risk sources, as do zero-gradient-row reduction orders. Prediction: full attention shape may improve parity, with less latency reduction than query-only; unchanged bounds and1.5 gate are not assumed to pass. Independent reviewer approved real-valued math and flagged those BF16 risks. Count1mask fixture added; CPUlayout1passed3CUDA-skipped/Ruffpassed.

Immutablepacket data/inverse_architecture/acquisition_query_execution_20261014_v2, sourceSHA e4a7b8df992399d9ba5ed7669ac6ebc0e37d370776efe4dbcd546c1c21da4f43; only numerical change fromv1 is acquisitions.py. Jobs13528trainproof/13529evaluationproof/13530dropoutproof, realprofile13531 depends on allthree success; priority11/max1/hard2m/compiler2 throughout. Same declared logit/gradient bounds and complete recipe. Operational supervisor PID1427671 with SHA b4c69201a02a8616dcf13b568bf7b99d8cdd9338a4c5398cb7fb0d6545d9961e gates full25m/29mfit sessions; original complete evidence and failedv1packet preserved, no re-extraction/no fit at launch.


**Full-attention-shape v2 also rejected by declared numerical bounds.** Train13528 failed10.06s before gradient assertions:41/512logits mismatch,maxabsolute0.0067436397,maxrelative13.925nearzero. Evaluation13529 failed8.74s:35/500mismatch,maxabsolute0.0078704953,maxrelative3.7725. Keeping full SDPA dimensions did not restore output parity; these results do not isolate a particular kernel as cause. Dropout13530 succeeded. Supervisor durableheld job13528:failed; profile13531 cannot satisfy prerequisites and no fit submitted. Both failed snapshots/jobs preserved; no tolerance or cost gate change. A boundary diagnostic is proposed before further variants.


**Live default restored after failed BF16 optimizations.** Restored src/casmi/inverse/acquisitions.py byte-identical to reviewed original full-token readout in acquisition_preflight_repair_20261013_v1. Removed the untracked live variant-only test; complete failed v1/v2 immutable packets/tests/jobs remain. No unvalidated readout execution remains default, no training/gate relaxation. Diagnostic and end-to-end cost-scope amendment proposals follow independent review before queue.

**Readout GPU proof and rejected preparation packet:** 13533 succeeded on the full
W1 population and B=8/C=500/P=768: nonzero-head compiled BF16 score parity error
4.77e-7, zero padding loss/gradient, finite optimization; 30-step wall 0.2086 s,
CUDA median 2.794 ms/p95 3.784 ms, warm-cache compile 1.47 s. This is feasibility,
not trained quality. Root prematurely froze packet `data/tmp/fcp_transfer_v2` and
started CPU cache job 13535 before the cache helper's final independent review
returned. That review found non-atomic completion publication, mapping replay,
optional incomplete-source handling and coarse resume boundaries. Stopped the
coordinator and cancelled own13535; no quality fit or export started. Preserve v2
as rejected preparation. Added an explicit exact-source review gate before future
freeze; corrected packet will use `data/tmp/fcp_transfer_v3` after review/tests.

**2026-10-14 prospective acquisition cost-scope amendment, before new profiling.** Root approved end-to-end real-data cost under existing run discretion. Original validated full-token numerical model remains unchanged; failed query/output pruning not adopted. Threshold stays1.5 for both train/evaluation, full maximum30-epoch/cull quality recipe unchanged. Frozen contract configs/inverse_architecture/acquisition_cost_protocol.json and history protocol amendment predeclare20 distinct epoch0 training batches[512,4,294],32 real development query groups[500,7,294] includinglargest/eightpercell, two matched counterbalanced arm windows. Train wall includes CSRpacking/standardization/H2D/CE/backward/fusedAdamW with synchronization only at window boundaries; eval includes onequeryforward/perqueryD2H and natural stablekeydedup/ranking. Verification/full normalization/startup/compile separately charged; resident timings diagnostic only. Prediction: common real packing/transfers may reduce relative overhead, but finite completed windows<=1.5 are not assumed. Separate2m profile leases/compiler2/priority11/max1; no fits until reviewed exact binding and complete costs pass. A single reviewed train-shape boundary diagnostic is also authorized, independently of original-model cost decision; its instrumentation/cold-fusion caveats remain.

**Reviewed v3 transfer execution admitted:** Packet `data/tmp/fcp_transfer_v3`
freezes144 source files and exact source-review proof; coordinator
`scripts/fcp/transfer_execute.py` waits/contracts, prepares resumable cache, profiles
v2/control/query exports, and launches the existing nested transfer chain. Own CPU
job13539 is running from reviewed helper c89b762f…; readout13533 and posterior13526
passed. Cache schema/sampled-fresh parity accepted eval_v2_shortlist, fcp_dev and
val_isomer stores; corpus failed frag_lo parity and was rejected, rather than assuming
compatibility from source-history comments. Mapping reuses692,008/69,696/151 records
from the accepted caches and freshly computes490,409. These are compatibility audits,
not proof that every cached record was freshly recomputed. The review also corrected
stage-2 evaluation from reciprocal-midrank to calibration-concordant harmonic expected
RR under random ties (cutoff25), including top-1 tie probabilities and failure flags;
25 transfer/report and11 cache-resume CPU contracts passed. No quality fit started yet.


**Boundary13538 completed; original-model cost preparation launched.** Boundarydriver complete14.99s/lease18.9s: isolated common-input final-block QKV and attention bitwise matched; first nonzero instrumented boundary was projection(maxabs.00390625), followed by residual/LN/FFN. Plain finalblock maxabs.01188695; instrumented-versus-plain finaloutputs0bothpaths. Full-modellogitdifference.00679195. This supports narrowedprojection GEMM as a diagnostic hypothesis, not production causal isolation; common-earlier fusion/coldexecution caveats remain. No optimization adopted.

CPUprepare13542(priority11/max1/hard2m/CUDAhidden/compiler2) validates all complete evidence and fits unchanged fulltrain normalizer before freezing20distinctepoch0batch/32devquery windows. Packet data/inverse_architecture/acquisition_cost_execution_20261014_v1 sourceSHA f14c90c71c98416a5d7d37fb50bcb0288b61692287c977a166b01f83b03f73ff; every src numerical file byte-identical reviewed420c446 source/readout e42c9d2c. AdamW state allocation is charged once during startup; existing tensors/initial weights reset outside each window and reset time separately reported. Finite loss/grad/parameter checks are outside timing; prepared/source/evidence/protocol identities rechecked at end. Contract regression7CPUtests passed. No profile/fit submitted at this receipt; durable controller awaits final review.


**Reviewed end-to-end learning controller launched.** Root and independent review approved persisted preparation acknowledgement cursor and complete-only matched1.5 train/evaluation wall gates. SupervisorPID1827310, opsSHA131cbf0ce68f8f7bc688821f67cd437c20b2394de7c34b6e580bce62c9e31137; immutable numerical/costsourcef14 unchanged, preseed13542 baselinecursor0. Runtimeversion/PYTHONPATH operationalreceipt saved separately; no numerical-source mutation. Controller serially resumes full train normalizer, profiles bothrealwindows2m, and starts maximum30epoch/cull matchedarms only if both complete bound wall ratios pass; each fullfit25m/29mpriority11/compiler2. No fits at supervisor launch.


**End-to-end original-model profiles completed but held fitting.** CPUprepare13542 completed all262351train groups/fullnormalizer in53.333s; preparedSHA23441b9da8ebe10299f7ab8f13a36b7bac8eec163a66f2390d9fecedcd182e4f. Train13543/eval13544 succeeded9.59s/8.09sleases, completeboundrealwindows and finite model/loss/grad checks. Trainratio8.530495: set20batchwindows.852888/.052410s, independent.053695/.052430s. Evalratio1.507397: set32querywindows.186538/.095725s, independent.093228/.094025s. Residentperiteration set/indtrain.88370/.73571ms; eval.18695/.08994ms. Fullgate failed and controller persistedheld before any fit.

Large first-set-window-only excess means these ratios do not establish steady set overhead8.53×. Hypotheses include lazy CUDAgraph/capture/allocator path startup after resident-only warmup and first CSR mapping touches; no cause isolated. Proposed correction would warm the full production-shaped fresh-input window outside timing, separately charge startup, and report compile-counter/page-fault deltas to locate residual cold work. It requires prospective scope review before another profile; no raw measurement discarded, threshold change or fit at this outcome.

**Shared-queue interruption / bounded CPU recovery:** 13539 was cancelled by
request at527,360 completed molecules/1,030 durable shards; root did not issue this
cancellation. Job13542, a priority11 acquisition preparation lease, subsequently
ran. Asked the other CASMI session about scheduling; no ownership/reason is inferred
from that sequence. To yield more frequently, `scripts/fcp/resume_transfer_cache.py`
resumes the unchanged frozen cache worker using90-second soft/120-second hard CPU
sessions, normal priority, four processes and one BLAS/OMP thread. Own continuation
13545 is running. Original cancelled journal entries remain; new actual job IDs and
resource-policy executor hash are recorded. This alters scheduling, not molecular
support, neural weights, readout/ranker recipes or frozen candidate/fold definitions.
After cache preparation/merge finishes, the original frozen GPU/quality coordinator
continues. No preemption or modification of other sessions' jobs.

**Prospective warmup-method correction v2, before new queue.** Root approved a complete fresh-input production window per arm outside the two mirrored timed windows, charged separately as startup. This tests residual cold fresh-input capture/allocator/mapping hypotheses without asserting cause. Protocol scope end_to_end_real_data_windows_v2 keeps original validated fulltoken numerics,20distincttrainbatches/32devqueries,1.5bothphasegates/fullqualityrecipe unchanged. Dynamo/AOT/Inductor counters and process minor/major page-fault deltas are sampled outside clocks; runtime/device metadata emitted from queued profiling. CPU preparation will recompute all fulltrain normalization under new binding and assert exact rows/polarity/order/mean/std versus preserved f14 preparation. Failed f14 packet/rawcosts held/no fits retained; no source-hash rewrite, threshold relaxation or candidate/exposure shrink.

Independent review approved v2 window-helper/counter/finiteness/binding implementation. Its estimand is warmed end-to-end cost for frozen20batch/32query windows, not realized full-population throughput/cache behavior. Cold fresh-window startup remains charged separately; zero Dynamo/Inductor counter deltas cannot exclude every CUDAgraph/driver/host transition. Full learning will record actual elapsed cost/exposures. Resetseconds include warmup resets already within startup and must not be added as disjoint cost.


**Warmup-corrected original-model cost v2 queued.** Immutablepacket data/inverse_architecture/acquisition_cost_execution_20261014_v2 sourceSHA da0e281a7819e56517eab31e997d0b598df271aac543c15c7023666ba5b54c7e, allnumericalsrc unchangedoriginal. CPUprepare13552 hard2m/priority11/max1/CUDAhidden/compiler2 recomputesfullnormalizer andasserts selecteddataidentical preservedf14preparedSHA23441b9d…; no derived-source migration/re-extraction. ControllerPID1971988 opsSHAbbc50d2674c107916f93be6f3aaa236906a419d41ed56e915fd48807187ce54a, same reviewed complete-only1.5wall gates/fullrecipe; firsttimingjobssubmitted onlyaftercompleteCPUproof. Previousfailedf14packet/rawmeasurements remainimmutable. No fits at launch.

**Operator-directed GPU-queue separation:** Sessionc98367ba reported that it
cancelled13539/13548 on the user's scheduling instruction because pure CPU chemistry
held mlq's single GPU lease. This resolves the cancellation origin; its13540–13542
ownership attribution was corrected (those are the acquisition session, not FCP).
Stopped further CPU cache submissions to that queue. Preparation now uses a bounded
systemd CPU scope (two-core quota,4G memory,no swap,nice10); intended CPU rank/report
stages use a four-core/12G scope via `scripts/fcp/dispatch_transfer.py`. GPU neural
exports/checks/readouts remain mlq normal-priority/max1/hard29m; no cb-bc2 preemption.
This amends the earlier generic CPU-through-mlq scheduling policy before any quality
fit; immutable scientific workers, model/data/fold hashes and recipes are unchanged.
Independent resource-overlay review checked worker-argument preservation/GPU dispatch;
added shared coordinator.lock and strict completed CPU-cache proof before preflight,
so neither duplicate entrypoints nor unfinished cache can reoccupy the GPU queue.


**Corrected warmed cost gates passed; full original readout learning running.** CPU13552 recomputed all262351trainnormalizer in59.282s and exactly reproduced previous rows/polarity/order/mean/std. PreparedSHA62680ceb28f5a8c1cb30595e4289f06fdd8d2c22fe6574db91bb17e122ecb37f. Train13558/eval13559 complete: wallset/indtrain3.217742/3.371410ms per20batchwindow unit, ratio0.954420; eval3.435982/3.188064ms per32querywindow unit, ratio1.077764. Bothunchanged1.5 gates pass; these fixed warmed-window ratios are not a realized fullpopulation throughput claim. Residentset/indtrain.897099/.715446ms, eval.195965/.093546ms remain separatelyreported.

Freshwarmsettrain1.222252s had718majorfaults, seteval.216771s had57; otherwarmarms/timedwindows0majorfaults, timedcompiler counter deltasempty. This supports cold input paging contributing startup, without excluding other transitions/interference. Startup19.680s train/14.347s eval; totaldrivers20.465/15.357s, separatelycharged. ActualqueuedruntimeTorch2.14.1+cu130/CUDA13.0/RTX5090(33,731,248,128bytes,SM12.0)/compiler2 in rawproofs+operationalreceipt. Preservedfailedf14costs/numericvariants untouched.

Merged boundprofileSHAa68d16d702897920cf4d9a6fe9046df4e0d7ee5c98f8fcadc444adbea7848502. Controller verified fullsource/evidence/recipe/protocol/completewarm-and-timedwindows/rawartifact hashes and submitted fullfit13560, RUNNINGattempt10814 priority11/max1/25msession29mlease/compiler2. Originalvalidatedfulltoken numerics, all262351train groups, fixed415development/1159outer lists, allthreearms, maximum30epochs/identicalcull unchanged. No abbreviated quality run, no re-extraction/default numericalchange. Quality result remains pending; historicalW1/negativeexposure limitations persist.


