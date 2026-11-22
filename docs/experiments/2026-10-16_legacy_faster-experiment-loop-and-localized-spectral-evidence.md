---
date: 2026-10-16
line: legacy
arm: faster-experiment-loop-and-localized-spectral-evidence
status: completed
result: latent alignment gate passed (angular error U-A .192, F-A .038; decoded MRR not measured); full-bank retrieval 428 queries 29.9 s (~106x singleton, retrieval only); FCP envelope engineering pass; W1 density keys all covered
topics: generation, speed, spectrum-density, compute-infra
moved_from: ABLATIONS.md line 4928 at b2b89c7b
---
### 2026-10-16 — faster experiment loop and localized spectral evidence (new authorization)

**Status:** implementation and new source-bound diagnostic/cache execution, no new quality result.
User authorized speed improvements and ambitious stronger models after stopping slow unchanged B1.
Protocol: `docs/history/ambitious-spectral-repair-2026-10-16.md`. Initial432-source-file hashes and
63 dirty/untracked paths preserved in `artifacts/ambitious-20261016/`; main direct work, no new worktree.

**Performance hypothesis:** current8,383,807×512 float16 relative bank is rescanned per query.
Shared traversal retaining legacy one-query GEMV/top-k shapes should eliminate repeated host transfer
and normalization. Predicted retrieval3–10x / three-arm turnaround10–30%, unmeasured. Existing
fast-v3 warm sample6.73s/beam1.65s is historical and is not a new speed result. CPU parity/mocked
checks pass; actual full-bank CUDA parity/profile remains required. Chemistry cache and deferred
sample output transfer preserve raw multiplicities/tie/RNG semantics pending GPU verification.

**New queued work (normal priority0, maxParallelRuns1,29m hard leases; no held job released):**
-13753 `casmi-fcp-numerical-envelope-v1`: independently reviewed full-production physical-batch BF16
base/base, wrapper/wrapper and cross-family captures/replays, original tolerance and complete-candidate
order sensitivity. Frozen diagnostic SHA5287c389ce698732aeba3becf872a3671748971c09217cbe694d786344e69bf0;
execution packet `data/tmp/fcp_numerics_20261016_v1/`. Seven CPU tests/Ruff passed. This is a new controlled
noise diagnostic, not a verbatim verifier replay, tolerance amendment, training or transfer-quality result.
-13754 `casmi-measured-alignment-paired-export-v1`: full original260,145 targets and1,781,769 retained
acquisitions; about4.22GB payload. Uses unchanged historical107-source packet_v3 and immutable new
runner SHA4362f20fde814caa44d61af5d8c459a646fdc94062bfde1378d25d65dec8907d under
`data/tmp/measured_alignment_execution_20261016/`. Twenty-one mocked/source tests plus independent
review passed. Estimate>=16GBGPU/24GBhostRAM; actual peak and cost unmeasured. Stage completion is
atomic and hash-bound; later twelve-epoch A/F fits, latent gates, common retrieval/certification and
quality remain unexecuted. Runner executes one explicit stage per lease, never B1 continuation.

**Strong candidate implementation:** frozen per-atom-subset fragment states before formula aggregation,
sparse observed-ion evidence, overlap/containment/complement relationships, discriminative hard-rival
training and atom-mapped legal relocation. Planning targets+.03–.06 conditional isomer MRR and
+.01–.025 full-chain MRR are subjective hypotheses; local/correspondence/spectrum-swap controls and
independent equal-cost repair rescoring must test the mechanism. No neural quality measurement yet.

All original source packets, checkpoints,444 B1 shards, stop marker and prior holds remain preserved.
Other projects' queue activity was observed read-only and not changed. DiffMS clean training/comparison
remains a separate subsequent generator task; no forbidden-source weights or data used.


**First actual outcomes and next full recipes:**13753 succeeded in60.23s invocation (31.90s preparation,
28.32s measured capture/replay work), peak allocation5.98GB. On original held0, base/base specLLmax
.003068 exceeds cross-familymax.002210. All support/nonfinite patterns match, noNaNs. Complete1088
candidates span only3partial query groups; cross comparisons change15–22near-tie pair orders each,
zero top1changes. Density samefamilymax.06772 versus crossmax.04742 (crossRMS.000743). This supports
numerical variation as explanation of old separate-capture2e-5 failures; it does not establish causal
kernel attribution or safe fullquery ranking. Prospective new same-output/reference and fresh-batch
noise-budget checks are under independent review; no transfer-quality fit yet.

13754 completed exact paired exports in171.11s,4,223,936,455 outputbytes including certificate/headers.
One telemetry sample during export showed97%GPU utilization; it is not an average saturation result.
No modelquality implied. Queued immutable finalization13757 (5m max1priority0); full matched twelve-epoch
A/F fits13758/13759 depend on successful13757,29m leases each/max1priority0, unchanged recipe5316updates.
No abbreviated training, multiple seeds, hold release, B1 continuation or automatic full decode.
Fullbank source-bound speed proof13755 (2m) queued with exact102-file source snapshot; first/last
singleton-reference byte parity plus full supported-development shared timing, not allquery empirical parity.


**Prospective FCP engineering amendment v2, before fresh outcomes:** immutable policy at
`data/tmp/fcp_export_envelope_20261016_v2/policy.json`. Audited samecall passthrough and independent
FP64 same-output density/gate identities retain original2e-5 bounds. Fresh held1–3 across v2/control/query
use matched independent captures/trials: both specLL and gate-free density cross RMS must be <=sqrt2
of matched intrinsic samefamily RMS; independently sampled base/wrapper nulls face the same rule.
This explicitly budgets extra squared discrepancy <= inherent BF16 discrepancy, not significance or
statistical equivalence. Exactsupport/noNaNs; report tail/bias/orderchanges without a zero-inversion gate.
held0 remains diagnostic. Full3arm scope required; subsetruns cannot claim engineeringreadiness.
Two independent native reviewers approved exact verifier372427e1cfb8f1ef030d5e112ca1050cca4c384485af7d0a5cfe368bbac29385;
19combined model-free tests/Ruff pass. Old13562failure/tolerance/sourcepacket stays immutable; a new
certificate cannot masquerade as the historical transfercheck status or scientific fit result.


**Speed proof13755 retained complete compute, timed out during verification:** setup64.34s;
full428supportedqueries against8,378,422permitted512Drows took29.939s. First/last legacy singleton
references took8.415/6.484s and both returned identical rowIDs and scorebytes (maxerror0). Deadline110s
arrived during finalinputrehash after all measurements; mlq outcome remains failed124, oldprogress
incomplete_deadline, no completed certificate claimed. CPU-only validation of retained observations is
being implemented to rehash exactinputs/source/context and publish a NEW recoveryreceipt without
repeatingGPUwork. Singleton extrapolation across428 would be~3188s (~106x retrievalpreparation ratio),
not a measured fulllegacy run and not an end-to-end generation speedup.

Fresh FCP engineering job13761 queued from frozen v2policy/source with all3arms; pending outcome.
First action-discrimination population job13763 queued (CPU-only normalpriority/max1/5m): all2750
originalqueryIDs, oracleformula, originalW1stage1rank_score top32 perquery, deterministicik14ties,
no truthkeys/presence in selection and no insertedtruth. This is conditional fixed-budget hard-isomer
ranking, not fullchain. Trainingpopulation will be24000 deterministic allowed/identity-excluded
competition identities, eight completeepochs with8hardrivals and cachedatom-distinctchemistry plus
sparsepeakcorrespondence. Dataset/caches/exactrecipes are frozen before model fitting.


**Action producer preflight correction:** independent actual-schema review found spectrum-store
`spec_id` is a noncontiguous RAW competition rowID, whereas queries/exclusion arrays address spectrum
POSITIONS. v1producer's contiguous-ID assertion and ID-based holdout/grouping would be wrong; own
queued13766 cancelled before any attempt. Frozenv1source retained, no data/modeloutput. Correctedv2
must preserve rawIDs for competitionlineage and separate positional indices for all arrays/holdouts.
External plus independent positional evalaudit finds all6759queryacquisitions valid and no prohibited
source labels; this is not a substitute for full raw identity/label correspondence check.

**Completed alignment and retrieval outcomes (October16):** finalization13757 and both full matched
12-epoch fits13758/13759 succeeded. A took57.375s and F44.694s, each5316updates/2,721,792draws;
both selected epoch12 by the frozen calibration rule, angular losses .1168423/.1574052 respectively.
Production13765 succeeded with428supported/436total conditions and common U-retrieved relatives.
Held-out mean angular-error reductions U−A=.191886 (paired stratified95% interval .185058–.198898)
and F−A=.037838 (.035237–.040461) pass the declared latent gate. Error here is 1−cosine, not radians.
These are latent improvements,
not decoded recall/MRR. New full-shape U/A/F correctness certification13769 is queued; no B1 resume.
Bindings: `data/tmp/measured_alignment_execution_20261016/production/receipt.json`;
executionpacket SHA9478aedb1102acb4a36ea8a3991acbe6ac673a718dc301f0d778bfafbafb2efc.

CPU publication13767 succeeded after complete independent content verification of retained13755
observations, inputs, sources and contexts. New `data/tmp/generation_speed_20261016_v1/publication.json`
records the29.939s full428-query retrieval measurement and two exact singleton comparisons. The
original13755 timeout remains unchanged. Extrapolated106.499x retrieval ratio excludes setup64.343s
and does not establish total decode speed or all-query empirical parity.

Fresh complete-three-arm FCP engineering13761 passed correctness and prospective engineering checks
in171.797s. New certificate: `data/tmp/fcp_export_envelope_20261016_v2/certificate.json`, status
`passed_engineering_only`; no scientific transfer-quality result. The initial follow-up freezes fresh
W1/control-add/query-add,45nested readout fits and15unperturbed ranker fits. FreshW1 is the matched
20-epoch readout comparator, not the exact submitted W1 artifact. Fit0 gives no jitter posterior.

**Reviewed FCP operational follow-up:** new v4 packet prepared from the original v3 manifest/cache
and complete13761 engineering certificate. Runner SHA
`c857bd3fc83c198b4c82558b8e6aa757dfb180579280052ae00d8c0d1ff87a48`; execution packet SHA
`d197c4040ea7fb971ed1a4c720468f248d0c1c907d43934bfa6fbfe3f2d83cb7`.
Independent implementation/methodology reviews plus32 CPU tests passed. Atomic exclusive JSON
publication and deterministic orphan-report recomputation protect interrupted stages. Full original
252 stages remain available; initial contrast is67 explicit stages, never an automatic supervisor.
First full export13772 queued29m/max1/normal priority, resumable25m sessions. Subsequent arms/fits
remain explicit. Prior13562 failure is preserved and no historical gate is rewritten.

Certification13769 was cancelled before start because its command named the mutable main runner,
although its own source check would reject changes. Replacement13771 names the exact immutable
runner path, same15m/max1/normal priority; no scientific recipe change or other-job modification.

**Source closure and preservation:** selective alternate-index checkout of reviewed generation speed,
alignment stage runner and FCP diagnostic/amendment/follow-up code passed81 CPU tests/1 GPU skip.
This checkout excludes unrelated mixed-main files. The factorial launcher is adopted unchanged only
after matching its original source.json SHAa27f825e…406d7 and reviewing its explicit queue boundary.
Rehash of the initial432-file inventory finds426 unchanged,6 intentional owned changes,0 unexpected
changes and0 missing. Receipt: `artifacts/ambitious-20261016/preservation-current.json`.

**Preparation cost correction:** own population13768 was cancelled after798.9s, before any published
population. It was consuming about one CPU core with no phase receipts. A newly located, source-bound
274,194-row metric normalization audit exactly covers the current corpus and all2,750 evaluation/415
FCP-selection spellings. Replacement preparation reuses that audit rather than repeating the serial
corpus rekey; only unknown spellings need bounded parallel normalization. This is a cost/observability
correction, not a changed training population, model result or timeout. Frozen v2 sources and logs remain.

First reviewed engineering batch landed on main6744fda and was pushed. New all436 quality runner
SHA6af5e2a75932b3cd6e0aa095e95984d916a6d03e2f94323e2729ee53f594dbc3 has14 CPU tests/Ruff and both
independent reviews. Its separate128draw/beam32 objective preserves all misses and common relatives;
protocol preparation awaits actual13771 correctness certificate. Planning A/U reach ratio1.5–2 and
A/F1.15–1.4 are subjective extrapolations from latent repair, not measurements or adoption thresholds.
The shared queue subsequently admitted another project's existing job;13771/13772 remain pending
exclusive admission. No priorities, old holds, scheduler settings or other jobs were changed.

**Actual execution receipts:**13771 succeeded in138.30s, all U/A/F using4096draws/beam512,
four common relatives,162positions, native BF16 caches and raw-selection parity. This is correctness,
not a population-quality result.13775 then froze the separate all436 fast protocol; six resumable
quality leases13776–81 remain explicit.13774 published the conservative263651-identity FCP-control
provenance, including original eligible-gradient versus checkpoint-selection exposure distinctions.

FCP13772 completed the full v2 export in425.89s lease/420.46s stage:1,371,319 candidates,
255,206,094 density cells,2542 packed parts and560,762,513 public bytes. All completion/receipt hashes
were independently verified. Control/query full exports13788/13789 and the first complete20-epoch
nested readout13790 are queued; the latter will measure actual fit startup/compile/I/O cost.

**Density inventory correction:**533179 missing keys applied to the narrow historical DETAIL binding.
The existing full W1 dump already has all1,371,319 target keys,516 explicit unsupported rows and the
same255,206,094 density cells. Fresh v2 covers533153 supported keys absent from DETAIL;26 others are
unsupported. Query910 has no shortlist rows and remains an evaluation miss. The old full dump lacks
a completion/weight-source manifest, so a decisive new feature uses the already-authorized fresh
checkpoint-bound export. Candidate-acquisition noise gates remain absent: this does not reproduce
the selected historical+.035 NP result. A new predeclared arithmetic-density intensity-view contrast
is being prepared, with no extra neural inference or automatic adoption.

**Stronger model preparation and source closure:** reviewed106-file cached producer13784 uses the
same24k identity budget and8hard rivals, with source-bound resumable four-worker normalization.
Frozen118-file runtime-v3 gates chemistry13787 → frozen export13791 → sparse observations13792 →
native BF16 proof13793 → descriptive B4/B8/B16 pricing13794. Chemistry/materialization can return75
at durable soft-session boundaries; downstream success dependencies then stop until explicit resume.
No full learned-discriminator training is queued before actual pricing. All90 model-free tests passed
in a selective clean checkout, including full action, temporal decoding and quality-runner tests;
unrelated mixed-main files were excluded. Repair remains heuristic localization, not learned causal
edit value; stereo parents are unsupported, and matched-spectrum swaps remain a future control.

Temporal graph chunks default to1; experimental8 is independently reviewed but unadopted. Strict
CUDA token/score/post-RNG parity plus ABBA component timing is queued as13786 from108 bound sources.
13785 was cancelled before start after preflight caught a wrong contract path; the corrected command
uses the immutable packet_v3 production contract. No scientific recipe or original source was changed.

**Completed cached population and next bounded checks:**13784 succeeded in428.539s with24000 training
queries,166693 acquisitions,48755 four-acquisition windows and301569 candidate rows. All2750 evaluation
queries remain;9have no candidates. Independent packet audit verified24000 unique normalized truths,
zero positive/truth/formula mismatches and zero declared-exclusion overlaps; the evaluation candidate
set exactly equals the normalized frozen shortlist.23742train queries have9distinct candidates,
57only the positive,201have2–8. Four evaluation structures have null metric keys and are unsupported.
The remaining observed-exclusion spelling closure is explicitly gated by queued CPU audit13798:
357/3650 original exclusions were already in the candidate cache with unchanged keys;3293need the
separate bounded audit. No quality model fitting is authorized to bypass its actual PASS report.

The earlier chemistry reuse count covered RAW84111evaluationSMILES, not final canonical strings.
Read-only SQLite reconciliation gives84067canonical evaluation molecules,50100exact FCP-cache hits
and33967misses. Whole pre-filter canonical union288350 has50188hits/238162misses. Historical immutable
FCP shard publication spans suggest~7.3min for the fresh chemistry portion, with10–25min total preparation
as an extrapolation; actual chemistry job timing still pending. Original cached/source files untouched.

13786 correctly failed BEFORE model execution because its submission omitted frozen PYTHONPATH and
the profiler rejected the resulting mutable-main import. It supplies no graph-chunk/RNG evidence.
13796 retries the SAME approved108-source packet with explicit frozen import routing and fresh output;
13786 report remains immutable. A separately reviewed CPU-only preflight command and subprocess import
regression improve future diagnostics without changing the queued algorithm or defaultgraph_chunk1.

Fresh-bound intensity protocol is frozen at `data/tmp/intensity_views_p0_20261016_v1/protocol.json`;
full feature computation13797 queued (CPU-only10m/max1/normal). Both independent reviews and19tests
passed. One prospective practical contrast: p.5arithmetic-density summary versus addingp0, no gate/floor.
Subjective targets+.005–.015conditional headlineRR25,NP+.015–.035,Pub−.005–+.005 are NOT intervals or
LB predictions, recorded before feature computation in planning_forecast.json. Shared-column feature
subsampling changes when adding a feature; a small single-fit gain cannot isolate the mechanism.
The selective follow-up checkout passed50 model-free tests. Main0cc791d was pushed;425initial sources
remain byte-identical,7owned sources intentionally changed,0unexpected changes/missing.

