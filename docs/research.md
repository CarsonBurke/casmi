# Research bets and execution plan

Canonical scientific plan, reconciled 2026-10-17. This page owns current priorities;
[ABLATIONS](../ABLATIONS.md) owns measurements and [validation](validation.md) owns evaluation semantics.
Dated protocols and the [October 14 ledger](history/task-ledger-2026-10-14.md) remain historical evidence,
not live execution instructions. The goal remains useful candidate support and final CASMI MRR,
including C3, rather than completing a publication packet or maximizing an intermediate metric.

## Current action, November 5

Whole-system review and a compute-efficient redesign program replace the qualification-heavy forward track as
the live plan. Direction (user): same or better score with substantially less compute, by exploiting that the
formula is solved, the decision is within-formula isomer ordering, and the structure database is fixed.
Verified defects D1–D6 (selection-confounded Oct 28 assay, metric key vs official scorer, A3 trainer only in
scratch, main submit lacks the guided pass, undecayed fingerprint table, row-level tie counting), hypotheses,
the P1–P8 program and a dated execution log: [compute-efficient redesign](history/compute-efficient-redesign-2026-11-05.md).

## Current action, November 1

Post-reboot live MLQ inspection finds no active leases or queued jobs. The completed15327
comparison below remains the latest valid model result. Follow-up15358 failed after9.292s lease:
the observed private-output footprint145,765,253bytes exceeded its128MiB budget during preparation.
The private CUDA cache alone occupies144,661,832bytes. No FX, endpoint gate or hybrid readout was
saved. This is a resource-estimation failure; numerical endpoint equivalence remains unassessed.
The one-attempt protocol supplies no automatic retry. A revised qualification must budget cold
driver/compiler caches separately and retain exact endpoint parity; observed cache size is only a
lower bound on eventual storage. No job was launched during recovery.

New bounded CPU analysis of the719,860byte saved paired-margin export excludes a tempting next
experiment: raw convex blending cannot meet this panel's frozen55% absolute nomination bar.
Both models have strictly negative margins on975/2130pairs, so even an optimistic pairwise oracle
wins at most1155/2130=54.2254%. A consistent global or per-query convex weight cannot exceed that
bound. This does not bound nonlinear rankers, changed normalization, MRR or another population.
Prioritize new discriminating evidence over a blend sweep; retain fragment-relative discrimination
as a component bet, with the weaker PubChemC2 ordering and measurement-block attribution unresolved.
[Source-bound recovery and independent review](history/reboot-scientific-recovery-2026-11-01.json).

Live Kaggle submission history remains unchanged: best W1 entry56972319 scores.484, latest
W0probe56972386 scores.074. No listed A13/A3/v13 entry. A13 remains unidentified; A3 jobs14787/14788
are now cancelled without attempts. Their older held/dependent descriptions below are historical.

### October 28 result and originally queued follow-up

Fresh paired forward job15327/12221 completed in107.415s, with source/fullgraph/native-repeat
admission. On all2130selected A3-lost far pairs/281queries, pair-win improves .369953→.464319
(367rescues/166losses), equal-query win .363557→.474827, delta+.1112695. The nomination stops:
v3 remains below the frozen .55 absolute pair-win bar, despite passing the +.03 delta bar.
No automatic secondary scoring, nomination, full-chain gain or architecture-causal conclusion.

A new cheap cached experiment ranks the exact2411 scored candidates within the selected partial
lists (2–62candidates, median5). Expected RR improves .393821→.476294; top-1 42→71queries,
44rescues/15losses. This is untruncated partial-list RR, not MRR@25 or full-list performance.
Truth is present by construction; this supplies no candidate-support or generative C3 result.
Query win fractions improve on107queries, worsen on45, remain unchanged on129. Pub C3 is
strongest (partialRR+.143977,16top1rescues/2losses); Pub C2 remains weak (pair-win .353428).
NP top-1 improves only2/65, with a descriptive90% interval crossing zero.

Current research bet: retain fragment-relative forward discrimination as a promising component
direction, especially for novel C3 truths, while treating transfer into stage2 as unresolved.
Before any new fit, distinguish conditional fragment-item allocation from noise/mass calibration
using the saved native outputs and exact same buffers. A separately reviewed four-combination
cached-head experiment is queued as15358:120s maximum,priority0/shared1,waiting behind PG15355
(priority3). Existing PG priorities and holds are unchanged. It cannot rescue the failed nomination.
Both original endpoints must reproduce all3072FP32 spectrum-score bytes on all3buffers, then exact
2411acquisition sums/2130pair decisions before any hybrid is evaluated. Any mismatch stops unassessed.
No new neural forward or long CPU ranker bag is needed. [Frozen protocol/source/review](history/forward-measurement-swap-2026-10-28.json).
[Measured result and cached diagnostic](history/forward-primary-result-2026-10-28.json);
[original recovery bindings](history/lead-recovery-2026-10-28.json).

New cached StageA arithmetic changes the repair diagnosis. Among queries not newly reached, C3
supplies56.59% of net deterioration but38.57% of gross losses; PubChem C2 alone supplies52.20%
of gross losses despite174improving versus147worsening queries. Including newly reached truths,
C3 contributes +.002707 overall; C2(-.004363) and C1(-.001413) outweigh that gain. C3-only
protection misses substantial observed C2 cancellation.
The saved plain-score repair-above-truth flag cannot causally split refit versus direct displacement
of the mixed plain/cleared headline. Separate these readouts before another repair/ranker fit;
the aggregate arithmetic neither admits the repair bag nor identifies a cause.
[Bound result, source and review](history/repair-displacement-cells-2026-10-28.json).

DiffMS remains a quarantined external diagnostic: released model,100draws,0/26 W1-absent truths,
24runnable plus2unsupported charged failures; positive control3/24. This is not an equal-budget
v13 comparison: v13 used4096draws plus512beam/context, and the external model is data-advantaged.
No new sampler execution or external input into competition assets is authorized by this readout.
Standalone component gains and stage2 increments also retain their distinct controls; simulator
redundancy is a hypothesis, not an isolated explanation for the matched inverse swap's stage2 loss.

Fresh authenticated Kaggle checks on October28 still list no A13/A3/v13 entry. A13's literal artifact
identity remains unverified; A3 is the separate mined8x+env release track. Its production stage2
boosters, overlay and validation/build receipts remain absent,14787held/14788dependent. Accessible
own-notebook list omits the intended A3 slug; direct status is denied/inaccessible, not proof of
global absence. No upload or held-job release occurred. [Actual API and artifact receipts](history/kaggle-a13-status-2026-10-28.json).

## Current priorities, October 22

The [integrated plan](history/integrated-plan-2026-10-22.md) supersedes the priority tables and
"next" statements below; sections underneath remain the evidence they were written as.
P1 W2 candidate bag (mined8x on the guided chain, ± env prior) in the frozen W1 tree under a
preregistered posterior-judge gate; P0 bring the W1 production source P2/P3 need into main with parity
checks (phase 1 merged: ranker, pools, guided generation, env prior, the posterior judge `arm_rr`/`lb_calibration`, checkpoint/cache/molstore, with W1 parity; [ABLATIONS](../ABLATIONS.md#october22-p0-phase-1-w1s-cpu-source-merged-into-main-with-parity-no-model-run)); P2 exposure-versus-rival test for isomer discrimination; P3 repair seeded from W1's own top
candidates. P4, library-presence explained-away evidence, was tested on saved outputs and mostly
refuted. Generator likelihood/connector work is closed.
October 23: P1's A3 (mined8x + env) passes every gate against C (judge +0.0134, P 0.991). C' and A2 are unbuilt,
and A3 is predicted about 50–55 % to fail e180 against C', mostly through C's near-ties. P1 is paused, formally
incomplete. Revised for discovery: mined8x (+ env) is the working stage-1 direction; fusion with W1's bag was screened and rejected. A pair-level and RR-level diagnosis the same day (cached) found its near-isomer losses mostly selection (np) and env (about 60 % of the e180 Tanimoto ≥ 0.7 give-back, about half of pub's), with e180's gate risk concentrated in queries 318 and 1877. P2 is therefore not a mined8x fix: the recoverable near-isomer cost at RR level is about 0.003 plus those two queries. Env's value given mined8x (the held A2 contrast) is the open stage-2 question. An inverse-checkpoint ensemble wins standalone (e180 +0.05, pub +0.03 over its best member) but is designed, not proposed, given that standalone gains have not transferred to stage 2 ([ABLATIONS](../ABLATIONS.md#october23-b-a3s-near-isomer-losses-are-mostly-selection-env-and-two-queries-not-a-broad-mined8x-defect-exploratory-cached-no-compute); P1: [ABLATIONS](../ABLATIONS.md#october23-p1-a3-mined8x--env-passes-every-gate-against-c-c-and-a2-not-built-e180-against-c-predicted-about-5055--to-fail-exploratory)).
October 24: env's increment given mined8x is about zero at the judge (cached; one or two matched fits could detect only a large interaction); A3 is carried unchanged and the next action is building it as the judge-cleared submission candidate ([ABLATIONS](../ABLATIONS.md#october24-envs-increment-given-mined8x-is-about-zero-at-the-judge-closed-on-cached-data-no-run-exploratory)).
October 24 (b): the judge's absolute bars are honest composition-only uncertainty (14/14 leave-one-out inside 90 %), wide because 14 LB scores share one 133-molecule draw. The paired A3 − C gain is rank-stable across every sensitivity and component except U (e180) and C1. Its P .991 omits per-system model error, though; with that error P(win) is between about .7 and .99, and one public submission cannot resolve +.013. FCP: standalone and ranker deltas are different contrasts; the control complement is real but its flexible ranker addition (+.0056, P .62) is fragile. Architecture is not exhausted. Learned C3 merging is worth about +.003 judge in the W1 world, since 24/33 learned-only truths are already in W1's pool. Plan: A3 artifact as the gate-incomplete second slot; expected-improvement second-slot scoring; selection-free outer readout of fragment alternatives; DiffMS readout on W1-absent truths; an OOF ranker-complement discriminator ([ABLATIONS](../ABLATIONS.md#october24-b-what-the-judges-bars-mean-fcparchitecture-and-c3-status-reconciled-contract-audit-next-action-plan-exploratory-cached-no-compute)).
October 24 (c): the saved A3-vs-C artifacts verify (manifest hashes, exact bag and judge recomputation, one shared fold map); the ranker complement gate is inconclusive (separable, AUC .657, but switching loses −.018), so combining existing forward evidence is closed and the forward lead needs new evidence on hard same-formula rivals; folds are now persisted query identities and ranked outputs and fit caches carry content receipts ([ABLATIONS](../ABLATIONS.md#october24-c-saved-artifact-provenance-verified-ranker-complement-gate-inconclusive-identity-folds-and-receipts-cached-short-cpu-only)).
October 25: the stage-2 ordering failures follow truth novelty (max Tanimoto to training structures) acting through the inverse model, not spectral information. On novel C2/C3 truths (.466 of weight, 46 % of loss) the forward model holds but the inverse halves. A3 stays the release track. The research bet is inverse generalisation to novel chemistry: simulated-spectra pretraining then the mined8x recipe, with a preregistered stage-2 swap (MLQ 14933–14938). Candidate repair from A3's top 25 is the next GPU candidate, and DiffMS executes inside its isolated packet ([ABLATIONS](../ABLATIONS.md#october25-stage-2-failures-follow-truth-novelty-through-the-inverse-novelty-inverse-study-queued-diffms-constants-and-contracts-cached-cpu-no-model-run-yet); live handoff `data/tmp/research_lead_20261025/HANDOFF.md`).
October 26: the inverse-novelty bet is killed as specified. Simulated-spectra pretraining made the standalone inverse better on novel truths (pub novel +.040 same-formula RR), but A3's stage 2 did not pass it through (novel contribution −.0097, headline −.0090), most likely because the simulator already reaches stage 2 through the forward features. Released DiffMS put 0 of 26 W1-absent pub decision-set truths into its candidates (low value; retraining deprioritised), and novelty-gated fusion is closed. A3 stays the release track. Next is the candidate-repair round through Stage A only, under the pre-data amendment RA1, whose Stage A reference averages A3's fit 0 over matched LightGBM row-seed refits (the seed-0 fit drew high among full reseeds) ([ABLATIONS](../ABLATIONS.md#october26-novelty-through-inverse-killed-at-stage-2-diffms-w1-absent-low-value-gated-fusion-closed-mlq-measured)).
October 26 (b): metadata-conditioned forward acquisition weighting was executed on the full saved
pair population. Cross-fitted C2/C3 far-tail reduction is only 1.305–1.324%, paired 90% envelope
−0.481% to +3.052%, below the frozen 10%/positive-lower-bound gate: stop this recipe. Sampled-list
RR is approximately unchanged; the label-oracle best acquisition still exposes unimplemented
selector headroom. Exact grouped native export passed; earlier singleton-path numerical failure
remains closed. [Result](../data/tmp/gpu_recovery_20261026/RESULT.md). No general acquisition-model
or full-chain conclusion follows.
October 26 (c): the selected forward-v3_set versus v2 pair assay is closed at its numerical
prerequisite, not scientifically rejected. Startup15089 failed beforemodel; replacement15094
completed the full127,271-row v2control in51.602s, then23/2,130 pair decisions differed fromcached
(1.0798%>1.0% gate). v3_set neverran; no tolerance relaxation/retry. Totallease60.580s, no cache
rebuild. Source bytes match; batch/compiled-BF16 dependence is plausible, not localized.
The useful bounded alternative census found12.76M mined rows (10.76M eligible-owner sameformula
beforekey exclusions), source/negative-exclusion gaps and no existing forwarddiscriminative trainer.
The stronger next direction is a source-qualified real-hard-negative objective with likelihood
anchor, not more unqualified scoring or unchanged simulations. This does not exhaust forward
architecture or acquisition information. [Actual receipts and next implementation gate](history/forward-fragment-assay-2026-10-26.md).
October 26 (d): numerical instrument 15119 completed in 26.389 s and falsifies identical-buffer
replay determinism: one boundary pair changes winner on replay alone. Padding-associated variation
is larger but does not isolate the historical 15094 cause. Its original 1% gate stays failed;
v3_set is untested. Main now has a reviewed original-row/exclusion auditor (`a2939ba`):
843 original-spelling negatives/19 owners, 692 eligible acquisitions, 13 adversarial tests; only
162 canonical spellings have separate witnesses. Defer negative training: the qualified slice is
mass-biased and the truth beats all 135 cached real-corpus rivals, with no primary hard-loss overlap.
Neither universal rival uselessness nor training benefit follows. Resolve the compiled numerical
contract first; strict deterministic native CUDA reductions are being qualified as a distinct
instrument (reviewed job 15124 queued, 180 s cap). Follow-through source census found only six
near pairs among 128 prospectively selected owners, all Enveda-180; no near-training bet follows.
A raw-ID/positional-index bug was corrected before model use without changing owner selection;
the intended CPU read budget was exceeded and recorded. No new-panel neural readiness.
[Measurements, exact examples and next decision](history/forward-numerical-contract-2026-10-26.md).
October 26 (e): strict compiled/native-CUDA execution **15124 succeeded in 54.287 s**. All 132
real LLs match byte-for-byte across repeats, capture/direct routes and both padding shapes; the
independent raw-result audit passes. This qualifies the local numerical package, not cached
parity, v3_set or quality adoption. Steady calls cost about 1.2 s. A bounded audit found 1.83 million
finite dummy entries in a 1.90-million-entry LSE reduction. Next engineering is a faithful three-arm
primitive benchmark of current strict LSE, precomputed segments and guarded repeated-dummy collapse;
point forecast 10× for this operator, practical gate 2×, no whole-model prediction. Source review
rejected treating finite dummy inputs as −inf. The negative trainer and underpowered near panel
remain unadmitted. [Actual result and optimization contract](history/forward-numerical-contract-2026-10-26.md#completed-strict-execution-15124).
October 27 UTC: primitive 15139 passed its frozen gate in 27.290 s. General stable segments
are 4.45× faster (1091.650→245.240 ms); guarded repeated-dummy collapse is 0.261 ms on this
96%-padding fixture, excluding its 2.013 ms value guard. All nine full outputs match byte-for-byte.
This is not model throughput. Main `fc17d98` provides an opt-in **general** backend; default scatter
and training stay controls, 27 tests + native review pass. Reviewed job 15153 is submitted for exact
1920-output canonical neural/layout parity before accepting speed; point forecast 3× on this fixture,
180 s total cap. No shortcut or MRR adoption. v3_set needs explicit restoration of 26 trained tensors;
strict META loading of v2 does not establish archive/main score parity.
[Measured operator result and concrete neural protocol](history/forward-segmented-lse-2026-10-27.md).
October 27 CPU continuation: the explicit v3 restoration is independently reviewed but **unapplied**
while 15153 waits for its shared lease. Nine CPU/META tests pass: strict v2/v3 loading covers
140/166 tensors, the active context matches archived source, and baseline resume accepts missing
new defaults without accepting recipe changes. The [exact patch](history/forward-v3-restoration-2026-10-27.patch)
and [producer/review receipts](history/forward-v3-restoration-2026-10-27.json) are preserved in Git.
Next science remains a prospective fresh-v2/fresh-v3 selected-recipe contrast through one strict
implementation, not an old cached-control retry or an attention-causality claim. It is **not launch-ready**:
15094 saved no yielded batch count; main candidate ordering and recursive overflow splitting prevent
pricing the new full panel from old timing. Restored-v3 native numerical/compilation admission is
also missing. The 19-owner negative slice and six near pairs do not justify negative-loss training.
Apply the reviewed source after 15153 terminates; qualify actual packing cost before proposing a full run.
October 27 follow-through: **15153 failed**, after all three arms, at five Boolean host-check
graph breaks; its three graph/two program counts were admissible. All15saved output dictionaries
were byte-identical, but the apparent3.247x replay speed remains diagnostic. Lease55.492s. The
new fix separates host admission from the unchanged tensor body and guards public replays too;
no gate widening or old-packet retry. New fullgraph qualification retains all1920outputs and180s
cap. [Failure, source repair and prospective decision](history/forward-host-admission-repair-2026-10-27.md).
The repaired source is committed as9cf0925; reviewed **15166** is submitted with60launchbindings,
one normal-priority shared lease/attempt and180s total cap. No result is asserted by submission.
The [rebased v3 patch](history/forward-v3-restoration-rebased-2026-10-27.patch) and
[exact CPU/META/review evidence](history/forward-v3-restoration-rebased-2026-10-27.json) preserve
the26-tensor restoration on this new private-body seam. Independently reproduced9GPU-hidden tests
and apply-check pass; public admission AST stays unchanged. It remains unapplied while15166source
bindings are live. Original earlier patch is retained; it no longer applies cleanly to the changed seam.
October 27 completion: **15166 also remains unqualified**, at source-program evidence rather
than graph breaks. All45saved vectors are byte-identical and fullgraph reports zero breaks/three
graphs; only the candidate program is retained (two FX hits/one miss). No exact baseline cache
link is recoverable from its own evidence; do not substitute earlier source. Lease62.541s,
4.024x replay ratio diagnostic only. The failed gate is preserved; no GPU rerun for code alone.
The separately approved v3 restoration is now applied after that process terminated: actual main
strictly loads140/166META tensors, with zero/two fragment blocks, and native v3 evaluation remains
unmeasured. Default scatter and frag_layers0 remain the control. A cache-aware compiler-source
observer and a prospective primary-futility/final-secondary recipe are being prepared; neither
qualifies the experimental dense backend nor grants quality/training adoption.
Actual bounded CPU source derivation is complete: all2130primary pairs/281queries map to2411
original candidate rows and618physical acquisition occurrences (13,123,584cold-page-charged bytes,
0.332sconsumer/0.373schild,231.9MBpeakRSS). No cache/model read or identity/spelling rewrite.
[Source/protocol/producer receipts](history/forward-primary-source-rows-2026-10-27.json).
A separate own-fixture check falsified practical metadata-only cost certification:42*U*peaks gives
68,354,664edges versus23470actual;43/69singleunits exceed268160capacity. The upper bound is valid
but too loose on that fixture. [Measurement](history/forward-edge-metadata-bound-2026-10-27.json).
Do not launch the known-unhelpful metadata census. A pinned ion-envelope bound is being prepared
using exactcachedformula_mass and ALLrawpeaks (chemical validity/precursor masks dropped as a
superset), within the same496MiBremaining/512MiBtotal prospective allocation. No payload/census
read or new neural run is implied; fixed scientific denominators/endpoints remain unchanged.
October 27 bounded-cost result: CPU job15181 failed its55s inner deadline while gathering formula
masses:205,021,184cold-page-charged bytes,5372attempts/5371completions, one charged pending4KiB
range. Snapshot verification, raw-m/z payload, ion counts and N bounds did not complete. Child55.633s,
CPU4.789s and observedtree992.4MB support a wait-heavy bottleneck; fsync versus source-read cost
is not identified. The original failure/cap stay unchanged. [Independent receipt](history/forward-primary-cost-failure-2026-10-27.json).
Main now provides a reviewed readonly physical-spectrum subset and an optional fullgraph FX
observer that delegates the actual default Inductor wrapper.58CPU/META/synthetic checks pass;
no native v3 result follows. [Implementation/review evidence](history/forward-subset-fx-readiness-2026-10-27.json).
The distinct batched write-ahead implementation is now independently reviewed and submitted as
CPU-only15187, one normal shared lease/attempt, same55INT/58KILL/60souter cap and496MiBread/2GiB
observed-memory gates. It completed in27.740slease/26.982schild,214,016,000cold-pagebytes and
973,799,424bytes observedtreeRSS. Independent audit reconciles all6790reads, source snapshots,
four output hashes and recurrence:2<=N<=9 over2587orderedunits/5136spectrum occurrences.
The4.5x bound range missed the <=2tightness forecast; it is not observed neural calls/runtime.
[Actual conditional result](history/forward-batched-cost-result-2026-10-27.json).
41composition/fault tests passed, including kill recovery and actual journal parser composition;
original15181 remains failed. Prior incomplete versus current complete elapsed times are not a
same-work speed benchmark or proof of the old fsync cause. [Sealed source/launch/reviews](history/forward-batched-cost-readiness-2026-10-27.json).
The executable fresh-v2/v3 primary runner has25independently reproduced stdlib fixtures. Initial
review caught artifact, generation, spectrum, runtime and actual-import-route binding holes;
all are fixed in prepared source. It must reproduce the original3620-spectrum witness before
model use, including intensities/CE/metadata, rather than infer history from matching costs.
[Runner and adversarial scientific review](history/forward-primary-runner-readiness-2026-10-27.json).
October 28 recovery: job15225/attempt12135 **failed after5.24s**, before spectrum-witness
reproduction, collation or model loading. The saved v2 configuration contains derived `shape`
metadata written by the trainer; the runner incorrectly passed that envelope to strict
`TrainConfig` overrides. This is a technical UNASSESSED result, with no native v3 or quality outcome.
The original packet, gates and charge are preserved. A separate strict-envelope repair validates
the complete derived-shape schema, removes only that metadata and retains strict nested overrides.
Its proposed single attempt has654s maximum, keeping prior5.24s plus new maximum below the
original660s allowance. Independent review approved the exact amendment; job15327 subsequently
succeeded in107.415s at normal priority/shared1. Both arms used the newly fitted
certificate-bound assay shape, native BF16/strictscatter/fullgraph CUDA and all-six-output byte-repeat
controls. All2130pairs/281queries remain fixed. Nomination requires pairwin>=.55 and equal-query
delta>=.03, followed by the separately qualified original secondary/near guard. A modest gain is
not a nomination; a technical failure remains unassessed. No automaticStage2 or held-job release.
[Original frozen source](history/forward-primary-qualified-launch-2026-10-27.json);
[repair patch](history/forward-primary-config-repair-2026-10-28.patch).
October 27 live Kaggle check: no later A13/A3/v13 entry is listed. W1ref56972319 remains the
best recorded public score0.484; the latest entry is W0ref56972386,0.074, bothOctober8.
A13 has no verified identity in the canonical records searched; do not equate it with A3 or v13.
A3 means mined8x+env, whose production stage2boosters and overlay are absent;14787 isheld with
zeroattempts and14788depends onit. Its intended notebook is absent from the accessible own list;
directstatus isdenied/inaccessible, not proof of globalnonexistence. No A3 completed-inference,
prediction-submission or scored receipt exists in the checked records. Credentialed list APIs work.
The old proposed fail-closed release patch still has reproduced missing-reference/null and duplicate-key
falsepasses, plus Pythonassert gates disabled under -O. The new unapplied corrective patch is now
independently reviewed:11synthetic cases pass normally and under -O, patch applicability/shellchecks
pass. It preserves witnessed all-null environment rows and reference-union extras. Actual booster
foldcount/params/recipe/parity and production assets remain unqualified; held paths/jobs untouched.
[Corrective source and review](history/a3-unapplied-release-gates-2026-10-27.json);
[live Kaggle receipts](history/kaggle-a13-status-2026-10-27.json).
Deadline 2026-12-14; no later scored entry than October8 is listed by the authenticated API.

## Consolidated ownership and source locations, October 16

Main is the active integration branch. The additive consolidation retains the original main
lineage and all four reviewed PR heads: #1 `c5f1718`, #2 `01402144`, #3 `6d610bd`, #4 `3a822971`.
The narrow PR stack never contained main's full generator/FCP implementations; both lineages matter.
The [consolidation receipt](history/consolidation-2026-10-16.md) records resolutions, validation,
source preservation and final PR/worktree disposition. Historical packets and results stay immutable.
Local artifact links require the preserved local data; Git alone does not reproduce the experiments.

One consolidation owner remains in channel `22a11e40-a0a7-4149-a4cc-1a8921ef49e1`.
This is a replacement session; preserved native `01a142c5-0e5a-73c2-ac66-106cc5a98fca`
and its PR4 receipts supply historical evidence, not evidence of a live former lead.
No old lead was restarted. Main is authorized for direct work; independent native reviewers
check integration and provenance. Unrelated dirty files retain their original bytes.

The user stopped unchanged B1 and asked to move to useful next methods and eventually compare DiffMS.
That stop covers B1 rescoring/full-chain/deployment continuation, not just sampling. Preserve all
444 partial shards and `stop_requested.json`. The October16 authorization permits the new scoped
experiments below; it does not permit B1 continuation, held-job release, scheduler/service changes
or automatic supervisors. The five existing holds, including Casmi `11343` and `13576`, remain.
Earlier queue inventories are point-in-time receipts, not descriptions of current admission.

The best *recorded submitted* reference is W1, public score 0.484 on October 9; this is not a fresh
leaderboard observation. Guided edits and forward readout gains are already incorporated. Neither
scaffold PR #1 nor a positive development metric constitutes new scientific adoption.

## Active ambitious work, October16

**October19 completed U/C result:** MLQ14081/attempt11250 succeeded once in53.093s total,
38.596s consumer scoring/reconstruction, all1888scores. Original stricter120s authority/110s group
kill retained; no retry/reset/downsize/fallback. Frozen source-bound audit reproduced the bundle.
Six of seven misses improve≥2nats (mean+13.458), matching the sensitivity forecast, but only3/7
are C-only robust rescues: the separate≥4 rescue-priority gate failed. No both-arm serialization
rescue. Truth support+7.441/wrongmax−6.017nats on misses; all3 rescued misses are canonical-positive
underC. This motivates a cheaper specificity control, not a universal cause or deployable repair.
[Result, per-query table and independent challenge](history/serialization-oracle-execution-2026-10-19.md).
**Completed specificity control:** MLQ14085/attempt11254 succeeded once in43.942s, all944D scores;
U/C scores reused unchanged. Primary joint forecast matched6/7 misses (≥4 SAME queries with C−D
margin≥2 and both reciprocal directions positive); directional forecast matched22/24 and7/7.
Miss mean truth C−D+14.814/selected-decoy D−C+15.155nats. Only10/24 decoys become top1 under their
ownD; q18 remains−70.773 versus the best other identity. This supports selected-pair structure
specificity, not reliable reconstruction, spectrum sufficiency or deployment uplift. q8/q15 contrary
weak pairs and q18's failed primary gate remain. Strict regenerated-C sanity passed; numerical
full/factorized/cached parity remains indeterminate. Independent actual-result audits passed.
[D protocol, source bindings, per-query results and limitations](history/condition-specificity-2026-10-19.md).
Original connector preparation was implemented and CPU-qualified: frozen inverse/generator, direct spectral-token
connector versus parameter-matched pooled final-global-state connector. BOTH retain normalized U and
final global condition state after inverse LayerNorm, before projection/unit normalization; this tests
incremental localized-state access. MLQ14094/attempt11263 passed once72.891s,1408 targets,68040 end
scores prospectively frozen. Evaluation128 is entirelyEnveda-180/timsTOF at128peaks; conditional C1,
not pristine upstream generalization. Predict fixed-rival margin gain that disappears under matched
peak-state swaps with U/global state fixed. Selection128 alone chooses epochs; separate U safeguard
prevents calling two harmful heads a practical improvement. Aggregate300CPU+1500model seconds,
one attempt each, no cap reset/downsize. Complete connector study MLQ14095/attempt11264 failed
once99.407s at mandatory exact zero-offset
U memory admission, after1408-row inverse export and before fitting. No fitted scientific outcomes;
the mechanism and practical forecasts remain untested. Source algebra matches on inspection, but
compiled route difference is undiagnosed because mismatch telemetry was absent. Durable
mask/finite/dtype/magnitude diagnostics now precede the unchanged gate in editable source, with
73CPU tests and no extra neural pass; this diagnostic version has not run. Do not select a tolerance or
retry this closed trial. Actual aggregateCPU+model172.298s; original caps and failure accounting
remain closed. Distinct numerical prerequisite MLQ14112/11281 succeeded once203.851s under300/290s
cap: original64 inputs/allfourfeaturehashes reproduced. Both unchanged head memories are bitwise
identical to each other but differ fromU in163839/163840values (maxabs.03125215/RMS.00355494), with
finiteFP32/mask/dtypematch. Allthreeinstrumented routes change their ownfinals; boundaryqualification
fails, so NOoriginalstage localized. Probedzerooffsets do not certify unchanged-route offsets.
Root and both independent CPUaudits passed. No scientific fitting or tolerance relaxation.
[Actual numerical diagnostic](history/connector-zero-offset-diagnostic-2026-10-19.md).
Distinct policy test MLQ14116/11285 failed API admission once8.093s under120/110s cap, BEFORE
policyapplication or encoderentries: config.triton.use_pytorch_libdevice was an uncheckedwrong
namespace. ParentCPUreplay/input/parameter checks passed. Policy-neutrality forecast remains
UNTESTED, not falsified. Source-onlycorrectgetter eager_numerics and realinstalledAPIisolatedCPU
contract nowcoverpatch/restoration/noCUDA; bothindependentreviews passed26tests. Originalfrozen
failedsource unchanged, recipeclosed/no retry/grid/newGPUjob. Remainingnumericalprerequisite:
exact compiledzerooffsetneutrality unresolved; no originalboundarylocalized or newpolicyoutcome.
No scientific fitting or old-scorer/deployment conclusion follows.
[Prospective package intervention](history/connector-precision-policy-2026-10-19.md).
[Protocol and source/cost qualification](history/spectral-connector-2026-10-19.md). Seven inspected
misses remain descriptive, not checkpoint selection.
**Completed policy result:** MLQ14179/11346 succeeded once23.695s under original120/110s cap.
Actual frozen CPU replay, recursive parent/source/native-byte audit and independent raw arrays pass:
U/direct/pooled native memories and masks are exactly equal and finite on all64 saved inputs.
PolicyU changes all163840 archivedU values (maxabs.08498168/RMS.01143429), so the result establishes
within-policy neutrality, not original-scorer restoration or unique compiler-cause localization.
No decoder, backward, fitting or MRR outcome. Original14095/14112/14116 remain closed.
[Actual result and independent evidence](history/compiled-memory-contract-2026-10-19.md#completed-result-independently-audited-october-20).
**Completed scientific contrast:** MLQ14220/11380 succeeded once374.251s under new900/890s cap.
All22 original-policy inverse hashes, exact64 policy memories and both actual first-gradient
admissions passed before updates; frozen generator digests unchanged. Full384updates/68040scores
completed; both arms selectedepoch4. Root and independent numerical/method CPU result audits pass.
Evaluation128Enveda180/timsTOF direct−pooled mean+.058571nat,67/128positive; genuine−swap+.332088:
all three mechanism thresholds fail. Practical direct−U−1.581143nat,6rescues/9losses also fails;
pooled−U−1.639714,8rescues/12losses. Pooled swap scores exactly invariant. All held roles fail both
gates. Truth rawNLL improves, but strongest wrong support rises more than truth support; target
likelihood gains did not yield fixed-rival discrimination.64donor pairs/32formula groups dependent.
**Decision:** do not adopt either head or continue this unchanged likelihood-training recipe.
This recipe failure does not prove absence of useful peak information or a universal objective flaw.
Any discrimination-aligned revisit needs a distinct prospectively controlled design; no further job.
All60 protected original dirty hashes match. Original failed gates/caps remain closed.
[Protocol](history/policy-spectral-connector-2026-10-20.md),
[actual evidence, contrary cases and interpretation](history/policy-spectral-connector-execution-2026-10-20.md#completed-comparison-and-decision).

User explicitly reopened promising subsequent scientific work with prospective prediction,
falsifiers, source/data bindings, proportionate finite budgets and independent review; ordinary
iteration needs no further root permission. Current trial cap/failure accounting is final.
B1, held jobs, user stops, paid compute, queue policy and destructive actions remain outside scope.

**Historical October17 authority and completion:** job13934 completed its single authorized full panel;
no new model/GPU/training/sampling/rescoring/full-chain jobs, CPU neural fallback, B1 continuation,
hold release or queue changes are authorized. The completed runtime is41.953s for1,818 scores.
[Source-bound result and decision](history/likelihood-panel-result-2026-10-17.md) supersede the queued
state and older proposed teacher-forcing/K1 priorities below; historical measurements remain intact.

**October17 CPU readiness completed:** the U/C serialization request, source/graph/vector reconstruction,
compiled consumer and finite-support auditor are implemented and independently reviewed.
[Exact protocol and receipts](history/serialization-oracle-readiness-2026-10-17.md) bind 1,888 scores,
98,924 predictions and the full 24-query panel. Fresh preflight imports no neural runtime. C-only
rescue, both-arm serialization rescue, U-only, neither and borderline outcomes stay separate;
C−U sensitivity alone is not rescue. New model authority and future resource admission remain absent.

**October17 scientific decision:** A−U common fixed-string margin is−1.5619nats overall/−2.7444 on seven misses.
All144 canonical margins are negative, including actual generation successes. The forecast matches
but cannot classify missing identities or establish a representation/search mechanism. Successful
aliases expose serialization sensitivity; full/factorized/cached numerical parity is INDETERMINATE.
Do not adopt A or buy more unchanged draws. Next proposed discriminator: equal four graph-preserving
spellings per fixed identity, U versus recovered privileged truth-structure condition C, empty
context. CPU readiness covers all236 query/identity records and24 C rows;1,888 prospective scores,
98,924 predictions, now CPU-ready with a bound request/consumer, but not execution-authorized. Report C-specific improvement separately
from positive-margin rescue. Direct spectral/fragment conditioning is the ambitious follow-on if
C specifically rescues; serialization or decoder/objective work follows other outcomes. NP weighting,
RL lens, attention and clean DiffMS remain separate bets with their original evidence and limits.

[Reviewed analytical decisions and competing hypotheses](history/scientific-decisions-2026-10-16.md)
define the current next steps and their expected information/cost.

### Historical October16 preparation and measurements

The following launch-readiness statements describe the pre-execution state; the October17 result
and current decisions above supersede their unexecuted/next-test status. The code they name
(`casmi.action_evidence`, `scripts/v13`, the v13 de novo modules and these one-off scripts) was retired on
November 21; [maintenance](maintenance.md#retired-code-november-21) says how to recover it.

Implemented next steps: `casmi.action_evidence train --training-view` consumes verified score-hard
training views while leaving evaluation untouched. The current up-to8 view only reorders candidates;
the requested31-rival view is incomplete and rejected before CUDA. New expansion inputs preserve
27,918 source rows with explicit normalization/source/state/score dependencies; they are nontrainable.
The generation likelihood diagnostic now has an actual frozen unscored24-query request:275 fixed
target/rival strings,1,650 paired sequence scores and82,548 active token predictions. Its validator
compares consistently rescored truth/rival margins and context interactions, rejects unbound scores,
and keeps cached/full-forward numerical equivalence unproven. No model execution is authorized.
[Executable CPU-readiness receipt](history/scientific-readiness-2026-10-16.json) binds the actual
packets and code. `scripts/experiments/prepare_rival_expansion.py` reproduces the new expansion
inputs without normalizing into or modifying the original cache. Combined56 focused CPU tests pass.

Continuation: `scripts/experiments/normalize_rival_requests.py` now implements isolated, source-bound
normalization with explicit partial/pricing status and recovery arguments. No full normalization ran.
`scripts/v13/score_likelihood_diagnostic.py` implements compiled teacher forcing, sharing each
query/arm/context encoder memory across strings. Its named full-forward reference remains available;
neither path has been executed on CUDA. A separate frozen schema2 packet adds28 observed truth-spelling
controls:303 strings,1,818 comparisons,87,180 active predictions, planned144 memories/4 encoder batches
and30 decoder batches. Controls never enter wrong-rival margins or imply identity probability.
[Continuation receipt](history/scientific-continuation-2026-10-16.json) records96 CPU/mock passes in
the mixed checkout,95 passes/one local-artifact skip from committed-source archive, and separate
actual-packet metadata validation. Independent reviews approved; original packets remain unchanged.

Bounded follow-up completed source provenance for all80 targeted pairs: four exact canonical
spellings and76 original spellings with freshly reproduced graph-preserving canonicalization.
Canonical-spelling database flags and raw-source derivation remain separate facts; no row is
promoted to training-ready. The generation audit now correctly treats
valid-but-unranked product rows as unretained. Its actual24-query result remains unchanged.
[Seven-miss diagnosis and decisive next test](history/missing-truth-next-test-2026-10-16.md) distinguish
source coverage, permitted relative retrieval, raw generation and selection. Next: the frozen24
teacher-forced panel with local constrained-token rank/gap telemetry from the same logits, before
another adapter fit or more unchanged draws. F retains the measured spectrum; it is not spectrum-null.
The predicted competitive-margin pattern and its falsifier are explicit; model execution remains
unauthorized. [Investigation receipt](history/scientific-investigation-2026-10-16.json) binds the code,
selected source evidence, corrected forecast and validation.

Saved-proposal chemistry audit: all2,422 formula mismatches are hydrogen-only, with no heavy-prefix
budget violations. Among9,216 sample draws,1,976 have wrong hydrogen counts;1,872 differ by two H.
This is real wasted support, not a sufficient explanation of the seven misses: they still produce
1,280 full-formula-valid samples, and successful q15 also has many H errors. All167 unfinished samples
belong to q18;111 still lack heavy atoms and56 could emit EOS under the heavy mask. None of these
counts proves that more decoding or chemical repair would recover truth.
Exact EOF admission also fails to recover q18:56 heavy-complete unfinished prefixes yield ten
parseable strings and three formula-correct identities, all wrong. This counterfactual adds no
truth; production admission remains unchanged.
The exact frozen launch packet at
`data/tmp/alignment_likelihood_launch_readiness_20261016_v1/manifest.json` now contains reviewed
argv/source snapshots and a pure preflight that verified412 files without neural imports. It retains
an explicit future job-ID placeholder and false execution authority. CUDA compilation, memory,
timing and numerical equivalence remain untested; no job or automatic continuation exists.
[CPU source-completion receipt](history/cpu-source-completion-2026-10-16.json) binds these final
source proofs, chemistry audits, reviewed launch packet and remaining runtime boundaries.

**Latest measured decisions:** the standalone forward blend's .325763 RR25 did not translate into
the predicted +.01–.025 incremental gain inside a ranker. Two matched600-round fits gave .475262→
.480885 (+.005622) on243 reserved fold1 queries, with NP+.060646/Pub−.012202 and3rescues/3losses.
Keep the control readout as a conditional lead; do not replace W1. Both anchored residuals failed:
test64 scalar .371540/full .203519/summary .206402; dev64 .421382/.208106/.241100. Exact zero-init
parity and falling training loss did not preserve heldout rankings. Do not scale this objective or
infer that attention itself fails. New24-query generation gave identical U/A/F truth sets: edits
16/24, every union17/24, one common new Pub truth and no new NP truth. Alignment's latent and
earlier gate gains have not established marginal benchmark support. Seven edit-missing truths
never appear among these raw valid proposals, so raising retained128 cannot rescue these draws.

The user previously authorized scoped speed/model experiments after consolidation, through normal
exclusive `mlq` leases. The latest direction above now limits further execution to CPU readiness.
[Original protocol and predictions](history/ambitious-spectral-repair-2026-10-16.md) remain historical.

- **Generation turnaround:** shared permitted-bank traversal, chemistry memoization and fewer host
  synchronization points landed on main6744fda. Full428-query retrieval took29.939s; first/last legacy
  references match row/score bytes exactly. The106.5x ratio extrapolates singleton retrieval costs,
  not full generation speed. [Measured receipt and scope](history/generation-speed-2026-10-16.md).
- **Measured alignment:** complete paired export13754 and matched12-epoch A/F fits13758/13759 succeeded
  using the unchanged historical107-source runtime and original ownership. Held-out428 identities:
  mean1−cosine U=.289624, A=.097738, F=.135576; both paired95% lower bounds favor A. This establishes
  a strong latent improvement. Full-shape certification13771 passed; the bounded decoded session13776
  has161 complete original-order development triples: U15/A25/F15 truth hits, A−U12rescues/2losses,
  A−F11rescues/1loss. This inspected prefix is promising exploratory evidence, not a full benchmark.
  A new hash-stratified48-query screen replaces automatic all436 continuation. B1 remains stopped.
- **Localized rival evidence:** implemented atom-distinct frozen states, exact fragment–peak edges,
  bipartite competition and atom-relation attention, with correspondence-broken/structure-only controls.
  Full24k-identity/eight-epoch objective remains untrained and deferred. The first deliberately defined
  task has1024 training windows and128 heldout queries (64development/64test), retaining all evaluation
  candidates/acquisitions and recording omitted training acquisitions. Frozen FCP control encoder exposure is separately reconstructed:
  263236 eligible gradient identities plus415 selection identities, explicitly conditional on C1/dev.
- **FCP transfer:** complete three-arm engineering13761 passed the prospective numerical policy;
  original13562 failure remains unchanged. All three full exports13772/13788/13789 are complete.
  The originally planned fresh-W1/control-add/query-add comparison using45 nested
  readout fits and15 unperturbed rank fits was overbroad for a first ablation and is deferred.
  Quick heldout-fold0 report13804 took43.988s after three full20-epoch heads. Reserved outer246:
  fresh-v2/control/query RR25=.198258/.216946/.183433. Control is promising (+.018687 over fresh-v2);
  selected query attention trails control by.033513. Defer the query grid; retain its Pub/NP tradeoff
  as a hypothesis for feature addition. Test control complementarity cheaply before nested validation.
  No stage2 or independent outer-generalization claim follows from this one fold.

The all436 alignment decode runner landed on30b66d2. Source-frozen correctness13771 gates preparation
13775 and finite resumable quality lease13776. Unstarted13777–81 were cancelled/skipped on the user's
fast-ablation correction; inspect the bounded session before allocating more decoding. Budget128draws/beam32 is a complete
new development objective. Subjective reach-ratio predictions A/U1.5–2, A/F1.15–1.4 are unmeasured;
all8 unsupported cases remain misses. This population has no identities in the declared NP/pub/e180
evaluation pools; its available cells are acquisition libraries and e180-containing/other strata.

Native performance/action/conditioning workers own disjoint files; independent methodology and
implementation reviewers check exact candidates. One owner maintains execution and measurement records.

## Current decisions and named recipes

| Priority | Baseline and experimental recipe | Next scientific decision |
|---|---|---|
| 1 | Frozen v13 `U`/`F`/`A`, identical budget and common U relatives; NEW24 C3 marginal test. | E16→E∪U/A/F17, identical hits, no NP rescue (budget 128 draws/beam32/retained128 vs B1's 4096/512/512; 16/24 identities are inside B1's first409, so not independent of it; the one new truth, qid1860, is absent from W1). The seven-miss audit locates failure before retention; length/incompletion, useful relative coverage and valid wrong-structure generation differ by case. Completed teacher forcing: all canonical targets trail fixed rivals, including successful identities; A mean margin worsens. Prioritize equal-serialization U/C oracle diagnostic; generic K1 relative contrast is lower priority. No new compute authority or B1 continuation. |
| 2 | `residual-full` versus `residual-summary-only` on the exact full-fragment scalar baseline; fixed1024 recipe `configs/action_evidence/mechanism_1024_v1.json` (code retired, see [maintenance](maintenance.md#retired-code-november-21)). | Both fail broadly on both inspected roles. Analyze offset-invariant score changes, true-rival reversals and train/eval rival hardness. Retain relationship modeling as a hypothesis; redesign objective/population before any proposed matched retrain. No24k expansion or fitted temperature sweep. |
| 3 | Newly matched W1-style baseline versus `control_added`, two600-round fits, trainfold4/evalfold1, heads exclude1/4. | +.005622 overall with NP/C3 strength and Pub losses misses the prospective distributed-gain criterion. Saved-aggregate mixture audit crosses zero at NPweight.167497 while holding within-pool distributions fixed. Preserve conditional complement; quantify gain concentration and require explicit nested source/weight contracts before future confirmation. No adoption. |
| 4 | Shared retrieval landed; temporal `graph_chunk=1` baseline versus experimental `8`. | Exact parity passed, replay ratios showed no useful gain. Keep chunk1 and stop unchanged chunking work. Separate retrieval, preparation, decoding and chemistry costs; do not attribute fixed-arm-order startup to an A speedup. |
| 5 | Clean allowed-data DiffMS comparison contracts. | No clean DiffMS training or quality comparison has occurred. Decide a matched-budget comparison after measured generation readout; retain independent scoring and novelty/reach/cost, without prohibited-source released weights. |

Fast ablations prioritize time to a discriminating result. Reuse frozen features, match controls and
candidate lists, run one complete fit per contrast, and record learning curves and end-to-end cost.
Use a small deliberately defined task before expensive population validation; an inspected ordered
prefix is diagnostic evidence only. Expand when the effect and failure pattern warrant it, rather
than finishing a validation grid for every idea. Original larger protocols remain immutable.

The action test establishes a useful correspondence contrast, not incumbent uplift. Development64
RR25=.175134/.185113/.102347 reverses the pairwise-bias contrast, and losses are still falling at
epoch8. The no-bias control retains dense attention and explicit atom-relation summaries; it only
removes additive pairwise bias and showed no meaningful compute saving. All53 pool truths in each
64-query role are supported, so missing chemistry does not explain the incumbent gap. The cached
stage1 comparison binds exact original candidate order and normalized identities; it is not a new
full-chain W1 run. The fresh exact full-fragment LL export subsequently completed in22.505s with
39,527 supported candidate-acquisition rows. Both residual fits completed and substantially degraded
ranking (above). They learned corrections large enough to overwrite the baseline; the unchanged
coefficient1 is not a trust constraint. The source-bound saved-score audit examines this without
fitting a new calibration. No repair improvement has been measured. Keep original exports immutable.

Temporal chunking13796 completed its18-case U/A/F first/last/first test in51.195s with exact raw,
selection and post-RNG parity. Counterbalanced replay speed ratios are0.9970sample/1.0011beam;
there is no useful observed speed gain. Keep chunk1 and stop this optimization for these shapes.
This constrains host replay grouping at128draws/beam32, not multi-query batching or all generation.

Standalone intensity diagnostic13811 took13.830s. On reserved1248 queries, uniform p0 and sqrt-intensity
p.5 are nearly tied in the frozen headline weighting (.080225/.080255 RR25); p0 loses.023652 on NP
and gains.007622 on Pub. Keep intensity weighting; uniform is a possible complementary feature,
not a replacement or evidence that the selected historical NP gain reproduces. No full ranker grid
is justified by these standalone results alone.

The all436 decode is a newly declared development objective. It does not silently replace the
older production128/512 gates. Shared-action learning remains the ambitious direction; the first
learned discriminator tests explicit fragment–peak correspondence and atom relationships. Its mapped
relocation priorities are still heuristics, with stereo parents unsupported. No numerical uplift is
adopted from readiness tests, latent gains, a selected historical recipe or a larger candidate pool.

## Preserved preparation evidence and superseded proposals

The table below records the pre-execution preparation milestones and then-applicable compute boundary.
The new authorization and current decisions above supersede its execution proposals. In particular,
the density gap referred to the narrow DETAIL binding: the full historical W1 dump already covered
the target rows, and the newly completed v2 export now supplies a fresh checkpoint-bound source.
Original gates, source exclusions and measurement scopes remain historical evidence.

| Priority / owner | Concrete work and current action | Decision / stopping boundary |
|---|---|---|
| 1 / lead, empirical perspective | Recover neglected positive signals from original artifacts. Peak-weight recovery now reproduces all three original RR columns exactly and records RR25 rank changes and current-W1 coverage in the CPU report (**local archive:** `../data/tmp/holistic_directions_20261015/peak_weight/report.json`) and reproducible calculation (**local archive:** `../data/tmp/holistic_directions_20261015/peak_weight/recover.py`). | Historical NP gain is broad enough to retain, but cached density misses 533,179/1,371,319 current W1 rows. Stop before a production feature comparison: no imputation, supported-only headline, new fit or implied adoption. A future fixed-list test first needs complete matching density/gate bindings and frozen one-variant selection. |
| 2 / lead, methodology implementation | Implemented and reviewed the existing alignment [source/selection contract](history/measured-alignment-contract-2026-10-14.md) as pure NumPy numerical operators in [denovo/alignment_selection.py](../src/casmi/denovo/alignment_selection.py), with fail-closed hashes, exact identity/acquisition lists, calibration EMA selection, first-three adapted-output aggregation, futility and paired gates. | 15 focused CPU tests pass. Actual verification rehashed all482 source copies and validated all18,190 bound acquisitions/900 identities (report (**local archive:** `../data/tmp/holistic_directions_20261015/source_verification.json`)). Numerical semantics are independently reviewed. That operator-only milestone did not wire the trainer; the CPU continuation below adds wiring without embeddings, CUDA certification or training authority. Preserve the difference between all-acquisition checkpoint loss and angular loss of the mean. |
| 3 / lead, next CPU engineering | Completed the [declared observed-spelling audit](#observed-spelling-selection-contract-october-15): exact historical-mask parity, then 8,167 exclusions and 251,978 retained identities. The new CPU integration below implements matched A/F residuals, 50/50 e180 identity sampling, calibration trainer selection and runtime source enforcement in a new packet. | The [source contract](history/measured-alignment-observed-spellings-2026-10-15.json) binds masks, witnesses and eligible ownership. The new packet consumes these explicit exclusions, witnesses and original eligible ownership. Coverage remains conditional on the historical corpus key index; no exhaustive alias claim or repair of the 343 decoder discrepancies/inverse exposure follows. |
| 4 / lead, gated compute proposal | Finish alignment's source-bound common U-derived relatives and production-context correctness contract; price the actual A/F shapes before proposing embedding/training/decoding. | Separate compute authority is required. Proposed 1.5/4.3/14 cumulative GPU-hour ceilings are extrapolated caps, not measured throughput or permission. Latent A-U and A-F lower95>0 on 428; frozen150 futility net<=0 stops; all436 decoded lower95>0 at both retained128/512. No full oracle-gap fraction without C; no independent outer claim after dev selection. |
| 5 / lead, preserved original FCP obligation | Prepare a source-bound export-numerics amendment and exact paired transfer plan from the existing v3 cache; retain selected-recipe replacement/addition versus fresh W1. | Cross-run BF16/atomic amplification is an inference. Do not relax tolerance from CPU reasoning alone. A separately authorized base-vs-base/wrapper diagnostic must discriminate it, followed by priced exports/nested readouts. No transfer quality exists; 1.25M cached molecules are preparation. |
| 6 / lead, comparator design | Finish clean DiffMS/FRIGID-style runtime/data/representation contracts after alignment implementation; preserve native-frequency and CASMI harmonized rankings, validity, novelty, reach and cost separately. | No released prohibited-source weights. Clean allowed-data retraining, spectrum adapter, sampler parity and common independent scoring are substantive dependencies. No claim that scaffold tests compare method quality. |
| 7 / lead, broader scorer/search mechanisms | Use R1–R5 below and the [shared-action plan](shared-actions-plan.md) for richer intensity/assignment evidence, analog localization and graph repair. | Choose one distinguishing contrast only after its support, matched controls, source exclusions, independent rescoring and whole-chain costs are bound. Do not start an architecture suite because recent pooled effects were small. |

Shared chemical state/action learning remains the overall architectural direction, as explicitly requested
in the original October 9 user discussion. Alignment and FCP are finite evidence-producing contrasts,
not a replacement for that ambition; subsequent priorities must change when their evidence warrants it.
The shared-action matrix retains P0–P5, M0/M1/M2, joint-process and F1/F0 feedback controls,
including uncoupled explanation exchange and completion/diffusion plus forward repair alternatives.

Mined8x Phase2a stayed **positive but inconclusive** under its frozen gate; Phase2b was not authorized and more identical jitter fits cannot resolve the population uncertainty. Superseded October 23–24: P1 A3 (mined8x + env) passes every gate against C, gate-incomplete (C' unbuilt), and is the working stage-1 direction (see current priorities). Packed
inverse and fixed-state acquisition results constrain their tested recipes, not all inverse or
acquisition reasoning. New engineering may proceed directly on main. Use explicit configuration and separately bound
experimental recipes for uncertain alternatives. Preserve frozen sources and prior measurements;
main cannot replace a hash-bound historical runtime.

## Baseline, alternatives and evaluation selection

| Name | Concrete configuration / entry point | Status and next scientific decision |
|---|---|---|
| W1 reference | Existing submitted W1 chain and bound ranker/pool artifacts in the evidence register below | Recorded system reference. No speculative recipe is promoted during consolidation. |
| Alignment U / A / F | (retired, see [maintenance](maintenance.md#retired-code-november-21)) `configs/denovo/measured_alignment.json`; packet-bound `train_alignment --arm A/F`, export and production entry points | Complete matched12-epoch fits, held-out latent gate and full-shape correctness succeeded. EMA calibration uses all eligible acquisitions with equal identity weight; the436/428 supported development denominator remains separate. Complete the new fast decoded comparison before any production/outer adoption. |
| NP weighting alternatives | Historical I^.5 control, I^.65 and top32 recipes; `configs/experiments/intensity_views.json` (retired, see [maintenance](maintenance.md#retired-code-november-21)) | The533179 gap was in DETAIL, not the complete W1 dump. Fresh bound v2 density now supports the new p.5-versus-added-p0 arithmetic summary contrast. Missing original gates and historical PubChem regressions still prevent adopting the old selected NP recipe. |
| Mined8x / RL lens | Preserved stage2 arm/control arrays and frozen RL-lens protocol | +.0112 bag MRR remains uncertain with C1 regression and failed chain gate. No2b or automatic continuation. Superseded by the P1 A3 judge pass against C (October 23); C' unmeasured. A new mechanism/control must distinguish query uncertainty and C1 cost. |
| v13 generator / B1 | Main generator implementation, frozen source/checkpoint packets; `run_baseline --stop-after` and hard `stop_requested.json` guard | B1 STOP covers rescoring/full-chain/deployment. Preserve444 shards. Learned-only33 truths are first409 ordered queries, all 33 in the `pub` pool (n350; the pub pool is COCONUT/LOTUS structures, not PubChem) and none of 59 NP. Learned-only is relative to B1's capped edits (`baseline_reach`), not W1's pool: 24/33 are already W1 guided-pool rows (mean RR .545) and 9 are absent from W1 (headline weight .0055); merge ceiling about +.003-.004 judge, below resolution (`../data/tmp/c3_audit_20261024/`, October 24). Not a full benchmark or uplift. Future changed methods require independent scoring and matched recall/cost budgets. |
| FCP and acquisition alternatives | `scripts/fcp/run_transfer_followup.py`, `quick_rank_increment.py` ([retired](maintenance.md#retired-code-november-21)); preserved inverse acquisition entry points | Engineering/exports and two-ranker contrast completed. Current work is saved-output CPU analysis; no new model/fit jobs authorized. Preserve original failures and held acquisition fit5. |

Use one canonical implementation per method and explicit source/config bindings. The new source-bound
alignment trainer supersedes the old untracked draft; the draft remains archived with its measured
preparation provenance. Historical trainer variants stay in frozen packets, not additional main modules.
Evaluation follows [validation.md](validation.md): declare development/outer selection, common fixed
lists and all-query denominators, nested dependencies and population cells before quality claims.
Neither test passage nor source closure establishes scientific uplift.

## Historical CPU integration readiness, October 15

This section preserves the pre-execution implementation contract. October16 actual fits, exports,
latent results and CUDA certification above supersede its readiness-only status. The code, configs and tests
it names were retired on November 21; [maintenance](maintenance.md#retired-code-november-21)
says how to restore them.

Originally published as [PR #4](https://github.com/CarsonBurke/casmi/pull/4), stacked on PR #3
`6d610bd`; that historical publication check preceded the October16 consolidation.

The [source-bound receipt](history/measured-alignment-cpu-readiness-2026-10-15.json) records the
exact new packet, runtime source inventory, recipe, U input and census hashes, tests and reviewed
coverage. This is a wiring result, not model-quality evidence. Historical packets remain immutable.
The source assembly copies the recovered measured 100-file Python tree, then applies only the reviewed
alignment overlays. It does not import unpublished mixed-main generator or inverse code. The clean
PR stack alone lacks the original model implementation/data; local source archives are required
for reconstruction. Tests use synthetic numerical/source fixtures and execute no neural model.

- **Matched A/F and sampling:** A uses `normalize(f + MLP([f, formula]))`; F uses
  `normalize(f + MLP(formula))`, with raw f retained. Both recipes are validated together, equal
  except arm. Hidden widths/depth and optimizer match; parameter counts differ (794,624 / 532,480).
  The sampler chooses stratum at p=.5, then uniform identity, then uniform eligible acquisition,
  with replacement and no inverse-stratum objective weighting. Membership ORs `enveda-180` over
  all retained eligible acquisitions. Original and compact identity indices stay explicit.
- **Actual retained-source census:** 226,496 train identities comprise 159,825 e180-containing and
  66,671 other; adapter-dev has 25,482. At batch 512, twelve epochs mean 443 steps/epoch,
  5,316 steps and 2,721,792 draws per arm. Expected repeated exposures per identity are 8.515 / 20.412
  respectively, not twelve unique passes. Sampler PCG64 state and identity/acquisition counters
  support deterministic epoch-boundary replay.
- **Trainer selection:** each epoch evaluates EMA outputs on all 10,322 eligible calibration
  acquisitions, averages loss within each of 458 identities, then equally across identities;
  earliest exact tie wins. Adapter-dev and strata are diagnostics. Gate loss instead normalizes
  the mean of individually adapted first-three outputs on 428 identities. Neither criterion is
  interchangeable, and all 436 still count in decoding.
- **Runtime enforcement:** the new source packet verifies every executing local Python module,
  including lazy imports and the `-m` entrypoint, against the complete frozen tree. It rejects
  mutable-main/namespace/bytecode fallback and binds the observed exclusion masks/witnesses,
  exact original eligible acquisition ownership, checkpoints, exports, paired recipe and dependency
  versions. Full large-input hashing happens at separately authorized runtime; it was not claimed
  by CPU assembly. Export and finalization entrypoints create new outputs, never replace history.
- **U production inputs:** the CPU script verifies the original cache/selection and emits 428
  first-three U aggregates plus explicit eight unsupported qids. The common-context loader loads
  six exact semantic source roles itself; source hashes cannot bless substitute arrays. Retrieval
  normalizes bank vectors for scores while preserving the original quantized decoder payload.
  The [production source contract](history/measured-alignment-production-sources-2026-10-15.json)
  binds corpus/arrays/bank/vocabulary, decoder 12288 and actual config: four relatives, max_len 162.
  Large bank/corpus/token declarations still require current-byte verification at runtime.
- **Production handoff:** `alignment_production.py` verifies completed twelve-epoch A/F selection,
  exports per-acquisition and first-three conditions, stops on a failed latent gate and retrieves
  the four common relatives once from U. `alignment_certify.py` consumes that verified export and
  exercises only the predetermined first supported gate identity across U/A/F: full 4,096 sample
  draws/batch, beam 512, max_len 162, shared relatives, raw-selection parity and BF16 cache checks.
  Both entrypoints had reviewed CPU wiring at this milestone; October16 production13765 and
  certification13771 subsequently succeeded. The certificate command has no population continuation.

Reproduce CPU tests from the main checkout with the repository `.venv/bin/python`, `PYTHONPATH=src`
and `PYTHONDONTWRITEBYTECODE=1` (`python -B`): the eight focused files are
`test_alignment_training_contract.py`, `test_denovo_alignment_packet.py`,
`test_denovo_alignment_context.py`, `test_denovo_alignment_selection.py`,
`test_denovo_alignment_spelling.py`, and `test_alignment_spelling_pruning.py`, `test_alignment_production.py`, and `test_alignment_certify.py`.
To rebuild into a **new** destination, run `scripts/v13/build_alignment_packet.py --source-root
<original-repository> --overlay-root <main-checkout> --recipe <main-checkout>/configs/denovo/measured_alignment.json
--output <new-directory>`. Use that emitted packet SHA, and its `src` as `PYTHONPATH`, with
`scripts/v13/prepare_alignment_context.py --source-root <original-repository> --packet
<new-directory>/packet.json --packet-sha256 <emitted-sha> --out <new-U-directory>`.
The historical PR4 receipt records77 focused tests. October16 consolidation reruns78 with the retained
loss regression and checks the indexed tree separately; see the consolidation receipt. The historical
final assembly has107 verified Python sources;
all four frozen entrypoint help commands/import guards pass without importing torch. These commands
prepare CPU artifacts. Trainer/exporter `--help` is safe; actual execution follows the scoped authority
above. Use `-B`; existing `.pyc` under the assembly is rejected.

**Historical proposal and cost:** the then-proposed milestone was paired export/production
correctness, without B1 continuation. The training export has 4,223,875,716 payload bytes
before NPZ headers (original target rows plus retained spectra/features/ownership), about 3.93 GiB.
Two A/F fits each have 5,316 updates. These are shape/exposure costs, not GPU throughput estimates.
The1.5/4.3/14 cumulative GPU-hour ceilings were extrapolated proposal caps. At this October15
milestone no export, model fit, retrieval or decode had occurred. October16 measurements in ABLATIONS
now price those completed stages; decoded quality and an independent outer readout remain unproved.

**M1/M2 sourcing:** these retain their exact [shared-action meanings](shared-actions-plan.md):
M1 transition-constrained shared-action marginals, M2 uncoupled action control C. Their required
sources are allowed structures/competition spectra, identical legal support, supervision and
negative refresh, held-out exclusions in completion/fragment priors, independent scorer and nested
evaluation. Exposure, capacity and inference-cost matching must each be declared. P0 source and
capability contracts and P1 action/ledger/permutation implementation are not supplied by alignment;
there are no fit-ready M1/M2 artifacts certified here. Their 24 GPUh envelope remains a proposal.
NP intensity weighting, C3 generation, FCP transfer, clean DiffMS/FRIGID and the R1–R5 mechanisms
below retain their existing evidence and gates; CPU source closure does not replace those bets.

## Compact evidence register

Entries marked **artifact** were inspected in saved outputs; **record** preserves the original scoped
observation without claiming a fresh recomputation. Source/config hashes absent from a historical
report stay unknown; do not infer a frozen provenance contract from a directory name. The alignment
[source registry](history/measured-alignment-contract-2026-10-14/sources.json) binds checkpoints and
482 source copies; the [selection registry](history/measured-alignment-contract-2026-10-14/selection.json)
binds populations/operators. Peak recovery records every input hash in its report. Original intent
and source mappings are in the recovery register (**local archive:** `../data/tmp/holistic_directions_20261015/source_recovery.json`);
the historical ledger records earlier mappings. This is a substantial recovery, not a claim that every child-only idea has been exhaustively inspected.

| Direction / evidence | Actual comparator, population and observation | Selection, confounds, decision |
|---|---|---|
| Guided C3 edits, incorporated (**record**, chain log (**local archive:** `../data/tmp/guided/val2_pool.log`), ABLATIONS “Spectrum-guided C3 generation”) | Original `eval_v2` readout vs `eval_v2g` guided pool; bag8 .5225→.5406, +.018, 90% approximately [.000,.034]; C3 recall np .866→.990, pub .624→.766. | C2 displacement; historical upstream stage1→pool nesting residual. Earlier val1/val2 logs joined the wrong pool and are invalid. Already in W1, not new pending uplift. W8 reachability (**local archive:** `../data/tmp/v10_gen/RESULTS.txt`) records weighted C3 presence .770, MRR .283, conditional .367; these are guided-pool diagnostics, not v13. Two-edit extension was rejected on bounds/cost. |
| Forward per-peak readout, incorporated (**record**, ABLATIONS “Forward per-peak readout”) | Same density dump/shortlist/folds/weights; stage2 8-fit mean .5109→.5217. Single fit +.0115 [.0029,.0207], NP standalone .230→.296. | Single-fit and fit-mean quantities differ. Nested audit .5410→.5418 within about .004; guided upstream dependence remains. LB .458 vs prior .466 did not resolve expected-value ordering. |
| Mined8x stage2 (**artifact**, 16 fit arrays/logs (**local archive:** `../data/tmp/p2_mined8x/s2_jitter/`), protocol (**local archive:** `history/rl-lens-plan-2026-10-12.md`)) | Bag8 control .5183→arm .5295, +.0112, 90% [-.0007,.0242], P .937. C2 +.0058 / C3 +.0056 mean-fit points; C1 -.0015 consistently. | Matched stage1 refit tied (-.0003); old +.011 comparator was stale. Frozen chain gate failed; query uncertainty distinct from jitter. Retain hypothesis, no2b. October 23: P1 A3 passed the posterior-judge gates against C (ABLATIONS October23/October24). |
| NP intensity weighting (**artifact**, original (**local archive:** `../data/tmp/audit_forward/weight_variants.parquet`), new reproduction (**local archive:** `../data/tmp/holistic_directions_20261015/peak_weight/report.json`)) | Truth-present same-formula np236: I^.5 RR .25118→I^.65 .28638; top32 .28860. Cached midpoint-tie RR25 gains +.03594 / +.03795, with 73/25 and72/32 improved/worse queries. Pub1257 loses .00849/.00476 RR25; e180516 about ties. | 16 variants screened on these NP queries; gate-free median-noise proxy, unweighted, historical candidate identity/tie treatment. Not official MRR25 or current W1. Exact reproduction and missing-density binding stop are new CPU results. |
| Learned v13 proposal complementarity (**artifact reproduction**, baseline bindings (**local archive:** `../data/tmp/v13/baseline_full_v1/bindings.json`), ABLATIONS “409/682”) | First409 retained qids in benchmark order (**local archive:** `../data/tmp/v13/execution_root_v4/bench/b1.parquet`): learned shards (**local archive:** `../data/tmp/v13/baseline_full_v1/b1_generation/b1/`) versus edit reach (**local archive:** `../data/tmp/v13/execution_root_v4/bench/baseline_reach.parquet`) reproduce learned93, larger unranked edits197, both60, learned-only33; np0/59 new-to-edit versus pub33/350. At retained128/512 learned75/93, learned-only25/33. | Unequal budgets, partial ordered population; no completed ranking/full-chain report. Decoder selected EMA12288 (SHA `cd5fa83e…`), trained33542; inverse `844936b4…`, pool `db1e8572…` in bindings. 444 retained shards now are not a fresh444 result. User stopped continuation. |
| Measured vs clean conditioning (**artifact reproduction**, paired readouts (**local archive:** `../data/tmp/v13/execution_root_v4/development_generation_best_12288/shards/`), recipe (**local archive:** `../data/tmp/v13/execution_root_v4/development_generation_best_12288/recipe.json`)) | Retained83 dev identities, known formula/no relatives/256draws+beam32: measured8 vs clean30 hits@128. | Not full436, production context, first-three aggregate, or causal proof of corruption mismatch. Synthetic residual transplantation geometrically cleaner in CPU simulation; covariance matters. Motivates alignment, not tangent transport adoption. |
| Alignment preparation/contract (**artifact**, preparation (**local archive:** `../data/tmp/intellectual_execution_20261012/measured_alignment_v1/prepared/manifest.json`), source/selection registries above) | Historical preparation:260,145 identities /1,845,775 acquisitions; gate436/428 supported, selection464/458 supported. Subsequent paired exports/fits and CUDA evidence are recorded in current decisions above. | Instrument/chemistry aliased; adapter dev inverse-exposed. These original counts are preparation, not quality; do not substitute them for the strengthened observed-spelling population or claim its audit fixes decoder cap/initializer exposure. |
| FCP standalone/transfer/ranker increment (**artifact**, dev comparison (**local archive:** `../data/tmp/fcp/development_comparison/comparison.json`), quick FCP13804 (**local archive:** `../data/tmp/fcp_quick_20261016_v1/report.json`), increment (**local archive:** `../data/tmp/fcp_rank_increment_20261016_v1/`), October 24 re-analysis (**local archive:** `../data/tmp/arch_audit_20261024/`, `../data/tmp/forward_ranker_gap_20261024/REPORT.md`)) | Selected-dev macro MRR25 .243608→.240674, -.002934, 90%[-.026234,.020767] (both culled, unequal exposure; matched 2960-step query arm +.003077 with better likelihood). Engineering transfer 13761, then quick 13804 on reserved fold0 n246: head v2/control/query .198258/.216946/.183433, control−v2 +.018687 (report weights; +.009789 [-.033,+.052] with reserved-cell weights restored). Ranker increment, fold1 reserved243, two 600-round fits: .475262→.480885, +.005622 [-.0206,+.0205], P .62, NP +.060646 / Pub −.012202; dropping its largest-weight query reverses it (−.0048). Same-fold fusion blend−v2 +.0787 [.024,.123], blend−control +.0301 [.010,.054] (alpha set on fold4). | Not a parity stop: quality fits exist. The positive control is not fragment-query attention (pooling off; query arm culled earlier and lost −.0335 to control). Standalone and ranker deltas are different contrasts (fold0 replacement vs fold1 addition to inverse/library/analog/prior); subtracting them does not measure lost information. Forward complement is real (Spearman control/v2 .94, control/full ranker .50; label-informed selector .583 vs .475, not attainable) but this flexible addition does not robustly extract it. Conditional lead, not adopted; architecture not exhausted. The OOF confidence-gate discriminator (October 24 (c), `../data/tmp/complement_gate_20261024/REPORT.md`) is inconclusive: the disagreement is predictable (fold1 AUC .657, lower bound .574) but switching loses (−.0181 [−.041,+.006]; the blend wins 42 and loses 142 disagreeing queries, mean +.36 vs −.50). Combination is closed; next is new forward evidence on hard same-formula rivals, no FCP campaign. |
| Packed inverse alternatives (**artifact**, report (**local archive:** `../data/tmp/inverse_architecture_packed_resume_v2/development_report.json`)) | Both trained7182 updates; selected ctl7182 vs arm6156; +.003777 macro, 90%[-.023345,.030313], NP-.024986 /pub+.032541; cost1.196x. | Selected development, no clean continuation gate. Each arm's checkpoint was selected on the same 415 queries; at the matched final EMA step 7182 alternatives .1771 vs control .1839 (−.0068), so the sign depends on selection. Pub gains also appear at zero ambiguity, against the ambiguity hypothesis. Initial OOM was repaired; not current blocker or all-generation verdict. Stop this recipe; a selection-free pub readout of the existing checkpoints on outer lists is the only cheap follow-up. |
| Acquisition fixed-state fusion (**artifact**, stack (**local archive:** `../data/tmp/acq_redesign/fitoof/stack.json`), cost redesign (**local archive:** `history/acquisition-readout-redesign-2026-10-14.md`)) | 1573 dev+outer queries, conditional-logit OOF on W1; primary summaries-minus-known -.0034 [-.0068,-.0005]. Pooled marginal variants' intervals span0; dev gains reverse outer. | Does not test upstream information recovery or nonlinear retrained production ranker. Set precision/offset and matched-arm incompletion constrain interpretation. fit5 held; no unchanged continuation. |
| Edit/site prior (**artifact/record**, bag4 (**local archive:** `../data/tmp/v10_edit/summary_bag4.json`), novel slots (**local archive:** `../data/tmp/v10_edit/controls/novel_slots_report.json`)) | Full W1 fixed historical posterior mean individual-fit gain+.002974; C3 conditional .36688→.41480 (+.04793), known-class regressions; bag4 approximately0. Frozen-slot control reduces conditional gain to+.01217. | Strong local C3 result does not imply global improvement; composition/OOF selection matter. Rejected by extension gate; do not reopen from conditional headline. |
| Critic/novelty/analog complements (**record**, [history index](history/README.md), ABLATIONS v9_d, W6 and analog kernel) | v9_d standalone+.045 SE.022, fused+.0067 SE.0084; novelty below stronger-control bar; analog apparent+.010 concentrated in qid2432. | Keep realism training insight, no fresh production adoption. Nested stacking, untouched NP and concentration checks required; existing priors/analog information already overlap W1. |

## Observed-spelling selection contract, October 15

The [machine-readable contract](history/measured-alignment-observed-spellings-2026-10-15.json)
binds the completed source audit and proposed adapter exclusions. It covers **267,645 observed
spellings of 261,727 identities** across prepared supervision, original corpus structures, raw
competition observations, generator corpus rows, B1 and validation900. All spellings were freshly
rekeyed and fingerprinted with the frozen chemistry and RDKit2026.03.3; no disagreement or zero
fingerprint was found. All2,184,776 metadata acquisitions passed raw-row/library/structure lineage;
2,022,629 relevant permitted raw observations contribute spellings. Raw coverage is broader than
eligible adapter acquisitions. Generator relevance remains conditional on the frozen full key index;
this is not exhaustive tautomer enumeration or a new upstream database certification.

For each adapter identity, maximize over its observed spellings and those of each reference.
Exclude at **each B1 reference's original cap, equality included**, or at validation900 similarity
>=0.7. Keep family overlaps explicit. Full original single-spelling B1 masks and validation maxima
reproduced exactly before the strengthened pass:

| Exclusion population | Original spellings | Candidate spellings expanded | Both spelling groups expanded |
|---|---:|---:|---:|
| B1-cap union | 3,355 | 3,396 | 3,792 |
| Validation-neighbor union | 6,395 | 6,410 | 6,414 |
| Combined identity union | 7,970 | 8,024 | 8,167 |

The combined change is **197 additional exclusions**, sequentially54 from candidate expansion and
143 more from reference expansion. These increments describe this order of expansion, not causal
contributions. B1/validation family changes overlap and cannot be added. Retained supervision is
**251,978 identities** (226,496 train;25,482 dev) and **1,781,769 eligible acquisitions**
(1,601,286 train;180,483 dev),3,710 fewer acquisitions than the original rules.

First-threshold witnesses retain candidate/reference variant IDs, exact fingerprints and original
source occurrence rows. The retention table and acquisition NPZ preserve **original prepared owner
indices**, not compacted identity indices. The new trainer preserves original target indexing; compact consumers must use its explicit emitted remapping.
The broader source `n_spectra` sum1,963,554 does not define eligible ownership1,845,775. Neither
original preparation, generator, held job nor B1 stop was modified. The documented343 historical
generator cap discrepancies remain; this audit supplies no ranking/generation-quality or MRR result.

Local evidence archive: `data/tmp/holistic_directions_20261015/spelling/` contains the immutable
`discovery_v3`, five hash-chained validation receipts and historical source bytecopies, plus
`pruning/historical_parity_v1` and `pruning/observed_max_v1`. The tracked contract binds full hashes,
retained masks/ownership and source witnesses; large local artifacts are not bundled in this PR.
Fresh validation took1,124.25CPU wall-seconds over five bounded stages; parity and strengthened
phases took45.6/60.7s end to end with peak child RSS602/606MiB. These are source-audit costs,
not model throughput estimates. **36 focused CPU tests pass** in the clean extracted tree.

The CPU continuation above now supplies matched A/F controls, the stratified sampler, calibration
trainer wiring and a new source-enforced packet using these explicit exclusions. At that preparation
snapshot, paired embeddings, common U relatives, CUDA correctness and compute authority were
prerequisites; subsequent execution/results are recorded in current decisions above. The immutable
old trainer and old first-acquisition G2 cells are not
substitutes for this new execution packet; B1 remains stopped.

## Preserved directions and choices

- **Scoring chemistry:** retain alternative assignments, fragment-conditioned atom weighting, richer
  mixture-compatible intensity and explicit detection/censoring as distinct mechanisms. Shared masses
  make assignment relations plausible; sparse graph correspondences need matched shuffled-edge and
  local-descriptor/capacity controls. Wider cut/H-shift reach alone failed; that does not settle relational
  evidence. Inverse priorities (**local archive:** `history/inverse-architecture-critique-plan.md`) 3–4 (atom weighting,
  peak/CE information) remain distinguishable from the completed packed recipe and fixed-state readout.
  The original audit found3,786/14,819 support-disagreement peaks outside strongest64, motivating an
  equal-token diverse-peak contrast; energy-set embedding was deferred because6,559 audited spectra
  had no distinct energy sets sharing mean/range, not because such ambiguity is impossible elsewhere.
- **Generation/search:** spectrum-guided graph evolution beyond fixed edits, analog modification-site
  localization from peak shifts, selective subgraph repair and charge-aware rearrangement remain
  hypotheses. Preserve [original report](../reports/Unexplored%20CASMI%20score%20improvements.md) and
  [generation notes](../research_notes/Unexplored%20CASMI%20score%20improvements/generation.md).
  Compare fixed operators, unguided and explanation-guided search at matched total cost; track novel
  metric keys, independent rescoring and C1/C2 displacement. Optimized scorer values alone are unsafe evidence.
- **Conditioning alternatives:** direct residual A then matched formula correction F is the current
  narrower contrast. Power-spherical multimodal proposal remains an untrained uncertainty prototype;
  direct spectral tokens, tangent transport, context/retrieval policy and clean-condition oracle C
  remain alternatives. No automatic cross-fitting from a residual-gap diagnostic. A mixture density
  objective or latent cosine alone cannot select a useful generator.
- **Coupling and transfer:** preserve R1–R5 and [shared actions](shared-actions-plan.md); negative
  transfer in old joint models does not forbid partial sharing or exchanging explanations. Simulation
  needs truth-excluded/transfer controls, especially C2 answer exposure and C3 prior exclusions.
  Analog localization is cheaper than a full graph-search model, not a measured uplift forecast.
- **Closed as tested:** unchanged B1/training continuation; edit/site prior extension; RL2b after failed
  gate; identical acquisition continuation; FiLM centring; new reach-only penalties. Sum/mean preserves
  direct within-query ordering but can change learned raw/gap/formula features: do not reuse the old
  stronger invariance claim. Programmatic versus learned MetFrag and GLACIER capability comparisons remain open; like clean
  DiffMS and FRIGID comparisons, they require eligible data and runtime contracts.

## Longer-term mechanisms

Working priority: shared chemical state/action learning connecting forward prediction, inverse
explanations and structure construction (R1–R3). [Architecture and run matrix](shared-actions-plan.md).
The leverage is new spectral evidence and new candidate support. R4 can dominate if acquisition transfer
is the main limitation; R5 controls cost. Priority is judgment, not an estimated effect-size ordering.

## R1. Coupled inference and generation

**Bet:** coordinate complementary roles through chemistry representations; retain private adapters
for retrieval, generative calibration and discriminative ranking.

```text
forward:   p_theta(S, Z, U | M, A)
inference: q_phi(Z, U | S, M, A)
proposal:  r_psi(M | S, A, permitted structures)
```

q proposes explanations for integrating forward evidence; it contributes no independent likelihood
factor. Observation-conditioned decoder scores require valid marginalization or a discriminative label.
Full sharing, partial sharing and distinct encoders exchanging explanations remain candidates.

**Evidence:** early multitask learning helped inverse validation but lost full-chain MRR; fixed-list
head swaps exposed weaker forward evidence. One already shares fragment/context states with split
heads. [Results](history/README.md#selected-evidence-relevant-to-model-design).
Gradient conflicts describe those parameterizations, not an inherent incompatibility of tasks.

**Prediction/test:** coupled explanations should rescue baseline same-formula mistakes without losing
proposal recall. Compare equal-support shared/uncoupled models, head swaps, spectrum swaps and fusion
rescues; then candidate expansion. If specialization consistently wins at matched cost, retain distinct
encoders and exchange explanations. Scalar agreement alone is insufficient.

## R2. Joint fragmentation explanations across measurements

**Selected-recipe evidence:** development query-minus-control macro MRR@25 is −0.002934,
with diagnostic90% interval [−0.026234,+0.020767]. Both arms were culled at unequal exposure.
Historical export gate13562 failed BF16 parity; subsequent engineering, exports and bounded
readout/ranker comparisons completed as recorded above. Full nested transfer remains unmeasured,
and current CPU-only authority permits no new transfer launch. See the local archive protocol
`docs/history/fcp-transfer-2026-10-12.md` and preserved development comparison.
The [fragment-conditioned pooling protocol](history/fragment-conditioned-pooling-plan.md) tested:

Replace shared atom-only attention weights with chemistry-dependent fragment queries while retaining
support, mean/complement/boundary features and the spectral objective. Compare fresh matched training
with ranking-aligned checkpoint selection; remove direct mean summaries only in a later ablation.
This tests adaptive readout before adding fragment interactions or acquisition-dependent pooling.

**Bet:** retain alternative atom-resolved assignments and model compatible ion states/transitions across
acquisitions. Acquisition-specific pathways share chemistry; mixtures need not follow one chain.

**Evidence:** W3 found overlapping cut-mass support and weak reach discrimination. Marginal intensities,
assignment compatibility and rearrangement-sensitive evidence remain open. Current critic jointly
encodes spectra but does not instantiate a latent process. A normalized action lattice can first improve
marginals; joint-spectrum inference is a separate extension.

**Prediction/test:** relational gains should concentrate on distinct energy/adduct/polarity views whose
rivals share mass support. Compare fixed-support marginal, interacting-fragment and joint-process models;
break assignment/path/acquisition correspondence while preserving marginals. If informative relational
controls tie, prioritize support/intensity/domain learning. Support expansion gets its own contrast.

## R3. Spectrum-constrained graph assembly and repair

**Bet:** infer uncertain supported regions and propose formula-compatible connectivity changes from
candidate contradictions. Include skeleton/ring/heteroatom changes beyond local edits; preserve several
formula and assignment hypotheses. Unlabeled completion learns a chemical prior; spectrum conditioning
must learn which completion is supported. Atom attention alone is weak localization evidence.

**Evidence:** guided edits improve seed selection within fixed operators. Reachability/W0 probes do not
test unbuilt graph assembly. Earlier notes already consider graph search and repair; field novelty needs
prior-art comparison.

**Prediction/test:** add correct keys with no existing edit route, especially farther from allowed known
structures. Compare fixed edits, unguided search and explanation-conditioned repair at equal total cost.
Measure new-key recall, independent rescoring, oracle/actual MRR and C1/C2 displacement. Rising optimized
scores with flat correctness indicate exploitation. Recall gains with MRR losses implicate scoring/pool
competition. Missing predicted ions drive repair only under a credible detection model.

### Proposal: Fragment-residual targeted repair (exploratory direction)

Rather than enumerating unguided combinatorial substitutions from a static vocabulary (as in Chimera),
target cuts and attachments using unexplained spectral peaks against the seed's predicted fragmentation:
1. *Unexplained peak isolation:* Identify prominent observed peaks in $S$ not explained by the forward
   fragmentation tree of the seed structure $M_{\text{seed}}$.
2. *Residual-formula matching:* Filter substituent candidates to those matching the formula shifts
   implied by unexplained peaks and the exact precursor difference $\Delta F = F_{\text{query}} - F_{\text{seed\_core}}$.
3. *Core locking:* Retain atoms contributing to verified high-intensity fragment peaks as an invariant core;
   restrict bond cuts and substitutions to unassigned peripheral regions.

*Uncertainties and failure modes:*
- Simulator error: false-negative predicted peaks cause true substructures to be falsely flagged as unexplained.
- Formula degeneracy: multiple subformulas match low-mass peaks within ppm tolerances, risking combinatorial drift.
- Gate: must show improved reach and positive net MRR on absent C3 without increasing candidate budget (>300/query)
  or displacing C1/C2 candidates in matched paired evaluation before any pipeline adoption.

## R4. Acquisition and chemistry transfer

**Bet:** model instrument/energy/adduct nuisance separately from source/chemistry priors; use simulation
where it supplies useful target-regime exposure. Existing library conditioning confounds these effects.

**Prediction/test:** gains survive on measured held-out target-regime spectra after removing simulated
answer spectra. Compare matched control training, with/without simulated C2 truths, distant structures,
calibration sensitivity and independent forward rescues; exclude C3 identities. Answer-specific gains
support transductive augmentation. Teacher agreement alone does not supply new chemistry.

## R5. Uncertainty and compute allocation

**Bet:** distinguish candidate absence, ambiguous connectivity and acquisition mismatch to allocate
retrieval, support expansion, search and integration. Best-candidate confidence need not reveal absence.

**Prediction/test:** improve the recall–MRR–cost frontier over fixed budgets on new candidate policies.
Outer-calibrate absence and within-pool uncertainty separately; include high-confidence wrong graphs and
runtime tails. If coverage confidence fails under expansion, retain diverse fixed exploration and revise
its population before using hard gates.

## Decision rule

Preregister the mechanism contrast, exposure/cost match, selection and outer population using
[validation.md](validation.md). A deployment tie can still resolve a mechanism. Keep predictions here,
measurements in [history](history/README.md), and update priorities when the distinguishing evidence changes.
