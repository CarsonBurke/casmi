---
date: 2026-11-12
line: legacy
arm: november-7-scoring-bundle-recovery-path-failure-before
status: legacy
result: infrastructure: chimera CPU scoring failed on a wrong analogs path (no quality result); prep kept 143,394 of 147,486 rows; v3_set shard 2 scored 170,877 rows in 79.8 s; synthesis-choice order v3_add, swap, swap_all fixed
topics: compute-infra, eval-protocol
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7378 at b2b89c7b
---
### November 7: scoring-bundle recovery — path failure before chimera CPU scoring

Bundle `18260` ran chimera preparation and a separate v3_set GPU branch under the shared
28 GB/no-swap cap, with at most two heavy child processes. Preparation retained 143,394 of
147,486 admitted rows after removing 3,043 within-new metric duplicates and 1,049 old-pool
metric overlaps. Module time 40.977868 s; supervised child wall 42.132306 s. The following
CPU stage failed while hashing references, before its scoring function ran: it assumed the
nonexistent `data/eval_v2g/analogs.parquet`. The intended historical analog reference table is
`data/eval_v2/analogs_k.parquet`. This is an implementation/path defect, with no model-quality
measurement. Failure evidence: `data/tmp/refactor_20261106/bundles/v3_2_3_prepare/cpu_001_chimera_cpu.stderr.log`;
the prior preparation receipt is preserved in that bundle's `cpu_000_chimera_prepare.stdout.log`.

The GPU branch continued independently: v3_set shard 2 completed all 170,877 rows / 344 queries
in 79.808944 module seconds; its saved scores and bindings remain valid. This is partial coverage,
not a full-shortlist quality result. Correct both reference-path sites, review the correction and
refresh source-bound prepare/CPU receipts before neural chimera scoring. The queued next bundle's
CPU sequence becomes prepare → CPU scoring → route-free analog fit; gate_swap_full is moved to
`18277`. Queued duplicate jobs were canceled without discarding executed GPU scores. Each bundle
retains the 840 s inner / 900 s outer limit; bundle wall and individual module timers are distinct.

Before `18261` started, its plan was amended atomically: the serial GPU track runs v3_set
shards 5/6/7, then chimera inverse/forward; the CPU track refreshes preparation, scores CPU
features, then fits route-free analog PoE. The separate neural-chimera/scaled-CSLS bundle is
held as recovery rather than duplicated. Observed v3_set shards 2/3 child walls (85.6/71.35 s)
motivated fitting these stages within the same capped bundle; these are planning observations,
not neural-chimera completion or an end-to-end runtime claim.

CSLS proximity-coverage audit: the existing candidate train-similarity caches cover 134,052
shortlist rows (9.7754%), selected from historical top-25 lists. They do not supply a full-shortlist
train_sim variable. The reported 372-query memo-cohort correlations remain a selected diagnostic;
neither they nor that cache union establish all-shortlist tilt reduction or a causal correction.
Obtaining that broader correlation would require a new candidate-to-training distance calculation.

Queue amendment while two unrelated small-memory GPU RL jobs (`18275`/`18276`) run: cancel
the unstarted gate_swap_full job `18277` and submit the identical CPU-only arm as `18278`,
with `max-parallel-runs=3`, MemoryMax=28G, MemorySwapMax=0 and a 15-minute limit. This admits
one memory-heavy CASMI CPU fit beside those two GPU jobs; it is not a three-heavy-job policy.
Other standalone PoE jobs retain max-parallel-runs=2 and GPU bundles remain exclusive at 1.
The temporary hold on `18261` was released after CPU admission. This queue adaptation changes
no candidate, source, fit or readout recipe; the unstarted cancellation supplies no quality result.

Synthesis-choice clarification, recorded after the gate and literal-CSLS results above but before
remaining v3_set/scaled-CSLS outputs: the original family qualification gate is unchanged—positive
headline and LB point deltas under both protocols, and route-free LB lower 90% bound above zero.
Choose the first qualifying v3 variant in the fixed order v3_add → v3_swap → v3_swap_all;
choose literal then scaled CSLS by the same first-qualifying rule. Gate_add is selected for the
gate family, since it already qualifies; its swap/free variants remain diagnostics. Analog has
its requested additive arm. Each selected variant retains its exact extra/drop recipe. Keep
swap/scaling contrasts visible separately, without picking the numerically largest variant delta
or searching combinations for a favorable readout. If at least two families qualify, evaluate
their selected arms jointly under both protocols.
If only gate qualifies, its existing gate_add pair is the selected-synthesis result; all_features
remains the separately declared exploratory interaction test. This choice clarification was not
registered before the already completed gate/CSLS results. Selected-result intervals remain
conditional and unadjusted for selection; no selection-adjusted inference is claimed.
Gate-profile residuals can algebraically reconstruct the old fwd_ll even if a selected v3 swap
drops its explicit column. Such a combined result tests feature fusion, not pure architectural
retirement of learned-gate information.

Before chimera ranker fitting, amend the earlier uniform-fwd_readout-drop plan to a matched
readout-preserving contrast. `casmi.studies.chimera_readout` reuses frozen fold heads for original
and expanded C3 lists in compiled BF16, retaining original non-C3 readouts and checking the
original query/fold bindings. The producer was reviewed at source prefix b09ac12f; 27 combined
chimera tests passed, including seven new readout tests. This verifies the producer's contracts,
not a generator-quality result. Fit control and treatment under both route protocols; report
treatment-minus-matched-control separately from each arm's mandatory original-reference delta,
so a shared BF16 readout shift is not attributed to generation. The four no-readout fits are
not run; their implementation remains available but supplies no measured control.

Queued bundle `18280` follows successful merge/preparation `18274`, with serial GPU density
dump → readout heads and a CPU scaled-CSLS fit. It retains the exclusive lease, shared
MemoryMax=28G/MemorySwapMax=0 scope and 840/900 s inner/outer limits. The short merge/preparation lease is exclusive to avoid
a new long PoE blocking the dependent GPU producer. This supersedes the earlier follow-on
readout policy before any chimera PoE result is selected.

