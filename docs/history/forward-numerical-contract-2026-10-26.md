# Forward numerical contract and negative-data qualification

The original forward-v3_set assay remains closed: job 15094's fresh-v2 control changed 23/2130
primary pair decisions (1.0798%, above the frozen 1% gate). v3_set never ran. This record adds a
separate numerical instrument and source audit; it changes neither that gate nor its result.

## Executed numerical instrument

MLQ **15119/12058** succeeded once, exit 0, **26.389 s lease**, 25.521 s measured child wall,
23.534 s consumer; peak allocated GPU 5,507,929,088 bytes. Child CPU 26.560 user + 2.650 system
seconds, maximum child RSS 2,062,944 KiB (2.112 GB), affinity 8/thread 4/compiler 2. These are child
accounting, not summed simultaneous worker RSS. Native BF16/default compiled execution used the
exact archived v2 source/checkpoint; two compiled graphs, no graphbreak or model fallback, unchanged
parameter bytes. The 180 s cap included startup/compilation; no retry or cap renewal.

[Protocol](../../data/tmp/forward_numerics_20261026/protocol.json),
[launch review](../../data/tmp/forward_numerics_20261026/review.json),
[import-only review amendment](../../data/tmp/forward_numerics_20261026/import-only-amendment-review.json),
[result](../../data/tmp/forward_numerics_20261026/result.json),
[raw-score reconstruction](../../data/tmp/forward_numerics_20261026/analysis.json),
[resource receipt](../../data/tmp/forward_numerics_20261026/guard-terminal.json).
The frozen launch checks 160 source/data/review bindings. Checkpoint SHA256:
`e8a7d6f43cea866c33f735410274ab9a4eeb45ce1d763ea49ad31e02c0171a74`;
probe SHA256: `9b169536b36fc9601438dd558b1e62b899c191ffd13963d943a46be8cad18a0c`.

All 23 changed pairs/19 queries plus 19 deterministic same-query stable pairs were retained:
61 candidate items, 132 spectrum occurrences. Both buffers contain the same real inputs. A uses the
recovered full-assay static shape; B adds exactly one empty token row (107→108). This deliberately
re-collates examples into a new populated batch; it does not recreate historical offending batches.
Each shape has three direct compiled calls and four capture-route calls, saving native outputs after each.

| Controlled contrast | Largest real-spectrum LL difference, nats | Finding |
|---|---:|---|
| Same-buffer direct repeats, A/B respectively | .001854 / .003408 | Exact determinism false |
| Same captured graph replays, A/B respectively | .001128 / .001857 | Exact replay determinism false |
| One empty token row, matched route | .007802 | Larger observed variation; repeat variation prevents isolated attribution |

Pair 77994/query 2733 (PubChem/C3), truth `NYSXWUPVOCFRSE` versus wrong `KJHLUUCWJFLULG`,
changes winner under an identical-buffer replay: A capture 1 margin +0.000013441 → capture 2
−0.000067800 nats. Across all 14 routes this is the only pair whose winner changes; all 19 stable
controls keep their decisions. The largest A/B per-spectrum difference is query 459,
`QXCWCMRDHUMVQD`, spectrum 2183826. These are tiny-margin decisions, not quality estimates.

The prospective .6-probability OR forecast (some A/B captured pair change **or** A/B delta exceeds
within-shape replay delta) occurs. The stronger assumption of stable repeats is falsified. Thus
compiled-vs-capture and shape-associated differences cannot uniquely identify the mechanism.
Float32 indexed reductions followed by BF16 quantization are plausible sites in the source, not
an established cause. Neither cached equivalence nor the historical 23 flips is explained by this test.
Three repeat observations do not define a global numerical tolerance. No architecture comparison
or automatic model adoption follows.

## Scientific choice

Resolve numerical repeatability before another architecture comparison. The next instrument uses
strict deterministic algorithms on the same frozen tensors. Installed Inductor code routes relevant
reductions to native CUDA ATen operators **inside** the compiled graph. Such extern kernels are a
normal compiler mechanism (the original route already had extern amax and matrix operations);
whole-model eager, CPU or precision substitutes remain forbidden. Exact runtime operator code,
capture support, deterministic outputs and cost must be measured. Global mode can change reduction
ordering, materialization and matmul/autotuning together, so success would support the execution
package rather than uniquely prove atomic-reduction causality. Unsupported operations fail explicitly.

## Actual negative-source audit and decision

The [auditor](../../src/casmi/studies/negative_witness.py) is on main at `a2939ba`;
13 adversarial fixtures and Ruff pass. Independent
[raw-source review](../../data/tmp/forward_negative_design_20261026/auditor-review.json)
verified the [fixture receipt](../../data/tmp/forward_negative_design_20261026/audit-receipt.json):

| Bound evidence | Result |
|---|---:|
| Unique owner/negative identities with original-row permission | 843 / 19 owners |
| Separately witnessed exact canonical spellings | 162 of 843 |
| Explicit eligible owner acquisition IDs | 692 |
| Normalized query / heldout source graphs | 2750 / 3474 |
| Forbidden metric identities | 3650 |
| Cached real-competition-rival pairs / queries | 135 / 85 |
| Strict forward wins / tied pairs in that cached slice | 135 / 0 |
| Such pairs among 2130 A3-lost far primary pairs | 0 |

Original spellings, physical source rows, Boolean allowed flags, source footer/stat/chunk hashes,
reproduced formula/metric identity, owner truth, forbidden identities and duplicate identity weights
are checked. Source reads cover 6,258,345 selected compressed bytes per pass. The initial fixture investigation
accounts 101,615,555 projected compressed bytes; its closing CPU audit took 50.94 s, with zero model
calls/jobs. The full source DB is not hashed or qualified. Recovery manifest SHA256:
`673f57daea970a8bdbf142c2676843ba666a997d7fe4a150dacbfaf5afb32b45`;
independent review SHA256: `a6affe4462c8fae14cbecba606cab1badef9de81bd5450ed88a5937829db1456`.

**Defer the negative-loss trainer.** These 19 complete owner pools come from a low-mass DB prefix;
they establish a provenance/exclusion fixture, not representative hardness. Membership of fixture
keys in 37 cached pairs/four primary pairs is against other queries, not training-owner hardness.
The 178,458 competition-owner metadata pool has 10,029,254 same-formula directed pairs and existing
molecule-cache rows, but the truth wins all 135 cached pairs in an exposure/selection-confounded slice. That does not establish that all real rivals are easy. A useful training proposal needs
source-qualified relevant hard rivals, a likelihood-continuation control with identical exposure and
compute, equal-owner weighting and a stage-2 incremental-value estimand. Earlier reported rank/
likelihood gradient antagonism is historical evidence, not remeasured here.

## Follow-through: strict execution and real-near coverage

**15124 is queued**, normal priority, one lease/attempt, hard 180 s including startup/compilation.
[Exact protocol](../../data/tmp/forward_deterministic_20261026/protocol.json) and
[independent review](../../data/tmp/forward_deterministic_20261026/review.json) bind the same frozen
inputs/checkpoint and the explicit strict-deterministic/native-CUDA reduction route. The forecast is
.65 conditional probability of exact within-shape replay/direct-repeat equality. Missing operator
code, unsupported capture, residual variation and cap termination remain explicit failure or
indeterminate branches. Both static shapes and all 132 real LLs stay fixed. No v3 or fit is queued.

A further cached audit found the 135 real-rival controls were 134 far pairs (Tanimoto < .4), one
middle pair, **zero near pairs**. Median truth margin is +3.583 nats per spectrum, tenth percentile
+1.354, minimum +.0419; the primary loss slice median is −.1095. These selected, exposed controls
cannot answer the real-near hypothesis.
[Margins](../../data/tmp/forward_negative_design_20261026/cached-margin-summary.json),
[bands](../../data/tmp/forward_negative_design_20261026/cached-rival-bands.json).

A prospective CPU census froze 128 owners by formula-group-size/source strata before fingerprints
or model scores. Its full union has 5932 normalized graphs, 789 nearest pairs and 771 separately
selected far controls: 1248 distinct owner/negative score cases. Only **six near pairs/six owners**
have Tanimoto ≥ .7; all selected sources are Enveda-180, with no NP inference. Keep all 128 owners,
including those without near or far rivals. This is insufficient near-pair power to justify a
training bet or a strong near-vs-far claim. Source-clean real-near rivalry remains unmeasured by a
model; sparsity is a coverage observation, not proof it is universally unhelpful.

Review caught an indexing bug before model use: the initial builder filtered positional split
exclusions using raw `spec_id` and described raw IDs as model inputs. The original source/results
are retained. A separate physical-row pass had already applied correct positional exclusions;
the [position amendment](../../data/tmp/real_near_rivals_20261026/position-amendment.json)
uses those saved witnesses, preserving the original 128-owner selection without replacement.
Corrected owner inputs contain 594 store positions; all 128 old raw-ID sets differ. Actual positional
witnesses cover 6256 acquisitions for all 1376 used molecules. Raw IDs are provenance only. The full
5932-graph union has normalization evidence, but complete acquisition closure is retained only for
used graphs; packed MolStore graph/fragment equivalence and raw-ingest lineage were not reverified.
No new-panel neural or training readiness is claimed. The independent
[panel review](../../data/tmp/real_near_rivals_20261026/review.json) records
`SOURCE_METADATA_REVIEW_COMPLETE_RESOURCE_BUDGET_FAILED_NO_MODEL_ADMISSION`.

I understated the extra cached-proxy read count. The corrected source projection ledger is
135,017,076 bytes, exceeding the chosen 128 MiB target by 799,348 bytes. Including conservatively
charged small amendment reads gives 135,279,216 bytes; the independent review records its saved-file
reads separately. Earlier within-bound claims are explicitly invalidated in the
[accounting amendment](../../data/tmp/real_near_rivals_20261026/accounting-amendment.json).
No further corpus scans or recovery were performed. This budget failure does not erase observed
row witnesses; it prevents claiming that the intended preparation budget passed.

The decision remains: finish the qualified numerical execution instrument; do not launch the
underpowered real-near score panel or negative training. If strict repeats fail, localize the
remaining compiled reductions before comparison. If they pass, measure shape/route sensitivity
and full-population cost before freezing a fresh matched architecture assay. A future negative
objective needs broader relevant hard rivals with original-row permissions and source/exposure
controls; old cached controls and this six-owner near slice do not supply that evidence.

## Completed strict execution: 15124

MLQ **15124/12066 succeeded**, exit 0, **54.287 s lease**, 53.187 s measured child wall,
48.405 s consumer. Peak allocated GPU: 5,535,323,136 bytes. Child CPU: 55.887 user + 3.428 system
seconds; maximum child RSS 2,393,588 KiB. Startup, two compilations, capture and shutdown stayed
inside the original 180 s cap, with no retry.

All 132 real-spectrum LLs are **byte-identical across all 14 routes and both shapes**. The separate
spec_score/explained outputs also agree. All 23 comparisons and 588 pair-margin entries were
independently reproduced from native outputs. The strict-package forecast occurs; direct/capture
and empty-row invariance also hold for this instrument. Query 2733's margin is now fixed at
−0.0000592172 nats, not an inferred ranking improvement.

The exact model-state hash is unchanged from 15119. Both emitted GPU programs contain seven real
accumulating index_put calls and three amax scatters, with no CPU allocation calls. The raw routing
receipt's scatter count of 12 includes comments; use the independently parsed count of three.
Native BF16 mixed precision remains; LL/reduction outputs are FP32, as before. The deterministic
flag/workspace changes several compiler policies, so the result establishes this execution package
on these inputs, not unique atomic-reduction causality or a global determinism guarantee.
Original 15094 stays failed; no v3 outcome, cached parity or MRR uplift follows.

[Result](../../data/tmp/forward_deterministic_20261026/result.json),
[independent raw-result review](../../data/tmp/forward_deterministic_20261026/result-review.json),
[588-entry reconstruction](../../data/tmp/forward_deterministic_20261026/analysis.json),
[per-call timings](../../data/tmp/forward_deterministic_20261026/call-timings.json),
[termination/resource receipt](../../data/tmp/forward_deterministic_20261026/guard-terminal.json).

Steady synchronized calls take 1.199–1.263 s. That sparse, heavily padded probe does not estimate
whole-panel throughput. A 3.17 s CPU-only [reduction audit](../../data/tmp/forward_deterministic_20261026/reduction-cost.json)
finds only 69,317 of 1,900,032 pair entries are query-real; 1,830,715 entries share a finite dummy
group. Real groups have at most 56 entries. Full LSE inputs contain 79.8 million FP32 values.

**The source rejects a tempting shortcut:** padding is not −inf before this reduction. Item masking
happens afterward, and the dummy path deliberately stays finite. Dropping padding under an invented
−inf premise would change the operator. A faithful three-arm primitive benchmark is being implemented:
current strict reducer, stable precomputed full segments, and a separately guarded repeated-dummy
collapse retaining its finite LSE. The guard requires actual byte-identical dummy values; shared
indices alone do not prove that property for model logits. All output rows, including dummy and
empty groups, must be checked. The prospective point forecast is 10× for this padding-heavy operator,
with a 2× practical gate, not a whole-model speed or quality prediction. No new model or source-data
scan is part of this primitive test.

The faithful primitive was submitted as **15139**, one normal-priority shared lease/attempt,
120 s total cap (SIGINT at 105 s, kill at 110 s). Nine math fixtures plus two receipt fixtures and
Ruff pass. Its exact producer source and preregistration are retained in
[the Git source snapshot](forward-segmented-lse-2026-10-27.json); binary descriptors and original
buffer remain in the preserved packet. [Native launch review](../../data/tmp/forward_segmented_lse_20261027/review.json).
Submission was queued; no primitive speed or correctness result is claimed here.
