# C3 writer conditioned on catalogue and measured parents

Train the lossless writer to reconstruct a measured molecule from its acquisition bag, an issued formula
hypothesis, and up to four retrieved structures. A catalogue parent contributes a plausible graph under that
hypothesis. A measured parent contributes a graph and fragment evidence about which regions could be retained
or changed. The decoder can retain a scaffold from one parent and use peaks aligned to another when deciding
where to make an edit. It can also write a complete structure with every parent slot masked.

At K=8 the certified two-edit union covers 39/204 z_np and 54/534 z_other queries. Rooted two-parent single-bridge
assembly adds two z_np queries and zero z_other queries. At K=4 the historical W1 catalogue has 235/470 certified
two-edit cases versus 73/470 for measured analogs. On common clean-z support the corresponding PMI lanes have
small paired MCS gaps despite a large advantage in exact edit witnesses. A short exact path, heavy-atom overlap
and an explainable measured fragment describe different properties of a parent. The strict shifted-peak
single-port menu added no new exact truth keys, so a fragment channel here conditions the decoder without
restricting it to that edit menu. [Neighbor audit](experiments/2026-11-25_c3-iterate_neighbor-distance.md),
[shift-site experiment](experiments/2026-11-25_c3-iterate_shift-motif-site.md).

## Parent and query contracts

A prompt is keyed by panel, query ID and issued formula hypothesis. Fit and selection prompts carry a signed
owner and exact target metric key for exclusion and supervision. Evaluation opens the truth key and structure
after sealing proposals. The prompt uses the same ordered physical query rows, encoded with the writer's
lossless spectrum and missingness fields, across every arm. Store the spectrum namespace and digest with the
row list. Bind the nonnegative neutral element-count vector and retain the observed ion carrier separately.
Clean-z uses its supplied formula in the first comparison. W1 uses the same frozen served hypotheses and
hypothesis order in each arm. A formula mismatch can lower end-to-end reach, so report hypothesis coverage
separately. [Validation protocol](validation.md), [lossless evidence encoder](experiments/2026-11-23_writer_lossless-evidence-encoder.md).

Each occupied slot keeps its source lane, original rank, physical drawing row, competition metric key, canonical
tokens with stable atom indices, and neutral elemental composition. A DB slot binds the source isomer store
generation, score release and physical catalogue row, and its formula must equal the prompt hypothesis. A measured
slot binds the library release, physical reference row and owner, the query row that nominated it, and the exact
reference drawing. Keep per-query-scan alignment rows if several acquisitions carry useful evidence. A corpus
ID, provider scan ID and array ordinal have distinct meanings. Resolve each namespace against the signed
metadata before gathering arrays. Deduplicate each lane by key and use at most one graph per key across mixed
slots. Apply the predeclared collision order, measured first when both lanes deliver a key, and leave the
other slot empty. Freeze the within-hypothesis order from the full archived slate before imposing model-specific
admission. Preserve the resulting slot positions after a veto or a token-length failure. Keep the original archive
rank for replay. A W1 row from another hypothesis never occupies this prompt's DB slots.

Start with signed catalogue PMI and unrestricted hybrid-entropy donors on clean-z. Prioritize W1's original
historical catalogue ranking and its candidate-blind Iso-RAG retrieval for the retrospective transport read.
The existing clean-z Spec2FP rerank had weaker verified edit support and is useful as a supply diagnostic.
Any comparison of blind raw-precursor catalogue or analog-fingerprint retrieval should share the same mass
windows, formula issuer and cap across retrieval sources, then rerun the frozen writer across those parents.
[Signed neighbor inputs](../scripts/editsearch/c3_neighbor_inputs.py), [W1 input adapter](../scripts/editsearch/c3_neighbor_w1.py).

Admission applies the signed union of outer competition keys and the C3 series guard to supervision, training
negatives, both parent lanes and learned auxiliary dependencies. Withhold the query's own metric key before
issuing parents, including for fit queries. Apply the physical guard to measured rows through exact identity,
raw and processed acquisition-copy closure, and registered series or scaffold vetoes. Recheck the actual carrier
payload and hidden bank members as well as the exported neighbor list. Exclude benchmark-injected catalogue rows.
Use the measured ROLE_TRAIN overlay for fit, with development groups disjoint by molecular owner, acquisition
copy component, and registered held series. A fitted parent retriever or negative scorer for a fit or development
bag must have a logged owner-disjoint fold and the same outer embargo. Verify initializer, tokenizer, carrier
bank, formula issuer and scorer lineage against the recipe. A failure in any prerequisite leaves the strict
comparison unadmitted. Treat recoverable ancestor exposure in historical W1 as a separate diagnostic.
[Writer release contract](../src/casmi/models/aligned/feedback_contract.py),
[guarded source audit](experiments/2026-11-25_c3-iterate_verifier-preference.md).

## Conditioning and matched fit

Use the existing lossless query encoder, formula-constrained decoder and four-slot context shapes. Extend the
slot memory with graph-aligned atom states, using the cached atom-to-token map and writer tokens. The decoder
attends to the query memory and the full set of occupied parent memories. A measured parent can pool direct and
shifted query-peak states into its atom states using cached fragment-to-atom masks. Distribute weight across
plausible fragment assignments and mask unresolved atoms. Direct matches, signed formula-mass shift matches
and neutral-loss matches are separate channels. Require same-carrier singly charged monomers and measured
precursor agreement for exact-shift evidence. When the cue is unavailable, mask its channel and keep the graph.
A DB slot carries the same graph/formula representation with masked measured evidence. Model inputs use
formula, graph and physical evidence. Keep archive scores, catalogue source, query and library IDs, membership,
popularity and release metadata only in the receipt. [Writer context fields](../src/casmi/models/aligned/writer.py),
[peak attribution audit](experiments/2026-11-24_analog-ctx_peak-attribution.md).

Fit every arm on the same guarded measured targets. Start from a common admitted lossless spectrum-to-structure
checkpoint with fresh parent weights, or establish that base from scratch under the same guard. Use identical
target draws, optimizer updates, parameter capacity, slot budget, negative rows and loss weights. During
conditioning, sample the same retained-slot count across arms, including zero, and withhold close parents
using cutoffs calibrated on fit only. Vary slot order within the allocated source mix so the decoder cannot infer
a source from a slot embedding.

Use per-bag mean teacher-forced token NLL on the canonical truth including EOS plus a fixed 0.2 within-bag
listwise term over length-normalized canonical log probabilities for the truth and at most 12 alternatives.
The alternatives share the prompt hypothesis. Allocate up to four distinct parent or native same-formula
choices, four local positional or scaffold isomers, and four sampled choices from the fit-only served-composition
replay. Fix model-independent ordering within each category before fitting. Drop a candidate if it resolves to
the truth or a held key. Leave unavailable choices masked in all arms. Train reconstruction on measured
targets whose issued hypotheses include the measured formula. Use incorrect formula hypotheses in serving
replay and candidate selection to measure the resulting support loss. Supervision uses exact keys from fit.
A stationary independently scored preference menu can be tested later under its own matched shuffled-reward
protocol, after the parent-conditioning comparison. [Guarded preference design](experiments/2026-11-25_c3-iterate_verifier-preference.md).

| Comparison | Four slots at inference |
| --- | --- |
| Measured-only | First four signed measured ranks |
| DB-only | First four eligible PMI ranks, or historical W1 ranks |
| Mixed | First two slots from each source |
| Permuted mixed | Apply the mixed checkpoint to reassigned parent bundles |

For the permuted control, derange parent bundles between unrelated query owners within issued formula, carrier
group and slot-availability strata. Keep each donor graph and its reference acquisitions together. Recompute
query-to-reference peak alignment on the receiving bag and apply all the same guards. Compare on the common
permutable support and report its denominator. Score the mixed checkpoint with all slots masked as an
additional missing-context read. Choose the checkpoint at a common fixed update or with a preregistered
fit-development exact-key reach rule under the same decode budget, then freeze checkpoint and score settings
before opening outer labels.

## Fixed-budget decision

Each query gets at most 96 terminal decoding attempts across its issued hypotheses, with allocation fixed
from the observed formula order. Use the same backbone, grammar, beam or sampling policy, length limit and
per-hypothesis compute for every arm. Invalid outputs, repeated keys and parent re-emissions consume attempts.
Record standalone exact-key Reach@25/@96, attained formula coverage, parent re-emission, distinct keys and
new truth support beyond the frozen direct-plus-beam lane. Rescore the same number of terminal writes with
one fresh, independently admitted spectrum/structure verifier. Read MRR@25 and net rescues at a fixed
incumbent shortlist size. Keep all issued queries in the denominators and use paired owner or copy-group
intervals. Report coverage strata and formula-conditioned reads alongside overall rates.

Advance if mixed rescues at least seven net z_np truths at Reach@96 over each single-source arm and loses at
most five net z_other truths against the stronger single-source arm. Require a positive mixed-over-permuted
paired effect with a 95% lower bound above zero on common eligible clean-z support. Require at least +.01
z_np MRR@25 after equal-budget independent rescoring and a positive z_other point estimate against the stronger
single-source arm, with absolute counts, intervals and copied-parent rates reported. If the pool-reach gate passes
and ranking stalls, retain the measured gain in proposal support and diagnose the verifier on the sealed draws.
If W1 passes alone, pursue the matched beam comparison on that cohort. Its 470 simulated C3 misses have
an exact catalogue hit in the unmasked store, historical shortlist exposure and uneven source representation.
The genuine-absence decision rests on clean-z. Supplied-formula clean-z supports conditional generation claims,
while a strictly guarded served-hypothesis replay is needed for end-to-end transfer.
[W1 recovery audit](experiments/2026-11-24_iso-unified_w1-recovery.md),
[neighbor audit](experiments/2026-11-25_c3-iterate_neighbor-distance.md).

Pack a lossless spectrum once per bag. Store the formula hypotheses, parent slots and candidate sequences as
indices into shared arrays. Store graph inputs and fragment indices once per unique physical drawing, and sparse
peak correspondences once per retained physical acquisition pair and shift hypothesis. Gather active parents
with the existing context-row indirection and reuse one query memory per prompt across negative candidates
and decoder beams. Cache encoded graph states only when their encoder is frozen. Group by measured peak and
token lengths to bound padding. GPU work uses resident batches.
CPU staging reuses the writer pack, published retrieval arrays and fragment cache. Before a run, register a
fit and evaluation budget from the measured tokens and peak counts, cache misses, the arithmetic minimum and a
representative packed profile. Use cpujob with zero VRAM for staging and priority-2 mlq leases of at most
30 minutes for training or scoring, with at least 80% GPU busy and VRAM reserved at 1.25 times measured peak.
