---
date: 2026-11-24
line: c3-iterate
arm: guarded-feedback
status: stopped
result: "Strict rewrite blocked by writer-v2 carrier embargo (414 scans). Sealed lossless parent audit: z_np changed misses +.0199 mean Tanimoto, 4 gains and 2 losses at .6 (n=182), versus 24/6 (n=374) on np500."
topics: generation, writer, analogs, c3-absent-truth, shortcut-leakage
---

## Verifier-guided second-pass writing

The [formula-complement search](2026-11-24_c3-evolve_fragment-complement-selection.md) reached 15/204
z_np structures before ranking after two rounds. The [guarded beam](2026-11-24_c3-search_switch-guided-beam.md)
found that several new keys did not make the served slate. This experiment asks whether structure
context from a verified generated candidate changes the writer's proposals at the same draw budget.

### Admission audit

Bind the signed C3 roster, metric-key and held-series exclusions, and processed-copy closure.
Count physical carrier-bank members affected by the guard, their use as training neighbors or
eligible random context donors, and affected inference slots. Compare v2 carrier-array hashes
against the v1 arrays that the v3 builder cloned. Predict the physical-veto breach survives
in v2, since the carrier bank comes from v1, and that some v2 fit rows can reach it.
Keep strict and development-only interpretations separate until the checkpoint and all references
are admitted. CPU budget is 8–30 CPU-s, with a 5 CPU-s floor for reading/hashing the column arrays,
0.9 GiB expected anonymous peak, 0.4 GiB floor, with two threads, 2 GiB reserved and zero GPU.

### Matched feedback

Freeze round-one draws in advance. Run two matched round-two continuations with fresh common RNG.
Both use the same query spectra, formula, exact grammar, eligible measured analogs and draw count.
One continuation retains measured analog context. The other reserves one slot for the highest
spectral-evidence proposal that passes the metric-key embargo. Also replace that slot with a
writer-only parent to distinguish verifier selection from introducing a graph. Empty and exhausted
bags remain in the denominator. A generated scaffold has no measured spectrum. Its peak evidence
and library similarity channels are zero. Keep at least two original measured analog slots when
available. Retain original round-one draws identically in each union.

The parent rank combines a frozen admissible comparative or independent spectral score and the
forward model's explained intensity, using 75/25 within-query percentile ranks. Build parent context
only from round-one drawings and scores with their signed acquisition and checkpoint receipts.
Evaluate after sealing. Compare total metric-key support and common-score expected-tie MRR@25
with a fixed issuance width. Report valid/unique draws, rescues and losses, and uncertainty by bag
with strata z_np, z_other and the independently guarded W1 C3 roster if available. Measure the
feedback-only gain even when donors are absent, and parent re-emission separately. No preference
fit uses these bags. A clean extension would fit on separate guarded proposals with reward
advantage over same-query alternatives and a frozen writer anchor, subject to a shuffled-reward control.

Predict +2 to +8 novel exact keys on z_np for a first single-slot prototype. Require at least
four added keys against the equal-budget independent continuation and no loss in their combined
common-score Reach@25 to justify preference training. Absolute promotion requires clean z_np
Reach@25 > .15 and a positive W1 C3 lift, each under its own admission protocol. The larger
40–60% reach target motivates improvements in retrieval and policy training if the feedback test
shows a transferable signal.

### 2026-11-24 · Admission read and lossless feasibility control

CPU job 25436 verified identical v1/v3 carrier-bank hashes. The v2 conditioning bank includes 414
physical scans in the signed embargo, from 161 otherwise eligible donor owners. The training
neighbor table makes an affected donor reachable from 5,072 fit-owner lists. The first four token-valid
inference slots reach affected donors on 1/738 clean-z, 5/500 np500, and 27/2,750 W1 rows. These are
possible exposures. The table audit does not reconstruct the actual training draws. The v2
checkpoint is ineligible for this strict test. The admission job took 3 lease-s and peaked at
.22 GB anonymous memory. [Receipt](../../data/tmp/c3_iterate_20261124/v2-admission.json).

Preflight the mechanism with the sealed lossless writer lane and common eligible proposals.
Use signed switch scores on clean-z, Omni on np500, and the same guarded cut-only explained
intensity head on both. Select the highest verifier and writer parent without labels. Freeze
both choices before reading truth proximity. The proximity audit reads all queries and the
common-supported first-round misses, including a paired comparison of whether each parent
reaches Morgan Tanimoto .6 to its truth. Predict +3 to +12 points of .6 coverage among changed
eligible z_np miss parents. Report changed selection, coverage, mean paired Tanimoto and
paired rescues/losses. This measures whether verifier feedback improves the starting point
for a rewrite. The minimum is read and join the signed proposal/scores once, then fingerprint
each selected graph once via the existing cache. Budget 12–55 CPU-s (floor 8), 1.2 GiB peak
anonymous (floor .45), two threads and 3 GiB reserved with zero GPU.

The first attempt (25449) stopped before selection because the Omni and switch archives store
different score dtypes. Standardize them to float64 and retry under the same protocol and budget.

The completed preflight 25450 was audited before interpretation. Candidate scores joined on metric
identity alone, allowing a catalogue drawing of the same key to score a writer drawing. The audit
found 120/29,047 clean-z and 181/19,777 np500 writer seed drawings with another representative.
Bind exact SMILES as well as key and physical scorer preparation, and repeat the unchanged
proximity read. The prior read remains provisional.

Archive 25452 passed the exact-drawing replay. The final receipt adds verification of the
released score payloads, the parent-selection source keys, the physical veto array and the
current lossless seed ledger. The same inference-only protocol applies. An omitted feedback
slot will stay empty in the matched no-parent control, so replacing a measured analog does
not drive the contrast. Keep an optional all-measured lane as a separate reference.

### 2026-11-24 · Sealed parent-quality read

The final admission and audit use jobs 25436 and 25454. The latter took 4 lease-s and peaked at
.50 GB anonymous memory. The read conditions on bags where the retained lossless writer slate
missed the truth and the two policies selected different identities.

| Panel | Full denominator | Lossless misses | Changed eligible parents on misses | Mean Tanimoto writer → verifier | Crossings above .6 / below .6 |
|---|---:|---:|---:|---:|---:|
| z_np | 204 | 193 | 182 | .2456 → .2655 | 4 / 2 |
| z_other | 534 | 476 | 449 | .2605 → .2795 | 13 / 6 |
| np500 | 500 | 393 | 374 | .2758 → .3060 | 24 / 6 |

The z_np change above .6 was 2/182 (+1.1 points), below the pre-registered +3 to +12 point
range. Candidate selection excluded all embargoed keys. The proximity evaluation reads truths
only after both parent rosters have been sealed. First-round hits are measured on the retained
lossless slate, capped at 40 keys per query. The experiment establishes modest improvement in
parent proximity under the lossless policy and does not estimate second-round reach.
[Paired read](../../data/tmp/c3_iterate_20261124/lossless-sealed/proximity.json) and
[parent receipt](../../data/tmp/c3_iterate_20261124/lossless-sealed/parents.json).

The held z_np [alignment audit](../../data/tmp/iso_rag_20261124/shift-audit.json) found shift-only
evidence on 149/204 bags. That independently guarded physical context remains usable when a
compatible writer's fit is admitted. The feedback slot is ready for that writer. It passes the
selected drawing and elemental counts, with the library similarities and measured-ion channels
zeroed. Rerun v2 fit with a donor bank rebuilt from allowed physical rows and a guarded
initializer, synthesis stream, and checkpoint-selection roster. Bind all of these inputs before
a matched decode. The W1 C3 gate additionally requires an independently guarded acquisition
roster and the exact native catalogue mask. Neither round-two generation nor preference training
ran on the held panels.

### 2026-11-24 · Measured context adapter

Project the signed Iso-RAG sparse alignments onto the lossless writer's selected peaks by
physical acquisition and exact writer-precision m/z. Skip ambiguous m/z collisions. Keep
the direct match and the stronger shift interpretation in the writer's two alignment
channels. Keep at most three spellable measured donors and reserve slot four across arms.
Use damped modified cosine in the similarity slot. The sidecar lacks the writer bank's
modified entropy, so leave that channel empty in every arm. Context weights and residuals
keep the signed Iso-RAG normalization. This adapter is a distinct feature distribution
from the writer v2 fit and must be held fixed across the decode comparisons.

Predict surviving shifted-only evidence on at least 80 of the 204 z_np bags in the
lossless writer projection. This stage is a CPU profile of every measured clean-z bag,
including empty bags. Forecast 15–45 CPU-s (floor 8 CPU-s for raw query store verification and
one annotation pass), 1.1 GiB peak anonymous (floor .45), and a 2.5 GiB reservation on two
threads. GPU cost is zero. Preserve a portable context bundle with the writer evidence and
final slot empty. Test both archive-bound parent lanes against the same measured slots.

### 2026-11-24 · Projected coverage and three-lane parity

Job 25473 staged all 738 clean-z bags. The writer's selected peaks preserve shift-only matches
on 139/204 z_np and 414/534 z_other. Measured context survives on 170 and 514 respectively.
The scope used 14.1 CPU-s and .79 GB peak anonymous memory. [Packed context receipt]
(../../data/tmp/c3_iterate_20261124/measured-context/context.json).

The CPU lane check must preserve exact equality of query tensors and of the first three context
slots. It must keep slot four empty in the control and verify zero measured-ion and library
similarity features in generated slots. Check the full 738 bags, including missing-parent and
unspellable cases. Budget ≤8 CPU-s, minimum 2 CPU-s for the imports, file reads, and exact array
comparisons, with one worker, .9 GiB expected anonymous RSS and .45 GiB minimum, zero GPU.

Job 25476 confirmed parity of the three measured slots and zero peak/similarity inputs in
the generated slot. Spellability differed on the two parent lanes (709 vs 711). Restrict
both lanes to the intersection so empty-slot availability cannot distinguish them. Keep
every query and run the same full parity check before using this policy.

The shared spellable support was 708/738 in job 25482, with exact lane parity. The adapter
review found that the archived rows already have dense donor ranks and zero padding. Add
explicit validity masks and verify sidecar peak addresses against the signed bags and both
native peak-array manifests. Republish deterministically under the same measured-context
CPU budget and require byte-identical payload.

Job 25483 reproduced the prompt tensors byte for byte after validation hardening. It used
4.6 scoped CPU-s and .67 GB peak anonymous memory. Shift coverage combines measured
precursor-loss and carrier-adjusted shift features from Iso-RAG. Coverage does not measure
exact elemental shifts or localization. Pose that stronger test with separate channels.

The writer owner found eight eligible historical prior rows and two synthesis rows under
the signed key embargo. The lossless scaffold diagnostic therefore has development-only
scope despite its signed roster, exact drawing joins and clean inference acquisitions.
Require the strict replay's feedback parent receipt to bind an independently admitted
writer fit, and reserve the historical roster for explicit development parity tests.
The signed measured context is independent of the historical generation fit.
