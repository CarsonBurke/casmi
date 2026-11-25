---
date: 2026-11-25
line: iso-rag
arm: v4-preflight-donor-completeness
status: completed
result: "R4/R25 V4 CPU wiring passes, with six fit exclusions and one measured held tail slot vetoed. Standard S2 co-training epoch 0 misses 7.03M/13.41M counts. On identical donors Flash weighting gains .01330 np500, .00515 H1 and loses .00712 on 49 pure W1 NP C2. 86 tests pass."
topics: library-matching, analogs, eval-protocol, shortcut-leakage
---

## 2026-11-25: Stage 3 V4 guarded CPU preflight and donor completeness

Use the [sealed wide packs](2026-11-25_iso-rag_wide-donor-materialize.md)
with the [Omni V4 joint role guard](2026-11-25_omni-np_v4-two-stage.md).
The V4 physical acquisition mask is newer than the original
Iso-RAG fit. A small signed metadata check found three new-fit
scan hits (bags 4377, 6501 and 8302), no vetoed candidate keys
after excluding them, no vetoed fit donor rows and one vetoed
held tail donor, qid 458 at rank 4. Project a common six-bag
fit exclusion into both widths and clear that slot in its two
independent held twins without moving any four aligned donors.
Preserve the original V3 packs. Then open fit, held, W1, H1,
np500 and all seven clean-z sidecars through the real reader.
Load the actual V4 donor inputs and Stage 3 split and run the
first native training batch through both widths on CPU with the
candidate-conditioned donor readout. Predict valid finite native
batch evidence and 2,736 exposure-qualified W1 qids.
Forecast 18–100 CPU-s, floor 15 for signed array reads, the
native split and a real batch, 3–5 GiB anon, 9 GiB inclusive,
four CPUs, 200 s, zero VRAM. No GPU training before 25996/25997
and the Omni V4 joint checkpoint and corrected reads
25982/26003/26004.

Use the actual frozen e-m1:mk@300 booster and exact historical
reference in [the matched prior read](2026-11-25_bayes-posterior_board-safe-catalogue-prior.md).
On the fixed wide donor roster, compare normalized Flash-entropy
similarity to the fourth power and normalized modified cosine to
the fourth power as Morgan-Tanimoto weights. Withhold the candidate's
own corrected key in both arms. W1 uses only the tail because its
aligned prefix was reranked with a different entropy scorer. H1
and np500 use their full common measured Flash roster. Use exact
expected ties and primary denominators, with the 14-owner W1
quarantine. Predict that Flash weighting yields complementary
rank signal where local shifts do not govern chemical similarity,
with the strongest expected advantage on pure NP C2. This is an
untrained truth-rank read. Forecast 3–14 CPU-s, floor 2 for
digest, pair read and ranks, .25–.7 GiB anon, 2.5 GiB inclusive,
two CPUs, 60 s, zero VRAM.

CPU 26043 reached the native split loader and refused the
worktree-local default corpus path. Pass the verified shared raw
spectrum namespace explicitly into the existing split loaders.
That preserves the standard loader defaults and uses the signed
shared corpus for this preflight. Repeat at the original cap.

Run focused CPU fixtures for exclusion rebinding, the held tail
mask, signed native projection, CPU score parity and fixed-step
fit receipts. Forecast 18–60 CPU-s, minimum 12 for model imports
and fixture graphs, 1.1–2.0 GB anon and 4 GB inclusive, two CPUs
and 90 s, zero VRAM.

CPU 26049 stopped before the weighting comparison because
the preflight required every physical donor to have a
measured packed peak match. Validate that each measured
match belongs to a signed physical slot and allow unmatched
physical slots to stay masked. Repeat at the same cap.

CPU 26047 opened all native packs and projected both fit
widths. Publishing the receipt exposed a geometry hash
failure on an empty scalar-feature axis. Flatten the
contiguous array view for hashing and keep the dtype and
original shape in the signed digest. Re-run the native
preflight and the same CPU fixtures.

CPU 26055 completed paired scoring and stopped at combined
publication. H1 family identifiers use strings and the other
panels use integers. Preserve their panel scope and normalize
the shared output column type during concatenation. Repeat the
same CPU audit.

Check the actual two native S2 donor cycles and their validation
stream that the standard Stage 3 co-trainer would schedule from
the V4 groups. The Omni V4 joint edge archive was built for
that backbone's distinct optimizer stream. Predict a partial
count miss across these different schedules. This CPU inventory
does not emit edges or authorize a GPU run. Forecast 25–85 CPU-s,
floor 20 for three native cycles and sorted pair differences,
2.5–5.0 GB anon and 8 GB inclusive, four CPUs, 170 s and zero VRAM.

## V4 CPU wiring results

CPU 26057 opened both fit widths, W1, the original R4 and
updated R25 held views, H1, np500 and all seven clean-z shards.
It matched the actual Omni V4 split and collated a signed native
fit batch into both readout widths. Donor tensors were 4 × 4 × 6
and 4 × 25 × 6. Both used 4 × 160 × 4 × 7 peak tensors and
produced finite, nonzero results from the V4 architecture's
candidate-conditioned readout. This is a CPU feature-wiring
check and uses an initialized test readout. The V4 donor
split schedules 20,154 fit bags in 5,072 batches and 498
validation bags with zero embargoed fit or validation acquisitions.
The scoped read used 7.55 CPU-s, 2.05 GB anon and 4.40 GB
inclusive. CPU 26062 passed all 86 focused tests.

The derived fit views bind six exclusions, 3561, 4377, 6501,
8302, 13912 and 20131. The three new exclusions contain
physical raw scans 1867068, 892887 and 1177898. Zero V4-embargoed
candidate keys or fit donor references remain. Held qid 458,
physical donor 1923682, rank 4, matches the additional V4 embargo.
Both native twins' slots are cleared, including one previously
measured slot. The four aligned slots and original V3 assets
remain byte-exact. The production comparison uses the original
signed W1 flags (2,736/2,750) for both widths. Clean-z retains
685 native-compatible queries, including 171 z_np and 514 z_other.
[CPU and guard receipt](../../data/tmp/iso_rag_20261125/v4-preflight/preflight.json)

Native eval `score-bags` now exposes the existing paired
`--backbone-ckpt` and `--backbone-sha256` relocation check.
For clean-z, run one signed `default=` sidecar per native view.
A spectrum-permutation read through `score-bags` needs its
own physical bag ledger and counted geometry. This reader
uses `bags.parquet` acquisitions; changing the table path
alone can leave the original acquisitions in place. Donor
evidence must be retrieved and packed on the permuted acquisitions
for a full-RAG permutation. A donor-ablated permutation measures
the spectral backbone/head independently of retrieval.

## Incumbent contract and physical donor features

The frozen 184-column e-m1:mk@300 booster contract has 25
`anb` and 18 exact-library fields. `anb` uses radius-2,
2,048-bit Morgan similarity to the top 25 distinct
Flash-Entropy structure owners. It withholds each candidate's
corrected metric key before aggregation. The read includes
the maximum spectral score × Tanimoto, the normalized
Flash score⁴-weighted mean Tanimoto, Tanimoto to the
highest-Flash donor, the best Tanimoto in its top five and a
query-only best Flash score. The four candidate summaries
each have raw, query-relative and same-formula transforms.
For exact library references, the booster reads maximum and
mean spectral similarity and precursor-cut fragment similarity.
It also reads inverse, forward, Omni, formula, edit and
catalogue features. The `.69892` reference uses the historical
family-OOF fit and writer `+2q` on 97 NP C3 nonmembers.
Stage 3 V2's `.30002` no-RAG is on that cohort. `.3546` R4-RAG
is the broader W1 result. Sixty-three of those 97 historical
C3 bags have an authorized exact truth reference in the
aligned Iso-RAG lane. Use the 34 structurally pure bags when
isolating analog evidence in that slice.
[Matched incumbent benchmark](2026-11-25_bayes-posterior_board-safe-catalogue-prior.md#matched-standalone-result) · [V2 panel results](2026-11-24_gemini_isoformer-stage3-unified.md#2026-11-25--track-a-results-runsisoformerstage3-v2clean-ragema_fixedpt-step-9576--libraryanalogfusion-v1-autopsy)

The signed R25 readout has the candidate-donor Morgan
Tanimoto, signed elemental differences, exact authorization,
direct and measured-loss modified cosine, matched-ion
count, signed precursor delta and adduct agreement. The
four aligned donors also supply direct, carrier-adjusted
shift and observed precursor-shift peak evidence. Readout
uses candidate-conditioned donor weights and context-relative
maxima over its rival anchors. Frozen e-m1 reads full
query/formula-relative summaries. The readout's stored
collision-energy coordinate is neutral because the sidecar
lacks comparable acquisition units.

Two incumbent signals are missing from the model input.
Raw Flash similarity drives retrieval and tail rank and
stays in the signed donor ledger. The packed donor tensor
carries recomputed cosine and modified cosine, which prevents
the readout from learning the original Flash weighting or
identifying the best Flash donor explicitly. It also receives
an exact authorization mask without separate literal
candidate–donor key equality. An unauthorized equal-key
rival can therefore enter the analog branch. The unfiltered
W1 donor ledger has 471 prefix and 237 tail such pairs,
including rivals. The paired W1 result withheld 234 measured
tail pairs after quarantine. The historic release comparison
measured +.039 NP C2 for corrected-key withholding.
[Candidate-own withholding record](2026-11-21_omni-full_c2-aware-analogue-read-results.md)

The frozen incumbent uses no standalone skeleton bit, no
DreaMS feature and no independent ModCos donor search.
The R25 readout uses modified cosine on the selected physical
slots. Writer ModCos/ModEnt consensus proposes different
structure keys, but merges peaks across acquisitions and
lacks a signed winning physical pair for this reader. The
archived DreaMS W1 export likewise lacks physical pair
bindings and verified fit exposure for a strict comparison.
A new physical donor source would need a matched retrieval
and guard check.

### Identical-slot weighting read

CPU 26060 used .93 scoped CPU-s and .19 GB scoped anon.
Exact MRR@25 uses the same measured slots, candidate-own
corrected-key masking and native candidate denominator.
The W1 rows below use the Flash-ranked donor tail. Its
four aligned donor selection used a separate full/cut
entropy scorer and is outside this isolated weight comparison.

| Cohort | Queries | Flash⁴ | ModCos⁴ | Query-wise oracle |
| --- | ---: | ---: | ---: | ---: |
| np500 | 500 | .33204 | .31874 | .34112 |
| H1 | 154 | .08844 | .08329 | .09254 |
| W1 exposure-qualified | 2,736 | .18907 | .18485 | .19629 |
| W1 pure-analog NP C2 | 49 | .18693 | .19405 | .19537 |
| W1 e180 C2 | 536 | .35823 | .34821 | .36467 |
| W1 NP C3 nonmember | 97 | .18206 | .18777 | .19068 |
| W1 pure-analog NP C3 nonmember | 34 | .08623 | .08486 | .08907 |

The direct Flash channel is a candidate for a paired
additive readout with modified cosine retained. A literal
corrected-key analog mask would match the incumbent's
candidate-local withholding while preserving authorized exact
evidence. The scalar read supports complementarity and
leaves the trained effect of both changes open. Neither
feature change is part of the matched width control.
[Per-panel audit](../../data/tmp/iso_rag_20261125/donor-signal-audit/audit.json)


## Native S2 count coverage

CPU 26068 streamed the two standard Stage 3 S2 donor cycles
and validation stream from the actual V4 groups. Against the
existing Omni V4 joint archive, epoch 0 lacks 7,031,178 of
13,409,496 unique candidate–scan counts. Epoch 1 lacks
7,043,566 of 13,430,428, and validation lacks 200,890 of 385,066.
The 43 s lease peaked at 2.58 GB anon and 2.84 GB inclusive.
The archive covers the backbone's own optimizer geometry.
A signed Stage 3 fit also needs a common exact S2 plan for
the comparison, using certified counted units after split
validation or counting its required residual pairs. The GPU
gate remains pending on 25996/25997 and 25982/26003/26004.
No GPU work was submitted in this arm.
[S2 coverage receipt](../../data/tmp/iso_rag_20261125/v4-preflight/s2-geometry.json)
