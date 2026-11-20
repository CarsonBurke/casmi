# De novo reach and admission, 2026-11-19

The archived series-held-out writer misses 564/688 keys with the formula supplied, including
157/171 NP-like keys. The serving writer reaches 310/353 artificially pool-absent Enveda-180
C3 keys with W1's inferred formula, yet its relative credit among hits is .443 RR@25. Those
measurements support different investments. Increase probability on new graph identities
for series-held-out chemistry. Improve competition between writes and catalogue keys where
the writer already reaches the truth. Public C3 needs both. NP-ex has one W1-pool-absent
example. Use the NP-like clean-z read and separately report NP-ex deletion controls with
same-formula rivals left intact. A deletion control cannot estimate real catalogue-absence
rates or natural NP writer reach. [D0](../../ABLATIONS.md#d0--natural-writer-reach-and-protected-admission-on-510-2026-11-19-completed-cpu)

## What the spectrum can supervise

At a known precursor formula, the experiment supplies weighted ion observations under specific
adducts and collision conditions. Shared and shifted ions can identify compositions of
connected substructures and relationships among them. Their occurrence, relative intensity
and recurrence across acquisitions depend on competing fragmentation routes. The observed
correspondence supports some distinctions between distant isomers. It may leave attachments
and stereochemistry ambiguous. Measured pair assignments by the writer score .97 below
Tanimoto .5 and .77 at or above .7 on clean pairs. K1's writer likelihood ratio has .668 RR on a forced-truth
formula bucket. K1's result falls to .055 among writer-selected rivals under forced insertion
(ABLATIONS, Line 2). That contrast matters more for training the writer than the full-bucket
headline. The rival's selection favours the writer's own errors. Train against such errors
and test matched wrong spectra to find out whether the model actually uses query information.
[Measured assignments](rethink-2026-11-20.md) · [One-model evidence](../one.md)

Exact peak support selects the true local chemical alternative by itself on .041 of Line 2c
contests, even when the rest of the molecule is given. Requiring a peak for every bond decision
would give many missed targets zero support. Use spectral evidence jointly across decisions
and keep uncertainty over unresolved continuations. Failed exact joins, GEMS moves and the
first graph writer constrain those implementations. A sampler with a truncated edit neighbourhood
inherits that neighbourhood's reach bound.

## Highest-priority route on natural series absence

First measure where the current writer assigns mass under its actual decoder law. Formula
masking can remove probability assigned to impossible continuations. Graph support is a sum
across disjoint trajectories to the same accepted identity. An unmasked score for one
serialization measures neither. D1 reconstructs the mask law in teacher-forced batches
and computes a lower bound on the identity mass from nine cached spellings. It compares
simple, non-training changes to the law. Its 50%-reach draw counts are upper
bounds for the full identity under the same law. A positive proxy would need a fresh natural-list test at equal decoded-token cost and equal
verifier calls. D1 measured .1053 known-path reach for the canonical path and .1082 across
nine paths. The actual formula mask changed median canonical NLL by .0012 nats. None of
the four sampling changes passed the follow-up gate. This makes a new objective more
promising than the tested decoding adjustments. The cached-path result alone gives no
estimate of the gain from a new objective. [D1](../../data/tmp/denovo_20261119/decoder_law.json)

The original representation bet was to train on the **mass of a graph under the actual proposal law**,
with spectrum-specific correction learned against competitors that the writer would emit.
D4 identifies measured spectral evidence that could inform the writer. Astra's archive
replay shows the cached traversal subset is insufficient to choose between objective changes
and spectral conditioning. The original design uses the writer as both an evidence reader and a generator,
compatible with the shared trunk and its cached graph and spectrum views. It differs from changing the mixture of
series-adjacent simulations or choosing local atom tokens with exact fragment support.

1. For one correct identity, reuse distinct cached traversals and sum their formula-masked
   sequence probabilities before taking the negative log. Distinct trajectories remain live
   alternatives until they reach the same metric identity. Use the same spellings for a graph
   under its measured and formula-only views. Compare against an equal-token ordinary CE
   control that draws from those same traversals. The lower bound trains the model to put
   probability on a real output, while random-spelling CE also rewards spreading mass according
   to a traversal distribution chosen by the preprocessing algorithm.
2. Train a separate evidence read of a partial or complete graph in the same trunk. Group
   out-of-fold writer proposals by metric key and keep their procurement blind. On measured
   same-formula pairs, compare the sum for both correct spectrum-to-graph assignments with
   the crossed assignments. This cancels additive candidate and query offsets. For naturally
   emitted negatives without a measured counterpart, use listwise supervision and a matched
   wrong-bag control with identical structures. A positive difference between correct and
   matched wrong bags is a test of query-conditioned evidence, even when a score separates
   measured structures from generated ones on both bags.
3. Give the generator the learnt evidence while it chooses what to retain from memory and
   what to build from the formula. Always keep an empty-start path. Prioritize atom groups,
   connected motifs and incompatible fragment routes as auxiliary prediction targets where
   they improve exact graph likelihood. Avoid requiring a literal donor, a fragment match,
   or a particular serialization. Test the graph-mass objective independently before adding
   partial-graph memory. If it gives no new keys, test whether whole-trajectory evidence from
   paired spectra predicts choices that per-token likelihood misses. A local edit model trained
   by the parallel editor effort is a complementary proposal control.

Hold out identities, close series, acquisitions and negative-generation models together.
Stratify by blind analogue proximity and by NP-likeness. Compare natural reach, conditional
judgement and all-query RR separately. Match the number of valid distinct candidates and the
verifier cost as well as raw decoder work. Score every competing proposal with the same
independent verifier, and include empty lists. The decisive read is additional exact keys
against a same-checkpoint decode restart and then additional RR with all new decoys present.
A forced positive helps diagnose the verifier. It earns zero recall or deployment credit.

## Admission

Keep the release as the comparator. Insertion requires two probabilities on a common scale:
the new key's probability of being true and that of each displaced incumbent key. The
generating score alone cannot substitute for the comparison, because the selection
distribution differs between origins. Train and evaluate on natural mixed-origin contests
against the strongest incumbent entries, with source/formula-held-out calibration and the
ranking team's placebo-spectrum checks. Report incumbent RR lost separately from novel
credit gained. The old lists are effectively full. Even perfect selection from the current
emissions earns at most +.00137 native-judge RR if all first 24 positions remain fixed. A larger
gain requires credible evidence to move a key higher, and incurs displacement risk on full lists.

Use a gain/loss surface over populations. For absence share h, mean novel credit gained g on
the absent cell, and mean incumbent credit lost d on the present cell, the two-term break-even
condition is h > d / (g + d) when the remaining changes are zero. This is decision sensitivity.
The public anchors admit absence from .002 to .451 under one bounded reweighting exercise.
The .32 loss-budget point estimate is unsuitable as a fixed training mixture or for translating
a local score delta to the hidden leaderboard. [Support bounds](../../data/tmp/toys_20261119/astra/challenge_mix/RESULT.md)

## Population sensitivity and the next completion test

Astra owns the issuer and cross-fitted admission. D0 is a historical replay. Use the
issuer implemented on kinetics-readahead in `f316e3f`. Build one roster per query with
`build_roster`. Collapse external draws by competition key and remove keys already in
the release. Give the remaining rows virtual ranks greater than max(25, list length),
canonical c2 q, frozen F summed over the actual spectral bag, and null c2 sampling
rank unless observed. Pass the untouched .510 order as `old_order` to `admission`
for the trace and `serve_query` for the issued first 25 keys. Abstention reproduces
the full original order, including short lists. Record the action, key and one-based
ranks, expected RR change, head and write probabilities, and protection flag. Reused
archive queries use their held-source fit. For external queries, read
`future_queries` from the selected issuer JSON (`emitter_evaluate.json` for the
frozen primary and `aprime_evaluate.json` for the predeclared secondary).
Pass its `final.coef`, `gate` and `threshold` through the issuer API. Freeze the
selection before opening the overlay outcomes and check it on independent data
under a fixed proposal and verifier-call budget.

On the historical .510 c2-origin roster, the primary missed its native-judge
gate at −.00021 [−.00325, +.00317]. The predeclared A′ secondary scored +.00108
[−.00165, +.00460] on the native judge and +.00813 under uniform weights.
The matched one-promotion oracle gained +.02131 native judge with known truth,
or +.00836 with rank one held fixed. These bounds cover movable, release-admitted
c2 writes. The native interval includes zero for each fit. Keep the primary
and secondary separate on the prospective writer overlay. The earlier hard-head
replay lost .0246 native-judge RR against .510.
[Issuer contract](../../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/CONTRACT.md) ·
[Primary and oracle](../../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/RESULT.md) ·
[A′ secondary](../../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/APRIME.md) ·
[Hard-head outcomes](../../data/tmp/toys_20261119/astra/challenge_f0_placement/head_lock/outcomes.json)

D2 shows why the choice depends on both chemistry and achievable rank. At assumed absent
share .32, crediting every fixed-formula new identity at rank five gives at most +.0053
headline on an entirely Enveda-180-like absence population or +.0525 on an entirely
clean-z-like one. The rank-one headroom of a judge working only on reached keys is .489
and .095 per absent query respectively. Comparing equal captured fractions of each
rank-one bound, generation wins at a clean-like mixture share above .360. Comparing
rank-five additions to rank-one judgement raises the crossing to .873.
[Population grid](../../data/tmp/denovo_20261119/headroom.json)

D3 puts series retention on the same model and formula regime. On ten shared source,
NP-likeness, spectrum-count and size cells, A reaches .099 on clean z and .428 on clean
z_mate. The raw .180 versus .675 difference includes population selection. Standardization
covers about 79% of each cohort and still leaves a .329 reach gap. This motivates
measuring actual series and catalogue availability in a fresh labelled panel. Use one
frozen writer and shortlist, the same formula alternatives and acquisition eligibility,
and stratify by verified catalogue absence, available half-core series and analogue
distance. Include both artificial e180 deletions and independently acquired, genuinely
absent measured natural products. The fresh panel needs identity and spectrum-copy audits
before use. Astra's frozen GNPS2 Direct Gold HRMS cohort retained two structures, both
catalogued. It supplies no verified catalogue-absent examples for this comparison.
[Fixed-writer comparison](../../data/tmp/denovo_20261119/series_reach.json) ·
[GNPS2 cohort](../../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/gnps2_direct_gold/RESULT.md)

A labelled validation panel estimates the response of each regime. Private proportions
remain unidentified. The 24-anchor transport sensitivity, at fourfold source leverage,
allows .097–.395 W1 full-pool absence and .091–.365 joint C3 absence. These are feasible
ranges conditional on the transport assumptions. The clean-z and Enveda-180 C3 response
curves should be evaluated across this range. Submit to Kaggle on a credible gain.
[24-anchor sensitivity](../../data/tmp/toys_20261119/astra/challenge_f0_placement/mix24/RESULT.md)

For the next generation mechanism, test whether a **blindly chosen retained subgraph**
leaves a learnable completion task. On 100 old misses, the closest of A's first 32 writes
had a witnessed coupling within 6 edited bond entries on 37 and within 12 on 67. Truth
guided the atom alignment, so these are structural existence witnesses. Given both true
pieces, A's attachment RR moves from .477 on matched wrong bags to .739 on the true bag.
This justifies an experiment that combines compatible frozen regions with spectral decoding.
[Examples and distance method](../../data/tmp/aligned_20261116/agents/basin/DESIGN.md) ·
[Attachment experiment, job 21634](../../ABLATIONS.md)

1. Freeze starts from the writer and memory, then propose a fixed budget of retained
   subgraphs at different sizes. Use the same region-selection algorithm on the matched
   wrong-spectrum control. Test support with cached graph arrays after committing each
   mask. A supported candidate must embed every retained labelled atom and bond in the
   target and respect the remaining formula. Track any incomplete search as unresolved.
   Report support of truly constrained masks and the empty-start arm independently. The
   empty graph has universal structural support and provides the ordinary decoder control.
2. Test the correct versus formula/acquisition-matched wrong and formula-only bags on
   the same blind starts and masks. Hold out complete series and use the same naturally
   reachable alternatives for the evidence read. The learned completion may introduce
   edges and ring closures within the unresolved region. It can generate a missing
   connecting graph and avoids the hard two-piece join restriction.
3. Compare new exact keys to a second same-checkpoint empty-start draw at equal decoded
   token and verifier cost. Count all query rows and isolate genuinely incremental keys.
   For a +.02 headline at assumed absence weight .32 and .6 average RR per new hit, the
   generator needs 10.4 percentage points of additional absent-query reach before
   displacement. On clean z that is 12.7% of old misses. At 37% blind-mask compatibility
   it would require solving roughly one third of compatible misses. Use measured blind
   compatibility and same-mask spectral gains to choose whether to train at wider scale.

## D4 revision to the training decision

D4 puts 227/402 low-training-similarity misses in F's top 25, including 107 first.
The nearer cell is 95/162 and 65 first. F retains a substantial own-spectrum advantage
over T-C donors on the distant cell. The case for transferring spectral evidence is
strongest on distant other chemistry. On NP-like misses F top-25 coverage is 67/157
and the matched donor contrast is smaller. Among F-first misses against A's first emitted
key, distant truths trail in both canonical formula-only and PMI margins. Nearer
truths have positive median PMI and a much larger negative formula-only margin. This
supports a separate retained-scaffold hypothesis particularly for the long-path group.
[D4 rows and controls](../../data/tmp/denovo_20261119/probability_wall.json)

The first training arm is a spectrum-dependent **continuation value** on writer A.
Keep the writer frozen and learn the extra evidence available from F-type fragment
interactions for completed graphs that share a decoder prefix. For a prefix, the
target is the log mean of exponentiated, tempered terminal evidence over its existing
continuation distribution. Natural sampled tails can estimate this expectation when
prefixes have repeated continuations. Use paired true-minus-matched-wrong spectrum
interactions on fixed rival graphs to learn query-specific evidence and supervise
teacher-forced positive trajectories separately from those sampled tails. A continuation value at the
child shifts its base token logit; within the same parent, normalization removes the
shared parent value. The head supplies the first mechanism's signal during decoding
without scoring complete F lattices at each step. Keep the formula/validity mask
and shared cached evidence states. Include natural writer rivals, measured positive
trajectories and a spectrum-blind control. Exact graph reach on a fresh matched decode
against a same-checkpoint restart decides whether the head is useful. Train series-disjoint
and select without the D4 targets. The physics line owns the fragment evidence interface;
the generation line owns how it changes proposals. Astra supplies admission.

**Decision before fit.** Reuse T-C scalars wherever both readers can use the identical
physical drawings and acquisition rows. Freeze one true key and up to four emitted
rivals per query (A first, F best where cached, and prespecified native-rank samples).
Map corpus acquisition rows to A's wpack2 rows, exclude copy groups and reused
donors, and report strict library/domain/adduct/CE support. Compare the two readers'
truth–rival score interaction between true and wrong bags. Proceed with F supervision
where F has surplus query-specific separation over A. A strong writer interaction
paired with a bad formula-only margin favors the blind retained-scaffold experiment.
Run the numerical replay on identical sampled paths if collecting fresh draws.
Astra's path-mass audit found 124 archive hits against 74.4 expected from nine paths.
Among 531 targets with cached P512 at most .01, the archive found 11 against .262
expected. Sampled mass exceeds cached mass by more than one nat on 21 original hits.
The cached subset understates reach on these cells, and the historical archive discarded
the tokens needed to distinguish alternate mass from numerical implementation differences.
[Independent mass audit](../../data/tmp/toys_20261119/astra/challenge_decoder_mass/RESULT.md)

**Cost before scheduling.** There are at most 470 donor-supported T-C bags. A five-graph,
two-view read costs at most 4,700 canonical sequences, about 260,000 decoder tokens and
940 bag encodes. The dense decoder minimum is about 15T operations (about .22 GPU-s
at 70 TFLOP/s), plus attention and encodes. D1 implies a preliminary 12–40 s read budget
including transfers, with 1.5–2.3 GiB host RSS and .8–1.3 GiB allocated GPU. Actual scoring
support and F-cache overlap must be counted before this run.

For a first full adapter fit, budget up to 8,192 eligible measured training bags, a
true key and one frozen emitted rival, and two acquisition views at 60 tokens each.
That is at most 1.97M decoder tokens. Cache one set of projected 64-wide BF16 states
and base logits for every used position. Their packed payload is about .43 GiB plus
metadata. The existing decoder needs about 115T dense operations (1.64 GPU-s analytic
compute floor, same throughput assumption). Eight passes over a 64-by-52 output
head with backward need about .32T operations, plus the actual losses, normalization
and weight updates. Compare to D1's measured 36 s for .716M tokens. Preliminary
stage budget 100–200 GPU-s to produce frozen states and 5–30 GPU-s for head fitting
and evaluation, with 25 CPU-s for metadata, packing and reporting. A packed microbatch
with one resident state/score cache needs about .7 GiB allocated above resident weights;
provisional host RSS 2.2 GiB. F scoring, any new trajectory collection and end-to-end
natural decoder evaluations are separate work items. Scope them from measured cache
coverage and present the full cost before queueing the fit. Neither the crossed read
nor training was queued in D4.

## T-D · F-selected full-model prefixes

Run the FRIGID audit proposal at 512 extra draws under three policies: a fresh A restart,
A-selected archived prefixes and F-selected archived prefixes. Freeze 100 clean-z NP-like
and 100 other archive misses; use the original true formula and acquired bags. Give each
of eight distinct stems 64 draws where possible. Both selectors use the same finite-F,
spellable roster and the same blind stem length for each query. Copy one prefix KV state
into its draw lanes. Record actual paid and live sequence positions. Decode with the
registered graph RNG, which makes the restart a contemporary control for both guided
arms. The original archived batches used an earlier RNG implementation.

After generation, count natural exact keys and keep at most 32 incremental keys per
arm. F scores compete with the same full catalogue bucket and archived A writes.
This answer-only cohort has no incumbent truth loss by construction. The endpoint
cannot price displacement on the mixed production lists. Using f0 for both parent
selection and final scoring also couples those two steps. An exact-key reach change is
independent of that final score. An improvement over the restart and A-selected prefix
is evidence for steering. A failure narrows the literal-prefix mechanism while leaving
partial-graph completion and fragment-conditioned generation open. [Frozen protocol and costs](../../data/tmp/td_20261119/PREDICTIONS.md)

The completed test reached four new identities with F prefixes, four with unrestricted
restart and two with A prefixes. The common cap retained three, one and zero respectively.
F-prefix gains were confined to non-NP queries. F-prefix RR .00342 trailed restart .00500,
while costing .697 times its decoder lane-steps after the archived F scores were supplied.
The ≥5 retained-extra gate failed. The next candidate for the physics interface is an
evidence-conditioned decoder or completion mask that can change the encoding of a retained
graph. F's score of the whole parent provides too weak a basis for choosing a fixed lexical
stem in this experiment. [Paired outcomes](../../data/tmp/td_20261119/evaluation.json)

## D5 revision after the cached graph assay

At 40% connected removal, the 200 T-D misses gave 39 strict matches for F-selected
parents and 23 for A, including 14 and 12 NP-like matches respectively. These results
fail the .38 pooled and .30 NP-like advancement gate. Relaxing bond orders, charges,
hydrogens and attachment constraints gave 79 and 67 matches. That leaves softer
topology features open. Advance the paired own/donor evidence test for continuation
values first. A tested hard mask can take credit only on compatible targets. After
reweighting NP-like queries, F's strict compatibility is .219 among clean-z old misses.
At rank five, full compatible-miss conversion, and no displacement, the fourfold
mix24 sensitivity gives +.0035 to +.0142 gross for the pure clean-z-like response.
The earlier fixed-formula Enveda-180 C3 reach ceiling gives +.0016 to +.0065 under
the same rank and admission assumptions. Evaluate after Astra's existing issuer
and preserve the uncertainty in the private mix.
[D5 outcomes](../../data/tmp/partial_graph_20261119/result.json)

## D7 parity on the matched archive-gap canonical paths

The archive stores a sum of distinct sampled path probabilities by drawing, and the
D1 estimate sums nine fixed paths. A matching canonical drawing leaves token overlap
unknown. On the 18 such archive-gap cases, fixed D1 canonical paths give a maximum
incremental-to-teacher gap of .000029 nat in CPU FP32 and .493 nat in CPU BF16. Formula
mask gains are below .001 nat and EOS scores agree. The exact-token replay leaves
historical compiled CUDA differences open. Judge the graph-marginal objective on
full same-path replay and ultimately on new exact-key reach.
[D7 results](../../data/tmp/denovo_parity_20261119/result.json)

## F-readable steering after D7

The T-D overlap with the frozen F-readable group shows that hard prefixes can
move a few keys into the top 25. It also shows unchanged raw reach and lower RR
than the matched restart in the overlap. The next cheap test uses shrinkage-based
continuation values from all archived writes and keeps every baseline-legal token.
Its held-out high-versus-low F trial reaches .612 concordance overall and .622
on the 322-readable cell. The guide uses terminal F and can inherit structural
selection effects. Natural exact-key results decide its value.
[Paired plan](../../data/tmp/denovo_steer_20261119/PREDICTIONS.md)

The integrated proposal path should use query-level peak states at generation.
Physics currently exports drawing-dependent per-scan and per-peak features. Those
are targets for distillation or inputs cached for retrieved complete candidate
drawings. For novelty, supervise the prefix decoder on measured true and emitted
rival completions with those per-peak features as a training-time teacher. Use
the same terminal drawings with matched donor and own bags to isolate the spectral
part of the evidence. At decoding time condition on the current prefix hidden
state and the existing query peak latents, and output a soft value per next action.
This permits new subgraphs and ring closures. Compare the integrated head, archived
guide and fresh A at equal output and F budgets, with a matched-donor ablation.
The generation line owns proposals and uses Astra's frozen issuer for mixed-list
evaluation. The physics line owns fragment features and their physical alignment.

## Fixed-graph gate and division of work

On D10's strict support, F gains .330 in truth preference on its own scan bags
against matched wrong bags. A loses .038 on the same physical pairs and exact
drawings. The surplus is .367 [.271,.464] overall and .420 on 119 F-readable
misses. T-C's candidate selection and five NP-like queries limit transport.
Use the guarded signed native c2 side for a value-head warm start and preserve D10
formula groups. There are 125 formula-disjoint fit bags and 500 branch pairs after
excluding the three shared formulas. Physics owns completed-drawing features and
their scan binding with c2-rank. Generation owns A's natural trajectories and
prefix residual. Start with scalar completed-graph own/donor targets; train a
small residual per possible next action and use natural A trajectories for prefix
occupancy. Keep the native vs shuffled spectrum control and matched A restart.
[Crossed results](../../data/tmp/denovo_crossed_20261120/result.json) ·
[Value protocol](../../data/tmp/denovo_value_20261120/PREDICTIONS.md)

## Sealed CASMI 2022 writer gate

Evaluate new writer arms in Astra's paired 156-bag natural and exact catalogue-deleted
views. The 154 initially catalogue-present bags measure the intervention. The two
already-absent bags are equality controls under matched inputs and RNG. Each view gets
its own native formula selection and complete .510 baseline. Use 512 matched raw draws
per query per generator arm, the frozen placement fit, and the same capped verification
and admission budgets. Evaluate each policy on the same physical proposal batch.
Report exact generation and issued recall, RR@25 and displacement, including zero and
unsupported rows, and audit equality of inputs and outputs on both controls.

The trusted harness removes every physical row carrying the sealed competition key
before search, formula selection, neighbour retrieval, memory softmax or truncation,
including cross-formula aliases and contributions to aggregates. The blind inference
process receives only the allowed views and bags. The historical C3 filter is scoped
to its original cohort. Regenerated exact hits remain eligible with blinded lineage
and separate evidence. The approved frozen checkpoint weights can be shared; each
query-specific retrieval, edited parent, feature or guide is bound to its view. T-D
and D9 historical ranked rival archives are unqualified inputs for this tier. The
first eligible use of either mechanism needs its guide rebuilt inside each allowed
view, with independently logged proposal lineage.

Before queueing, have Astra verify full active-provider coverage, aliases, backfill
and control equality, and price actual physical requests. A two-view, two-generator
case at the frozen cap uses 319,488 raw trajectories before any physical cache reuse.
The two W1 reruns and matched scoring need their own measured prices. The exact
intervention and the historical 524-query far-C3 head metric have separate baselines.
[Sealed rule](../../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/catalogue_deleted/RULE.md) ·
[Trusted-harness integration](../../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/catalogue_deleted/INTEGRATION.md)

## Edit reach and insertion decision (2026-11-20)

On the 96 far C3 truths absent from the full .510 roster, blind
two-wave edits reached 22, released c2 reached 12 and their union
reached 29. The union reached 44 of all 138 C3 roster misses. Under
independent F0 ranking against masked W1 stock, the far union placed
17 truths in the top 25 compared with 9 for the writer, and raised
gross native RR contribution from .002103 to .006986.

The fixed Astra slot-2 rule did not transfer that gain to .510.
Seven absent C3 truths entered the top 25, yielding +.002019 gross
native RR. Present-truth losses consumed .003111, for net −.001092
with paired 95% interval [−.003611, +.002018]. The rule preserved every
rank-one truth and evicted two rank-25 truths. This closes the tested
insertion design. The edit proposal result remains available as
evidence for candidate generation.
[D24 and D25 ablations](../../ABLATIONS.md#d24--two-wave-edit-reach-on-exact-c3-510-misses-2026-11-20) ·
[Paired replay](../../data/tmp/denovo_edit_net_20261120/issue.json).
