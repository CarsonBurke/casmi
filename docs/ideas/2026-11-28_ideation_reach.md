# Reaching PubChem-absent truths

Prioritize open generation conditioned on spectral evidence over a library of whole-structure edits. Keep the MassSpecGym structure supplement as a separate admission and ranking test. Exact tailoring from the admitted NP prior recovers one clean V5 miss out of 193. Even a perfect ranker would gain about .001 board MRR from that witness rate.

## What the unreached structures look like

The census joins the 204 z_np truths and 739 donor-disjoint W1 C3 truths to the 320,401 spellable rows in the signed measured-free NP prior. The prior vetoed exact keys, acquisition copies and shared nonempty Murcko scaffolds. The ≤6-edit rule applies to certified retrieved donor slots. For example, the separate 410-query W1 cohort has no certified close donor in that context, yet a different donor in the NP prior can be close. W1 C3 includes simulated native-catalogue removal. The 416 below are the C3 misses on the archived Stage 2 OOF parent. [Admission and cohorts](../experiments/2026-11-28_np-denovo_formula-only-roles.md) · [W1 shelf decomposition](../experiments/2026-11-28_ranker-union_c3-reach-vs-order.md)

| Truths | n | Nearest Morgan Tanimoto, median | Median graph-distance bounds within top four Morgan donors | Witnessed within 4 / 6 / 8 / 12 / 20 graph edits | All four certified >6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| z_np | 204 | .440 | 22–30 | 1 / 2 / 7 / 20 / 53 | 188 |
| z_np V5 K48 misses | 193 | .442 | 22–30 | 1 / 2 / 7 / 20 / 50 | 177 |
| W1 C3 | 739 | .443 | 15–20 | 63 / 99 / 137 / 194 / 388 | 597 |
| W1 C3 parent misses | 416 | .395 | 16–22 | 9 / 18 / 29 / 57 / 184 | 381 |
| W1 far-donor cohort | 410 | .457 | 15–20 | 41 / 65 / 87 / 117 / 209 | 326 |

Graph distance charges unmatched heavy atoms and changed bonds, hydrogen counts and charge labels after element-preserving alignment. The top-four bounds apply to the nearest of the four inspected graphs. Upper witnesses bound the distance to the whole roster from above. The complete ≤6 frontier over all 320,401 admitted drawings gives 5 verified near, 161 certified far and 27 unresolved for V5 K48 z_np misses. Beyond both V5 and MSG those counts are 3 / 150 / 21. W1 historical parent misses give 31 / 326 / 59. Distances are exact for four near z_np and 19 near W1 misses, and interval-censored elsewhere. All categorical survivors were visited. A bounded per-pair exact solver leaves some global intervals open at six. Morgan rank does not order this distance. These counts use the labelled truth and measure geometry only. [Complete frontier](../experiments/2026-11-28_ideate-reach_admitted-complete-frontier.md) · [Distance and tailoring record](../experiments/2026-11-28_ideate-reach_admitted-np-support.md)

The z_np V5 misses include 68 nitrogen-ring, 36 long aliphatic-chain, 18 catechol, nine steroid-like, three exact menu glycoside and one chromone-scaffold matches. The W1 parent misses include 343 nitrogen-ring and five menu glycoside matches. These are overlapping structural motifs. Nitrogen in a ring does not establish alkaloid biosynthesis, and a hydrocarbon chain can occur in many families. W1's nitrogen-ring skew is a transfer risk. Shared nonempty Murcko scaffolds are outside the admitted prior by construction, so the scaffold comparison tests what remains after enforcing family transfer.

The 193 z_np Writer misses have 148 and 155 correct formulas in the archived five- and ten-formula menus. On 192 with usable spectra, the signed two-cut, Forward-v4 and full monoisotopic lattice explain 54.44%, 78.17% and 90.74% of TIC. W1 C3 parent misses report 73.70%, 87.85% and 93.89% respectively. Formula determines the elemental box, and related fragment masses can shrink its uncertainty. Many isomers can occupy the same box and explain the same masses. Reach requires the right attachment and bond arrangement. [Formula controls](../experiments/2026-11-25_c3-iterate_formula-loss-graph.md) · [Physics definitions](../experiments/2026-11-28_lead_ceiling-audit.md)

## 1. Generate the graph from competing fragment hypotheses

Represent each reproducible product-ion relationship as evidence over alternative subgraphs and elemental assignments. Score consistency where hypotheses overlap, and let the same spectrum compete over formula, attachment and unobserved bonds. Use admitted structures for fragment proposals and a chemistry prior. Reserve probability for graphs without an admitted exact fragment. Whole-graph generation can express all structures in the representation, including unseen scaffolds. NP-only pretraining can improve the prior independently of this spectral mechanism, so read the ongoing matched-dose arms before attributing any gain to new conditioning. [Design](fragment-posterior-graph-completion.md) · [NP prior-dose experiment](../experiments/2026-11-28_np-denovo_prior-dose.md)

**Reach curve and size.** Clean V5 reaches 3 / 6 / 10 / 11 at K8/16/32/48 on z_np and 183 / 208 / 228 / 249 on the certified 410-query W1 subset. Matching those offer and attempt budgets, set a conditional development target of 10–18% at K16 and 18–30% at K48 on z_np. This is a design forecast. A 12–23 pp disjoint K48 increment with mean issued RR .45–.50 gives +.011–.031 board MRR at .20–.27 absent weight, before displacement. At mean RR .45, +.02 requires 34–46 net additional truths per 204, about a quarter of the 148 correctly formula-routed V5 misses. Subjective probability of +.02 is **20%**. For scale, +.02 from W1 C3 alone would require +.0513 C3 MRR at .39 weight. C1 .16 and C2 .45 get zero credit in these scenarios.

**Cheapest deciding test.** On signed candidates already carrying fragment evidence, freeze equal formula lanes and same-formula structural decoys. Score overlapping product-ion hypotheses against the actual and matched foreign spectra, with a formula-only control. Hold out scaffold families, count missing features as failures, and score only hypotheses that can enter the candidate slate blind. Budget 40–120 CPU-s, analytical floor ~20 CPU-s for projected peak and candidate rows plus comparisons, under 1.5 GiB anon. Advance only if the paired lower interval for spectral localization is positive and a frozen proposal reorder finds ≥10 additional unique truths at the same K48 budget. A later serving read must reach the +.02 arithmetic with the actual paired RR and losses. Kill the conditioning mechanism if the right spectra cannot beat both controls on the fixed rivals.

**Red team.** The direct product-ion lookup found an exact core for 3/180 historical z_np misses. Bounded two-fragment assembly moved unranked reach from 12 to 15/204 and fixed ranking moved −.00007 MRR. A repair bridge preserved wrong seeds and recovered 0/55 exact W1 truths in its conditional slice. The new bet is joint, soft inference among alternative subgraphs with an unanchored branch. Truth-derived fragments, fixed correct formula, unusually easy decoys or close-training copies could manufacture the gain. The test must preserve the same candidate and formula lanes across spectral controls. [Product-ion assay](../experiments/2026-11-26_codex-subspec-np_product-ion.md) · [Fragment crossover](../experiments/2026-11-24_c3-evolve_fragment-complement-selection.md) · [Bridge repair](../experiments/2026-11-28_specworld_gen-v5-combined-repair.md)

## 2. Add independently eligible structure-only sources

A mass-indexed union recovers missing exact structures with low candidate load. The signed MassSpecGym 10 ppm list supplies 431 distinct nominations. Ordered by absolute ppm error and then metric key, it reaches 11 / 17 / 19 / 20 z_np truths at K1/4/8/16. The increment over clean V5 K48 is 11 / 16 / 18 / 19. K16 adds 9.31 pp [5.13, 14.29], family-bootstrap 95% CI, and the union is 30/204. Expanded-source exact membership gives 23 additional keys over the clean Writer before mass filtering or ranking. The broader catalogue census attributes all 20 measured-window increments over native plus variants to MassSpecGym. NPAtlas, LOTUS and HMDB contribute no incremental exact z_np keys on that comparison. [Blind source tape](../experiments/2026-11-25_foundations_msg-structure-audit.md) · [Open catalogue](../experiments/2026-11-25_c3-iterate_open-catalogue.md)

**Size.** Nineteen additional exact keys imply +.019–.025 at perfect RR, or +.009–.013 at .50 RR, before displacement and release-level overlap. At .27 absent weight, the mean RR would need to exceed .79 to move the board by +.02. Subjective probability of +.02 is **5%**. This is a coverage supplement with a catalogue ceiling.

**Cheapest deciding test.** Intersect the 431 frozen nominations with incumbent execution scores and keys, check source provenance and exact/copy exposure, and score the paired issued subset where there is complete quality-qualified support. Budget 5–30 CPU-s, floor ~2 CPU-s for the indexed joins, under .6 GiB anon. Keep separate the identities now present in an inference catalogue and any claim about genuine absence. Drop the lane if its independent exact-key increment is under 10/204 or its paired issuance delta is nonpositive. Score any uncovered nominees before claiming the full release delta.

**Red team.** MassSpecGym has large overlap with W1 NP nonmember identities and can shift class definitions. A visible exact structure in approved metadata only qualifies as retrieval if no held labels, acquisition copies or derived training weights were used. The clean Writer is a control for overlap and differs from the actual v7-fix portfolio. W1's masked native key recovery cannot validate a new source's gain on genuinely absent molecules.

## 3. Keep biosynthetic edits as a minor specialist

Generate legal products of admitted donors using group and site priors. The full roster reverse witness at one and two forward additions reaches **1 / 1 of 204 z_np** and **13 / 23 of 739 W1 C3**, with **0 / 0 of 416** W1 parent misses. Forward confirmation from the admitted drawing recovers the only z_np key through methoxylation or hydroxylation followed by methylation. It lies outside both V5 and MassSpecGym. No glycosylation, acylation or prenylation witness reaches z_np under this menu, despite detectable detachable groups in the truths. W1 paths include hexose/deoxyhexose, methyl, methoxy and hydroxyl additions, one acetyl-containing two-step route, and no prenyl witness. This audit covers one or two additions of named groups. Removals, swaps, C/N glycosides beyond the implemented grammar and novel biosynthetic chemistry remain outside it. [Operation ledger and replay](../experiments/2026-11-28_ideate-reach_admitted-np-support.md)

**Size.** The z_np curve has .49% incremental support at both depths (Wilson 95% CI .09–2.72%). Its perfect-order board ceiling at the observed rate is +.0010–.0013. Subjective probability of +.02 for this route on this donor roster is **<1%**. The wider archived K8 same-formula catalogue/spectral search reaches 27 / 43 at one/two edits. Its donors differ, and formula-neutral graph switches dominate one-step evidence from the separate edit-proposer census. That ceiling motivates graph repairs where independently found isomers are close. It gives little evidence for added biosynthetic groups on the strict prior. [Earlier edit tests](../experiments/2026-11-24_c3-search_exact-tailoring-audit.md) · [Menu growth and candidate load](../experiments/2026-11-21_gen_biosynthetic-edit-arm-on-clean-z-np.md)

**Cheapest deciding test.** If a separately eligible source changes scaffold supply, first run the same reverse lookup and report incremental exact witnesses after V5 and MassSpecGym, then test K16/K48 blind nomination. The witness-only pass needs ~30–90 CPU-s (floor ~15 CPU-s excluding the unrelated nearest-neighbour census), under 1.5 GiB anon. Stop broad enumeration unless a new source gives at least 20 disjoint witnesses on z_np at depth two. That gives a credible specialist subset and still needs materially better coverage or near-perfect ordering for +.02.

**Red team.** The Murcko veto deliberately removes exactly the series that make late tailoring cheap. The best challenge to this result is a lawful donor source with new whole cores and the same held-key and copy guarantees. Feeding reverse-derived donors or the correct formula into blind routing would overstate reach. A neutral loss by itself leaves the attachment site, linkage and many ring assignments unresolved.

## Second pass · Product-ion signal after formula routing

The matched foreign control still loses 7 formula successes on the 123 z_np bags that miss both V5 K48 and MassSpecGym and have a matched view. The paired difference is +5.69 pp [1.48, 10.57]. With the correct formula already in the five slots, the 131 residual bags yield two exact spectral top-five cores, two disjoint mass-only cores and only one spectral one-cut witness. The paired spectral core advantage is 0 pp [−2.75, +3.15]. Even a perfect judge could turn two extra exact graph hypotheses into only +.0020–.0026 board MRR at the stated absent weight. A mandatory exact measured core fails the coverage requirement. [Matched localization challenge](../experiments/2026-11-28_ideate-reach_fragment-localization-challenge.md)

Open generation remains first. Revise the probability of this **specific fragment-conditioned mechanism** delivering +.02 from 20% to **10%**. Its distinctive promise depends on multiple individually ambiguous product ions localizing the same bond arrangement. The archive shows formula signal at that operating point and does not establish graph-local signal. Register the cheapest comparison as fixed-formula same-family decoys against the same stored exact-key truths. Match fragment support and formula across rivals, then use matched foreign spectra and within-formula product-ion label reassignment. A positive paired localization interval advances the mechanism to the blinded K48 ordering gate. A null at decision-grade precision sends effort back to the independently measured NP-prior generation result.

## Rank 2 provenance challenge · shared public sources

MassSpecGym v1/v1.5 is on the project allowlist. The source records qualify the neutral
drawings and formulas for catalogue analysis. Acquisition lineage and copy status are
unresolved for the released spectra, and this task excludes third-party pretrained weights.
The z_np constructor does not select on MSG membership. It selects previously measured
corpus molecules, many from GNPS, which also supplies MSG.

The 19 clean-V5 incremental keys are concentrated in GNPS-only queries (18/150). The other
is Spectraverse-only (1/44). The timsTOF Enveda-180 slice is 0/4, and the separate W1
native-index-absent census is 0/22, mostly e180. Fourteen of the 19 keys are in MSG's official
train fold. Shared public-library coverage can account for the observed enrichment, and
there is no independent rate estimate for hidden PubChem-absent timsTOF targets. If only
half have GNPS-like coverage and the rest have zero, the board scenario shrinks to
+.006–.008 at .50 mean RR before losses. Zero remains plausible. Keep the source as a
cheap paired-replay candidate. Hold deployment and board credit until an independent
source-matched read shows coverage and net issuance gains.
[Provenance and transport record](../experiments/2026-11-28_ideate-reach_msg-provenance-transfer.md)

### Fixed-shelf check from np-denovo

At K16 with 128 attempts, clean V5 reaches 6/204 z_np truths versus 4.85 expected
from formula-route order with ties uniform within each route. The paired gain is
+0.56 pp [−0.52, +1.76]. In the 131 correctly top-five-routed V5/MSG misses, 122
actually have the truth formula among V5's three routes. Only two corresponding
exact keys occur anywhere on the 128-attempt shelf, both below K16. The
512-attempt shelf for those same 131 contains zero. Each prefix gets its own
support bound. Reranking the 512-attempt shelf cannot recover these misses.

The fixed-shelf control uses the observed spectrum's formula route priority
and its proposed candidates in both arms. The archive lacks same-key foreign
and fragment-label scores. The whole-evidence shuffle changes donors and draws,
so its result will speak to generation under that joint perturbation. Conditional
graph localization still requires scoring identical same-formula candidates under
matched foreign acquisitions and a fragment-label control.
[Fixed-shelf read](../experiments/2026-11-28_np-denovo_prior-dose.md#2026-11-28--fixed-shelf-localization-read)

## Continuous ideation · First cycle

Four hypotheses from the failed anchor, edit and fixed-shelf reads:

1. **Allocate draws by graph topology.** A formula has a total degree of unsaturation, while
   cycle count and the multiple bonds can vary. Writer draws may spend many keys in the same
   topology. Decide using ring-count coverage conditional on the exact formula and a formula-only
   NP prior. A missing ring class measures an opportunity to generate that class.
2. **Use carrier changes as observations.** The relative m/z of ions across protonated and
   sodiated acquisitions says where the carrier stays. This could constrain fragments without
   requiring an exact library anchor. First count independent residual bags with usable carrier
   contrasts, then measure peak pairing against matched foreign acquisitions.
3. **Infer a shared scaffold among unknowns.** A set of related unlabelled queries could jointly
   identify a scaffold even if none has been decoded correctly. This differs from propagating
   an issued answer. Test whether blind same-series spectral edges survive on both-missing
   bags and validate shared cores and reaction deltas only after the edge freeze.
4. **Treat persistent unexplained peaks as evidence.** A subformula-compatible ion outside a
   truth's cut grammar may be a repeatable rearrangement signature. Deduplicate across
   libraries and compare recurrence in compatible acquisitions against shifted-mass
   controls. Recurrent ions can support soft subgraphs when a library lacks the exact core.

Select topology allocation first at a subjective .02 upside × 20% conditional probability,
with one projected formula/key join and linear SMILES text scans. The other ideas require
checks on physical acquisition or cross-query support even to estimate their scope.

**Cycle 1 result.** The truth ring count is already represented on 144/152 well-filled z_np
V5 misses, versus 117/121 far-donor W1 misses. The K48 z_np shelf has only eight
correctly formulated misses without its ring class. The earlier 30% prediction was too
optimistic. The prediction of a Writer modal advantage was conservative (+40.16 pp
over the formula-only NP mode on the common 127 queries), and the W1 direction held.
At perfect ranking the eight missing classes would add +.0078–.0106 on the board.
Reduce the probability of +.01 from standalone ring quotas to below 5%. The failure
locus is the coarse objective. Finer topology within a common ring count remains open.
[Cycle 1 measurement](../experiments/2026-11-28_ideate-reach_formula-topology.md)

**Cycle 2 hypothesis.** Raw draws are nested and issued keys are independently score-capped.
Protecting useful earlier draws and allocating across graph modes could retain scarce exact
keys. This interacts with topology diversity because redundancy can hide an already drawn
mode. The two small-prefix truths absent from the higher-budget shelf motivate measuring
raw support before prescribing a new generator. Start with a +.01 upside at 10%.
[Raw draw prediction](../experiments/2026-11-28_ideate-reach_raw-draw-frontier.md)

Three other cycle-2 hypotheses stay provisional. Allocate attempts by measured formula-route
yield when one route returns mostly duplicates. Favor disagreement between fragment-spelling
hypotheses within an already represented ring class. Use a chemical subgraph edit to sample
novel graph arrangements from several nearby Writer draws jointly. The raw census localizes
where the first two could matter. The third still needs a guarded graph evidence test and
cannot be justified by close ground-truth distance alone.

**Cycle 2 result.** Exact raw reach is 7 / 9 / 14 / 15 at 64 / 128 / 256 / 512 attempts.
K48 retains 7 / 9 / 12 / 11. Four truths are recoverable by perfect ordering at the
largest budget and screening the two earlier-prefix reserves yields no wins. Even if
all four additions ranked first, the board scenario is +.0039–.0053. Reduce the
probability of +.01 from this cap change to below 2%. Failure locus is the proposal
budget and distribution. All registered count and directional forecasts held, while
the prior opportunity estimate was optimistic about the useful end of the range.
[Raw reach record](../experiments/2026-11-28_ideate-reach_raw-draw-frontier.md)

## Continuous ideation · Third cycle

Four potential observations to distinguish structures sharing a formula and coarse topology:

1. **Carrier perturbation instead of carrier frequency.** Compare matched protonated and
   metal/adduct views of the same unknown. A product ion can shift with a retained carrier
   and its neutral fragment mass can stay fixed. Count available pairs before claiming
   general reach from this design.
2. **Challenge precursor isolation with two elemental boxes.** A reproducible upper-mass
   product beyond the precursor may indicate a separate isolation component. Estimate
   evidence for mixtures with two feasible precursor mass ladders, using the old
   single-parent lattice and measured repeat controls.
3. **Use neutral-loss paths across several small fragments.** A small fragment has more
   same-formula alternatives than a complete library core, but a chain of overlapping
   transformations can exclude many alternatives jointly. Test mass-path evidence on
   fixed, same-formula graph decoys with equal marginal peak support.
4. **Group related unknowns by corroborated product-ion shifts.** An isolated precursor
   delta is ambiguous. Requiring several exclusive shifted and unshifted peak pairs in
   independent views may create reliable edges among molecules that neither writer
   reaches. Compare against a similarly filtered random graph before using shared
   scaffold generation.

Select carrier perturbation. It is separable from prior calibration and feeds the soft
fragment design if there is coverage. Subjective upside +.015, probability 10% before
the raw acquisition census, with a floor of one projected scan read.

**Cycle 3 result.** Same-domain, same-polarity carrier contrasts with a 10 ppm neutral
mass match are available on at most 15/193 z_np V5 misses and 36/416 W1 C3 parent
misses. The z_np contrast is always proton/sodium. At .30 conditional RR the board
ceiling is +.0044–.0060 and the input gate fails. Reduce the paired-only route's
probability of +.01 to below 5%. Transfer from independently measured carrier pairs
to singly acquired queries remains a different test.
[Carrier coverage record](../experiments/2026-11-28_ideate-reach_cross-carrier-coverage.md)

Across the three cycles, seven of eight registered directional or count predictions
held. The exception was the hypothesized ≥30% missing ring class rate, which came
in at 5.3%. The modal signal estimate was conservative. The opportunity estimates
lean optimistic when a measured physical or graph support rate is used as a proxy
for recoverable exact structures. These diagnostics share candidates and query
families, so the calibration counts describe this batch and should carry little
weight as a probability estimate on their own.

## Continuous ideation · Fourth cycle

The previous three tests constrain observation availability and existing proposal support.
Four new tests target why an observed peak fails to constrain a complete graph:

1. **Test small nested fragment origins at equal marginal support.** Assume neither
   fragment is unique. For two observed ions linked by a plausible loss, compare how
   many simultaneously compatible origins retain the lower-mass atom subset. Use right
   and foreign observations and compare with element-matched random origin placement.
2. **Use shared-rival failure to choose a different proposal objective.** If graph-mode
   and formula support are robust but rival scores are insensitive to observed
   acquisitions, weight proposal generation towards uncertain subgraph equivalence
   classes. First bound how many realistic rival pairs have identical native emissions.
3. **Learn the common core of two unknowns before linking full candidates.** Exact-key
   propagation needs a seed answer. Multiple shared ion constraints can instead narrow
   local arrangements jointly with no full seed. Check existing source-independent
   spectral neighbours for a held common substructure after masking native donors.
4. **Use charge-site consistency across alternative origins in one acquisition.**
   Penalize candidate explanations that independently localize the charge carrier to
   incompatible branches. This tests persistence within a single scan and avoids the
   failed requirement for multiple carrier measurements of the same query.

Select the nested-origin control (conditional +.02, subjective 10%) because it
directly attacks the defining spectral claim of open generation. Existing fixed
draws and matched foreign ordinals let this test proceed without a fit.

**Cycle 4 result.** With the full 368-drawing geometry join, only 13/131 routed
z_np V5/MSG misses support an actual/foreign comparison at equal marginal mass
support. Pair accuracy is .423 actual and .554 foreign, delta −.131
[−.465,+.231]. The same-ring subset also trends against the claim. The sparse
coverage is decisive against requiring these fixed edges. The wide intervals
leave broader local signal unresolved. Reduce the probability of +.02 with the
specific fragment-conditioned route from 10% to 5% pending a higher-coverage
positive localization result. Failure locus is input support for the hard
edge condition. [Cycle 4 assay](../experiments/2026-11-28_ideate-reach_nested-fragment-localization.md)

## Continuous ideation · Fifth cycle

Four ways to infer structure from unlabelled measurements around the unknown:

1. **Infer a shared scaffold among unresolved query molecules.** Existing network
   propagation needs a confidently identified seed. If independent unresolved
   spectra share enough atom-specific fragments, fit the common structure directly.
   First test coverage of both-missing edges and their structural validity.
2. **Let measurements invalidate a reported precursor.** A better neutral formula
   may be recoverable within a joint isotope/adduct model, even when the top pool
   started from the wrong monoisotopic precursor. Bound current misses attributable
   to mass windows and compare rescues against matched precursor perturbations.
3. **Find a shared fragment family across otherwise dissimilar natural products.**
   A library of small, recurring local fragmentation environments could be useful
   even when exact core lookup fails. Test transfer at fixed formula and fragment
   composition, with same-library and family-disjoint controls.
4. **Infer formula and topology regime together from recurring fragment deficits.**
   If a spectrum's unmatched region moves under alternative formula assignments,
   generation could allocate by posterior uncertainty rather than a fixed formula
   menu. A viable read must preserve physical scan identity and a matched negative.

Select unresolved-series edges. Its optimistic upside is +.02 at 10% given the
old e180 failure, and a small coverage test separates a lack of measured families
from an inadequate decoder.

**Cycle 5 result.** The copy-closed unknown-query graph links 35 residual z_np
endpoints, including 30 with a shared exact half-core and 25 whose top spectral
peer is structurally closer than the best admitted NP. The paired top-neighbour
comparison finds a shared half-core on 26/32 source queries versus 12/32 for a
same-cell mass-only control. The enabled cohort is much larger than predicted,
and 11 components reduce the risk that a single family drives all the gain.
All qualified z_np endpoints come from GNPS or Spectraverse acquisitions.
At net .30 RR on all 30 measured supports, the board sensitivity is
+.0088–.0119. Raise the subjective +.01 probability for shared unknown-scaffold
generation from 10% to 15%. Exact assembly and source transport remain
unmeasured. [Cycle 5 network read](../experiments/2026-11-28_ideate-reach_unknown-series-sharing.md)

## Continuous ideation · Sixth cycle

The network result gives more structurally related unresolved spectra than the
admitted nearest-NP context. Four mechanisms could turn that context into proposals:

1. **Intersect different Writer shelves at the level of exact one-port cores.**
   Coincidence across two independently decoded full graphs can identify a common
   subgraph while neither complete candidate is right. Measure this on held
   spectral and mass-matched edges before building a remnant search.
2. **Learn a shared latent core to explain two residual spectra simultaneously.**
   Use mutually consistent product-ion compositions to condition a partial graph
   without requiring a complete proposal at either endpoint. A decoder should
   retain a per-query branch when the link is wrong.
3. **Let shifted peaks vote on the attachment region.** Unshifted peaks can anchor
   an unknown shared core while consistently shifted counterparts indicate a
   different tail. Require multiple peak pairs and candidate geometry before
   copying any structural information.
4. **Describe interacting precursor fragments by a shared emission process.**
   Infer which peak groups should recur across several linked spectra, discount
   ubiquitous loss chemistry, and price cores by likelihood over the full component.
   Compare against the two strongest independent spectra at equal peak support.

Select the first hypothesis because its inputs exist and exact-core availability
sets a direct ceiling on reusing these shelves. The clean graph relation raised
the generic joint-network possibility to 15% for +.01. The narrower shelf-reuse
version starts at 10% given hard-anchor and cap losses.

**Cycle 6 result.** Among 33 linked V5/MSG residual queries, the unrestricted
intersection of both archived Writer shelves finds zero true shared half-cores.
Two uncapped partner-only core witnesses appear and K8 contributes zero. Five
of 54 full-roster query sources have correct K8 intersections versus three
for the mass-only route, but those counts include existing exact outcomes.
The K8 reuse gate fails on residuals. Reduce the probability of +.01 for
shelf reuse to below 2%, and for newly generated joint cores to 10%. The
failure locus is upstream input support, even with copy-closed edges that
show real structural relatedness.
[Partnered-core assay](../experiments/2026-11-28_ideate-reach_partnered-core-offers.md)

Cycles 4–6 were mixed on predictive calibration. Joint fragment support
was much sparser than predicted, then independent unresolved structural
links were much more common than predicted. The compound forecast remained
too optimistic about converting linked spectra into offered exact cores.
The next informative read is whether both measured spectra directly carry
the linked core or whether the similarity comes from smaller subfragments.

## Continuous ideation · Seventh cycle

Four explanations for cross-query similarity among the correct core links:

1. **The whole core appears as a common product ion.** Intact core mass in both
   spectra may route a shared partial graph cheaply. Count co-observation with
   an equal-size false-core mass control before committing to this route.
2. **Topology is expressed as shared smaller fragments.** A common core may
   never detach intact. Learn to infer its internal graph by conditioning on
   distinct small ion families from the two spectra.
3. **A conserved neutral loss can identify chemistry without locating a site.**
   If shifted fragments dominate, infer the exchanged group first and marginalize
   which locus carries it. Placebo chemistry should preserve mass and site counts.
4. **Multiple edges sustain a core even when individual links are ambiguous.**
   Compare motifs across paths of length two and across different sample
   acquisition cohorts before using a component as a structure constraint.

Choose the intact-core visibility test because it distinguishes a directly observed
anchor from more complex latent inference without introducing a new fit. Standalone
upside is +.01 at 7% before the read, given prior single-spectrum failures.

**Cycle 7 result.** Known same-adduct core ions co-occur on 10 of 30 shared-core
endpoints, rising to 12 with water-loss hypotheses. The matched true core mass
is seen on 5/28 edges versus 1/28 nonshared masses. The strict count hit the
upper end of its predicted range and the broader window helped only through
water. At mean RR .50, even perfect completion supplies +.0049–.0066. This is
a plausible small component of joint core inference. Keep its standalone
+.01 probability below 5% and use the ion as an optional constraint. No known
truth core or mass entered the edge search.
[Core ion visibility](../experiments/2026-11-28_ideate-reach_linked-core-ion-visibility.md)

## Continuous ideation · Eighth cycle

Four ways to make the newly linked structural context useful under source shift:

1. **Route joint generation only where independent related spectra exist.**
   Replicate the blind relation screen on W1 parent misses in the host
   acquisition domain. A source-limited opportunity calls for a small specialist.
2. **Infer a formula difference jointly.** A known homologous mass shift
   constrains two uncertain formulas even when neither individual spectrum
   determines its formula. Apply a soft relation over frozen formula posteriors
   and compare mass-matched foreign edges before changing generation budgets.
3. **Use source-invariant small-subgraph recurrence.** Held GNPS and Spectraverse
   inputs may carry related structures from the same campaigns. Test whether
   separately acquired spectra across sources still agree on several
   subfragments after matching neutral mass and adduct.
4. **Adapt the generator budget by which ambiguity survives.** Cluster only
   independent graph hypotheses that explain complementary same-formula ion
   subsets and distribute attempts across remaining unresolved subgraphs. This
   tests connectivity after the cycle-count quota failed.

Select transport because a simple source census can invalidate the needed board
share even if the joint core mechanism itself works. The z_np relationship is
strong, while a hidden +.01 from the same route remains at 10%.

**Cycle 8 result.** Timstof spectral links are five times more frequent than
the upper prediction. There are 91 linked residual endpoints, all Enveda-180,
at median Morgan .143. None reaches .70 or shares a nonempty Murcko scaffold,
and the sole additional Orbitrap pair also fails. The rate and structural
quality of links decouple. This kills transfer of strong core route coverage
using the current relation rule. Set generic joint generation P(+.01) at 6%
pending a structural bridge under a host-like acquisition regime.
[Network transport](../experiments/2026-11-28_ideate-reach_network-transport.md)

## Continuous ideation · Ninth cycle

1. **Let weak ions decide among graphs tied on strong peaks.** Reuse fixed
   same-formula rivals and foreign spectra. Read independently of training
   and evaluate the rank 41–128 window apart from the post-128 window.
2. **Estimate scan mass calibration from held anchors.** Use shared
   unambiguous fragments to estimate one bounded ppm correction, then test
   exclusive ions on a disjoint set of masses against zero and reversed offsets.
3. **Measure fragment isotope co-transmission.** Test whether small peak
   pairs at the isotope spacing occur above offset controls where acquisition
   metadata permits co-isolation. Their abundance may help constrain retained
   carbon counts independently of graph fragmentation.
4. **Model in-lattice co-isolation within one scan.** Existing out-of-lattice
   diagnostics miss a competing same-formula precursor. Stress authentic
   residual discrimination with additions from a matched foreign scan.

Select weak ions because fixed rival and foreign views already exist. Equal
strong-ion evidence tests the weak portion directly, complementing the earlier
inverse near-isomer read and the null trained 512-peak extension. Prior P(+.01)
is 8%, given uncertain physical coverage and graph specificity.

**Cycle 9 result.** Ranks 41–128 have 21 eligible pairs, giving +.021
[−.084,+.127] right-versus-foreign accuracy and −.018 after the mass-density
control. The physical count already falls below the forecast before any
drawing gate. At ranks 129–512 the six eligible queries give an inconclusive
interval. The .30 net RR stretch on 21 residuals is +.0062–.0083 board,
conditional on successful completion, so P(+.01) falls below 3%. Prior W1
near-isomer evidence leaves a role for learned within-cap weak features.
[Weak-ion locality](../experiments/2026-11-28_ideate-reach_weak-ion-locality.md)

**Calibration after nine cycles.** Cycle 7 hit the upper forecast for shared
core observability. Cycle 8 over fivefold underpredicted available host-like
spectral links and correctly predicted sparse structural links and both
follow-up source checks. Cycle 9 overpredicted physical paired coverage and
right-spectrum advantage, and correctly forecast sparse, inconclusive
post-128 coverage. The principal overestimate remains conversion from an
available observation to structure-specific exact reach. Audit that conversion
with matched controls before raising board odds.

## Continuous ideation · Tenth cycle

1. **Use product-ion isotope transmission to separate equal-mass subgraphs.**
   The carbon envelope can distinguish elemental assignments with similar
   monoisotopic mass. Recheck the W1 finalist null at the unresolved z_np
   graph-completion entry point where the candidate chemistry is different.
2. **Isolate an exact core across two acquisitions by subtracting contaminants.**
   Use the signed acquisition pair to remove peaks that survive only in one
   measurement. Preserve reproducible low-intensity and high-energy channels;
   benchmark against masking with an independently matched spectrum.
3. **Allocate local graph enumeration by the missing bond class.** The earlier
   wider archive has a large witness-to-offer gap before pruning. Measure
   whether high-reach graph operations split by mass-neutral rewiring versus
   chemistry-dependent tailoring can be recognized without seeing the truth.
4. **Make structural neighbourhoods self-validating with transitive evidence.**
   A pairwise spectral edge transported badly to W1. Require profiles
   across two independent neighbours to agree on a subgroup of unchanged
   and shifted peaks before treating a relation as structural.

Select isotope geometry for its cheap exact input gate and independent physical
evidence. Ranked above replicating weak intensities or expanding network work
because the matched-spectrum negatives already show low structural specificity
for those paths. Start the isotope branch at 4% for +.01.

**Cycle 10 result.** Thirty routed z_np residuals have an M+1-like product
spacing (32 foreign). Eleven also have precursor M+1 in the same scan.
No anchors across 368 cached drawings supply a shared
monoisotopic assignment with disjoint carbon counts differing by at least
two. Both predictions hit and the geometric gate fails. With zero
observed qualifying bags, keep P(+.01) below 2% for this channel. The result
does not price possible competing subgraphs beyond the frozen rivals.
[Isotope availability](../experiments/2026-11-28_ideate-reach_fragment-isotope-availability.md)

## Continuous ideation · Eleventh cycle

1. **Spend computation on which local products to make.** Measure conditional
   exact witness supply beyond the clean current Writer, MSG and the old direct
   routes. A large remaining supply would shift the emphasis from designing
   more reactions toward proposing the right atom sites and products.
2. **Use fragment negatives to select a part of a drawn seed to forget.** Find
   ions explained by the shared scaffold and expected intense emissions contradicted
   only around the seed's peripheral group. Test whether the localization survives
   swaps before letting an editor redraw that region.
3. **Use formula as a small program around a partial graph.** The difference
   between measured formula and a supported core specifies a residual atom budget.
   Predict the size and topology of the residual separately with an exact graph
   identity constraint. A witness from another candidate family is an input,
   whereas whole-molecule Morgan rank is a poor proxy for edit support.
4. **Use analytical chemistry to define the order of proposed edits.** Propose
   tentative conjugate removals from attachment-compatible fragments and require
   reciprocal evidence for the alternative connected drawing. Audit how often
   both bases in a matched acquisition distinguish an actual local graph change.

Choose the first to find whether the documented 46-to-zero nomination loss
survives as material opportunity beyond today's exact candidates. It is a
single exact-key join across existing runs. P(+.01)=8% before read.

**Cycle 11 result.** Guarded archived one-/two-edit witnesses reach 11/25,
18/30, 23/35 and 28/41 at parent K1, 2, 4 and 8 among the correctly routed
V5/MSG residuals, even after removing old direct catalogue and writer exact
keys. Forty of 41 have a same-formula parent. All 28 single moves are
formula-neutral 2-switches. Nineteen have the corresponding parent key in
current V5 K48, higher than forecast. At .30 net RR, perfect nomination
projects +.0121–.0163 board from all 41 and +.0056–.0075 from V5 parents.
The old exact-formula seed menus and their guard need a current blind replay.
At .235 weight and .30 conditional RR, +.01 requires 29 issued truths, far
above the measured action nomination. Raise P(+.01) for a redesigned
conditional editor to 12%, before testing whether score changes on the
archived menus identify the required actions.
[Residual edit witnesses](../experiments/2026-11-28_ideate-reach_residual-edit-witnesses.md)

## Continuous ideation · Twelfth cycle

1. **Subtract a foreign spectrum's preferences on the same graph products.**
   A small archived local editor signal could combine with its independent
   structure prior if the foreign response identifies chemistry shortcuts.
   Check fixed-key fusion and unconditional union supply before scoring more.
2. **Classify rewiring by how it changes the cuts that retain a substituent.**
   If a group relocates, its detached mass stays constant. Ions whose origins
   straddle the old and new sites can distinguish attachments. Restrict to
   diagnostic cuts and compare them with sibling products at equal formula.
3. **Distinguish a true fused-ring alternative from a linear 2-switch chain.**
   Count simultaneous ring opening and closure as one event whose likelihood
   reflects the proposed graph, rather than forcing both single intermediates
   to score well individually. Keep a full-open graph prior for unseen changes.
4. **Use spectrum-conditioned agreement to select a useful parent drawing.**
   V5 key overlap alone may not preserve the actionable charged graph.
   Check exact drawing carryover across formula lanes before allocating edits.

Select the first because all six candidate menus exist with exact keys and
no decoding is needed. This isolates reuse of the surviving issued support
after the earlier localization failure and the red team's V4 custody review.
Start at 5% for +.01 from this archived menu mechanism.

**Cycle 12 result.** All six archived K64 menus jointly add five exact
keys beyond V5/MSG. The real-minus-foreign policy retains three at K64,
the reversed placebo two, and real alone four. The paired contrast is
+0.49 pp [0.00,+1.63]. Even the whole incremental union ranked first
would project +.0049–.0066 under hidden weight and perfect transfer. Kill
further repacking of these menus for +.01. Keep a redesigned editor at
10% for +.01, conditional on new action evidence. The date-specific
learned tape lacks current V4 deployment custody.
[Residual edit portfolio](../experiments/2026-11-28_ideate-reach_edit-portfolio-residual.md)

**Calibration after 12 cycles.** Six of eight diagnostic predictions
held across cycles 10–12. Both misses underestimated retained parent
availability in the earlier exact witness archive. The archive experiment
confirmed why those favorable misses leave board odds low. Guarded actions
exist on paper for far more queries than either the score or proposal
menu can realize. No result in this batch meets +.01 with P ≥20%.

## Continuous ideation · Thirteenth cycle

1. **Test exclusive ions for known corrective switches.** Quantify whether
   the actual spectrum prefers the structure after a verified graph
   correction over the graph before it. Give the same test a real sibling
   product to distinguish separation from a general preference for editing.
2. **Anchor candidate likelihoods to invariant product ions.** Common ion
   support may reveal how much of the structure is genuinely observed and
   set the expected intensity of the new ion channel under an edit.
   Estimate the prediction error on disjoint common and exclusive ions.
3. **Split a graph into observed and hidden bonds with observable consequences.**
   Many two-switches preserve standard cuts. Deduplicate graph proposals
   by fragment signatures within formula until the observation recovers
   a distinction. Distribute the remaining rank mass by a chemistry prior.
4. **Use repeated scans as a check on predicted repair direction.** Ask
   whether physically distinct acquisitions favor the same local graph
   correction when top ions change. Compare acquisition groups against
   copy-closed foreign replacements matched for peak count and carrier.

Choose exclusive masses first. Earlier head tests addressed unrelated same-
formula alternatives and the held site predictor learned a small prior.
Here the wrong parent is a mechanically verified immediate neighbour.
The same-parent sibling control is smaller but harder. Start at 10% for
+.01 if the observations can drive a new proposer.

**Cycle 13 result.** Four of ten comparable exact switches have any
right-exclusive peak against the parent. Right-minus-foreign accuracy is
+.025 [−.175,+.275] and +.050 [−.150,+.300] after density correction.
Four sibling queries are insufficient for the harder generalization.
Even before graph binding, only 14 of 28 have matched protonated views.
Kill this simple exclusive-ion matcher as a standalone switch selector.
Its observed .30 net RR ceiling is +.0029–.0040. Set P(+.01) below 5%
for the matcher. A more complete observation model remains open.
[Switch-exclusive ions](../experiments/2026-11-28_ideate-reach_switch-exclusive-ions.md)

## Continuous ideation · Fourteenth cycle

1. **Certify distance over the whole admitted roster.** Morgan ranking
   misses graph-edit geometry. Compare every graph under conservative
   element, hydrogen, charge and bond-order histograms. Only structures
   still feasible at six edits need alignment.
2. **Make partial-graph proposals that are maximally unlike each other.**
   The coarse ring quota retained almost every wrong proposal class. Use
   contradictions against distinct peak families to diversify subgraphs
   rather than drawing repeatedly from one whole-structure mode.
3. **Use paired neutral-loss complements as an atom-budget test.** Multiple
   supported disjoint product formulas can shrink the allowed core before
   proposing a bond. Count capacity across independently aligned precursors
   and compare same-composition alternative allocations.
4. **Use frontier witnesses to identify missing shared chemistry.** Split
   cases with true global near donors from cases where all donors need
   extensive edits. The latter might benefit from a structure prior that
   leaves systematic subgraphs unconstrained instead of masking an entire
   observed chemotype during decoding.

Run the first. A stronger full-roster lower bound answers the outstanding
identification question and saves exact comparison compute. It can also
separate possible search failure from proven source impossibility. Prior
P(+.01) for admitted-neighbour local repair is 4%.

**Cycle 14 result.** Full-roster categorical graph bounds certify
108/193 V5 z_np misses, 103/174 V5/MSG z_np misses, and 165/416 W1
historical parent misses beyond six drawn-graph changes. In the z_np V5
misses the median count surviving falls from 23,101 after atom
composition to 51 after bond order to zero after label counts. The
scope excludes alternate tautomers and still leaves 85 z_np V5 misses
possibly near. The proof yield exceeds the forecast. An arithmetic
check forced a corrected signed-count replay before accepting the result.
Admitted-local repair stays at P(+.01)=4% pending upper certificates.
[Whole-roster graph bounds](../experiments/2026-11-28_ideate-reach_whole-roster-graph-bounds.md)

## Continuous ideation · Fifteenth cycle

1. **Search the edit frontier after certification.** The initial Morgan
   neighbourhood was far in the relevant metric. Measure whether bounds can
   identify hidden viable admitted seeds and how many near paths use
   bond rewiring versus atom changes.
2. **Tighten graph bounds with incident bond-order patterns.** Each changed
   bond touches at most two atom neighbourhoods. Counting unmatched
   incident signatures by element can shrink the complete unresolved
   frontier without committing to an alignment.
3. **Ask which spectral modalities can distinguish reachable chemotypes.**
   Where an upper witness and a measured analogue disagree, compare the
   candidate's purely structural similarity with copy-closed spectral
   differences and use the mismatch to choose modality and geometry.
4. **Represent the unseen truth as a different graph assembly route.**
   A known scaffold can differ by a small bond cost yet require a
   biosynthetically different route. Treat bond changes as measurement
   geometry and use observed fragmentation and priors to prefer a route.

Choose the first. Exact checks on a fixed frontier can overturn the negative
top-four bound cheaply or define which misses genuinely need more than six
drawn-graph changes. P(+.01) for a resulting admitted-local method stays at
4% until direct upper witnesses pass the threshold.

**Cycle 15 result.** The corrected categorical frontier gave two
additional ≤6 upper witnesses, versus 3–12 predicted. Both conserve
heavy atoms. One changes two bonds and two node labels, and the other
four bonds and two node labels. The combined V5-miss bracket has
4 near, 154 far and 35 unresolved at six. Beyond V5/MSG it has
2 near, 143 far and 29 unresolved. At four, those counts are 3, 164,
26 and 1, 153, 20 respectively. Three nearest V5-miss distances are
exactly resolved at ≤6. The observed two complementary witnesses
at .30 net RR imply +.0006–.0008, and P(+.01) falls below 3% for
admitted-neighbour editing. The cheap full numerical frontier is
now the target for completing the distance characterization.
[Admitted near frontier](../experiments/2026-11-28_ideate-reach_admitted-near-frontier.md)

**Calibration after 15 cycles.** Four out of seven primary numerical
forecasts held. Parent/spectrum pair availability and exclusive-ion effect
were optimistic. Coarse global exclusions were too pessimistic and local
upper-witness conversion was too optimistic. Positive raw geometric
or spectral input has repeatedly overpredicted exact structural constraint.
The corrected all-roster distance proof also changes the interpretation
of the first negative Morgan result. Failure within four neighbours no
longer explains most of the witnessed short-edit scarcity.

## Continuous ideation · Sixteenth cycle

1. **Complete the six-edit frontier across both residual cohorts.** The
   full signature census cut the search to a few thousand pairs in z_np
   and tens of thousands in W1. Certify censored nearest distances with
   the exact solver rather than treating unvisited donors as impossible.
2. **Estimate uncertainty with competing fragment-lattice allocations.**
   Compare agreement of exact product formulas across acquisition views
   after separating common ambiguous losses from near-unique assignments.
   This can expose observation degrees of freedom at the missing truth's
   formula before learning a graph proposal.
3. **Group pretraining reuse by local mass-balanced transformation.** Use
   exact incidence differences to decide when a query benefits from many
   globally distant NP structures carrying the same partial chemistry.
   This treats transfer as support for subgraphs under the family veto.
4. **Let a generator hedge its entire graph before conditioning on a seed.**
   Test current archived de novo candidates for distinct classes of
   thermodynamic or ionization errors. A seed prior can improve support
   only in the constrained classes and should remain an optional latent.

Select the complete threshold replay. The cheap full sparse census
can now decide whether significant admitted local supply is hidden in
unseen ranks. Start with only 3% probability for +.01 on hidden absence.

**Cycle 16 result.** The complete ≤6 frontier yields 5 near, 161 far
and 27 unresolved among the 193 z_np V5 misses. Beyond both V5 and MSG
it yields 3, 150 and 21. All 416 W1 historical C3 parent misses give
31, 326 and 59, with 13 near witnesses beyond Morgan K4. The new z_np
witness takes one atom, two bond and two node-label edits. The W1 and
new-near forecasts pass. The unresolved count exceeds forecast because
of the per-pair branch cap. Even all 21 post-MSG unknowns joining
the three witnesses would project only +.0071–.0095 at .30 net RR.
P(+.01) falls below 2% for strict admitted z_np repair. W1 remains
a simulated omission and needs a join to clean V5 before assigning
any additional reach.
[Complete admitted frontier](../experiments/2026-11-28_ideate-reach_admitted-complete-frontier.md)

## Continuous ideation · Seventeenth cycle

1. **Remove W1 geometric reach that clean all-query writing already covers.**
   Close analogues could identify a part of W1 suitable for local repair,
   or simply identify historical misses that the clean Writer solves.
2. **Offer several conditional priors at one total writer budget.** Older
   issued graphs may retain distinct exact support. Verify role and formula
   coordinates and separate diversity of key supply from rank tie effects.
3. **Give the sparse-regime decoder an explicit uncertainty posterior.**
   Calibrate on archived structures that explain different peak subsets,
   and test whether uncertainty predicts misses after formula control.
   Use uncertainty to widen the graph hypothesis family rather than to
   rerank unsupported exact keys.
4. **Measure transferable mass defects instead of catalogue membership.**
   Partition inferred product elemental regimes by what remains unidentified
   under exact precursor and isotope controls. This may expose families
   that need an open generation route even when many registry entries
   happen to share a formula.

Choose the signed Writer overlap. It can remove the practical W1 upper
opportunity at negligible cost, before considering a new local model.
P(+.01) for a W1-specific local repair remains 8% until the overlap read.

**Cycle 17 result.** Clean all-query writing reaches only 11/31 W1
near historical misses at K48, versus 262/326 certified-far misses.
The near-minus-far difference is −44.88 pp [−61.82,−27.57].
Both forecasts miss decisively. The 20 near residuals are 19 `pub`
and one `np`, with zero Enveda-180. They give +.0032 at .30 net RR
using the W1 C3 weight. Treat the surviving local edit difficulty as
a W1 diagnostic. The result does not support hidden absent NP transfer.
Lower W1 conditional repair P(+.01) below 5%.
[Clean W1 near overlap](../experiments/2026-11-28_ideate-reach_clean-w1-near-overlap.md)

## Continuous ideation · Eighteenth cycle

1. **Constrain graph partitions with both measured complementary ions.**
   A known NP scaffold is rarely near enough. An actual paired cleavage
   cut can supply two connected partial compositions. Explore independent
   protonated scans without requiring the sparse opposite-polarity pair.
2. **Coordinate model independence by structure lineage.** A general
   decoder can learn the same rare scaffold miss as every other Writer.
   Test whether independently conditioned checkpoint families contribute
   disjoint raw exact keys even at equal proposal budgets.
3. **Use a spectrum to choose a partial graph based on mandatory
   connected formula capacity.** Some candidate fragments jointly require
   more of a rare element than the precursor contains. Detect combinations
   that violate inventory before solving exact fragment probabilities.
4. **Ask whether repeatable losses are shared covariates of a source.**
   If a background motif repeatedly mimics a valid fragment formula,
   centering its frequency within a physical acquisition class could
   restore specificity on otherwise generic neutral-loss graphs.

Select the same-carrier partition test. Compared with the polarity pair
read, two ions from separate copies and energies should give a broader
denominator, with fixed-formula rivals holding total mass constant.
Its P(+.01) starts at 5%, conditional on a later graph proposer.

**Cycle 18 result.** Same-carrier complementary one-cut product ions
appear for 11 truth drawings and 13 rivals. Four queries have a
truth-only pair against at least one rival. Paired right-minus-foreign
accuracy is +.0036 [−.0236,+.0297], and disjoint scan pairs add no
truth query coverage. The physical cue survives. Its exclusivity and
coverage fail as a hard-anchor route. Even all 11 at .50 net RR give
+.0054–.0073 board. P(+.01) falls below 2% for this mechanism alone.
[Same-carrier complement](../experiments/2026-11-28_ideate-reach_same-carrier-complement.md)

**Calibration after 18 cycles.** Five of eight diagnostic forecasts
passed. The exact sweep left more unresolved graph pairs than forecast.
The contribution of prior graph closeness to clean Writer success
reversed sign on W1, with near and far classes from different source
mixtures. Same-carrier partition availability behaved as forecast.
Coverage predictions remain better calibrated than claims about which
cases a given generator will solve or how often a cue selects a specific
graph. No new mechanism reached the +.01 at P ≥20% escalation gate.

## Continuous ideation · Nineteenth cycle

1. **Use generated drafts as a broader structural source for refinement.**
   A clean Writer can supply an exact nearby graph even when every
   admitted natural product lacks the scaffold. Determine its short-edit
   witness frontier on the true PubChem-absent misses.
2. **Price the missing degrees of freedom before generating.** Compare
   same-formula graphical ambiguity from strong, independent mass-balanced
   fragments to partial queries where even product formula is uncertain.
   Fit-free diagnostics can indicate where the graph prior dominates.
3. **Express a rare structure by an editing path between two draft modes.**
   Two imperfect same-formula candidates may expose separate supported
   portions. Search observed crossover compatibility after a paired
   wrong-spectrum check, and keep a no-anchor path for unseen motifs.
4. **Treat library independence as one latent uncertainty.** Fixed
   z_np recall varies by original source. Compare which families remain
   missed when mechanical catalogue supply and all signed open candidate
   channels have been exhausted.

Select the draft frontier because it decides whether local moves have
substantial input supply from a genuinely different source. Prior P(+.01)
is 7% following the W1 null learned bridge and equal-budget refinement.

**Cycle 19 result.** Current clean V5 K48 supplies a verified ≤6-edit
draft on 12/131 routed V5/MSG misses, with 60 far and 59 unresolved.
The near curve is 8 / 11 / 12 / 12 at K8/16/32/48 in the deep tape,
and 8 at native K16/128. All 12 near cases have same-formula parents.
The full 174 V5/MSG residuals have 14 verified near, giving a
+.0041–.0056 board ceiling at .30 net RR for those witnesses.
The near-count forecast and 25-witness gate fail. P(+.01) falls below
5% for short editing of the archived drafts. A different partial
graph mechanism and unresolved geometric support remain distinct.
[Current z_np Writer geometry](../experiments/2026-11-28_ideate-reach_current-z-writer-geometry.md)

## Bounded de novo pass · Twentieth cycle

1. **Measure the admitted prior on the missing structures.** Teacher-force
   the audited NP 12M/36M and measured-owner 36M decoders at fixed truth
   formula and compare against already-issued same-formula rivals.
2. **Train a formula-conserving graph prior with a tractable sequence
   probability.** Use an atom-inventory bond and valence trajectory,
   preserving a path to every graph and removing invalid probability
   mass at each action. Compare with the exact trained SMILES prior.
3. **Condition the prior on the spectra by predicting changes to the
   distribution over subgraph decisions.** Train on measured controls
   and predicted spectra from admissible structures. Require the
   same candidates to respond differently to matched foreign spectra.
4. **Use a small proposal bank to cover multiple distinct connectivity modes.**
   Allocate decode budget by a formula-conditioned posterior over
   graph motifs instead of refining the most frequent partial path.

Choose the held prior likelihood assay as a necessary read on the
starting distribution. The selected z_np panel is repeatedly inspected,
and the held likelihood only measures how the model allocates probability
on named spellings. It cannot establish the outer spectral treatment gain.

## Bounded de novo pass · Twenty-first cycle

1. **Quantify the proposal probability needed under actual formula budgets.**
   Price the raw-to-issued losses and the nats-per-exact-key change that
   a stronger generative prior would have to produce at fixed compute.
2. **Divert a limited draw budget to fallback formula hypotheses.** A new
   route can recover some observations without improving the graph prior.
   Measure the closed ceiling independently of novel candidate generation.
3. **Allocate attempts adaptively among prefixes with different uncertainty.**
   A prefix that burns many attempts on canonical aliases should release
   budget to a chemically different latent mode, while retaining incumbent keys.
4. **Separate graph likelihood from decoder-search recall.** A near
   posterior can have meaningful exact mass and never pass native top-K
   under the same string sampling strategy. Contrast fixed keys before
   changing either the prior or candidate ranking.

Select the first because the actual route ledger sets absolute targets
for the screened prior, even if the current incomplete spectral fits
never finish. This complements the formula-only likelihood read.

## Bounded de novo pass · Twenty-second cycle

1. **Check whether the NP-specific likelihood advantage belongs to truly
   far truths and persists against their own formula competitors.**
2. **Replace a canonical SMILES decision with a graph edge decision.**
   Preserve exact formula and track uncertainty over connectivity and
   attachment independent of which spelling the sampler happened to emit.
3. **Use predicted fragments as a differentiable posterior check at
   construction time.** Separate admissible fragment hypotheses from
   a hard constraint and evaluate sensitivity on the same frozen graphs.
4. **Allocate graph search effort by the measured spectral contribution.**
   If the same spectrum is ambiguous among near alternatives, carry a
   larger posterior over structures rather than chasing one low-ranked
   sequence. Require held, instrument-matched calibration.

Select the far subset before specifying the next generative comparison.
The full-panel likelihood improvement was already observed. This check
can show whether the learned transfer is absolute or structure-selective
among the strongest target cases.

**Cycles 20–22 result.** NP 12M→36M improves residual truth
canonical likelihood by median 13.34 sequence nats, and NP36 beats
measured36 by 2.24 nats. On all z_np, NP36 readout is .697 vs
.797 nats/token for measured36 despite its worse .790 vs .373
on the measured internal selection. Yet the 122 qualified
same-formula menus rank truths median fifth of five. Pair-win
drops 25.20%→18.24%, and measured36 gives 19.88%. On the 109
certified-far truths, NP36 improves median likelihood over
measured36 by 1.80 [.05,3.80] nats, with −2.50 pp
[−8.71,+3.54] relative pair-win on the 100 matched menus. The
matched-dose difference vs NP12 is −7.25 pp [−13.33,−.79].
No evaluated prior spelling mass reaches .00044. The visited
spellings do not upper-bound all representations of a key.
[Held sequence support](../experiments/2026-11-28_ideate-reach_formula-prior-support.md) · [Far selectivity](../experiments/2026-11-28_ideate-reach_far-prior-selectivity.md)

The actual Writer prompts give the right formula to 122/131
routed residuals, at median 320 attempts. The archived raw 3/131
at 512 amounts to a scale-equivalent .0000865 probability per
right-formula attempt, with zero issued K48 matches in that slice.
At .45 net RR, .73 raw-to-K48 retention and .20–.27 board
weight, +.01 needs 17–23 new K48 keys and 8.6–12.1× that
probability. +.02 needs 34–46 new keys and 19.6–30.0× that
probability. Perfect formula or perfect ordering alone leaves a
substantial deficit. The baseline .73 retention comes from 11
of 15 full-panel raw successes and is especially optimistic for
the harder residuals. Four additional keys, the current np-denovo
treatment prediction against V5, would imply +.0018–.0024.
[Fixed-budget projection](../experiments/2026-11-28_ideate-reach_de-novo-throughput-target.md)

**Calibration after 22 cycles.** Eight of the nine preregistered
checks in this bounded pass hold. The measured-owner prior's
internal NLL advantage did not transfer to broad z_np absolute
sequence likelihood, where the prior exposure direction reversed.
The fixed-rival comparison avoided the stronger but incorrect
inference that absolute likelihood improvement should imply better
top-48 reach.

## De novo decision after the matched-dose read

Use the formula-constrained V5 autoregressive decoder as the
first qualified structural-prior experiment. It already represents
almost the entire admitted 320k pool and gives a much stronger
exact baseline than the archived whole-graph bridge. Keep all
three calibrated formula lanes, an open graph branch, and exact
key deduplication. Compare the 36M measured-free NP initializer
with equal-dose measured and zero-dose controls. Use the NP prior
for broad reachable chemistry, adding learned spectrum evidence to
connectivity and attachment choices. The generator must represent
graphs without any matching whole seed or exact fragment. An
immutable transfer control should keep the exact same proposal
keys for actual, matched foreign and formula-only rescoring.

The larger architectural bet is a formula-conserving generative
prior over connected atom, bond and attachment trajectories.
Pretrain legal graph actions on the 320,401 admitted structures,
using several traversals of each graph and an exact atom inventory.
A graph with one canonical answer can be followed through multiple
construction orders. Marginalize their mass or pool it at the key
level. A connectivity-first expansion supplies the grammar and
coarse topology. A spectrum-conditioned head reads a posterior
over product compositions and softly rescales each legal bond
decision. Include unobserved ions and an explicit unresolved
branch, so fragmentation ambiguity never makes a graph
unrepresentable. Condition using internal V4-acquisition supervision
and full copy closure. Judge exact generation without seed graphs.
The earlier bridge could scarcely copy a correct graph, and the
prior graph-flow/AR controls failed under their locked edit or
connectivity conditions. A state representation that preserves
supported bonds, tracks legal new bonds and separates graph mass
from spelling is the change. The existing spectra-only posterior
and V5 score are fixed controls.

**Reach estimate and odds.** For the matched-dose Writer, 3–10
additional independently issued K48 keys is a judgement range,
with 4 the registered prediction and no outer treatment outcomes
yet. From 11/204 clean K48, that implies roughly 7–10% total reach
if the baseline keys are retained. Those additions would give
+.0013–.0060 at .45 net RR on the hidden absent share. K16 currently
reaches 6/204, and the registered hope is a smaller +2 keys versus
matched measured dose. A +.02 break-through at the same operating
point requires roughly 22–28% total K48 reach if all incremental
keys are orthogonal and none are displaced. My current P(+.01)
is 8% for the matched-dose Writer and P(+.02) is 3%. The broader
graph-action factorization has room to exceed that requirement,
with P(+.02) 10% contingent on an independent spectral contrast.
No measured reach curve yet qualifies its expected gain.

**Decisive experiment.** Use np-denovo's plateau-qualified
NP36, matched measured36 and zero-dose tapes from identical
formula routes, query spectra, donors, acquisition budgets and
nested attempts. Require exact/copy demarcation and use
current held chemistry families as bootstrap clusters. Read
64/128/256/512 attempts and K8/16/32/48, including raw graph
validity, raw exact key appearance, first issuing rank, retained
keys, displacement, and net RR versus the served key union.
Report all 204 z_np, the 174 V5/MSG misses, the certified-far
routed subset, and W1 as a different proxy. Use a matched
spectral permutation with unchanged candidates and donor
geometry for the score intervention. A redraw with changed
donors answers a different question. Lock all score rules before
late joins. For a +.01 research go require at least 17–23
genuinely complementary additions at K48 depending on absent
weight, net RR consistent with .45, and a positive paired
actual-spectrum advantage over both formula-only and
matched foreign on the independent same-key test. If real
reach rises only with correct formula disclosure or changed
donors, the distinct spectrum mechanism fails. Fewer than
ten incremental raw keys together with a flat dose-corrected
reach curve kills current dose extension as the board bet.
A stronger factorization then needs a separate guarded
matched-budget experiment.

The CPU read is roughly 8–45 CPU-s per already-issued tape,
minimum ~8 for one projected token/key scan, plus at most
20 CPU-s for paired intervals. The previously scored control
spent about 45 GPU-s on z_np decode and 70 on W1 at 512,
before exact chemistry and setup. Reuse a treatment publication
from the np-denovo line. No GPU or fit was dispatched in this pass.

## Bounded decode-law pass · Twenty-third cycle

1. **Measure native masking on the same exact paths.** Strong grammar
   constraints may remove a large amount of invalid prior probability.
   Verify whether mandatory chemistry improves truth support and rank.
2. **Preserve exact-key mass across alternate traversals.** A valid path
   may have low probability while the key gains mass from many paths.
   Use the known finite-spelling bound and actual raw counts to distinguish
   token renormalization from structural breadth.
3. **Learn local graph actions under the inference grammar.** If important
   paths are vetoed, validate representation before training a new prior.
   Otherwise prioritize spectral selectivity of legal bond decisions.

Choose the mask replay. It directly compares the native decode conditions
with the already-published formula-only likelihood read without sampling
new candidate lists.

**Cycle 23 result.** The native formula mask adds median .007 nats on
the 131 residual canonical paths and strict grammar adds .033.
All survive and the maximum sum over evaluated spelling masses
moves only from 7.75e−8 to 7.92e−8. Both masked distributions leave
zero truths above .00044. Pair-win remains about .18. The predicted
normalization gain misses by 61×. The mask is still a useful
validity constraint, with no reason to treat this renormalization
as a de novo reach lever. Match strict grammar between spectral
arms in the plateau experiment.
[Masked prior support](../experiments/2026-11-28_ideate-reach_masked-prior-support.md)

## Bounded decode-law pass · Twenty-fourth cycle

1. **Separate no-formula and no-draw losses on the far-only cohort.**
2. **Protect early sampled truths where prefixes evict exact keys.**
   The earlier complete-prefix test tied on the full panel. The newer
   far-only count supplies the maximum reach any revision can retain.
3. **Test alternative graph factorization at the same issued budget.**
   The full formula inventory strongly constrains correctness. A
   different representation should increase reach inside that inventory.
4. **Require raw key progress before scoring wider slates.**
   A treatment that changes only issue ranks should be priced against
   the three-key archival ceiling before using any run for board potential.

Choose attribution since the existing far exact tape leaves a cheap
scope ambiguity. No extra decoding, fitting or scoring is needed.

**Cycle 24 result.** On 109 certified-far residuals, the losses
partition into nine missing formula prompts, 97 with the right
prompt but no exact draw, and three exact draws lost at K48.
The correct prompts get 28,288 attempts, median 320. At the central
+.02 scenario of 39 new K48 keys and .73 retention, this cohort
alone would require 25.9× its existing per-attempt equivalent.
Perfect ordering of the observed draws would contribute only
+.0029–.0040. The qualified spectrum-conditioned comparison is
the next decision point.
[Far loss attribution](../experiments/2026-11-28_ideate-reach_far-loss-attribution.md)

## Frame closeout

**Close admitted-neighbour editing as a board strategy.** Across the
320,401 signed drawings, the six-edit frontier of 174 V5/MSG misses is
3 verified near, 150 certified far and 21 unresolved. Even granting
all 21 as near, .30 net reciprocal rank yields +.0071–.0095. The
named biosynthetic grammar reaches one new z_np and zero W1 parent
misses. The 20 W1 near misses remaining after clean V5 are 19 public-
source and one NP-source query, with no Enveda-180 examples. The
distance is on the as-drawn graph at a finite threshold. The estimates
apply to this roster, and the W1 holdout simulates many omissions.
[Complete frontier](../experiments/2026-11-28_ideate-reach_admitted-complete-frontier.md) ·
[Named edits](../experiments/2026-11-28_ideate-reach_admitted-np-support.md) ·
[W1 overlap](../experiments/2026-11-28_ideate-reach_clean-w1-near-overlap.md)

**Close the tested proposal reuse and hard fragment routes.** Six
archived K64 edit menus add five exact keys beyond V5/MSG. Their
perfect-order board ceiling is +.0049–.0066. Complementary ions give
11 truth and 13 rival witnesses with +.0036 [−.0236,+.0297] paired
accuracy against foreign controls. Cross-query z_np spectra do
carry structure in selected sources, with 26/32 shared half-cores
versus 12/32 for mass controls. The same blind relation rule joins
91 W1 timsTOF Enveda-180 parent misses, with median Morgan .143 and
zero edges satisfying the tested Murcko or Morgan ≥.70 gate.
The W1 gate measures different structural labels from the z_np
half-core test. The visible competition file is a training-copy
placeholder. Its 45.3% historical spectral-link rate is an acquisition
check with no evidence of hidden chemical series. MassSpecGym is an
eligible structure-only supplement, with 18 of 19 incremental clean
z_np hits from GNPS and no validated transfer at that rate.
[Edit-menu complement](../experiments/2026-11-28_ideate-reach_edit-portfolio-residual.md) ·
[Complementary ions](../experiments/2026-11-28_ideate-reach_same-carrier-complement.md) ·
[z_np network](../experiments/2026-11-28_ideate-reach_unknown-series-sharing.md) ·
[W1 network transport](../experiments/2026-11-28_ideate-reach_network-transport.md) ·
[Placeholder comparison](../experiments/2026-11-21_legacy_m1-how-related-are-the-query-sets.md)

**Calibration.** I repeatedly overestimated conversion of geometric
or spectral support into exact proposals. I underestimated the
whole-roster proof yield, and the W1 relation screen found far more
spectral links than forecast without a corresponding structure
signal. The 36M NP prior reversed the measured-panel ordering on
absolute z_np likelihood, while the truths lost ground against
same-formula rivals. Native strict masks changed marginal sequence
likelihood by .033 nats, about one-sixtieth of the minimum forecast.
On the 109 far misses, the largest loss is 97 unsampled truths whose
formula was present. The other losses are nine missing prompts and
three exact draws omitted at K48. This supports prioritizing proposal
supply and keeping probability forecasts tied to gated exact-key
gains. The CPU runs provide calibration on diagnostics, with no
previously unopened board read.
[Far likelihood and rank](../experiments/2026-11-28_ideate-reach_far-prior-selectivity.md) ·
[Masking](../experiments/2026-11-28_ideate-reach_masked-prior-support.md) ·
[Loss attribution](../experiments/2026-11-28_ideate-reach_far-loss-attribution.md)

**Park the graph-action prior.** The current native de novo treatment
has P(+.02)=3% and awaits the matched plateau exact-reach read owned by
np-denovo. The parked spec retains an unrestricted, formula-conserving
graph construction path, a spectrum-conditioned bond policy, and a
distinct key-level measure of sampled probability and reach. Reopen
against matched raw/issued exact counts and fixed-key spectral controls.
At .45 net RR the +.02 gate remains 34–46 complementary K48 keys.
No GPU, fit or new board submission was dispatched by this line.
[Parked graph-action prior](formula-conserving-graph-prior.md)
