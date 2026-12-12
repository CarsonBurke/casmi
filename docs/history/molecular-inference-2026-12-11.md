# Learn the distribution of molecules before asking for a shortlist

Independent architecture review · 11 December 2026 · main `55608a2fa` · joint worktree `74c0236fd`

**My recommendation is to make the model answer structural questions at every level of resolution.** Given a spectrum and a partially specified structure, what probability belongs to each chemically distinct completion? Which observations moved those odds? Would that proposed difference predict a reproducible change in another scan? A catalogue lookup, an isomer comparison and writing a new graph become three ways of resolving the same uncertainty.

I would continue the matched v33 comparisons. I would stop treating the proposed live Forward plus Pairformer as the definition of the optimum. Even perfect training on its retained lists leaves the most important learning problem for missing structures outside the loss. I also revise my own earlier emphasis on allocating search. A policy cannot recover a distinction that the representation erased or that supervision never rewarded.

**The most important bet** is that training a model to predict alternative completions *and* the measurement changes that distinguish them will transfer to plausible wrong structures that have never been measured. The strongest alternative is a discriminative model that learns those posterior odds directly, without assigning physical causes to peaks. Give it the same graph and memory inputs. If it wins on unseen families and acquirers, use it. Interpretability alone does not earn a place in the solution.

The [first review](solution-review-2026-12-11.md) gives the version history and the [Protenix review](protenix-review-2026-12-11.md) traces the training analogy. This document changes the proposed unit of inference and spells out how to disprove the design.

## 1. What the available numbers actually demand

### A ceiling that can be calculated

The working [reach and order report](../../data/tmp/reach_vs_order_20261211/report.json) and its [decomposition](../../data/tmp/reach_vs_order_20261211/analyze.py) are newer than the first review. These are provisional replay artifacts. The [transfer protocol](../experiments/2026-12-11_board_transfer-table.md) uses expected reciprocal rank at 25 after metric-key deduplication. Use its companion exact mix here because the 238 masked queries avoid the 167 changed-coverage cases in the primary comparison.

| v32 after pruning | Weight | Truth retained | In issued 25 | MRR | Weighted loss with truth present | Weighted loss with truth missing |
|---|---:|---:|---:|---:|---:|---:|
| Reference or catalogue member | .85 | 591/607 | 570/607 | .8095 | .1395 | .0224 |
| Masked C3 | .15 | 193/238 | 183/238 | .5484 | .0394 | .0284 |
| Total | 1 | | | .7703 | .1789 | .0508 |

For a group of weight w, post-pruning recall r and score m, the two losses are w × (r − m) and w × (1 − r). Perfect placement of every available truth gives **.9492** on this particular replay. It is an oracle on the current support. The remaining .0508 includes retrieval, hypotheses, canonicalization and pruning. It cannot all be charged to chemistry generation. Conversely the .1789 includes irreducible ambiguity. It cannot all be claimed by a better judge. The dominant measured opportunity here is discrimination on members. This is one reason to demand a stronger reader even if a new writer is spectacular.

A weight sensitivity check matters. Member loss per query is .1905, masked loss .4516. The latter contributes more total residual above a masked share of .1905 / (.1905 + .4516) ≈ 29.7%, holding both conditional scores fixed. This break-even calculation leaves hidden prevalence unknown. A series-deleted or truly uncatalogued population can have very different conditional scores.

### Closing on v13 and approaching the ceiling are different questions

On masked C3, 190 queries retain the answer in both the upper v13 replay and v32, 29 only in v13, three only in v32 and 16 in neither. Of the +.1334 v13 advantage, the contribution on both-supported cases is +.0914 [+.0346,+.1489]. Net exclusive support contributes +.0420 [+.0165,+.0692]. Both are averaged over all 238, with family bootstrap intervals. Restricting v13 to the no-write replay reverses the total to −.0991 even though the both-supported contribution is still +.1484 [+.1044,+.1937]. The population of common cases also changes.

This is a warning against reading a single scoreboard. A system can gain because it finds answers while doing worse where both find them. And “both found” leaves different distractors, template access, priors and contextual scores. Reordering frozen scores on the intersection removes some distractors but preserves their earlier influence inside a set model. Recompute both models on the same intersection and union to identify that influence. The [raw-precursor variant](../../data/tmp/reach_vs_order_20261211/v13_stages.py#L125) filters existing rows. It cannot introduce a previously missed raw-mass candidate. Treat it as sensitivity analysis.

The [public history](../experiments/2026-12-11_board_transfer-table.md) supplies a second constraint. v13 .529, v8 .526, v31 .494, v28 .431 and v30 .406 do not support promoting a more integrated system on elegance. v15.9 reached .8241 offline on the primary mix and .495 public. Preserve v13’s per-query member versus generated arbitration, retrieval breadth and reference behavior as capabilities for the replacement to reproduce under matched access. Keep v31’s independently testable spectral stream. Removing catalogue priors at deployment would throw away information that the prior-free diagnostic is designed to isolate.

### Why local repair alone is too small a vision

| Evidence | What it rules out as a sufficient strategy |
|---|---|
| [Far residuals](../experiments/2026-11-28_ideate-reach_far-loss-attribution.md) had 97/109 correct formula prompts with the key never sampled, nine missing prompts and three sampled keys lost by K48. | Better pruning of that historical writer cannot explain away its main loss. |
| [Gen-v5](../experiments/2026-11-28_specworld_gen-v5-combined-repair.md) recovered 736/768 identities and 146/377 constructed switches, then 0/55 historical near cases raw at K16. | Copying and recovering training-style corruptions are inadequate evidence of repair on real errors. |
| [Atom error localization](../experiments/2026-12-03_plddt_atom-mcs-head-and-errormap.md) reached 24/83 W1 one-edit cases versus 5/83 uniform, yet 0/28 on z_np witnesses. | Knowing which region is suspect leaves the replacement and its connectivity unresolved. |
| [Nested origins](../experiments/2026-11-28_ideate-reach_nested-fragment-localization.md) qualified only 13/131 cases. [Uncapping the lattice](../experiments/2026-11-28_specworld_physics-v6-ceiling.md) added 4.65 points of W1 product intensity coverage, while [v6](../experiments/2026-11-28_specworld_physics-v6-structure-spread.md) still had .11497 conditional MRR versus .45740 for Forward-v4. | More explainable signal does not imply greater discrimination. A permissive model can explain the same signal for every rival. |
| [The corrected Omni analysis](../experiments/2026-11-21_omni-full_identifiability-bound-red-team-corrections-and.md) measured excess NP losses to unrelated rivals of +.090 [.017,.162]. | A curriculum containing only close positional isomers leaves an observed class of gross errors untouched. |

These are distinct populations. The [ceiling audit](../experiments/2026-11-28_lead_ceiling-audit.md) found strong separation in a small eligible subset. It gives no universal numerical ceiling. If two equally probable keys induce identical observations in the available acquisition regime, the best expected RR for those two is .75. The target is to recognize such uncertainty, use a defensible prior and still place both answers well.

## 2. Four places where the implementation changes the learning question

Paths in this section are relative to `.worktrees/v33-joint-e2e` at `74c0236fd`. Use `git show 74c0236fd:PATH` if the branch has moved. These are code and pack observations. No effect size on CASMI is implied.

### 2.1 The intended fragment posterior loses the ion identity too early

In [joint_forward_pairformer.py](../../.worktrees/v33-joint-e2e/src/casmi/v33/joint_forward_pairformer.py#L1172), each fragment contributes logits indexed by energy, mass row and ion channel. The code reduces across fragments for the physical row logits and separately across **all channels** for fragment salience. Lines 1271–1285 mix salience over energies and build a single vector per row. At 1364 the matched peak uses that vector, even though the matching edge already knows the channel. The absent path does likewise. The physical score at 585–596 includes an energy-dependent spectrum normalizer absent from this salience mixture.

A minimal test has two fragments in one row with positive weights (99,1) and (1,99) across two valid channels. Each fragment totals 100. The row summary is 50/50 for either match. With one energy, equal transmission and an unambiguous channel, the correct responsibilities are 99/1 and 1/99. Swapping those columns leaves the row totals and per-channel totals fixed. A downstream triangle update cannot reconstruct the lost association from those totals.

**Prescription.** For a matched row and channel, carry the conditional weights for each contributing fragment and live energy. Use its channel logit plus transmission, energy log weight and minus the same per-energy log partition as Forward. Exclude invalid channels. Normalize over contributors to that specific item. Combine with the item’s mass-error-weighted responsibility for the peak. Carry the noise posterior separately, since the current edge softmax conditions on signal. A detection factor common to all contributors to one item cancels inside that conditional. Contributor-dependent factors must remain. Check that summing the contributions recovers the existing item probability before changing the physical model. Compute only on matched or queried edges, with a residual bucket for truncated alternatives.

Compare the existing row summary, a correctly conditioned mean, and the same conditioned distribution retained through relational updates. Otherwise a gain credited to joint reasoning could be a repair to the input. The existing [no-hpost arm](../experiments/2026-12-11_v33_joint-forward-pairformer-factorial.md) answers a different question.

### 2.2 Weak and rare have different meanings

Lines 1266–1269 normalize predicted mass across a scan. Lines 942–950 turn mass in a missing interval into log(1 − mass). The [detection head](../../.worktrees/v33-joint-e2e/src/casmi/v33/bilateral_pairformer.py#L568) also emits sigmoid × mass. This effective probability can only decrease. A 2% relative intensity ion recorded on 95% of comparable scans would incur at most about .0202 nats of absence penalty from that product, versus 2.996 nats under the illustrative recurrence law. The head exposes other features and the network can compensate. The product itself has the wrong range for that interpretation. Forward already has a [detection floor](../experiments/2026-11-29_forward-v5_physics-v1.md). The issue is what the normalized output means afterward.

**Prescription.** Predict occupancy of a resolution-matched interval, then intensity conditional on occupancy. Represent an unavailable interval, a recorded ion removed by preprocessing, and a genuinely empty observed interval separately. Where raw traces are unavailable, learn only observed recording probability. Do not label physical non-emission. The [packer](../../.worktrees/v33-joint-e2e/scripts/v33/build_joint_bags_from_slates.py#L1175) retains raw masses but sets suppressed masses to None. The raw veto helps avoid false absences. It does not supervise the missingness process.

Draw evaluation intervals from the candidate and acquisition before seeing the held-out scan. Include ions shared by rivals, disputed ions and background intervals sampled with known probability. Correct for sampling. A floor estimated from the target intensities is unavailable to a prospective predictor. Treat it as a latent or estimate it from independent context. Report reliability and log loss for recurrence separately from conditional intensity. Compare within narrow predicted-intensity bins. The strongest test is whether low-intensity reproducible ions improve ranking of real close rivals.

### 2.3 Template alignment needs a scan coordinate

The [builder](../../.worktrees/v33-joint-e2e/scripts/v33/build_joint_bags_from_slates.py#L923) uses the first scan’s precursor to form each template shift. [Packing](../../.worktrees/v33-joint-e2e/src/casmi/v33/bilateral_packer.py#L602) and [attention](../../.worktrees/v33-joint-e2e/src/casmi/v33/bilateral_pairformer.py#L674) use one shift per template. For a second scan whose precursor differs by d, the shifted match is displaced by d from that scan’s precursor-relative coordinate. This matters only on affected bags. Count them before attributing a panel effect.

Retain source scan identity, polarity, carrier, charge, energy and template identity. Compare product and neutral-loss coordinates in the appropriate charge frame per scan. Reverse the scan order while holding the selected scans and templates fixed. The result should permute internal rows and preserve key scores. Compare same-precursor controls. Also distinguish [Track 245’s](../experiments/2026-12-11_v33_t245-af3-template-probe.md) explicit shared structural sketch from lines 2906–2917 of the joint forward path, which pad or truncate a learned fragment state on the candidate side. Learned projection can work. Test a shared atom-environment basis against independent projections and the existing within-template shuffle.

### 2.4 The training population is selected by the old retriever

The [25k pack metadata](../../data/tmp/v33_joint_bags_20261211/pretrain_25k/meta.json) records 27,460 queries before the truth filter, 6,199 outside top 128, five without scans and 21,256 packed. All retained train and validation bags have a target. The [panel pack](../../data/tmp/v33_joint_bags_20261211/eval_1012_v13cond/meta.json) has 910 targets in 1,012 bags before further model truncation. These denominators describe different populations.

The [internal metric](../../.worktrees/v33-joint-e2e/src/casmi/v33/bilateral_pairformer.py#L2385) skips missing targets and uses reciprocal midrank. That is a conditional training diagnostic. For promotion, reconstruct the entire roster, count misses and use [canonical expected RR](../validation.md). A tie across ranks 25 and 26 gives .02, while midrank with a cutoff gives zero. The helper alone cannot certify full-system performance.

Keep every scan-bearing miss. On a miss, supervise the true graph outside the candidate list, the first unresolved decision, and the outside event. Never insert the answer into a deployment replay. A separate teacher-forced graph loss may read it as a target. Report which gradients these cases contribute. A scalar “none” class trains calibration but cannot tell the model which molecule to build.

## 3. The model I would build

### 3.1 A single probability space for judging and writing

Let X be the observed bag, A the known acquisition metadata, M the admissible memory and K the true metric key. For any partial description H, define p(H) as the posterior probability that K satisfies H given X, A and M. The root has mass one. A complete key is a singleton. A database row is a way to propose a singleton. A reference spectrum is evidence. A writer path is a way to find a singleton. These three roles must never be counted as three physical events.

Define structural questions whose answers partition H. Possible questions include the count of a particular subgraph, a ring closure, the attachment of a group to one of several inequivalent sites, and “none of these.” Use a deterministic normalized representative for graph questions about a key. Where normalization leaves multiple structures, define the event on the key or explicitly model the latent realization. Formula, adduct, isotope offset, protomer and acquisition assignments can overlap in key space. Maintain their joint mass with the key, then sum over mutually exclusive realizations. A peak with two possible origins is not two copies of the observation.

For a partition H₁ … Hₙ, predict a chemistry-only conditional p₀(i | H,A,M₀) and a spectrum-dependent update uᵢ. M₀ contains only the memory available without the query spectrum. The target form is

    p(i | H,X,A,M) = softmaxᵢ(log p₀(i | H,A,M₀) + uᵢ)
    p(Hᵢ) = p(H) × p(i | H,X,A,M)

The difference uᵢ − uⱼ is the change in log odds between alternatives. With a correctly specified prior and posterior it is a conditional log likelihood ratio for the new evidence. A freely trained residual need not have that interpretation. Train and calibrate both distributions separately, then test the difference. Keep provenance out of the measurement generator. Give it to the population prior and test its sensitivity to source shift.

**A worked example.** Suppose a partial graph has mass .60. Its chemistry prior over attachment A, B or another completion is .60, .30, .10. The spectrum changes their relative weights by factors 1, 6, 2. Normalizing gives .231, .692, .077. Their absolute masses are .1385, .4154, .0462. If B is uncatalogued it still outranks a retrieved key of mass .25. If B contains twenty equally probable completions, each gets about .0208 and none outranks that key. A site prediction, a broad branch and a concrete answer have different values. This is why a class-level novelty probability is insufficient.

**Consistency is testable.** If two questions are applicable in either order, the log probability of the same intersection must agree via both paths. For example, first infer presence of an ether bridge then the attachment site, or reverse them. Train both paths against graph truth. Penalize disagreement on valid diamonds after validating each conditional independently. Two wrong paths can agree. Do not sum their scores as independent evidence. For exact issuance use a single disjoint partition tree with a deterministic fallback serialization of the normalized key. Arbitrary overlapping prompts and edited donors guide inference but are never additional probability mass. Retraction returns to a parent and repartitions its residual. A learned question order can change approximation error. Test sensitivity to it.

**How to implement a common probability scale.** Start with a spectrum-independent decision tree. Use a fixed normalization and ordering of graph predicates learned on fit structures only. For example, partition by normalized elemental inventory, then by counts of selected rooted environments, then connectivity between distinguishable units. Finish equal signatures with the next symbol in a canonical graph encoding including an end marker. Verify that the encoding round-trips to the evaluation key and use the same canonical representative for aliases. Every question needs an escape branch for values absent from the fit dictionary. An invalid or unresolvable leaf consumes probability in an explicitly reported failure bucket until validity is guaranteed. A prefix trie over known keys shares conditional evaluations. The trie cannot define which branches are legal in open chemistry.

An adaptive proposer may start from a donor, change the order of questions or jump to a complete structure. Rescore every proposed key along the common tree, retaining unresolved siblings. Never compare locally normalized scores from two different donor sets. A key from a rare family can be penalized by one early mistake in a long path. This is the main risk of the design. Compare to a direct full-key scorer with the same state. Track the first divergent conditional and path-length bias by graph size. If arbitrary serialization drives losses, use the structural events as auxiliary supervision and let the direct scorer determine final odds.

This design makes two existing ideas precise. The [open-support posterior](../ideas/open-support-key-posterior.md) gains a target *inside* its outside event. The [nested-list identity](../ideas/nested-slate-posterior.md) becomes a special case of probability conservation. A shared trunk with separate retrieval, judge and generator heads, as in [SpecWorld](../ideas/specworld.md), can still assign incompatible probabilities to the same decision. Here that inconsistency has an observable residual.

### 3.2 State and information flow

| State | What survives to the next update | What it must predict |
|---|---|---|
| Acquisition | Per-scan precursor error, carrier hypotheses, energy program, calibration, detection limits, background and dependence on other scans | Held-out metadata where available, recorded ion occupancy and conditional intensity |
| Ion alternatives | Continuous mass residuals and distributions over elemental compositions, charge, isotope, loss, candidate fragments and unexplained signal | Reproducible changes across held-out scans and analogues |
| Partial graph | Connected units, atom environments, open valences, remaining inventory, unresolved ports, ring and bond alternatives | Valid joint completions, graph distances, multiplicities, attachment and closure choices |
| Memory | Catalogue subfamilies, compatible whole donors, reference alignments, provenance and copy exclusions | Which observations a reference predicts beyond global similarity, and residual probability outside memory |
| Decision | Separate coherent hypotheses, conditional odds at each split, unresolved mass and reliability | Exact-key posterior, correct retention of good proposals and repair of bad ones |

**Acquisition first.** Share a molecule across the bag. Keep scan-specific excitation, charge and measurement conditions. Represent a stepped program as a distribution over energies, mix emissions before the detector, and compare with a model fitted directly to the stepped acquisition. For an unknown single energy, integrate uncertainty over whole-scan hypotheses. Mixing a different energy independently for every peak gives each candidate too much freedom. A mixture physically delivered in one scan and uncertainty about which single setting was used are different likelihoods. Preserve shared run effects across dependent scans. Treat digital copies as one observation. Real independent repeats can add evidence.

**Read memory before locking a graph.** Index catalogue structures by formula-compatible inventory, structural questions and cached motif representations. Cross-attend to distributions of possible substructures and their alternatives, including representative complete donors. Retrieval of a reference by similarity is a selection event. Compare a selected reference against similarly selected decoys, not an arbitrary random library entry. Train with exact, analogue-only and library-deleted access on the same owners. A structure-only prior must not see spectrum-retrieved ranks. Keep a free branch even when a good donor exists. A motif vocabulary accelerates common completions. Atom addition and valid bond closure preserve representational reach beyond it.

**Alternate two kinds of relational reasoning.** Within one structure hypothesis, relate an observed peak to each compatible subgraph, and those subgraphs to the attachment or bond under dispute. Across hypotheses, compare how changing that bond changes the predicted observation. Use sparse messages over peak → fragment → port and port → fragment → predicted ion. Include a learned unresolved-emission component for rearrangements or missing enumerations. Give every candidate the same noise model conditional on the acquisition. Otherwise a losing graph can explain away every contradiction by raising its noise budget.

Retain several coherent explanations of a region, including a null origin. Preserve joint choices when occupancy, inventory or connectivity couple them. Marginalize interchangeable atom mappings. Avoid requiring all observed ions to arise on a single cleavage trajectory. Different precursor copies can generate different products. For example, two competing cuts can both contribute ions without occurring sequentially in one molecule. A triangle should encode a testable relation, such as two fragments sharing atoms that constrain a disputed attachment. A mass difference alone does not prove that relation.

**Close the loop.** A provisional graph proposes expected occupied and empty regions. Observed surprises send messages back to the graph alternatives that would change those regions. The model can retain the graph, reopen a bond, replace a unit or discard the scaffold. Recompute predictions from revised graphs. Train the next decision on mistakes the model actually makes. Keep an explicit path from the spectrum directly to the first graph questions so a bad initial reference cannot determine all later answers.

### 3.3 How this works without an oracle hole

For a retrieved molecule, generate questions from disagreements among candidate graphs and from residuals of the measurement model. For an empty start, predict distributions over elemental inventory, broad connectivity, unit multiplicity and junctions directly from the bag. Let coarse and local evidence interact before committing. Do not hard-route a query through a single scaffold count, formula or adduct. Include valid answers absent from the suggested choices via “other,” recursively refined to atoms and bonds.

Suppose two library candidates agree on a common core and disagree on a side chain. Their disagreement is an excellent question but neither side chain may be right. Enumerate the two hypotheses and an explicit complementary event. If the core itself is uncertain, keep a sibling without that core. A full donor is a shortcut to an existing leaf. A single edit proposes another leaf. A completely novel structure can develop along a separate branch. Score all three by the same normalized structural choices. A structural action is useful if it preserves posterior on the right family and concentrates it on the right key.

A branch’s mass bounds each leaf under a coherent tree. That bound can be loose. A learned estimate of the strongest leaf or top-25 mass helps guide expansion, but is no certificate. Never discard the residual probability merely because a finite search did not enumerate it. Account separately for probability left unresolved, model error and actual exact-key recall. Compute allocation follows from this representation and is secondary to learning it.

## 4. Supervision that could make the model learn

### 4.1 Teach the graph distribution independently of the measurement

Every admitted structure supplies many labeled structural questions without a spectrum. Draw connected regions, disjoint units with missing links, ring-opening problems, whole-group substitutions and empty starts. Teach inventory, occurrence counts, graph distance across withheld boundaries and the joint distribution of bonds needed to finish a graph. Include a valid “leave unchanged” answer. Prevent masked labels from leaking through hydrogen counts, atom typing derived from hidden neighbors, canonical positions, full-graph fingerprints or route IDs. Recompute visible features from the visible graph. Resolve symmetry at the event level.

Distinguish a chemistry prior trained on catalogue frequency from a population prior for the competition. A graph corpus can teach plausibility and still give the wrong odds of being assayed. Evaluate source-held-out conditional log scores and profile errors by popularity. Keep the pure structural prior as a baseline on every masked task. Easy bond reconstruction can be solved from valence. It is useful for validity and poor evidence of spectral understanding.

### 4.2 Measure how many decisions the spectrum changes correctly

For a held-out structural choice y, report

    spectral gain = log₂ p(y | visible graph, metadata, memory, spectra)
                  − log₂ p(y | visible graph, metadata, memory)

A question selected using the spectrum leaks information through its wording. A retrieved scaffold, the alternatives offered and even their order tell a prompt-only model something about the query. Measure absolute spectral gain along the fixed, spectrum-independent tree. For adaptively selected questions compare against a trained prompt-only baseline and label the difference incremental gain *after selection*. Neither baseline receives ranks or embeddings derived from the hidden answer.

Use the same question, owners and access policy. The baseline gets its own trained predictor. A test-time zero mask on a model that never saw one can fake a large gain. Report gain by question type and prior entropy, alongside wrong-spectrum and duplicate-scan controls. Sum along one disjoint path to get key-level log-score gain. Summing overlapping probes double-counts information. This is a measured difference between predictors. It estimates conditional mutual information only under the appropriate population and well-specified distributions.

Separate information from retrieval and information from direct peak reading with three views. First give structural memory only. Next add identities and scores of retrieved references. Finally expose aligned peaks. Retrieval identities already encode the query. Holding them fixed asks what the alignment adds, while recomputing them on a swapped bag tests the entire path. Both comparisons matter.

The [earlier prior experiment](../ideas/conditional-prior-odds.md) found that multiplying rank-derived evidence by popularity lost .24652 on W1. A percentile is not a likelihood ratio. As a calibration diagnostic, sample independent spectra from the same metadata stratum and check whether the average predicted child probability returns to the prior for a fixed parent. For a non-root parent, draw from owners known to satisfy it, with representative weighting. Repeat on held-out sources. Failure can arise from selection, prior mismatch or posterior error. Passing the mean alone is weak because a reader that ignores X also passes.

### 4.3 Supervise the change in the measurement

Pair measured structures with matched acquisition, including unrelated same-formula pairs, scaffold-preserving substitutions and positional changes. The forward direction sees the graphs and acquisition only. On a common resolution grid predict neither, A only, B only or both recorded, followed by a distribution for the intensity change. For unequal mass comparisons include aligned neutral losses. Do not use the target spectrum to select which bins the predictor is allowed to get wrong.

Where independent repeats exist, infer the changed relation on acquisition group one. Commit to predicted changed regions and signs. Score them on group two against a graph-only predictor and a same-molecule repeat control. Exclude mirrors, shared raw acquisitions and mixtures composed of the input scans. A repeatable spectral difference supports the prediction. It does not identify a unique fragmentation pathway. Real isomer pairs can differ in sample preparation and laboratory source. Hold those out and measure residual dependence.

An additional consistency test joins the two directions. Given graphs A and B and independent scan groups X and Y, the change in inferred log odds A versus B after observing Y should match the conditional predictive log-density difference for Y given X under A and B. Use the same prior and memory policy on both sides. This is Bayes’ rule for the joint model. A sum of marginal peak losses is only a composite score, so test exact agreement first on a small normalized outcome, such as occupancy of one predefined disputed interval. Compare an independently fitted unconstrained reader before adding consistency loss. A misspecified simulator can pull a better posterior in the wrong direction.

### 4.4 Train exchange without hiding a one-sided failure

Let a = s(x,A) − s(x,B) and b = s(y,B) − s(y,A). Define I = (a + b)/2 and D = (a − b)/2. Correct exchange needs I > 0. Both independent decisions need **I > |D|**. With a = 9 and b = −3, exchange looks excellent and B still loses its own spectrum. Use separate normalized single-query losses for both directions. Test exchange as an extra contrast. Count cases with I ≤ 0, with 0 < I ≤ |D|, and with I > |D| before and after clearing prior inputs. Do not force D to zero when population odds are genuinely asymmetric.

This issue is empirical. In [ten near controls](../experiments/2026-11-20_legacy_reciprocal-native-versus-swapped-spectra-on-the-measured.md), three writers got nine or ten assignments right but only five both-correct each. The [V4 census](../experiments/2026-11-29_ideate-system_v4-reciprocal-isomer-census.md) found 41,073 component-disjoint pairs but direct coverage of only 14/1,713 historical W1 wrong winners. The transfer test is a plausible wrong rival **with no measured reference**. Hold out both molecules’ families together. Compare pooled single-query and paired training using the same owners and candidate access.

### 4.5 Train on deployment errors without encoding the answer

Use out-of-fold proposals, including false high-confidence catalogue matches, generated distractors, absent truths, and initially correct cases. At each visited partial state label whether the true key is still possible. If yes, supervise its next partition. If no, supervise the earliest commitment to reopen and the correction from a compatible ancestor. For states with uncertain atom alignment use invariant graph predicates or set-valued labels. Never treat a single maximum common subgraph alignment as experimentally observed.

Construct three distinct exercises from one miss. Rank the unmodified natural list with an outside outcome. Teach the true path by graph supervision on a separate view. Revisit the wrong branch and train recovery. During evaluation allow only natural starts. Remove labels and their derived hints from every input. Mine hard errors out of fold and retain ordinary and already-correct examples so that training does not teach “always edit.” If oversampling by error, retain a representative calibration stream and record sampling probabilities.

Use separate gradient probes on the measurement law, structural posterior and final context prior. A rank loss can exploit acquisition or library shortcuts while harming prospective prediction. [Forward-v5 contrastive training](../experiments/2026-12-01_forward-v5_contrastive-v1.md) regressed across five panels. Compare joint updates with a stopped measurement path and a learned residual at identical initialization. Track held-out spectral gain and prospective log score after each change. Apply consistency training only where it improves transfer. This is the point of using Protenix’s selective supervision rather than assuming every loss should backpropagate through every component.

### 4.6 A concrete training update

Draw a family, then an owner and its eligible scans. Use a population-weighted stream alongside a deliberately balanced hard-case stream. For each owner preserve one unaltered deployment view. Construct a second view with a randomly selected level of graph information and reference access. Give the posterior only the visible constraints. In a separate graph-to-measurement pass hide the target acquisition and its derivatives. Predict the next structural answer on the canonical path and on a compatible alternative ordering. Retrieve a previous out-of-fold failure for this owner if available and supervise its retain or reopen decision. Share the encoders, with explicit gradient boundaries around the prior and reliability estimates.

Normalize each objective first by owner. Otherwise a molecule with more peaks, valid graph orderings, scans or proposals silently receives more votes. The full-key path loss is the sum of its conditional log losses. If sampling decisions instead of traversing the path, account for selection probability. Keep per-question averages as diagnostics. Preserve the natural deployment stream for probability calibration. Treat contrast, recurrence, correction and consistency as distinct auxiliary gradients. Inspect per-family gradient agreement with held-out key prediction on development folds and run matched removal comparisons. A favorable gradient cosine by itself cannot establish better deployment behavior.

The closest negative control is a model that sees the same structures, metadata, reference availability, corruption masks and retrieval decisions, with query peaks replaced by an independent acquisition-matched bag. If it predicts the correct edit almost as often, identify which retained inputs reveal the edit. A graph prior legitimately helps. An answer-dependent hole, source or candidate order invalidates the intended spectral comparison.

## 5. What I would actually compare

### The strongest competing explanations

Build the complete design as one comparison target. Preserve a direct conditional alternative that can win without a correct mechanistic decoder. A posterior may exploit patterns the fragmentation model cannot yet express. Conversely, a high-performing list classifier can exploit selection regularities that vanish on another instrument. A fair comparison shares owners, question construction, allowed memory, native distractors, graph representation, acquisition metadata and update exposure.

| Comparison | Prediction if this review is right | Decision if it fails |
|---|---|---|
| Full model versus direct structural posterior with no forward consistency | The full model transfers better on withheld acquisitions and rivals without measured spectra. | Retain the direct posterior if prospective prediction improves without a transferable ranking gain. |
| Existing v33 input, lane-conditioned mean, explicit alternatives, shuffled relations preserving marginals | The first change matters where one mass row has multiple distinct channel preferences. The second matters where rival predictions depend on their joint arrangement. | If corrected means suffice, remove the relational machinery for this path. If no affected rows exist, retire the explanation. |
| Normalized mass versus recurrence plus conditional intensity | Better absence calibration within intensity strata and fewer wrong promotions of candidates missing reproducible diagnostic ions. | If recurrence improves alone, inspect whether such ions distinguish actual rivals. |
| Priors alone, alignment withheld, full memory, matched foreign spectra | Useful spectrum gain survives removal of exact references and source cues. | If gain vanishes only with retrieval rerun, locate it in retrieval. If it persists on foreign bags, audit shortcuts. |
| All-query graph training versus survivor-only list training | Better free-running recovery on natural retriever misses without a corresponding loss of initially correct keys. | If improvement occurs only with inserted truths, the proposal process still fails. |
| Shared posterior versus independently trained writer and judge with identical coverage | More consistent relative odds and better net RR as new keys enter. | Keep the stronger independent model if enforcing consistency degrades transfer. |
| Real out-of-fold mistakes versus synthetic edits at matched change size | More real repairs, fewer damaging changes and higher truth survival after several decisions. | If synthetic controls improve alone, examine wrong-state coverage and target ambiguity. |

### A diagnostic sequence on the same owners

1. **Known answer, unknown observation.** Supply the graph and acquisition. Predict a disjoint held-out scan. Test occupancy, intensity and prediction of rival-specific differences against measured repeat variation. This locates observation error before search enters.
2. **Known units, unknown connections.** Supply the true formula, units and multiplicities. Withhold their links. Measure joint completion probability and exact recovery. Construct indistinguishable structural inputs for reciprocal examples. If even a graph-only predictor solves most cases, condition the spectral comparison on unresolved choices.
3. **Withdraw one privilege at a time.** Hide attachment locations, then multiplicities, then unit identities. Start from the true formula alone, then the measured precursor and metadata. Cross every level with right, acquisition-matched foreign and absent spectra. Removing information can change task difficulty and search branching. Report teacher-forced log score and free-running exact recovery side by side.
4. **Use real proposals.** Compare exact reference, analogue-only, catalogue-only, key-deleted, series-deleted and naturally absent settings. Keep [GC v5](../experiments/2026-12-05_specworld_gc-v5-guided-search-verifier.md) as a serious comparator. Its reported unified@32 reach on z_np is 28/204 including 12 heavy structures. The [zero-training partial-anchor failure](../experiments/2026-12-06_specworld_znp-frag-partial-test.md) concerned GC v4. A failed decoder cannot adjudicate the quality of the structural information supplied to its successor.
5. **Issue the native list.** No forced truth, oracle hole, correct formula hint or paired rival spectrum. Compare natural v13 and v32 access, a common-support replay with recomputed features, and the replacement with its own support. Evaluate new proposals against all incumbent successes they can displace.

At each graph expansion mark the first event that removes every truth-compatible branch. Distinguish a missing answer in the action vocabulary, a low-scored valid action, pruning a viable branch, a wrong irreversible commitment and a correct completed key lost at issuance. For infeasible exhaustive compatibility checks use a known witness path as a lower bound and label unresolved cases unknown. The success of one teacher path does not establish that it is the sole path. Replaying from the first lost correct parent is the corresponding intervention.

### Evaluation that can reject a convincing story

- **Freeze comparisons before fitting.** Group mirrored scans, owners, skeleton families and both sides of reciprocal pairs. Split these groups before retrieving references, mining rivals or fitting calibration. Use eligible references according to the declared deployment regime. Withholding a truth by validation label simulates an access condition. It is never a switch available on an unknown query. Keep H2 sealed. Repeated inspection makes the 1,012-query panel development evidence.
- **Separate chemistry shift from detector shift.** Evaluate a crossed table of familiar versus held-out chemistry and familiar versus held-out acquisition. Where a cell lacks coverage, say so. A source-held-out test changes both at once. Use repeated molecules across acquisition regimes and different molecules on the same instrument as complementary controls. A model can succeed by identifying the lab. Refit the null on metadata alone and compare against an acquisition-matched foreign bag.
- **Test for structural shortcuts.** Shuffle candidate order, atom numbering, equivalent port labels and scan order. Duplicate a proposal by another route, add an exact digital copy of a scan, or add a known irrelevant alternative without changing evidence. Canonical key mass should be stable to duplicates. A genuinely new measured reference or independent scan can change odds. Preserve the old fixed-evidence output mask as a separate control.
- **Read uncertainty at the decision scale.** For every model report eligible queries, families, support, conditional and all-query scores, probability on the true key or outside event, and gains and losses in reciprocal rank. Bootstrap paired families jointly across cells so repeated owners stay together. Report np250, low- and high-literature NP, heavy550 without twins, public, e180, C3 and CHO-only, plus prior-free C2. Use the registered primary mix and exact companion. If a cell has no qualifying pairs its result is undefined. Do not transport a conditional pair result by multiplying by guessed hidden prevalence.
- **Trace the served artifact.** Compare key and order parity, ties, failures and unsupported rows on the exact served path. Keep the family of model, candidate access and evidence version explicit. Use the public result to decide cross-family replacement. A confidence interval on this replay cannot express distribution shift.

### What I would ask the leads to prioritize

**Measurement and representation.** Own the lane-conditioned fragment test, scan-relative template coordinates and held-out ion recurrence together. Produce the smallest counterexamples before interpreting an expensive arm. Report how frequently each condition arises among actual high-ranked errors. Keep the matched live/frozen contrast, overlap control, gradient audit and correspondence shuffle already in the [v33 addendum](../experiments/2026-12-11_v33_joint-forward-pairformer-factorial.md). Passing them does not validate the target semantics.

**Molecular inference.** Own the shared partial-graph posterior, all-query supervision and independent direct-posterior challenger. The first deliverable worth judging is one model that can take the same owner from a known graph through the withdrawal sequence to a free-running prediction, with a readable account of where the correct answer disappeared. Evaluate members and genuinely absent structures together. Keep the incumbent’s best complete donors available to the new model in the matched comparison.

**The deciding outcome.** A model that improves only measured-pair matching has learned a restricted task. One that improves only graph validity has learned chemistry. One that predicts repeatable ion changes, places more probability on correct unseen graph decisions and recovers more exact keys without displacing the gains elsewhere has evidence for replacing the decomposition itself.

New claims are registered as [structural event inference](../ideas/graph-event-posterior.md) and [ion occurrence](../ideas/ion-occurrence.md). This is a design and code review. The arithmetic uses existing artifacts. The proposed tests have no new fitted results.
