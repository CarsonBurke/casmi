# Why the truth loses on the v7-fix shelf

**Keep v7-fix (.518) as the board control.** Same-formula ordering
accounts for a +.147 class-weighted RR oracle on the W1 shelf, or
+.105–.116 if genuinely PubChem-absent queries provide zero transferable
gain. Across 24 CPU-only cycles, no frozen intervention earned a release
recommendation. The live ordering bet is SpecReader A's learned residual
on frozen Forward-v4. The closing synthesis follows.

## Where the rank is lost

| v7-fix control | Owners | Truth reached | Strictly outranked | Rank-one or tied at max | MRR@25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 disjoint, Stage 2 held folds | 1,713 | 1,274 | 360 | 914 | .59011 plain / .59629 class mix |
| H1, exact native Stage 2 | 154 | 145 | 80 | 65 | .52724 |
| NP500 right, blind native Stage 2 | 500 | 482 | 131 | 351 | — |
| H1, native issued top 25 | 154 | 118 | 58 | 60 | .48523 |
| NP500 right, native issued top 25 | 500 | 480 | 108 | 372 | .82126 |

W1 Stage 2 uses frozen native weights out of fold and excludes donor-linked
owners. One historical query has no score tape and stays in the denominator
as a miss. H1 native is the exact archived pre-C2 shortlist with reproduced
scores. NP500 native uses the signed shortlist mask and resolves candidates
that can share the truth key. Its native row reports reach and strict
outranking. The issued rows use the actual ordered lists and count each
competition key once. The NP500 .82126 measures the issued answers. The
earlier .719 estimate in the [served error audit](../experiments/2026-11-28_serve-errors_failure-mode-ranking.md)
ranks the scored answer table by score and ordinary InChIKey14. This
difference in estimands is large enough to affect any ordering budget.

| Top rival on a reached loss | W1 (360) | H1 (80) | NP500 (131) |
| --- | ---: | ---: | ---: |
| Same formula | 349 | 78 | 118 |
| Skeletal | 150 | 30 | 49 |
| Substituent or glycoside position | 76 | 18 | 34 |
| Same skeleton, distinct metric key | 0 | 0 | 0 |
| Ring versus acyclic | 8 | 4 | 0 |
| Other same-formula relation | 115 | 26 | 35 |
| Different formula | 11 | 2 | 13 |

Positional labels use cached scaffold, substituent and glycoside annotations.
A distinct metric key on the same heavy-atom skeleton would flag a
tautomer-adjacent or bond-order candidate. None occurred in the exact
rank-one pairs.
Stereochemical variants and tautomers collapsed by the metric cannot
outrank their own truth key. Of the 360 W1 misses, 326 have only same-formula
rivals above the truth and 64 have the truth below rank 25. A top-two swap
can use only 122 same-formula rank-two opportunities.

**Forward evidence.** On the baseline mistakes, the legacy peak readout
likes the truth more than the winner in 117/360 W1 and 19/80 H1 cases. Omni
agrees with it on 53/360 and 7/80 respectively. The v7-fix ensemble serves
Forward-v2. The separate Forward-v4 comparator favors the truth on 23/73
exact drawing pairs on W1, 20/56 on H1 and 1/1 on NP500 right. The
independently signed Forward-v2 fragment assay covers both exact keys on
87/360, 4/80 and 25/131. Median shared observed-peak weight is
.512/.412/.459 and the median differential support on W1 and NP500 is zero.
Only 71/0/0 pairs in those matched subsets meet that assay's clean-pair
exposure check. Peak support and a whole-shelf ordering delta remain
different measurements. [Forward assay](../experiments/2026-11-26_frag-physics_equal-support.md)

**Prior direction.** The W1 winner has more PubChem synonyms on 174/360
and more literature on 137/360. The truth leads on 117 and 72. H1 flips
the synonym comparison (truth 54, rival 24, tie 2) even while literature
leans toward the rival (5 vs 31, tie 44). The rival alone has COCONUT/LOTUS
membership on 92 W1 losses, all C3, 28 H1 losses and six NP500 losses.
On NP500 the truth alone is curated on 33. The W1 membership effect
partly measures the design of simulated absence. The [nopop board probe](../experiments/2026-11-24_lead_board-member-advantage-from-nopop.md)
still loses .016 in a contrast that also changes overlays.

**Acquisition.** W1 reaches the truth on 436/512 queries with no recorded
CE, 156/227 with one distinct reported CE vector and 682/974 with multiple
vectors. Of those reached, 167, 50 and 143 lose. Forward-v2 readout and
Omni jointly favor the truth on 29/167, 6/50 and 18/143 losses. timsTOF
loses on 92/561 reached W1 owners, Orbitrap 93/319, QTOF 142/318 and mixed
Orbitrap/QTOF 31/70. H1 is Orbitrap with about 13 scans per query and no CE
recorded in the serving store. NP500 right is mostly QTOF (430/500) with
70 timsTOF owners. Missing CE occurs on 320/500 and its native loss count
is 85/320 versus 46/180 with CE. CE vectors can represent stepped/ramped
acquisitions. Domain, source, similarity to training and bag size all
vary across these strata. These are descriptive differences.

## Ranked bets

Weights are C1 .16, C2 .45 and C3 .39. The affected share includes all
queries satisfying the stated opportunity definition. Multiplying by
their mean recoverable RR gives a perfect-conversion oracle before harms.
For sensitivity, assign .20–.27 absolute board weight to truly
PubChem-absent queries within C3 and give those queries zero transferable
gain. This scales only the C3 contribution by 1 − absent/.39. A method
that works on generated absent truths could recover some of the omitted
mass. Probabilities are judgments for reaching **net** +.02 MRR on the
hidden board after a successful implementation. The bets overlap.

### 1. Suppress rivals with contradictory chemistry — 10%

Keep the measured precursor/formula and ion carrier explicit. For each
candidate, compare diagnostic fragments at attachment sites and ring
junctions. Promote a candidate only if it survives the same disproof
checks applied to its competitors. Include both measured exclusive ions
and confidently predicted-but-missing ions. This differs from adding a
fragment coverage score for each candidate independently.

Position alone affects 4.47% of the W1 mix with .614 mean recoverable RR.
That gives **+.0275** at perfection and **+.017–.020** with zero absent
transfer. Ring/chain alone offers +.0034. The rank-one skeletal category
reaches +.0809 at perfection and spans several mechanisms. +.02 requires reaching multiple
structural classes and converting roughly a fifth of the wider
same-formula budget after transfer, before harms. A practical first
target is +.006–.012 gross in position cases at 35–60% conversion.

Cheapest decisive check is a predeclared support-versus-absence contrast
on the signed comparable emissions for exact rival pairs, stratified by
chemistry. Read all higher rivals and rank-one controls and match ion
detectability by acquisition. Roughly 30–90 CPU-s from archived emissions
where both sides exist. Kill the bounded edit-class rule if it stays below
+.02 even at its coverage oracle. Kill broad disproof if right/wrong
spectrum contrasts on fixed pairs have similar switch rates or held
pair gains vanish after fusion. Red team. The older absent-peak penalty
helped standalone NP500 (~+.020) after tuning its weight there, then
lost that gain in the blend. Mass-only evidence will miss rearrangements,
and positional convenience labels can overstate coverage.
[Absent-peak attempts](absent-peak-evidence.md)

### 2. Validate rival-specific fragment evidence across acquisitions — 8%

Use the signed peak differences between candidates, estimate what can be
seen in each acquisition, and retain only evidence that predicts what
happens in a separate acquisition. Penalize predicted ions that should
be detectable when emissions are available. Retain the existing odds
when the evidence is weak. Extend the check to every above-threshold
alternative. A rule limited to two candidates has a structural ceiling.

The all-higher-rivals-same-formula population is 20.65% of the W1 class mix
with .713 mean recoverable RR, an oracle of **+.1473** or **+.105–.116**
under zero absent transfer. Converting 20–25% of that adjusted loss gives
+.021–.029 before harming correct incumbents. A strict recorded-CE
top-two policy has only +.0167 at perfection before transfer. Broader
coverage must come from candidates below rank two or from when CE is
missing. The current top-five agreement challenge fired on 191 W1 and 17
H1. It rescued 16 and one while demoting 80 and nine correct rank-one
answers. Class-weighted W1 Δ −.02632 [−.03894, −.01876], H1 Δ −.03582
[−.06559, −.00981]. Part of the proposed mechanism hinges on evidence the
frozen scalar outputs did not retain.

The predeclared same-formula top-two swap based on observed exclusive
support fails below. A follow-up must use scored fragment trajectories
that predict the held acquisition, including strength and absence, and
must handle small bags. Use the same fixed pairs to compute a directional
right-spectrum vs matched wrong-spectrum contrast from archived ion
emissions, with a one-acquisition control (30–120 CPU-s where both
candidates have compatible emissions). Kill the mechanism if it cannot
beat the same-cell control and establish an adjusted >+.02 coverage
budget before fitting.

Red team. A finite density can reflect a permissive grammar. Common
adducts and near-identical repeats can agree for the same wrong reason.
Missing CE and the W1 compound/source mix can create a spurious
acquisition effect. The previous protocol-cell and scan-weight checks
were flat. SpecReader B's near-first third read fell to .221 versus
Forward-v4 .457 [Δ −.237, 95% CI −.259 to −.214]. This bet requires a
physical held-acquisition contrast rather than adding near negatives
or repeating A's frozen-Forward residual. [Protocol-cell weighting](protocol-cell-weighting.md) ·
[SpecReader B](../experiments/2026-11-28_specworld_specreader-cross.md) ·
[Idea](acquisition-replicated-rival-veto.md)

### 3. Correct provenance only when the acquisition contradicts it — 7%

Use a portable prior on being an independently identifiable sample
conditioned on acquisition and catalogue state. Trust it on ambiguous
spectra, and let physical evidence change its odds in both directions.
Treat measured library provenance separately from catalogue popularity.
Evaluate an incremental prior against the exact frozen policy.

W1 cases where the incumbent winner leads on synonyms affect 10.33%
of the board class mix. Perfect conversion gives +.0774, or +.045–.053
with zero absent transfer. Only 39 baseline mistakes have both readers
backing truth against that synonym direction. These are 2.22% of the
mix with mean RR recovery .633, a ceiling of **+.0140** or **+.007–.009**
with zero absent transfer. Even a 50% conversion of the measured
contradictions gives +.0035–.0045 gross in the sensitivity. The path to
+.02 needs additional independent evidence.

Cheapest decisive experiment is one frozen odds challenge with two
predeclared prior directions, tested against synonymous-feature ties
and rank-one controls on W1 native and H1. Reuse existing score columns
and NP500 fixed-key contrasts (15–60 CPU-s, zero fits). Kill a rule if it
harms H1 or merely switches synthetic C3 member flags. Kill the prior
replacement if it cannot isolate a cue that clears the +.02 adjusted
coverage gate. Red team. H1 standards carry synonyms as a selection
prior, and vendors can identify the actual assay plate on development.
NP500 curated membership more often favors the truth. Blanket prior
removal already failed the board and a frozen noprov alternative failed
H1/NP500 noninferiority. [Physical sample prior](physical-sample-prior.md) ·
[Frozen noprov](../experiments/2026-11-28_kaggle_active-v8-noprov.md)

### 4. Infer biosynthetic plausibility from an independent analogue — 5%

Infer a precursor or scaffold family from independently identified analogues
and test whether the candidate's specific reaction path conserves the observed
aglycone and produces the measured fragments. Apply it to catalogue and
generated structures with the same chemistry, and integrate over ambiguous
precursors. Measure directional support beyond generic NP membership.

The observed substitution, side-chain and position categories are 8.27%
of the class mix with .673 mean RR recovery, an oracle of **+.0557**.
With zero absent transfer it is **+.038–.043**. At 20% conversion this
is +.008 gross. A +.02 gain requires over half that adjusted RR budget
after charging wrong suppressions. These categories indicate eligible
chemistry and say little about how often an independently inferred donor
can distinguish the rivals. Membership has opposite direction on NP500.
The older LOTUS batch prior lost −.00309 on NP500 and even its revealed
family oracle was +.01929.

Cheapest decisive check is to intersect the archived top analogues with
the guarded matched reaction/structure pairs and compare directional
reaction witnesses with reversed-edge placebo and score-only controls.
Use existing graph and analogue stores (30–120 CPU-s, zero fits). Kill
if the independent donor coverage oracle is <+.02 or the gain vanishes
under isolate/collection exclusion. Red team. A deposited derivative
or an assay plate can expose the correct key or family, especially
for simulated absence. Collapse all copies and exclude held identity
routes before conditioning. A finite graph-edit menu is a probe, whereas
the mechanism requires arbitrarily rich reaction paths.
[Biosynthesis prior](biosynthesis-prior.md) ·
[LOTUS falsifier](../experiments/2026-11-26_codex-lotus-eb_batch-taxonomy.md)

## Second pass on acquisition consensus

The top two native candidates stayed fixed. The predeclared rule swapped
them when runner-up-exclusive observed peak weight beat winner-exclusive
weight by .03 in the first scan of two distinct recorded cells. Wins
and harms count all owners. The cells describe recorded acquisition
conditions, which can share errors.

| Policy | W1 swaps / rescues / harms | W1 class-mix Δ MRR@25 (95% CI) | H1 Δ MRR@25 (95% CI) |
| --- | ---: | ---: | ---: |
| First scan | 113 / 4 / 47 | −.01262 [−.01590, −.00889] | −.00325 [−.01701, +.00974] |
| Mean across scans | 104 / 3 / 42 | −.01064 [−.01446, −.00694] | .00000 [−.00993, +.00915] |
| Agreement across recorded cells | 36 / 1 / 15 | −.00347 [−.00445, −.00112] | No eligible cells |
| Two scans in one cell | 6 / 0 / 3 | −.00076 [−.00254, .00000] | +.00325 [−.00676, +.01534] |

On the 118 W1 queries eligible for both two-scan policies, neither
changed truth rank. In top-two pairs containing the truth, the
threshold-free AUROC of mean exclusive weight for preferring the
rank-two truth was .486 on W1, .507 on W1 with multiple cells and
.523 on H1. The stricter trigger shrinks coverage. At perfection the
cross-cell rule reaches +.02171 on the W1 class mix and +.01751–.01860
with zero hidden-absence transfer. Its smaller negative delta provides
no evidence of better discrimination.

This kills the frozen observed-support override and lowers my
probability for the broader acquisition idea from 15% to 8%.
Candidate-specific false predictions, intensity trajectories, and
better handling of missing CE remain open. The separate system
red team puts the C1/C2 top-five rescue oracle at +.05886, falling
to +.00771 if an archived higher rival must qualify for independent
replicates. Run the absent-emission contrast before spending compute
on a new reader or prior fit.
[Independent coverage check](../experiments/2026-11-28_ideate-system_ordering-redteam.md) ·
[Second-pass receipt](../../data/tmp/ideate_order_20261128/attack-final.log)

The [shelf audit record](../experiments/2026-11-28_ideate-order_shelf-audit.md)
binds the artifact scopes and predeclared checks. The checks do not access
H2, introduce V4 exposures or add any trained weights. Producer exposure
in historical tapes remains a limit on interpreting the results.

## Continuous ideation · cycle 1

1. **Conserved-ion disproof.** Penalize only missing products that
   distinguish two structures after integrating over carrier and
   energy. The failed observed-support override never saw this
   negative evidence. Scope the archived differential penalty against
   the native control before reading a new reader. Prior 10% for +.02.
2. **Adduct agreement on neutral losses.** Fragments that retain
   different carriers can represent the same elemental loss. Collapse
   that common chemistry before looking for conflicting structural
   evidence, then use agreement across carriers to rule out peaks from
   coisolates. This could make acquisition consensus informative even
   when CE is missing. Prior 6% for +.02. Count existing mixed-carrier
   opportunities before seeking ions.
3. **Precursor survival as a calibration reference.** An isolated
   precursor and fragments from the same scan can carry a relative
   fragmentation depth measurement. Transfer a breakdown curve
   by survival and several conserved losses, keeping adduct explicit.
   This differs from reading CE from metadata or assigning a weight
   to the scan. Prior 6% for +.02. An equal-energy replicate check
   should establish whether the axis is stable.
4. **Chemical precursor inference independent of catalogue labels.**
   Infer which attached group was lost under multiple observations,
   then use a prior on transformations of the surviving scaffold.
   This couples the plausible part of biosynthesis to the conserved
   ion evidence. Bind parent witnesses and disallow same-key donors.
   Prior 6% for +.02. A wrong-adduct or reversed-edge control must
   remove the effect.

**Read.** Conserved-ion disproof lost −.00074 [−.00239,0] when the
archived penalty introduced new top-two flips against native W1.
Zero rescues, three demotions. Its exact coverage ceiling is +.00130
[0,+.00259], even with perfect selection. PP NP500 pair wins stayed
16/37. This kills the archived penalty as a native intervention.
Disproof with appropriate ion detectability and wider coverage stays
open. I revise the broader +.02 odds from 10% to 7%.
[Cycle 1](../experiments/2026-11-28_ideate-order_missing-ion-transport.md)

**Calibration.** The first audit overestimated the value of combining
already-correlated features. The second pass and cycle 1 correctly
anticipated coverage or discrimination failures. None of these tests
resolves the broader +.02 endpoint, so the idea priors cannot yet be
scored against realized board gains.

## Continuous ideation · cycle 2

1. **Carrier independence as a coverage test.** Two different
   cations on the same measured molecule can validate neutral-loss
   assignments. This requires actually measured carrier diversity.
   A mask on nominal ion types is too generous. Prior 6% for +.02.
2. **Put single-carrier bags in a common coordinate system.** Build
   matched reference distributions over neutral losses by molecular
   family and precursor mass. Integrate product-carrier uncertainty
   instead of subtracting the carrier mass blindly. This borrows
   from multicarrier translation without requiring multiple ions at
   serve time. Prior 8% for +.02. Hold out the reference source and
   compare against the common-loss frequency as a placebo.
3. **Score fragment genealogy.** Pairs of intense losses observed
   together can violate a specific candidate's connected fragmentation
   paths even if each loss is independently feasible. The method
   distinguishes a path that fits masses from a joint explanation.
   Prior 8% for +.02. Watch overlap with the existing cascade and
   confirm path-specific gain on the exact higher rivals.
4. **Treat diagnostic peaks as competing explanations from two molecules.**
   An intense peak may belong to a coisolated precursor or to the
   visible candidate. Demand that the two explanations account for
   the full spectrum with consistent adduct, precursor window and
   fragment response, and reduce the evidence of peaks assigned to
   the nuisance component. Prior 5% for +.02. Bounds from the
   off-lattice regime alone cannot establish coisolation.

**Read.** My prediction that different measured positive carriers
would leave less than +.010 ordering room was too pessimistic.
The adjusted W1 ceiling is +.0212–.0231 across all ranks, but only
+.0063–.0064 for same-formula top two. The strict gate covers 195 W1
and 156 NP500 owners. It covers zero H1 owners. Even at 20%
conversion, the all-rank version adds only +.0042–.0046 before harm.
I move the dual-carrier-only +.02 probability from 6% to 4%. The
single-carrier transfer hypothesis retains 8% while it lacks a test.
[Cycle 2](../experiments/2026-11-28_ideate-order_carrier-coverage.md)

**Calibration.** The first explicitly probabilistic proxy forecast
assigned 80% to a <+.010 adjusted ceiling and was wrong. Brier
loss .64 on that one binary forecast. The error was equating
carrier diversity with the much narrower pure-carrier deficit.

## Continuous ideation · cycle 3

1. **Score the same predicted pathway under two positive carriers.**
   Conserved loss coordinates are the experiment, and the same raw
   peaks at true vs offset mass are the negative control. Stronger
   alignment alone could arise from ubiquitous water or sugar losses.
   Prior 4% for +.02 as a dual-carrier-only predictor.
2. **Estimate a collision-energy ordering without knowing the units.**
   Order scans by survival of the precursor and ancestral fragments.
   Require a common candidate to predict the appearance and depletion
   order before using quantitative intensities. The earlier frozen
   CE recovery ([frozen acquisition](../experiments/2026-11-26_codex-tta-cal_frozen-acquisition.md))
   asked for an effective absolute energy. The partial-order signal
   could survive instrumentation recalibration. Prior 7% for +.02.
3. **Negative controls for universally common ions.** Detect which
   of a candidate's predicted missing or observed products are
   frequent among incompatible unrelated structures at the same
   precursor mass. Jointly debias absence and support using that
   reference distribution. Prior 8% for +.02. The wrong-spectrum arm
   with fixed drawings must lose any apparent identification power.
4. **Find common chemistry across an owner's repeated spectra with
   different backgrounds.** Treat peak groups that repeat across
   acquisitions as a decomposition into structure, source and
   interference components. The components can be learned
   lexicographically from repeated loss patterns and m/z overlays
   before a candidate is proposed. Prior 7% for +.02. Require evidence
   beyond an ordinary library search on the common spectrum.

**Read.** Shared losses are real at the mass-match level. They carry
6.23% of observed weight across 175 exact W1 pairs, versus .08%
with offset loss axes and 16.59% with raw m/z matches. The frozen
candidate-exclusive two-scan rule makes no switches. Using the
same scans without loss alignment makes four, for zero rescues and
one harm. The exact rank-two recovery ceiling is +.00516. I lower
the dual-carrier-only mechanism from 4% to 2% for +.02.
[Cycle 3](../experiments/2026-11-28_ideate-order_shared-loss-specificity.md)

**Calibration after three cycles.** Two of three probabilistic proxy
forecasts hit, with a mean predicted event probability of .733 and
Brier loss .273. This sample is too small to infer probability
calibration. The specific weak spot is forecasting coverage from
line-level summaries. Candidate-level evidence has been weaker
than mechanism plausibility alone suggested. I now size the
observable eligibility before assigning implementation odds.

## Continuous ideation · cycle 4

1. **Allocate conflicting exact keys across owners.** Independently
   measured spectra can distinguish repeat acquisitions from two
   molecules that have been assigned the same candidate. If both
   owners declare incompatible fragment evidence, score costly
   conflicts jointly. Prior 7% for +.02, with a narrow early audit
   on collided winner keys.
2. **Use a motif graph with negative edges.** Molecular networking
   usually assumes a similar fragment supports a shared structure.
   Add exclusions for motif combinations that cannot occupy the
   same topology simultaneously. The graph can link formulas
   farther apart than one methyl step. Prior 6% for +.02. Test
   edge direction with unrelated precursor-matched controls.
3. **Use out-of-context loss occurrence as the prior.** Reference
   loss frequencies from molecules where a candidate motif is
   absent put a price on generic cleavages and rare rival-specific
   fragments. Factual support should determine how much a loss
   separates rivals, instead of global peak or structure popularity.
   Prior 8% for +.02. Exact signed pairs make an inexpensive
   comparison possible where emission tapes record motif products.
4. **Let corroborated motif annotations propose the shelf.** Read
   every query as a distribution of motif constraints. Assemble
   structures satisfying enough independent fragment observations,
   and rank by how many constraints each path explains. Candidates
   already on the shelf can receive an additional proof from the
   same assembly path. Prior 7% for +.02. An oracle should count
   whether held truths satisfy multiple independent constraints
   in the first place.

**Read.** Five W1 pairs share a winner key. At perfection, fixing
every ordering loss on them recovers +.00732–.00751 after the
hidden-absence adjustment. Top-two repair gives +.00119. The
fixed margin auction is flat on W1 and −.00325 on H1. NP500's issued
winners contain zero collisions. The exact-key lever moves from 7%
to ≤1% for +.02. Grouped inference over looser motifs is a separate
bet. [Cycle 4](../experiments/2026-11-28_ideate-order_cross-query-key-collisions.md)

## Continuous ideation · cycle 5

1. **Let two candidates compete on relative abundance of shared
   products.** A shared ion's availability is weak evidence, but
   its intensity relative to other shared ions can test whether the
   candidate predicted the observed fragmentation. Trace whether
   removing occupancy and total mass improves the exact native
   decision rather than the forward reader alone. Prior 8% for +.02.
2. **Use within-bag intensity ranks when normalization is unreliable.**
   Learn which products consistently outrank which other products
   under the same precursor. Ordinal shape could survive changes in
   acquisition dynamic range and make missing CE less important.
   Prior 6% for +.02. Use raw, normalized and order-only shared products
   on the same pairs.
3. **Expose model disagreement in physically identical coordinates.**
   Normalize two emission readers to identical observed support
   and ask which direction survives when structure disappears from
   the shared product masses. Disagreement can locate which response
   channel needs missing evidence. Prior 7% for +.02. A raw vote
   already failed and this retains the actual disagreement locus.
4. **Use intensity errors to revise a structure rather than a score.**
   If both candidates give the same shared products but make opposite
   abundance errors, infer the local branch change required to
   explain the observed products, then feed it to the proposal
   process. Prior 6% for +.02. A candidate edit needs a repeated
   error associated with the same site, above shuffled-spectrum rate.

**Read.** The shared-peak shape AUROC rises from .563 uniform and
.554 rotated to .596 with measured weights on exact native W1
pairs, but falls to .524 from .576/.622 on H1. Using measured
shape to reorder costs −.03576 [−.04616,−.02695] on W1 and
−.03571 [−.06536,−.00649] on H1. The W1 direction effect is
real relative to these controls. The frozen overlay is killed,
and I reduce the broader common-ion intensity intervention
from 8% to 5% for +.02. [Cycle 5](../experiments/2026-11-28_ideate-order_common-intensity-decision.md)

## Continuous ideation · cycle 6

1. **Price relative-intensity evidence at the decision boundary.**
   An incumbent with a strong margin should need strong contrary
   evidence. A small gap is useful only if the new evidence also
   exceeds its own support-preserving controls. The joint gate tests
   this interaction. Prior 5% for +.02, 10% for +.01.
2. **Capture the evidence unique to a second reader by conditioning
   on the response of the first.** A reader vote double-counts
   correlated support. A conditional posterior should explain what
   the new reader knows that the frozen reader fails to simulate.
   Prior 8% for +.02. A second reader must provide a wrong-spectrum
   matched residual on candidates the incumbent actually confuses.
3. **Model the order in which competing substructures are eliminated.**
   A posterior over motif branches can acquire a short attention
   history rather than collapse every score into one number. This
   allows uncertain decisions at one branch without corrupting the
   others. Prior 7% for +.02. Compare with simply narrowing the shelf.
4. **Measure whether calibrated indecision predicts late tail losses.**
   A small top gap can mean genuine ambiguity or two weak candidates.
   The latter should trigger a structure proposal callback rather
   than swapping arbitrary incumbents. Prior 8% for +.02. Size reached
   and unreached truth separately across score-gap and evidence strata.

**Read.** The lowest incumbent margin quartile has a +.01810 W1
class-mix rank-two oracle. Measured shape alone in that quartile
gives +.00120 on W1 and +.00649 H1, both with intervals crossing
zero. Adding the control-excess requirement yields +.00028
[−.00075,+.00061] W1 and +.00325 [0,+.00993] H1. It trades
away most of the gross gain. The available shape still costs
too much relative to the small set of wins. Prior for +.02
with this static policy now <1%.
[Cycle 6](../experiments/2026-11-28_ideate-order_uncertainty-shape-gate.md)

**Calibration after six cycles.** Seven of nine registered
binary proxy forecasts hit. Mean stated probability .733,
Brier .185. Two misses matter. I was too pessimistic about
carrier eligibility and about the sign of a highly selective
shape gate. In both cases the +.01 policy gate still fails.
I was too optimistic early about the amount of independent
evidence already present in scalar reader votes. The board
effect probabilities remain judgments because these tests
measure archive mechanics and bounds.

## Continuous ideation · cycle 7

1. **Route based on what kind of failure a score encodes.** A
   small native gap suggests ambiguity among candidates. Two weak
   candidates suggest a missing choice. Put this distinction to a
   fixed-budget test with the actual held slate and clean K16 keys.
   Prior 10% of +.02 through a targeted search and reread policy.
2. **Buy an observation only if it changes the decision.** Evaluate
   whether a resolver, analog or predicted fragment disagrees with
   the current winner in a way that could change placement. Spend
   compute to predict only that observation. Prior 8% of +.02.
3. **Send a low-confidence formula to another nomination channel.**
   Two competing formulas can look like a structural ranking failure.
   Read only one additional formula's spectral constraint evidence
   when available, then keep the existing candidate for comparison.
   Prior 9% of +.02. Existing formula-bucket allocation sets the
   comparator.
4. **Probe whether hard probability belongs to the answer class
   or the exact structure.** Posterior uncertainty can be intrinsic
   to the measured molecule or due to a missing substance. A coarse
   predicted scaffold with high confidence can support complex
   local decoding even when the exact field is poorly calibrated.
   Prior 9% of +.02. Require gains outside de novo donor overlap.

**Read.** The gap did identify more reached errors (149 vs 129),
but fewer class-weighted recovery points than low top score by
−.00462 [−.02338,+.00825]. Low top score finds only five extra
K16 truths, +.00264 [−.00101,+.00602] weighted. Both signed
predictions miss. Native confidence can find low-RR owners,
while the distinction between weak evidence and missing structure
needs a separate observation. I lower the present confidence-only
splice from 10% to 5% for +.02. The archive's +.0795–.0906 adjusted
combined oracle supports a better oracle-action router if both
actions themselves become reliable.
[Cycle 7](../experiments/2026-11-28_ideate-order_native-margin-routing.md)

## Continuous ideation · cycle 8

1. **Allocate evidence over physical forms of one answer.** A
   molecule with more scored aliases has more chances to win the
   max. Physical protomers and tautomers should add evidence
   through an acquisition-conditioned mixture. The urgent check
   is whether choosing the highest-scoring drawing even causes
   enough v7-fix errors for the correction to matter. Prior 15%
   for +.01 from a fixed-shelf change before sizing.
2. **Independently supported reaction paths deserve additive weight.**
   Multiple catalogue routes help when the witnesses are chemically
   distinct. Enumeration duplicates of a single edit do not supply
   independent evidence. Separate physical-form multiplicity from
   graph-route multiplicity. Prior 8% for +.02 for independent
   directional routes, conditional on copy and family closure.
3. **Score evidence for the answer identity instead of the drawing
   used to simulate it.** Fragmentation operates on transient ion
   states. A correct key's physical ensemble may make products
   absent from the stored reference drawing. Trigger a chemistry
   state search for the leading rival only when the observed peak
   family demands it. Prior 8% for +.02, with current shelf alias
   reach as one lower bound on the available mechanisms.
4. **Marginalize uncertain product identities before ranking.** A
   measured peak can have many feasible elemental assignments.
   Certain assignments can be uniquely related to a branch even if
   their mass match is shared. Charge each assignment only once
   and reduce ambiguity with complementary losses. Prior 7% for
   +.02. The existing lattice support audits are overgenerous here
   because they count any match independently.

**Read.** Multiplicity is common somewhere on the W1 shelf, but
only 140/1,713 winners have it. Max→log-mean-exp costs −.00658
[−.00912,−.00232]; a count penalty costs −.00987. Even removing
all alias-bearing false keys gives +.00905 [.00531,.01874] at
perfect deployment and +.00760–.00798 under the adjusted point
arithmetic. The near-neutral prediction missed. The fixed
correction moves from 15% to 2% for +.01. Physical state coverage
remains a distinct question.
[Cycle 8](../experiments/2026-11-28_ideate-order_metric-key-order-statistic.md)

## Continuous ideation · cycle 9

1. **Falsify a rival using its own replicate envelope.** A confident
   mismatch against independently recorded spectra for a rival
   could remove it without requiring a spectrum for the truth.
   Warned by prior veto failures, measure both maximum support and
   exact acquisition coverage before changing scores. Prior 12%
   for +.01.
2. **Use charge-opposed products from the same cleavage.** An
   observed protonated product and a deprotonated product can
   represent opposite components of one candidate's connected
   cleavage. Match both ends of the structure's same cut and
   neutral mass balance rather than checking repeated losses.
   Prior 7% for +.02, conditional on dual-polarity coverage.
3. **Treat spectral library evidence as a range of conditional
   response distributions.** One spectrum nearest the query
   conflates tolerance to protocol shift with meaningful overlap.
   Use copy-closed same-key ranges under matched protocols even
   when a query has no diagnosis by exact reference. Prior 8%
   for +.02. Orthogonality requires a held reference distribution
   rather than a duplicate spectrum.
4. **Counterexample search at the fragment graph level.** Ask what
   synthetic product pattern could distinguish two supported
   candidate graphs. Rank alternative explanations by whether any
   existing measured scan already contains that counterexample.
   Prior 8% for +.02. Avoid conditioning support on a catalogue
   motif known only from the truth.

**Read.** Dropping every independently measured false key above
truth would buy +.01127 [.00718,.01864] on the historical W1
class mix, or +.00918–.00973 with zero absent transfer. Within
the old matched-cell regime it buys +.00431 [.00118,.00854].
Both proxy forecasts hit. Scope remains thin before pricing
false positive exclusions. I reduce +.01 odds for a
rival-only archived-library envelope from 12% to 4%.
[Cycle 9](../experiments/2026-11-28_ideate-order_rival-only-library-envelope.md)

**Calibration after nine cycles.** Ten of 15 binary proxy forecasts
hit, against mean stated confidence .727. Brier .230. The largest
misses in this block were assuming low margin identifies which
intervention to buy and expecting alias pooling to be nearly
neutral. Both ingredients were individually plausible, yet their
gates were sensitive to how native ranking already uses them. I
have been modestly overconfident on these proxy forecasts. The
strongest empirical constraint remains the exact-shelf harm and
coverage accounting.

## Continuous ideation · cycle 10

1. **Witness both sides of the same cut across polarities.**
   A neutral-loss match under two carriers can be generic.
   Two opposite-polarity observed products can constrain the
   identities of both connected cut components. The stronger
   chemical constraint may matter on a smaller eligible group.
   Prior 7% for +.02 before the test.
2. **Use negative space in complementary products.** If a
   candidate-specific cut has a conserved neutral fragment,
   downstream product genealogy can corroborate it even when
   charge only lands on one side. Prior 8% of +.02. Require a
   shared path, not just mass sums of independent ions.
3. **Let a topology be uncertain between plausible charge sites.**
   Rather than chemically broadening cuts for all candidates,
   gate plausible charge carriers by observed daughter charge
   and known local functional groups. Prior 8% for +.02.
   A broad assignment that improves coverage without opposite
   candidate margins fails.
4. **Exploit scaffold exclusion without requiring an exact
   library identification.** A candidate's class may predict two
   widely separated response modes. The evidence of a repeat
   precursor fragment that its entire reachable path family
   cannot produce can locally prune the class. Prior 7% for +.02.
   The strict cut coverage test measures the necessary first layer.

**Read.** On 258 W1 exact dual-polarity pairs, 18 complementary
one-cut matches survive on the real axis and zero on the shifted
axes. Nine pairs witness precisely the same cut support for both
candidate drawings. Nothing switches. Rank-two perfection would
give +.00453 [.00260,.00730]. Both forecasts hit. I cut the
one-cut dual-polarity implementation from 7% to 2% for +.02.
The signal is much more interesting as a shared graph assembly
constraint than as a finalist veto.
[Cycle 10](../experiments/2026-11-28_ideate-order_opposite-polarity-cut.md)

## Continuous ideation · cycle 11

1. **Recover activation order rather than absolute energy.** One
   domain's 20 need not equal another's. Ask if observable fragment
   depth orders activations within matched acquisition cells. A
   response model may need the direction of change rather than
   numeric CE for each record. Prior 8% for +.02 if portable.
2. **Use appearance and disappearance as inequalities.** A
   proposed fragmentation graph must support a partial order of
   parent depletion and daughter appearance, even if absolute
   cross-scan response drifts. Prior 8% for +.02. Check whether
   acquired spectra supply enough comparable scan pairs.
3. **Separate repeated interventions from repeated measurements.**
   The variation of a peak at fixed CE defines expected measurement
   noise. The change across CE can reveal a structure-specific
   pathway only above that variation. Prior 7% for +.02.
4. **Use a nonmonotonic response as evidence against a candidate
   transition rather than against a whole spectrum.** Distinct
   paths can produce the same peak from different ancestors and
   attain maxima at different energies. Prior 6% for +.02 with
   sufficient held path witnesses and adequate energy coverage.

**Read.** A simple within-cell activation proxy works. Observed
fractional neutral-loss depth gets CE order .979 [.902,1] across
679 W1 owners and .945 [.903,.979] across 145 NP500. Raw precursor
survival gets .904 and .845. H1 CE cannot be assessed. The eligible
W1 all-rank oracle is +.03655. I raise the broader ordinal
activation-response mechanism from 8% to 12% for +.02, conditional
on proving candidate-specific response rather than merely inferring
which scan fragmented more. No ranking gain is measured here.
[Cycle 11](../experiments/2026-11-28_ideate-order_ordinal-activation.md)

## Continuous ideation · cycle 12

1. **Compare fragment turnover on a measured energy axis.**
   The important structure cue may be which shared product
   increases and which is consumed. Test ordinal physical response
   on the same exact candidates and two fixed CE endpoints.
   Prior 12% for +.02 before candidate-specific evidence.
2. **Use activation differences as a query instrument calibration.**
   An observed change in fractional loss can align independent
   reference scans without assuming equal native CE units. This
   needs transfer outside extreme endpoints. Prior 8% for +.02.
3. **Follow fragments with energy as a causal parent variable.**
   Fit a future graph model that attributes correlated increases
   and decreases to specific bond paths with a sign transport
   constraint. Borrow evidence selectively from independent ion
   states. Prior 10% for +.02 if there is an archived within-pair
   direction effect. This is an exact causal-path edit rather than
   weighted pooling.
4. **Use changing isotope partner intensity to follow element
   retention on the activation axis.** This connects useful
   precursor-independent isotope evidence with chronology.
   Prior 5% for +.02 as a stand-alone mechanism. Exact matched
   scan support and the halogen-coverage kill come first.

**Read.** On 405 W1 signed exact pairs, the relative turnover
margin has AUROC .615 versus .483 after permuting which measured
fragment changes. Despite that directional signal, the
native swap loses −.00174 [−.00256,−.00056] and never rescues
a rank-two truth. Perfection on those 17 right truths is +.00430.
I revise the top-two trajectory intervention below 2% and the
broader activation-conditioned decision from 12% to 8% for +.02.
[Cycle 12](../experiments/2026-11-28_ideate-order_kinetic-turnover.md)

**Calibration after twelve cycles.** Eighteen of 23 registered proxy
forecasts hit, mean stated probability .709 and Brier loss .188.
The last eight indicators hit, reversing the earlier overconfidence
on decision-target forecasts. The later events are more closely
tied to eligibility and physical controls and share underlying
data. Neither the aggregate hit rate nor the Brier score calibrates
the +.02 board probability.

## Continuous ideation · cycle 13

1. **Use the energy trajectory to reconsider more than two finalists.**
   The previous reader sees real direction but too few rank-two
   truths. Hold the physical test fixed and let it select among ten
   native keys. A deeper shelf also adds false extremes. Prior 8% for
   +.02 for the broad activation-conditioned approach.
2. **Partition the trajectory into bonds affected by structural
   differences.** One matched fragment pair can contain many
   shared components. Summarize changes by candidate-exclusive
   fragment ancestry so twenty generic ions do not outweigh one
   distinguishing feature. Prior 8% for +.02 with a transferable
   ancestry definition and an independent placebo.
3. **Treat extra candidates as posterior structure hypotheses with
   per-branch quotas.** One scaffold family can create hundreds of
   helpful minor variants that drown a chemically rare trunk.
   Buy additional evidence across distinct trunks, then localize
   the winning group's candidate. Prior 8% for +.02. Count distinct
   topology support at equal request budgets first.
4. **Measure uncertainty in the wrong-observation response rather
   than between models.** Two iid evaluations of the wrong
   spectrum can reveal a highly unstable feature. Require
   real-minus-wrong spectrum evidence to be calibrated by family,
   peak density and candidate count. Prior 9% for +.02 if it
   reliably prices false promotion.

**Read.** The top-ten kinetic oracle grows to +.01348 across
33 covered truths. The frozen rule realizes one rescue and 36
harms, −.00862 [−.01160,−.00564]. The rotation is worse, but right
turnover still misses the native decision. All proxy forecasts
hit. Stop widening the frozen overlay. I leave the broader
acquisition-conditioned mechanism at 6% for +.02.
[Cycle 13](../experiments/2026-11-28_ideate-order_kinetic-wide-challenge.md)

## Continuous ideation · cycle 14

1. **Price the conflict between native ranking and actual issuance.**
   Proposal additions and rank controls need different treatment.
   Restore a high-margin native winner without deleting the rest
   of the writer's order. Prior 10% for +.01 before comparing
   the identical stage boundaries.
2. **Use the writer to reinterpret only structures it demonstrably
   knows how to spell.** Native likelihood can be systematically
   wrong on novel but valid motifs. Compare spellability and
   conditional improvement where equivalent states share a key.
   Prior 8% for +.02.
3. **Decode a resolution request into one fragment hypothesis.**
   Instead of adding structures indiscriminately, request the
   writer's sharpest physically reconstructible fragment interpretation
   of a given undecided branch and search the old shelf with it.
   Prior 9% for +.02 if that signal passes a wrong-spectrum control.
4. **Trust a new candidate's exact surviving support only after
   testing it against native rival candidates generated by the same
   evidence.** This changes the contrast's negative distribution.
   Prior 8% for +.02. First isolate how much usable evidence
   generation contributes before the slot-fill policy touches it.

**Read.** Native-winner restoration has H1 upside, +.02211
[−.00169,+.05063], at a fixed high-margin gate. The exact released
NP500 control gains +.00133 [−.00201,+.00569], and the W1 same-shelf
2q read +.00043. The H1 oracle is +.05850 while NP500 is +.00933.
The median gate is a poor transfer hypothesis even while H1's
placement failure is sizeable. Two of the three proxy forecasts
hit. I place the current blind fallback at 10% for +.01 board
and an acquisition-specific writer diagnosis at 15%, pending
a direct conditional-versus-prior check.
[Cycle 14](../experiments/2026-11-28_ideate-order_writer-placement-regret.md)

## Continuous ideation · cycle 15

1. **Use the writer's conditional evidence to audit its own final
   winner.** A final placement may largely reflect which structure
   was common in text/graph training. Compare its spectrum-conditioned
   q after removing formula-only preference against the same native
   challenger. Prior 15% for +.01 at the publication boundary.
2. **Decompose structural confidence into support for different
   parts of the same predicted structure.** Match two finalist graphs
   by shared core and measure how much of the writer preference
   comes from the changed motif. A formula-only score can penalize
   perfectly sound rare cores. Prior 8% for +.02.
3. **Distinguish generation probability from model search confidence.**
   Agreement of multiple wordings can be evidence of a stable
   generation state or a flexible representation. Disallow duplicating
   one evidence path before comparing candidate probability.
   Prior 8% for +.02, conditional on novel exact keys being reached.
4. **Train future placement on intervention-specific absolute gain.**
   A finalizer sees whether the earlier ranker is probably wrong
   and whether the writer can supply a better competing explanation.
   Budget conflict resolution by expected RR change. Prior 10%
   for +.02 if a held scorer exposes independent alternative
   observations. An oracle upper bound does not authorize a fit.

**Read.** Subtracting the formula-only prior yields H1 +.00921
[−.01186,+.03368] and NP500 −.00533 [−.01202,+.00100] on 55/56
and 73/74 exact final winner conflicts. H1 confidence protection
is still the stronger local effect. The frozen PMI fallback
fails both the H1 target and NP500 guard. I lower the publication
PMI diagnosis from 15% to 5% for +.01. Better conditioned writer
evidence remains open.
[Cycle 15](../experiments/2026-11-28_ideate-order_writer-conditional-restoration.md)

**Calibration after fifteen cycles.** 24 of 32 proxy forecasts
hit (75%), mean stated confidence .702, Brier .195. Eligibility and
physical direction forecasts have recently been more conservative
than their observed frequencies. Transfer safety was too optimistic
on the writer restoration. The pairs share archives, so these are
calibration diagnostics over explicit questions, not 32 independent
board experiments.

## Continuous ideation · cycle 16

1. **Protect independently supported scaffold identity from a
   later writer's substitution decision.** If the writer changes
   the generic ring-and-linker scaffold, it may be wrong on a
   fundamentally different hypothesis. Static topology direction
   is a crude mechanism test. Prior 12% for +.01.
2. **Require matched fragment ancestry before changing scaffolds.**
   Generic-core changes may be justified when product ions support
   a different atom topology. Verify the exact ions, then reorder
   whole scaffold families before fine site decisions. Prior 9%
   for +.02 if archived harms are concentrated at that seam.
3. **Propagate strong scaffold evidence into generation controls.**
   Draw diverse decorations of a supported fragment core when all
   proposed exact structures remain wrong. Protect alternatives
   when cores themselves have comparable posterior. Prior 10%
   for +.02 conditional on independent core localization.
4. **Price candidate edits by which measured motifs they explain.**
   Physical support compatible with both scaffolds should never
   favor one merely via many spelling or edit paths. A rare
   plausible graph needs an explanation of a distinct product.
   Prior 8% for +.02; test ranking at matched path multiplicity.

**Read.** Protecting the earlier scaffold improves H1 +.02466
[−.00256,+.05633], where scaffold/ring changes carry 59.5% of
the perfect-restoration value. It costs NP500 −.00894
[−.01816,0]. The static chemistry flag fails transfer just as
conditional prior subtraction did. I revise the static policy
from 12% to 4% for +.01. A directly evidenced core is still a
useful intervention target.
[Cycle 16](../experiments/2026-11-28_ideate-order_scaffold-preserving-issuance.md)

## Continuous ideation · cycle 17

1. **Use publication's other conditional witnesses to audit its
   switch.** Two archived scorers can challenge the q-driven
   preference without a new predictor or extra drawing. Prior
   10% for +.01 at the actual publication seam.
2. **Reallocate trust based on absolute false-rejection evidence.**
   A score that assigns tiny probability to both finalists is
   unreliable even with a large relative advantage. A principled
   alternative is a calibrated null spectrum with the same
   acquisition and precursor. Prior 10% for +.02 if the correct
   scan has substantially better absolute coverage.
3. **Run an independent candidate-specific counterfactual before
   deciding movement.** The ranking context may repeatedly give
   the same candidate high support no matter which input spectrum
   is given. Selectively authorize switches where that tendency
   can be subtracted as an acquisition-local prior. Prior 10%
   for +.02 on a matched published candidate set.
4. **Keep alternative branch explanations when the available
   physical evidence refuses a binary decision.** Replace a
   brittle point estimate with uncertainty over a small set of
   tree paths that reach the same fragments. Weight downstream
   slots by the supported explanations they add. Prior 7%
   for +.02 after accounting for the cost of demoting a correct
   incumbent.

**Read.** A′ and F0 agree on only one H1 native restoration
and it changes no truth rank. F0 alone gains +.02642 on H1
and costs −.00611 on NP500, with intervals crossing zero.
A′ behaves like the earlier raw q comparison. I lower the
dual-head publication rule from 10% to ≤2% for +.01.
[Cycle 17](../experiments/2026-11-28_ideate-order_writer-finalist-independent-read.md)

## Continuous ideation · cycle 18

1. **Combine native confidence with a physically different last-stage
   witness.** A high margin is useful when an actual forward
   scorer prefers the same drawing. The intersection can reduce
   NP500 damage if the two scores make different mistakes.
   Prior 13% for +.01 at the board scale before transfer testing.
2. **Treat new keys and reranking as distinct interventions.**
   Retain writer proposals while declining its winner change
   when same-formula forward evidence contradicts it. This
   could retain recall improvements where prior-driven placement
   is weakest. Prior 10% for +.02 with a contrast on all issued
   ranks and a wrong-observation guard.
3. **Audit score-group failures by paired primitive.** Estimate
   which conditions most favor a calibrated native score and
   which favor the later writer. A mode transition may require
   changing evidence expectations and proposal types together.
   Prior 8% for +.02 for a truly independent observed switch.
4. **Hold sparse alternative candidates in reserve until the
   estimated posterior fails a consistency check.** A reserve
   around multiple scaffold families can avoid overwriting
   the old answer. Prior 8% of +.02 when reserve members have
   exact physically independent evidence on true absences.

**Read.** The intersection retains 89.1% of H1 high-gap gross
benefit, at +.01894 [−.00430,+.04733] net. It passes the
NP500 transfer bound, +.00033 [−.00298,+.00402]. The union
violates it (−.00511; lower −.01345). The registered local
tests pass, but W1 exact issuance and wrong-observation risk
are unresolved. I hold +.01 board odds at 13% pending the
existing NP500 permutation read.
[Cycle 18](../experiments/2026-11-28_ideate-order_writer-margin-forward-intersection.md)

**Calibration after eighteen cycles.** 31 of 41 binary proxy
forecasts hit (75.6%), mean stated .695, Brier .191. The
biggest recent misses were NP500 transfer for the raw scaffold
guard and an H1 benefit from joint writer-head votes. Practical
point successes frequently have wide transfer intervals, so
I still price a physical measurement, its eligible support
and deployment safety as separate events.

## Continuous ideation · cycle 19

1. **Require the head-only publication change to survive the actual
   wrong-observation branch.** The strongest local restoration policy
   should make few false moves under a signed acquisition shuffle.
   This tests safety on a release action, not single-scorer accuracy.
   Prior 13% for +.01 board pending a fixed publication check.
2. **Normalize finalizer evidence to a fixed candidate response bank.**
   Counterfactual response on a mismatched acquisition can reveal a
   model's candidate prior. Use the response to price visible score
   gaps on the same literal candidates, avoiding nomination shift.
   Prior 9% for +.02 with a copy-closed physical response direction.
3. **Lift overrides only where two whole policies share a valid
   primitive.** Both new and old choices must be supported by
   candidate-level evidence on the same graph, precursor and data
   regime. Missing evidence should authorize extra observation,
   not a fallback to arbitrary positive score. Prior 10% for +.02.
4. **Propagate the uncertainty about publication eligibility to
   shortlist construction.** Give a novel hypothesis a tail slot
   when it fits some but not all acquisitions. Request a stronger
   physical discriminator before awarding first place. Prior 9%
   for +.02 if proposal calibration survives a frozen risk test.

**Read.** Actual NP500 wrong-lane v7-fix scores exactly zero
before and after the three native-gap plus F0 actions.
Operational Δ upper is zero, equal to the zero parent
allowance. That equality fails a strict improvement forecast
and gives no safety evidence. Wrong spectra rekey the
candidate pool, rather than holding the competing right
keys constant. I leave +.01 board odds at 13% for the local
restoration. [Cycle 19](../experiments/2026-11-28_ideate-order_writer-restore-permutation.md)

## Continuous ideation · cycle 20

1. **Transfer the useful H1 restoration to the exact archived W1
   C3 publication.** Hold the runtime geometry fixed and read
   a held-margin shadow to expose producer dependence. This is
   the quickest way to determine whether the H1 repair extends
   beyond its standards panel. Prior 13% for +.01 board.
2. **Select separate probabilities for a missing structure and
   an incorrect first slot.** A model can know the shelf is
   complete and still distrust the winner. A single loss score
   biases both interventions toward the same place. Prior 10%
   for +.02 if independent evidence supports the decoupling.
3. **Ask whether writer benefit scales with the collision set of
   candidates it can spell.** Likelihood should be interpreted
   differently when alternatives are an overcomplete tautomer
   ensemble or rare disjoint structures. Prior 8% for +.02 if
   a matched exact-key measure generalizes outside W1.
4. **Optimize the whole issuance order under a calibrated
   replacement risk.** Explore assigning written structures to
   lower slots before buying discrimination for a top promotion.
   The exact native-to-issued dual seam may hide more useful
   moves outside position one. Prior 9% for +.02 with exact
   paired coverage over the full ranking.

**Read.** The exact released W1 C3 parent reproduces .59790.
Native gap plus F0 acts 29 times with 4 rescues and 14 harms.
Conditional Δ is −.00243 [−.00734,+.00292], a −.00095
contribution at .39 synthetic C3 weight. The held-margin
shadow is more negative, −.01375 [−.02036,−.00715],
when the issued side stays fixed. Kill the static general
restoration. Odds for this rule producing +.01 board fall
from 13% to 4%. H1's .01894 remains a narrow conditional
read. [Cycle 20](../experiments/2026-11-28_ideate-order_writer-restore-c3-issuance.md)

**Calibration through cycle 20.** 36 of 47 forecast
events occurred versus 32.75 expected (76.6% observed
against 69.7% mean confidence, Brier .186). Most high
confidence predictions were deliberately conservative
falsifiers. Underconfidence on those events gives little
basis to raise upside odds.

## Continuous ideation · cycle 21

1. **Correct for local isomer multiplicity across exact keys.**
   One enumerated pocket might have ten chances to produce
   a high score while an equally plausible alternate pocket
   gets one. This combines graph redundancy with a
   prior-driven first-slot maximum. Prior 8% for +.02.
2. **Require a particular analogue relationship, not generic
   chemical similarity.** A donor observed in a related
   acquisition should support a second-ranked candidate only
   when their substitution accounts for where spectral
   changes occur. Prior 17% for +.02 if the coverage and an
   acquisition control both hold.
3. **Price ambiguity at the fragment-family level.** Multiple
   neutral-loss satellites can all be caused by one initial
   cleavage. One common fragment family should enter once
   when scoring a rival. A structure with orthogonal physical
   explanations can then win without more reader capacity.
   Prior 12% for +.02 conditioned on cross-cell transfer.
4. **Find chimeric acquisitions before ranking molecules.**
   Partition complementary product sets into distinct
   precursor explanations where a single structure would
   require contradictory carrier or neutral-loss assignments.
   This puts nuisance estimation upstream of both reach and
   ordering. Prior 8% for +.02 if exact fixed-shelf controls
   distinguish ion mixtures from normal fragmentation.

**Read.** Suppressing the denser top candidate loses
−.01152 [−.01656,−.00595] on W1 and −.02597
[−.04452,−.00974] on H1. W1 gross +.00206, or
+.00115–.00139 with zero transfer on truly absent queries,
prices it far below the bar. Promoting density is milder
but loses −.00200 on W1. All feature reads were cache
hits. Kill static shortlist density suppression, now
1% for +.02, and retain independently verified family
support as the distinct hypothesis.
[Cycle 21](../experiments/2026-11-28_ideate-order_shelf-neighbour-multiplicity.md)

**Calibration through cycle 21.** 39/50 events versus
34.70 expected. Mean confidence 69.4%, observed 78.0%,
Brier .183. Underconfidence remains concentrated in
negative or small-effect forecasts.

## Continuous ideation · cycle 22

1. **Count a product-ion family once when comparing
   finalists.** A rival with one plausible cleavage can look
   strong because its subsequent neutral-loss products are
   redundant. Analytic decorrelation can test this without
   changing the candidate reader. Prior 12% for +.02.
2. **Treat product-ion families as explanations that can
   conflict.** A candidate might fit each peak in isolation
   but require mutually exclusive sites when matched to the
   same root ion. Preserve multiple possible roots and score
   only their consistent assignments. Prior 17% for +.02 if
   the clean support covers final decisions.
3. **Give prior mass to supported chemotypes before ranking
   their members.** Estimate separate evidence for the
   family and for the member given the family. Correcting
   density at member level failed because it confounded
   plausible chemistry with enumeration. Prior 14% for
   +.02 if families can be inferred on the complete shelf.
4. **Use collision regime to price when the leading fragment
   family should be absent.** A secondary loss can contradict
   a higher-CID assignment but its absence at low activation
   is unsurprising. Use empirically ordered activation and
   actual fragment support before making a veto. Prior 11%
   for +.02 with adequate signed site-level coverage.

**Read.** Counting a connected loss ladder as one unit
changes 16 W1 choices with seven harms and no rescues.
W1 −.00271 [−.00564,−.00075], H1 no truth-rank change.
Its zero gross ceiling survives either hidden absence
weight. Real links are common, but mass-offset components
do not certify a candidate-specific origin. Kill the
static grouping recipe, now 1% for +.02.
[Cycle 22](../experiments/2026-11-28_ideate-order_fragment-family-evidence.md)

## Continuous ideation · cycle 23

1. **Protect the published first slot and arbitrate the
   remaining list.** Price the earlier native runner-up
   or champion as a discounted alternate. Unequal losses
   make this a different action from replacing the leader.
   Compare it at constant 25-key capacity. Prior 13% for
   +.02 if the oracle survives across acquisitions.
2. **Require one candidate-specific cleavage explanation
   to cover all linked ions simultaneously.** Cycle 22
   penalized redundant intensity without requiring physical
   compatibility. Search for exact geometry of the hits'
   atom-bounded routes before spending compute. Prior 16%
   for +.02 if exact matched negatives survive.
3. **Improve the order statistic of a multi-reader policy
   instead of its first prediction.** Reserve small
   numbers of early slots for incompatible physical
   explanations, then price their overlap with the
   incumbent. Prior 12% for +.02 if the observed coverage
   pays for displacement in non-NP cases too.
4. **Demand fixed-candidate evidence transport under
   spectral corruption before trusting a score.** Reuse
   copy-closed signed negative candidate score lanes where
   their exact structures match. The rekeyed wrong lane
   in cycle 19 made a zero guard uninformative. Prior 15%
   for +.02 if the comparison bounds false positive support
   tightly enough to support an intervention.

**Read.** One protected slot limits severe demotions, yet
the replay loses on W1 C3 −.01598 and NP500 −.00630.
H1 +.01456 [−.00069,+.03212] is the only >+.01 point
gain. W1 C3's perfect rank-two choice from either exact
menu gives +.02277 at .39, of which at most +.00132 comes
from previously missing keys. The actual policy recovers
two of those keys and costs −.00623 at .39. Three locked
slots leave only +.00588 perfect C3 allowance. Park static
source merge at 4% for +.02 board. The H1 uncertainty
keeps it from failing the literal predeclared kill rule.
[Cycle 23](../experiments/2026-11-28_ideate-order_protected-prefix-merge.md)

**Calibration through cycle 23.** 45/56 events versus
38.65 expected, Brier .177. This remains apparent
underconfidence in predictions of small gains and failures.
It does not validate the upside priors of untested designs.

## Continuous ideation · cycle 24

1. **Quantify publication repeatability under changed
   recipient identity.** The rekeyed NP500 wrong lane
   becomes a useful same-acquisition repeat when scored
   against its physical source. Compare first-key churn,
   new offers and score drift separately. Prior 9% for
   +.02 if identity-independent publication removes a
   large source of avoidable errors.
2. **Make whole-slate scores invariant to irrelevant
   additional offers.** A new candidate that never issues
   should leave odds among existing hypotheses unchanged
   when it adds no physical evidence. Use the existing
   append tape to audit relative-feature failure. Prior
   11% for +.02 if the effect extends beyond the observed
   slot-fill appendix.
3. **Emit a stable family posterior then spend slots
   within each family.** The one-lock native alternate
   revealed a rank-two oracle even though no static
   source order realizes it. The second slot could
   hedge a different believed family only when members
   have correlated spectral ambiguity. Prior 12% for
   +.02 given reliable family-level disagreement.
4. **Audit failure dependence between two candidate
   menus at equal recall.** After holding reach and
   formula fixed, estimate whether attacks against
   the publisher rely on shared Forward errors.
   A third evidence channel is valuable if it breaks
   these specific dependencies. Prior 14% for +.02
   if a signed same-candidate spectral control qualifies.

**Read.** The NP500 source-rekeyed same-acquisition
comparison changes the first key on 4/376 sources.
Three of the four new firsts were absent from the right
issued list. Source-weighted RR changes by +.0000063
[0,+.0000192]. Shared q, prior and A′ values are exact.
The finding prices observed workflow instability near
zero on this NP500 geometry. Lower that mechanism to
1% for +.02 board. It does not explain the H1 publication
regret, for which we have one issuance only.
[Cycle 24](../experiments/2026-11-28_ideate-order_writer-physical-aa.md)

**Calibration through cycle 24.** 47/59 events occurred
against 40.60 expected, Brier .179. We remain
underconfident on bounded downside forecasts. The missed
composition forecast overestimated shared-key reordering
among just four cases.

## Frame closure

The exact W1 native shortlist reached 1,274 of 1,713 owners
and strictly misranked 360. The winning rival had the same
formula in 349 of those losses. On the C1/C2/C3 weighting of
.16/.45/.39, rank-one correction is worth +.1473 when every
higher rival is same-formula. Assigning zero transferable gain
to actual PubChem-absent truths at hidden weight .20–.27 leaves
+.105–.116. Recovering one fifth would gross +.021–.023 before
charging harm. This is a loss budget, based on knowledge of the
truth, and gives no estimate of a policy's achievable accuracy.
[Native shelf audit](../experiments/2026-11-28_ideate-order_shelf-audit.md)

| Tested frame | What the archives rule out |
| --- | --- |
| More votes from existing readers | Fixed top-five agreement loses −.02632 W1 and −.03582 H1. A Forward-v2 exclusive-peak challenge replicated across observed cells saves one W1 case and harms 15. Broad scalar CE order is recoverable from spectra, yet top-ten intensity-turnover promotion loses −.00862 on W1. Agreement, shared intensity shape and acquisition order can carry information without identifying the correct rival. [Shelf audit](../experiments/2026-11-28_ideate-order_shelf-audit.md) · [Kinetic challenge](../experiments/2026-11-28_ideate-order_kinetic-wide-challenge.md) |
| Static chemical veto or reward | Available predicted-but-absent ions give −.00074 W1. Grouping common neutral-loss peaks yields zero rescues, and local isomer-density suppression loses −.01152 W1 and −.02597 H1. A rival-only empirical envelope has a perfect-deletion budget of +.00918–.00973 after absence sensitivity, and narrower matched coverage. The failed rules leave open precise, candidate-specific chemistry with genuinely independent support. [Missing ions](../experiments/2026-11-28_ideate-order_missing-ion-transport.md) · [Fragment families](../experiments/2026-11-28_ideate-order_fragment-family-evidence.md) · [Shelf density](../experiments/2026-11-28_ideate-order_shelf-neighbour-multiplicity.md) · [Library envelope](../experiments/2026-11-28_ideate-order_rival-only-library-envelope.md) |
| Fixed provenance or biosynthetic adjustment | Of the W1 losses, 39 have two existing readers contradict the winning synonym prior. Their perfect correction gives +.0140 before transfer and +.007–.009 with zero absent transfer. The broad tailoring relation has +.0557 nominal opportunity without a directional witness. Exact issued prior changes transfer in conflicting directions across panels. Catalogue or analogue precedence alone cannot select a portable override. [Shelf audit](../experiments/2026-11-28_ideate-order_shelf-audit.md) · [Issued prior transfer](../experiments/2026-11-28_ideate-prior_issued-transfer.md) |
| Static repair of publication and tail slots | High native margin plus F0 restores +.01894 H1 [−.00430,+.04733], then loses −.00243 on exact W1 C3. A one-slot protected merge gives +.01456 H1 with uncertainty through zero, −.01598 W1 C3 and −.00630 NP500. The positive H1 seams are real paired observations with uncertain transfer. Same-acquisition re-keying moves the first key on just 4/376 NP500 sources and changes mean RR by +.0000063, so workflow variation accounts for little in that comparison. [C3 restoration](../experiments/2026-11-28_ideate-order_writer-restore-c3-issuance.md) · [Protected prefix](../experiments/2026-11-28_ideate-order_protected-prefix-merge.md) · [Physical repeat](../experiments/2026-11-28_ideate-order_writer-physical-aa.md) |

**Calibration.** Of 59 recorded forecast events, 47 occurred
(79.7%) against 40.60 expected (68.8%). Mean Brier score was
.179. Forecasts were underconfident on their mix of mostly
small-effect and downside events. Events share panels and
mechanisms, and this result does not calibrate subjective
upside odds for new architectures. The fixed-reference append
replay remained an untested hypothesis at closure.

**The lever that needs learning.** SpecReader A's active
residual on frozen Forward-v4 can learn when a spectrum
contains enough differential evidence to correct the order of
same-formula candidates. The residual needs to discriminate
among the hard rivals that actually occupy early slots, use
acquisition-dependent evidence, and preserve the high-precision
decisions already made by the parent. The v7-fix release uses
Forward-v2, so compare A against both its own frozen Forward-v4
parent and the actual v7-fix ranking on identical shelves.
The closest previous negative is SpecReader B read 3, which
lost further after near-isomer negatives. Near negatives alone
therefore give no reason to expect A to win.

The decisive read is a held exact-key improvement on fixed
candidate lists with correct and matched wrong acquisitions,
including already-correct rank-one cases. Hold retrieval and
provenance fixed to attribute the residual. Price absolute
rescues and harms on W1 OOF, and require transfer to the
permitted H1/NP500 comparisons before crediting a board gain.
The official NP500 re-keyed wrong lane can yield zero simply
because it changes the menu, so it cannot establish this
candidate-specific discrimination. Rank-one protection and
formula matching are controls, while the learned residual
must supply the ordering evidence. Stop the arm as an ordering
replacement if it cannot beat its frozen parent on right
acquisitions or preserves a comparable advantage under matched
wrong acquisitions. Retain the +.02 board bar. This line ran
no fits or GPU jobs. H2 stayed sealed.
[SpecReader negatives](../experiments/2026-11-28_ranker-union_specreader-hard-negatives.md) ·
[SpecReader B](../experiments/2026-11-28_specworld_specreader-cross.md) ·
[Wrong-lane control](../experiments/2026-11-28_ideate-order_writer-restore-permutation.md)
