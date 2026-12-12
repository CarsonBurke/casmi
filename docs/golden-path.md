# The golden path: from .51 toward 1.0

Written for the lead (2026-11-21, by the outgoing lead 3d3741f3 at the user's request). It's a guide to the route
that gets closest to 100% MRR, not an estimate of how close we can get. Every claim here is a hypothesis with a read
that decides it. Where a claim rests on a measurement, the measurement is cited; where it rests on argument, it says
so.

An independent red-team checked the first draft against the repo. Four of its central claims were already
contradicted by existing work, and those sections were rewritten (section 11 lists what changed). Treat this guide
the same way: read the cited evidence before acting on a section, and rewrite any section that's wrong.

**Standing rule for every proposal below: read what exists first.** Several pieces this guide argues for already
have implementations and recorded results:
- `poe.py`: structured product-of-experts stage 2;
- `novelty.py`: known/novel nest mixture;
- `transductive.py`: test-set self-training;
- `prior_shift.py`: EM label-shift tilt;
- omni's censored detection model.

Before proposing work on any of them, state the existing implementation, what its result was, and what
specifically failed: the objective, the inputs, the signal or the comparison.

## 0. The target, stated exactly

The score is MRR@25 over metric keys (stereo-free, tautomer-canonical InChIKey-14). For one query with posterior
p_k over keys, a ranking's expected reciprocal rank is

    E[RR] = sum over listed keys k of  p_k / rank(k)

This is maximised by sorting keys by p_k, descending. Consequences:

1. **What matters is the within-query order of a good posterior.** MRR depends only on order within each query, so
   cross-query calibration matters only where probability mass is added across sources: catalogue vs generated
   rows, formula hypotheses, the novelty nest.
   - Report a within-roster listwise cross-entropy, with an explicit "truth not listed" mass, beside RR.
   - Expect the two to disagree sometimes. Log loss is dominated by tail and absent queries, so a component that
     raises RR with flat log loss isn't automatically suspect. A disagreement is something to explain, not a
     verdict.
2. **One answer per key.** Retrieval already keeps one row per (qid, ik14), and ik14 is stereo-free, so
   stereoisomers are merged before scoring (`eval/candidates.py:169-182`). Tautomers with different ik14 are merged
   at shortlists by keeping the best-scored row (`dedupe_tautomers`, `eval/candidates.py:193-199`). They're a small
   share (`docs/data.md:97,235`).
   - Don't sum scores across spellings: that rewards enumeration count, not evidence.
   - Compute the evidence once per key. Aggregate the prior over every catalogue identity (CID) behind the key, and
     check that prior features do.
   - Collapse generated rows that duplicate catalogue rows under the key before scoring, so the duplicates don't
     split slots.
3. **MRR needs no diversity term.** With one truth, sorting by marginal probability is optimal. The "portfolio"
   reduces to calibrating sources against each other (section 4, C4).
4. **1.0 means the truth's key is the posterior mode for every query.** Each query's failure factors as

       P(fail) = P(truth not hypothesised) + P(hypothesised) x P(not the mode | hypothesised)

   The two terms need different machinery: coverage, and evidence plus prior. Keep them separate in every read.

The posterior has two factors over a hypothesis space:

    P(G | S, context)  is proportional to  P(S | G, acquisition)  x  P(G was chosen as a query | context)

Every piece of the project is one of four things:
- **evidence:** the likelihood of the observed spectra under a structure;
- **selection prior:** who picked this molecule and why;
- **coverage:** is the truth among the hypotheses;
- **decision layer:** combines and calibrates the other three.

The served stack mixes all four inside a LightGBM ensemble, so none of them can be driven toward its own ceiling.
The golden path separates them, improves each where it's actually short, and recombines them in a decision layer
whose form follows from the equation.

## 1. Where the score is, and what's actually short

From `data/tmp/budget_20261121/BUDGET.md` (base variant; board .510):

| class | share | RR now | measured plausible ceiling |
|---|---|---|---|
| C1: own reference in our libraries | .22 [.12, .31] | .76 | .93 |
| C2 listed in the 25 | .35 | .83 | .90 |
| C2 lost past 25 | .20 [.05, .31] | 0 | .33 (bracketed, unmeasured) |
| absent from catalogues, reached | .11 | .43 | .80 |
| absent, not reached | .06 | 0 | .18 |
| formula, adduct or input failure | .04 | .10 | .40 |

**What's short is not general spectrum reading on dev.** Rethink T1 (`docs/history/lead-2026-11-20.md:134-141`): on held-out measured
same-formula pairs, existing readers already match a cross-library reference lookup (writer .93 pub / .95 np,
against lookup .85/.86). Both are weak only at Tanimoto ≥ .7: writer .77, and even the lookup only .64. The older
anchor, that "references support about .9", was retracted (`docs/macro-2026-11-20.md` §6): its panels had few
rivals, and the reference edge held only within a collection.

So the distance to 1.0 is four things:

1. **Transfer to the hidden conditions.** Dev np C1+C2 reads .95 while the board reads .51. Transfer of dev gains to
   the board is k ≈ .23. The loss sits where dev doesn't reproduce the conditions: timsTOF reads of NP and public
   chemistry, cross-lab acquisition, and the absent share.
2. **Near-isomers that even a reference can't separate.** This is the Tanimoto ≥ .7 band. It's the identifiability
   frontier, and only better near-isomer evidence (bags, kinetics) or a selection prior crosses it.
3. **Coverage of truths in no catalogue.** Absent share .19 [.09, .34].
4. **Kernel reliability and budget.** A bundle that crashes or overruns scores nothing. The v5 bundle spent 2.84 h on
   a T4 before stage 2 and then crashed (`data/tmp/advisor_neon_20261121/REPORT.md:57`). That is a ceiling item,
   not plumbing.

## 2. Pillar A: evidence that transfers to timsTOF NP and separates near-isomers

### A1. Likelihoods where the training marginal would leak

An inverse model's training minimiser is p_train(G | S). It carries the training structure marginal and, through
anything that identifies the library, that library's chemistry. A forward likelihood P(S | G) has no incentive to
add log p(G | lib), because G is given. That's why it transfers to unseen chemistry: in K1, F adds .169 over the
writer on series-held-out rows (`docs/one.md`).

So:
- Use inverse models only in forms that cancel their marginal:
  - the PMI log q(G | S) - log q(G | f), with both terms from one network;
  - S1-PF/APF, where a cross-fitted offset b(lib, domain, m) absorbs p(m | lib) in training and serving reads s.
- Any listwise discriminative term (A6) gets the same per-library offsets, because a listwise score can learn the
  prior shortcut just as an inverse model can.
- When an inverse and a forward model are exact for the same joint, the PMI and log F are the same evidence twice.
  Weight them once, by relative error (`docs/one.md`, the beta correction).

### A2. Acquisition: what's done, the hole, and what only data fixes

**Done.** omni already models acquisition as a fixed-form observation term outside the chemistry network:
- a detection floor anchored to the observed weakest kept peak, plus a learned shift per (domain, cut);
- a censored detection term (`src/casmi/models/forward/kinetics.py:26,337,453,632-636`);
- the domain kept off the trunk (`query.py:29-38`).

**The hole in "low-capacity physical conditioning".** One bit is enough to identify a library:
- CE alone classifies e180 at AUC .973.
- A floor of ~1e-4 against ~7e-3 is essentially an "is Enveda" flag.
- Physical inputs can't stop a score that wants the library's prior from finding the library. Only the objective
  can: forward likelihoods have no incentive (A1); inverse and listwise scores need offsets.

**What no conditioning scheme fixes.** e180 is all of the training timsTOF scans. An acquisition × NP-chemistry
interaction is therefore unidentified until timsTOF NP spectra enter training. So:
- `enveda-np-examples` is the primary development panel for transfer.
- It must enter the final refit, with dev guards lifted for the release.

**The NP failure is not mainly acquisition.** omni's NP shared-reach intensity AUC is ~.50 on *QTOF* public NP
spectra too (`advisor_neon_20261121/REPORT.md:15`). It's chemistry, data quality (A3) and kinetics form (A5).

### A3. A likelihood robust to what isn't the molecule

Model each observed spectrum as a mixture:

    x = (1 - eps) * Emit(G, acquisition) + eps * Background

Each peak gets a responsibility. Peaks no subformula of the precursor explains get a high prior responsibility for
the background. The explained share (`casmi.quality`) sets the prior on eps per spectrum.
- npchem (ABLATIONS 79be1827) found that a third of the in-sample NP gap is spectra whose intensity no subformula
  explains, concentrated in riken and mona.
- In training, the mixture stops the model bending its chemistry to explain contamination. It keeps the clean part
  of a dirty spectrum, which filtering throws away.
- At serve time, a co-isolated or chimeric peak costs a bounded amount.
- First check what omni's per-peak noise gate (`casmi.forward.model.PeakNoise`) already does. The proposal may be
  an extension of it, not a new term.

### A4. Near-isomer evidence: bags and kinetics

The identifiability frontier is the Tanimoto ≥ .7 band, where isomers share fragment formulas and differ in relative
intensity. About 98% of the near-pair deficit is relative intensity of shared peaks. Two sources of evidence aren't
fully used:

- **The bag.** Each query is several spectra (energies, adducts).
  - Breakdown curves (how a fragment's share rises and falls with energy) carry structure no single spectrum has.
    This was the AF3 review's surviving item.
  - Check that every evidence model scores the bag jointly, with shared acquisition, rather than averaging
    per-spectrum scores.
- **Sequential and competing kinetics.** NP fragmentation is cascades: a low-energy glycosidic loss consumes the
  precursor before the aglycone fragments, and acyl losses compete with ring cleavage.
  - Arrhenius per edge is fine, but the topology must allow consecutive and competing channels.
  - Test against a free CE-conditioned intensity head on clean-NP M1sh (npchem's residual: -.08 to -.11 on
    spectra with explained share ≥ .8).
  - If the free head wins, the parametric form is the bottleneck. If neither moves, it's data or the basis.

### A5. The fragment basis

- The bond-cut basis misses rearrangements: H transfers, McLafferty, RDA, ring contractions, radical/even-electron
  shifts.
- npchem's (4) found that most of riken's *low-coverage* tail isn't explainable by any subformula. So the basis
  isn't the main loss on dirty spectra.
- The open question is clean spectra. There, what share of intensity sits on subformulas of the precursor that the
  basis doesn't reach? If it's material, add a learned rearrangement channel over the subformula lattice (lattice
  rows exist in omni).

### A6. Training signal aimed at the decision

- Add a listwise term over served-like rosters, with per-library offsets (A1).
- Draw negatives to match the served composition: npchem measured ~10% COCONUT/LOTUS negatives in omni's training
  lists, against ~34% in served NP lists.
- Measure whether `single_dataset=True` donor units starve NP formula groups. Relax to cross-dataset banks only
  with the offsets in place.

### A7. All the data, designed for the final refit

- Dev guards remove about half of NP-like training scans and all of `enveda-np-examples`. The release model trains
  on all allowed data, so hyperparameters must transfer:
  - schedules set in epochs over the data, not in steps;
  - regularisation set per example.
- Rehearse the refit pipeline early (section 7), and keep one small unrefit holdout to check score calibration.

### A's decisive measurements

- **Transfer.** Evidence-only RR on `enveda-np-examples` and on leave-one-collection-out panels, on full formula
  rosters, reported as RR and as listwise cross-entropy.
- **Reference gap, cross-instrument only.** On measured same-formula pairs where the reference comes from another
  instrument or collection, rank by reference similarity and by the model. T1 already did this within collections.
  The open number is across instruments, and the Tanimoto ≥ .7 band within it.

## 3. Pillar B: the selection prior, built after the evidence is deconfounded

Once evidence is acquisition-invariant, the remaining ambiguity is candidates the data can't separate. Only a prior
over what the host picks resolves those. The prior is real; the token's value on e180 shows that. The danger is
re-learning it from the wrong samples.

### What's been tried, and why it failed

- **Inferring the class from spectra.** `prior_shift.py`'s EM label-shift tilt on unlabelled test queries moved mass
  the wrong way on e180 mixes, -.008 to -.015 (`ABLATIONS.md:9264-9275`). The instrument change is a conditional
  shift, and EM misreads it as a prior shift.
- **Vendor and depositor priors.** These were parked: no enrichment after the popularity confound
  (`docs/macro-2026-11-20.md:512`).
- **"Host samples" as training data.** The visible host samples are effectively e180-type purchased standards. A
  classifier of "host-chosen against same-formula background" fit on them learns "is an e180-type standard", which
  is the token's prior made explicit.

### What can work

- **A query class read only from formula and candidate attributes, never from spectrum statistics.** Formula and
  the composition of the formula's catalogue (NP-database share, popularity spread) are instrument-free. The class
  posterior then weights class-specific priors.
- **The board's prior reads as the anchor.** BUDGET.md:99 reports prior-only reads on the board: prior .121,
  np_prior .173. Use them to fit the mixture weights instead of held-out host samples.
- **Prior aggregated over a key's CIDs** (section 0.2).
- **A novelty prior per class:** P(truth absent | class). Enveda-isolated NPs are likelier absent than purchased
  standards. It feeds C4.

**B's decisive measurement:** the listwise cross-entropy gain of the prior on top of deconfounded evidence-only
scores, per class.
- Kill if the class posterior is near the marginal on held-out data.
- Kill if the prior moves mass the wrong way on any class mix, as prior_shift did.

## 4. Pillar C: coverage

### C1. Present truths lost past 25

- On dev, full-pool scoring with no cut is worth +0 np and +.0013 pub (`data/tmp/lead_20261121/lost25/REPORT.md:7`).
  97% of the C2 deficit is reranking inside the 500.
- The board's C2-lost-past-25 share (.05-.31) is therefore an evidence-transfer problem (Pillar A), not retrieval.
- Precomputing per-structure work offline (section 10) is a compute enabler for a wider serve, not a coverage lever.

### C2. Formula, adduct and element evidence

- The test schema gives precursor m/z, adduct and MS2, not the formula, so the formula is inferred, and a wrong
  formula loses the query outright.
- Carry a formula posterior through to the decision layer instead of a hard choice.
- Read element evidence from isotope sub-peaks in dense timsTOF MS2: Cl, Br and S patterns on fragment ions.
- Infer adducts by consensus across the bag.
- Widen ppm when a precursor is reported at low precision.
- The class is .04 with a ceiling of .4, and the fixes are cheap. Treat its share as uncertain upward, since formula
  failures can hide inside other classes' losses.

### C3. Truths in no catalogue: generation as search with a verifier

The writer measurements settle what doesn't work:
- A truth with a series mate in training sits at -5.6 nats under the writer.
- Without one it sits at -25.6, with spectrum PMI only +2.4.

No decoder architecture closes a 20-nat gap the spectrum doesn't carry. What can is conditioning on retrieved
structure, plus a verifier:

1. **Seeds from retrieval.** Mass-shifted library analogs, structural neighbours of top catalogue candidates, and
   COCONUT/LOTUS scaffolds sharing the evidence's core.
2. **Edits from biosynthesis.** Decompose Δformula = F_query - F_seed into tailoring steps.
   - `generate/edits.py` already has galloyl, coumaroyl and caffeoyl (`:41-43`), with sugars on O hosts only
     (`:36-39`).
   - Real gaps:
     - C-glycosides (ubiquitous in flavonoids) and N-glycosides;
     - furanoses and apiose;
     - feruloyl, sinapoyl, benzoyl, tigloyl/angeloyl;
     - two-step combinations pruned by the verifier after step one.
3. **Sites from peak shifts.** Between query and seed spectra, fragments that shift by the substituent's mass contain
   the site, and fragments that don't, don't. That's ModiFinder's single-pair insight. Done over the bag and
   several seeds, it often leaves fewer positions than 25 slots (`docs/ideas/slots-cover-positions.md`).
4. **Verification by Pillar A's likelihood,** and ranking by the same decision layer as catalogue rows. The AF3
   lesson applies: more diverse conditioning helped, more samples per seed didn't.
5. **The writer as an evidence term** (K1: PMI +.08 over F on series-held-out rows) and as one proposal source
   among several. Retrieval-augmented: give c2's encoder memory the retrieved analogs and Δformula, with the truth
   excluded from retrieval in training.

**A host-targeted catalogue.** Enveda's own patents and papers name structures it has isolated, and PubChem links
patents to compounds (PubChem is allowed). That's a targeted prior and seed set for exactly the "Enveda-isolated,
likely absent from COCONUT" class. Check its overlap with e180 and enveda-np-examples truths first. The data rules
apply: PubChem-linked records only.

### C4. Calibrating generated rows against catalogue rows

`novelty.py` already mixes a known and a novel nest by a query-level P(novel). Before building anything, read its
recorded result and what limited it. A generated structure's posterior is P(absent | query) x P(G | absent,
evidence), and P(absent | query) has two inputs:
- **The class novelty prior (B).**
- **A goodness-of-fit test.** If the best catalogue candidate explains the bag much worse than the model's fit to
  true structures typically does, mass moves to absent. "Much worse" covers likelihood, coverage and unexplained
  intensity, relative to the model's calibrated distribution for truths.

This needs absolute, calibrated likelihoods, which is a concrete reason for Pillar A to produce likelihoods rather
than scores.

### C5. Transduction

- **What failed.** Transductive analogs on dev were null: -.0004 [-.0048, +.0035], with truth-truth Tanimoto
  .13-.19 (`ABLATIONS.md:527-537`). `transductive.py` exists; read it first.
- **What's left.**
  - **Acquisition calibration on the test spectra.** Fit CE calibration from precursor-survival against CE, which is
    nearly structure-free, within the observation model's few parameters.
  - **Measuring the hidden set's query network.** The hidden set is visible only inside the kernel, so this costs a
    probe submission. It's worth one only if the expected class mix (Enveda NP extracts) makes families likely.

### C6. Spend kernel time by uncertainty

Under the 9-hour T4 limit, don't run a uniform pipeline. Gate the expensive stages (generation, verification, wide
scoring) on per-query P(absent) and posterior entropy. A query whose top key holds 0.95 of the mass needs nothing
more; a flat one gets the budget.

## 5. Pillar D: the decision layer (replacing LightGBM)

### D1. Start from what exists

`poe.py` is already a structured spline product-of-experts stage 2, and it's exportable. It's the natural base for
the structured form:

    logit(G) = sum_i w_i(class, reliability) * evidence_i(G) + log prior(G | class) + source(G)

- The weights depend on the query class and on evidence reliability (number of spectra, coverage, eps).
- Train it with listwise cross-entropy over the full roster, with a "not listed" mass, summed per key.
- Free-form ensembles over 150 columns learn routes, provenance and pool artefacts that stand in for the truth.
  Every unexplained interaction is a transfer risk.

### D2. Read the list

Candidates in one list are hypotheses about one molecule. A small set model over the head of the roster can read
consensus substructure and relative evidence (`docs/ideas/candidates-as-alignment.md`). Give it the structured logit as its base, so it
learns corrections rather than relearning evidence.

### D3. Explain LightGBM's win first

ranker's first step is to decompose e-m1@300's gain over omni alone by feature family: model scores, catalogue and
provenance priors, formula statistics, list position.
- If priors carry the gain, Pillar B is the decision layer's main input.
- If interactions between spectral scores carry it, the reliability-dependent weights are what to build.

### D4. Train on what is served

- Served rosters.
- Components out of fold on family folds.
- Class weights matched to the hidden mixture.
- Effective sample size reported per cell. np's obscurity-weighted ESS is ~21: too small to fit, and smaller still
  to select on.

## 6. Pillar E: measurement that transfers

- **The public board:** 133 molecules, sd ~.04. Use it for class-composition probes (rows_library and successors)
  and the final check, never for model selection.
- **Evidence models:**
  - evidence-only, on full formula rosters;
  - on `enveda-np-examples` and leave-one-collection-out panels;
  - split by nearest-training Tanimoto band;
  - reported as RR and as listwise cross-entropy.
- **Ceiling metrics:**

  | pillar | metric |
  |---|---|
  | A | cross-instrument reference gap, and the Tanimoto ≥ .7 band |
  | B | cross-entropy gain per class |
  | C | recall@N of absent truths from retrieval-conditioned proposals, per band |
  | D | listwise cross-entropy and calibration of the nests |

- **Integration reads** are judged by effect size and family-bootstrap interval. Don't use hard vetoes on small
  strata: pub/C1 n=136 can't resolve .015.
- **A component is judged standalone against what it replaces.** Its fused gain is a diagnostic.

## 7. The order that unblocks the ceiling

These are dependencies, not dates. Each step names the read that decides its successor.

1. **Read what exists, and rehearse the release.**
   - T1, prior_shift, novelty, transductive and poe: what each found and what limited it.
   - ranker's LightGBM decomposition (D3).
   - A release rehearsal: frozen refit pipeline, a T4 timing kernel, a bundle that runs end to end. Every later gain
     needs a kernel that finishes.
2. **Deconfound and robustify the evidence.**
   - Inverse S1-PF/APF with offsets.
   - The robust mixture likelihood (A3).
   - `enveda-np-examples` as panel and, for the release, training data.
   - Decisive read: evidence-only transfer on `enveda-np-examples` and leave-one-collection-out.
3. **Generation, in parallel from now (C3).** The absent share (.19) is the largest class with near-zero credit, and
   generation doesn't depend on step 2. Add formula and element breadth (C2) alongside it.
4. **The structured decision layer on poe (D)**, over today's components first, then step 2's.
5. **The selection prior (B),** only after step 2's invariance check, with the class read from formula and candidate
   attributes.
6. **Kinetics and basis work (A4-A5)** if D3 and clean-NP M1sh say the forward model is the bottleneck. Bag-joint
   scoring (A4's first half) is cheaper and comes first.
7. **Release:** refit on all allowed data, calibrate acquisition on the test spectra, and serve within budget with
   uncertainty-gated stages (C6).

## 8. Bets beyond the plan

Ranked by how much ceiling each could move if it works, each with the read that would kill it.

1. **Reference-translation model:** P(S_query | S_ref, G_ref, Δ-edit), the forward model conditioned on a measured
   reference of a related structure (`docs/ideas/library-pairs-translation.md`).
   - It makes every library pair within an edit radius a training example (N² pairs, not N).
   - It's the exact regime of absent truths with a known analog, and of cross-instrument C1.
   - Kill: peak shifts between measured pairs don't localise the edit above chance.
2. **Retrieval-conditioned biosynthetic generation with peak-shift sites (C3).** Kill: recall@25 of absent truths in
   the low-Tanimoto band stays under a few percent with oracle-quality seeds.
3. **Host-targeted catalogue from PubChem patent links (C3).** Kill: no overlap with known Enveda truths beyond the
   existing catalogue.
4. **Goodness-of-fit novelty (C4).** Kill: truth-likelihood and best-rival-likelihood distributions on absent
   queries overlap too much to move mass.
5. **Competing-cascade kinetics (A4).** Kill: a free CE-conditioned head shows the same clean-NP residual.
6. **Element evidence from fragment isotope patterns (C2).** Kill: formula failures aren't element-driven.
7. **Uncertainty-gated kernel compute (C6).** Kill: per-query cost is flat enough that gating saves little.
8. **Self-mined hard negatives from the model's own near-misses** (`docs/ideas/self-mined-hard-negatives.md`). Kill: they're no harder than
   mined catalogue rivals by the model's own margin.

## 9. Traps this project has fallen into

- **Tuning the incumbent instead of replacing it.** Each LightGBM arm looked locally worthwhile, and together they
  became the program.
- **Conditioning or objectives that let a score learn the library's prior.** Physical-looking inputs identify
  libraries too (CE AUC .973).
- **Compensating patches:** always-firing clips, early checkpoint selection against memorisation, softcaps.
- **Benchmarks that can't see the lever.** Reads on a pre-cut shortlist give zero credit to recovering truths past
  the cut.
- **Weighted reads with tiny effective sample size,** read as precise.
- **A recorded loss treated as a verdict on an idea,** and the reverse: a proposal written without reading the
  existing implementation. The first draft of this guide did the second four times.
- **Per-job efficiency mistaken for system efficiency.** The card idled while jobs waited behind an exclusive
  compile.
- **Cost estimates from samples drawn unlike the real workload:** 4.7 vs 0.49 CPU-h.

## 10. Compute for this path

- **Query-independent work is computed once, offline, and shipped:** per-structure fragment tables, cached structure
  latents. Serve-time work is reading plus a small interaction. That's how a wide serve fits a T4.
- **Late interaction is the default** for scoring wide rosters. Full cross-attention is reserved for the head of the
  list.
- **Kernels follow the profile.** Small graphs and cells belong in bucketed dense attention or explicit block-sparse
  masks. Flex score_mod over a giant packed sequence computes every block and pays atomics in the backward. The
  advisor put omnirow at 40-75x its floor.
- **Idle card capacity counts as a cost** (`scripts/host/gpulog`). Memory over the minimum is a defect, and it
  directly limits how many GPU jobs fit.

## 11. What the red-team changed from the first draft

- **Acquisition.** The first draft proposed per-spectrum floors and censoring as the crux. omni already has them,
  the NP failure appears on QTOF too, and physical inputs identify libraries anyway. A2 now says what's done, where
  the hole is, and that only timsTOF NP data identifies the interaction.
- **".9 from references."** That anchor was retracted, and T1 shows dev evidence is at reference grade on held-out
  measured pairs. The thesis moved to transfer and near-isomers.
- **The selection prior.** It reintroduced the token's shortcut through e180-type host samples and spectrum-read
  classes, and ignored prior_shift's failure. B now comes after deconfounding and reads no spectrum statistics.
- **Summing over spellings.** Stereo is already merged at retrieval. The point became evidence once per key, with
  the prior aggregated over CIDs.
- **Factual fixes:**
  - the token effect's attribution;
  - the "forced to timsTOF" read, which was a dev intervention, not a board read;
  - the floor's indexing;
  - existing acyl groups;
  - the cost of measuring the test network;
  - full-pool scoring's dev value.
