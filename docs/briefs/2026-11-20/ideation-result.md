# Ideation result (agent `ideation`, 2026-11-20)

Read-only work; nothing was run on a panel. Predictions are my estimates, not measurements. Record citations:
`AB:n` is `ABLATIONS.md` line n; `macro` is `docs/macro-2026-11-20.md`; `c2rank NOTES` is
`data/tmp/c2rank_20261119/NOTES.md`; `FC/` is
`data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/`. I spot-checked the lines my
argument leans on, and an independent reviewer then checked the document against the record. That review found
real errors in my first version (a wrong mechanism in idea 3, selected H1 counts, a cherry-picked calibration
point, mixed E3 contrasts); they are corrected below and the corrections are marked. Record facts I did not verify
myself: the 54.5% / 35.6% rival figure and AB:810, 9436, 11119, 12227, 12405.

Order of work, as the brief asked: I wrote 13 ideas from the briefs alone (section 6, kept as written), then read
the record and the Gemini list. The record killed or weakened five of them and changed what I think the problem is.
Sections 1-5 are the result after that reading.

## 1. What I think the problem is

The brief's premise is that our models read spectra in a way that does not transfer. The record supports a
different statement: **outside Enveda-180 chemistry our models never read spectra well, and the internal panels hid
that behind a prior.** One scorer alone ordering the truth's formula group on W1's lists, internal C2
(c2rank NOTES:130; group sizes 478 / 453 / 303):

| pool | n | W1 | c2 q | F readout | inverse |
|---|---:|---:|---:|---:|---:|
| np | 113 | .822 | .663 | .284 | .154 |
| pub | 779 | .746 | .512 | .322 | .252 |
| e180 | 536 | .840 | .734 | .745 | .495 |

- On a different row set (A3 shortlist, within-formula RR, unweighted; AB:10294), a literature count alone scores
  np C2 .848 against W1's .820 on the same rows (n = 113, no interval, so a tie), pub C2 .396, e180 about .02.
  On np the prior alone matches the pipeline.
- On pub the spectrum scorers sit at .25-.51. Only on e180, where 822k timsTOF spectra of 178.5k structures of
  one chemistry are in training (AB:1774), does a spectrum model reach .73-.75 alone.
- H1's .37 is therefore about what our spectrum reading is worth when the prior stops helping. That is a level
  problem (evidence quality on unmeasured rivals of sparse chemistry), not only a shift problem.
- On H1 no single channel is shown to carry. The pairwise counts in `FC/stage_loss/blocker_features/` compare the
  truth with one selected top rival, so they depend on which stage picked the rival. Popularity favours the truth
  80/28 against stage-2 heads but 25/79 against stage-1 heads and 52/50 at the fused stage; a literature count
  alone is 9 for, 25 against, 74 equal. The inverse mean is near even in every subset (53/55, 49/55, and 17/20 on
  correct-head controls). Stage 1 to stage 2 is +.017 [−.041, +.073]. Fixing the forward outputs drops stage 2
  from .385 to .256, but stage 1 has no forward features and scores .368, so that ablation overstates the forward
  share. (Corrected after review: my first version read the 80/28 as "popularity carries" and concluded the fusion
  was losing usable signals. The record does not support that.)

Two things follow, and they order the ideas below:

1. Evidence on unmeasured rivals needs one model trained on the decision, and every past attempt at that learned
   "this structure looks measured" instead (ideas 5-8). This is where I think the score is.
2. No standalone number exists on H1 for any channel, so nobody knows whether the decision layer has anything to
   work with there (idea 1), and which panel stands for the hidden set is unsettled (section 5).

## 2. Ideas

Each: mechanism; why it should transfer; record for and against; cheapest decisive experiment; prediction; how it
fails. "Transfer panel" means the bench agent's panel once defined; where I name H1, the read needs the lead's
approval and the prediction here can serve as its registration.

### 1. Standalone and two-term reads on H1's frozen rows (diagnostic that prices the rest)
- **Mechanism.** On the 154 H1 rosters, with features already computed: RR of each single score (f0/F likelihood,
  c2 q, inverse, log popularity) and of unit-weight z-sums F + popularity and F + popularity + q. No fitting.
- **Why.** It tells whether H1's loss is in the evidence or in the fusion. macro §1a lists it as an unrun next
  read; no standalone H1 number exists.
- **Record.** The pairwise counts are selected by stage and do not answer this (section 1). Unfitted z-sums are
  uneven internally (np C2 .921 against W1 .820, but pub C2 .519 against .760, AB:10294).
- **Experiment.** CPU minutes, one H1 read.
- **Prediction** (lowered after review): F alone .25-.35; inverse alone ≤ .20; q alone .20-.30; F + popularity
  within ±.03 of stage 2's .385. I expect no simple combination to clear .42.
- **Reading.** If a two-term sum reaches .42 or more, the fitted fusion is losing signal and idea 2 is the
  cheapest gain available. If nothing clears .40, the decision layer has little to work with on fresh chemistry
  and effort belongs to the evidence model.

### 2. A posterior with few parameters in place of the two LightGBMs
- **Mechanism.** score(m) = w_F log F(x | m) + w_q [c2 evidence] + t(m), with t a short explicit prior (log
  popularity, at most two membership terms), fitted by listwise cross-entropy over the same-formula roster. Under
  ten parameters, all with a sign fixed in advance; no feature whose sign differs between panels (NP-likeness is
  −.97 SD internally and +.24 SD on H1).
- **Why it should transfer.** A 141-feature tree model fitted on truths selected by "has a library spectrum, is in
  COCONUT" finds every correlate of that selection. A model with ten monotone terms cannot. The prior's weight
  becomes a number that can be tied to the board's prior-only probe (.119) instead of to internal truths.
- **Record.** For: a conditional logit on 25 raw features cost only .015 against LightGBM on everything (.5017 vs
  .5164, AB:2145; measured on the 2026-10-04 shortlist, not W1), so the internal price of simplicity was small. Against: rerank's
  conditional-logit readers lose .016-.136 to W1 on the judge (AB:12405); factorised stage 2 passed no arm
  (AB:9436); all judged internally, where the shortcut is rewarded.
- **Experiment.** Fit on internal rosters with query folds, read on the transfer panel and, if approved, H1. CPU.
- **Prediction.** Internal judge −.02 to −.05; H1 between −.02 and +.04 over .385. Run only if idea 1's read
  shows a simple sum at or above stage 2.
- **Fails if** the evidence terms are so weak on novel chemistry that no weighting helps (idea 1 shows this first).

### 3. Withdrawn after review: exposure-symmetric training of the decision layer
- **What I claimed.** That rivals in ranker training lists are mostly training molecules of the upstream models
  while the truth is withheld, so "unfamiliar" marks the truth internally.
- **Why it is wrong.** Rivals are mostly unmeasured: of rivals above the truth, .09 (pub) and .24 (np) have a
  library spectrum and .64 are generated rows (c2rank NOTES:139). The cue runs the other way: internal truths sit
  at median Tanimoto .74-.80 to the library, and subtracting proximity cuts the truth's win rate from .894 to
  .525 on clean queries (AB:6297). Nesting the upstream readout inside stage 2 was measured and is null (+.0008
  [−.0037, +.0051], AB:459-473).
- **What survives.** Internally, closeness to measured molecules is a valid prior; for a fresh lab's compounds it
  is not. That is the novelty factor of section 5, and it is the bench agent's panel question, not a new idea.
  Novelty-conditioned fusion was tried internally and was null (AB:1100-1110, AB:6338).

### 4. Channel-union shortlist instead of the stage-1 cut
- **Mechanism.** The top-500 cut is made by a ranker with no forward features, built on the inverse family that is
  at chance on H1. Replace it by a union of per-channel top-k (forward, c2, inverse, prior), sized to the same
  budget.
- **Why.** The cut costs .003 internally but .058 on H1 (9 of 154 truths lost). A union cannot lose a truth that
  any one channel ranks well.
- **Record.** For: the numbers above. Against: needs F on the whole pool; f0's cost per candidate decides it.
- **Experiment.** Recall of the union on internal pools where F is already scored on full windows (np-ex full
  database windows exist, AB:12227); price F per pool row from f0fast's receipt before anything else.
- **Prediction.** Recovers at least half of the nine H1 shortlist misses at equal budget; worth at most about
  +.03 on H1 and only after ranking improves.
- **Fails if** the lost truths are also low in F.

### 5. Lists that cannot be solved without the spectrum (precondition for every discriminative model)
- **Mechanism.** Three attempts to train on the decision learned a structure-only cue: E3 (fwd-v2 with NLL + CE
  over 31 rivals: +.067 over base and +.108 over the matched NLL-only control; on the 320-query swap subset the
  gain over base was +.035, of which +.009 ± .023 depended on the spectrum, AB:10838-10848), the
  kinetics rank stream (+.000, lists separable on structure, AB:11067), e2s's listwise arm (train top-1 1.0, no
  transfer, macro §3). The cue exists because truths are measured molecules and rivals are not. Close it in the
  data and gate it in the loop:
  - **Propensity-matched rivals.** Fit a structure-only model of "is a training truth" within formula groups.
    Sample each list's rivals with probability proportional to that model's odds, so the truth is not
    distinguishable from its rivals by that model. Refit and resample once or twice.
  - **Blind gate.** For every discriminative model, report top-1 on its training and validation lists with the
    spectrum replaced by another spectrum of similar mass and class. Anything above chance is shortcut, and the
    run is not read further.
  - **Role-symmetric rivals where they exist.** Measured isomers (3,029 same-formula fit pairs / 993 formulas,
    `protected_blocker_pair_supply.json`) as rivals in both directions.
- **Why.** It makes the only route to low loss the spectrum-structure interaction, which is the part that can
  transfer. Post-hoc removal cannot do this: centring frozen scores costs .16-.57 (c2rank NOTES:412) because the
  frozen model's spectrum reading and its offset were learned together.
- **Record.** For: E3's own decomposition shows the cue is most of the gain. Against: measured isomer pairs are
  already assigned at .997-1.0 by every checkpoint (Astra CHALLENGE.md:72), so symmetric pairs alone teach
  nothing new; matching on one blind model leaves cues that model missed, hence the gate.
- **Experiment.** Repeat E3 with propensity-matched pools (E3 cost about 1.4 GPU-h; needs the lead's approval and
  a current price) and report E3's own split into structure-only and spectrum-dependent gain, plus the blind gate.
- **Prediction.** Blind top-1 at chance ± .02; spectrum-dependent gain over base ≥ +.04 where E3 had +.009; total
  internal gain smaller than E3's.
- **Fails if** the spectrum-dependent part stays near zero with inseparable lists: then F's inputs (≤ 3-cut items)
  do not contain the isomer signal and the model, not the objective, is the limit. That result is itself decisive
  for idea 6.

### 6. One evidence network over peaks × candidate atoms (the single system)
- **Mechanism.** One network scores a candidate against the query's whole set of scans, in the manner of the brief's design principle (AlphaFold 3 as reference), with the domain's exact relations as its geometry:
  - **Tokens.** Peaks of every scan in the query (no cap below the store's 512; subformula candidates under the
    precursor formula, intensity rank, scan energy and adduct) and the candidate's atoms.
  - **Pair blocks.** Atom-atom is known (bonds, graph distance). Peak-peak is known (formula difference of two
    peaks is a neutral loss; same ion across energies; complementary pairs summing to the precursor). Peak-atom
    is the unknown: "atom a is retained in the ion of peak i".
  - **Updates.** Triangle-style updates carry the two real constraints: connectivity (a neighbour of a retained
    atom is probably retained: peak-atom through atom-atom) and nesting (an atom in a daughter ion is in its
    parent: peak-atom through peak-peak). Formula conservation is a hard readout: the element counts of the soft
    mask must equal the peak's subformula.
  - **Logit.** Read only from the peak-atom block and the peaks' intensity ranks: how cheaply and consistently
    the candidate explains what was observed, and what it predicts that was not observed. No pooled
    structure-only path to the logit.
  - **Losses.** Main: listwise cross-entropy over the same-formula roster, on lists from idea 5. Auxiliary, on
    the truth only so they cannot carry the shortcut: masked-peak intensity-rank prediction (the forward head,
    idea 7); atom-mask supervision from exact enumeration where it exists (idea 8). A confidence head trained on
    the model's own out-of-fold lists (the analogue of AF3's rollout) sets how much the evidence outweighs t(m).
  - **Recycling.** A second pass receives, per peak, how many roster candidates explained it in the first pass,
    so peaks every candidate explains stop counting and peaks none explains are treated as contamination.
  - **Cost.** A cheap pass for the pool, the pair trunk for the top few hundred. To be priced on a profile, not
    assumed.
- **Why it should transfer.** Structure reaches the decision only through its correspondence with observed peaks,
  under constraints that are true for every molecule and lab. Fragmentation deeper than three cuts is inferred
  rather than enumerated (about a fifth of NP truth intensity has no ≤ 3-cut item: .215 unannotated on 31 NP
  truths, 21-27% unexplained by fwd-v2 items, AB:810).
- **Record.** For: "explanations need a price" (single-cut restriction removes rivals' advantage; hand-set Occam
  penalties as LightGBM columns were null, which is the stage-on-frozen-scores pattern again); c2-rank's X design
  and physics2's contact adapter aim at the same thing as stages. Against: one.md and e2s were single-model plans
  that stalled; my reading is that e2s solved its lists without the spectrum and one.md's F is bound by
  ≤ 3-cut items and likelihood training, but I have not audited either in depth. A new trunk is expensive.
- **Experiment.** Not the full model. First run idea 5's E3 repeat: it says whether inseparable lists yield
  spectrum-dependent gain at all. Then a small pair trunk on the bench loop's training rosters, judged standalone
  against F and c2 q on the transfer panel with the blind gate.
- **Prediction.** Standalone on novel chemistry above F and c2 q by ≥ .08 RR on the transfer panel, if idea 5
  passes. Low confidence: I would put the chance of clearing that bar near one in three.
- **Fails if** it reproduces e2s (blind gate catches this), or if the peak-atom block cannot be learned without
  assignment labels on deep cascades.

### 7. Channel competition as an ordinal head
- **Mechanism.** For near isomers the information is which of two shared fragments is stronger (.807 [.650, .927]
  on 11 targets cross-collection; near-isomer controls .62-.78 on 55-621 pairs,
  `astra/challenge_blockers/allocation/reference/RESULT.md`). F ignores it: shuffling real intensities moves F's
  RR by +.035 / −.006. Train a head that, for two ions of the same molecule at the same energy, predicts which is
  stronger (pairwise or Plackett-Luce over the observed order). Labels are every pair of peaks in every training
  spectrum; there are no rivals in the loss, so no shortcut. At serving, the candidate's score is the likelihood
  of the observed order.
- **Why.** An order survives any monotone intensity distortion, and the head learns local chemistry (which
  channel wins given the cut environment and charge site) from all 1.9M scans rather than from rare isomer pairs.
- **Record.** For: I found no trained ordinal intensity objective (Plackett-Luce exists only as the unbuilt N1);
  I did not check the kinetics arm's rank streams (AB:11060-11071) against this. Against: mass-dependent transmission
  reorders peaks across instruments; E2 found the truth loses on many faint peaks only the rival reaches, which
  an order over shared peaks does not address.
- **Experiment.** Train the head on f0's item states; evaluate on Astra's ordering assay (does the predicted
  order side with the truth where truth and rival references disagree), then near-rival RR on the transfer panel.
- **Prediction.** Assay agreement ≥ .65 where F is near .5; near-band pairwise gain +.03 to +.06; headline small
  alone (near rivals are 22% of blockers).
- **Fails if** order within a spectrum is as lab-dependent as intensity.

### 8. Exact-label pretraining on the catalogue
- **Mechanism.** 91M structures have no spectra but do have exact answers to combinatorial questions: given a
  graph and a subformula, is there a connected piece with it, at how many cuts, containing which atoms. Use these
  as the atom-mask auxiliary of idea 6 and to pretrain its trunk, with truths drawn uniformly from the catalogue
  so "was measured" carries nothing.
- **Why.** It puts NP and other sparse chemistry into the trunk without needing their spectra.
- **Record.** Against: enumeration already gives F these facts as inputs, so the gain is in representation, not
  information; inverse training on fwd-v2 simulations of 282k structures was mixed (pub C1 +.083, NP C2 −.05 to
  −.08, AB:400-440). For: those simulations carried the simulator's intensity errors; exact labels do not.
- **Experiment.** Only inside idea 6's small trunk: with and without the pretraining, same budget.
- **Prediction.** Faster convergence and +.01 to +.03 standalone; not decisive alone.
- **Fails if** intensities, not reachability, are the whole deficit.

### 9. Decode the 25 slots, do not sort
- **Mechanism.** Adopted from the Gemini list (its idea 9), not mine. MRR@25 rewards slot k only when slots
  1..k−1 are wrong, and score errors are shared within a cluster of near isomers. Choose slots greedily by
  posterior given earlier slots wrong, with one shared-error parameter per cluster.
- **Record.** Only flat key deduplication was tested (≤ .001, rethink §7).
- **Experiment.** CPU on cached scores and fingerprints; two to four scalars fitted out of fold.
- **Prediction.** +.005 to +.015; larger where evidence is flat among near isomers.
- **Fails if** truths sit in the largest clusters.

### 10. Instrument × chemistry composition (demoted by the record)
- **Mechanism.** The hidden instrument (assumed timsTOF) is dense in training but with 91 natural products;
  natural products are dense on other instruments. Many Enveda-180 molecules have both timsTOF and Orbitrap
  spectra, so a structure-free spectrum translator could move NP spectra to the timsTOF domain for training.
- **Record.** Against, and I accept it: scoring np-ex on its gnps/riken/pluskal spectra changes F by −.009 /
  −.023 / +.101 (AB:11119), and a scalar energy map already matches across instruments at cosine .839. The
  deficit is chemistry, not acquisition.
- **Experiment.** None proposed unless the bench decomposition shows an instrument term.

## 3. Ranking by expected final-score gain per compute

| rank | idea | cost | my estimate of hidden gain | confidence |
|---:|---|---|---|---|
| 1 | 1 standalone H1 reads | CPU minutes, one H1 read | none directly; decides 2 and 4 | high that it is informative |
| 2 | 5 inseparable lists (E3 repeat) | about 1.4 GPU-h | none alone; gates 6 | medium that it changes E3's split |
| 3 | 9 slot decoding | CPU | +.005 to +.015 | medium |
| 4 | 6 single evidence network | GPU hours to tens | +.03 to +.10 if it works | about one in three |
| 5 | 7 ordinal head | GPU minutes to an hour | +.005 to +.015 | medium-low |
| 6 | 2 few-parameter posterior | CPU | 0 to +.02 | low until idea 1 is read |
| 7 | 4 channel-union shortlist | F on the pool | ≤ +.01 until ranking improves | medium |
| 8 | 8 exact-label pretraining | inside 6 | inside 6 | low |
| 9 | 10 composition | — | about 0 | — |

Idea 3 is withdrawn and not ranked.

**Bets.**
1. **The single evidence network on inseparable lists** (5, then 6, with 7 as its first auxiliary head). It is the
   only route I see to a large gain. The E3 repeat is a cheap test of its precondition, and a negative result
   there is also decisive: it would say ≤ 3-cut items do not hold the isomer signal.
2. **Idea 1's read.** It costs minutes and one H1 read, and it settles whether any decision-layer work is worth
   doing. My first version bet on the decision layer itself; the review removed the evidence for that.
3. **Slot decoding** (idea 9) as the one cheap change that does not depend on which panel is right.

## 4. Comparison with the record and the Gemini list

**My pre-record ideas the record killed or weakened** (section 6 numbering):
- 4, energy-ordered nesting: tested as E1; truth .996 against rival .995, one pair decided (AB:10779). Dead.
- 5, interaction objective on measured isomer pairs: every checkpoint already assigns them at .997-1.0; the
  loss is in transport to unmeasured rivals. Dead as a training signal; kept only as a rival source in idea 5.
- 7, centring frozen scores: catastrophic internally, including with the real normaliser (−.16 to −.57). I
  predicted negative internally and positive on H1; the size of the internal loss says the frozen scores are not
  separable this way. I withdraw it rather than spend an H1 read.
- 1-3, discriminative normalised forward model with a rank observation: this is macro's N1, proposed and not
  built, and the nearest runs (rank_comb, E3) learned the structure cue. My normalisation argument was wrong as
  stated: a normalised model can still lower a structure's likelihood on every real spectrum by wasting mass, so
  normalisation does not close the shortcut. Idea 5 is what replaces that argument.
- 11, transductive nuisance fit: the hidden instrument is dense in training and the acquisition term is small
  (idea 10's evidence). Dropped.
- 9, cross-fitted or novelty-weighted ranker: a cross-fitted novelty mixture was run and is null internally
  (+.0085 to −.0040, AB:1100-1110).
- 13 survived and grew into section 5.

**Where I agree with the record.** macro §3's rule that lists must not be separable on structure, and one.md's
decision rule (evidence + explicit tilt), are the same frame as my pre-record factorisation. The team has the
right principle and has not enforced it in any trained model or in the served ranker.

**Where I differ from the record.**
- Bet 1 (discriminative c2 over catalogue rivals and its own writes) uses lists of exactly the kind that taught
  E3 and e2s the structure cue, and its gate is internal. I would not read it without idea 5's blind gate.
- macro treats the structure offset of c2 as the largest ranking gap. On H1, c2 adds nothing and the inverse
  family is at chance; the larger fact is that no evidence model is strong on sparse chemistry.

**Gemini list.**
- Overlap: its 5 (axial peak × candidate attention) and 6 (pairwise microscope) are in the same family as my 6;
  mine puts the pair block on peak × atom with exact constraints and adds the list construction, which its
  "mandatory safeguard" names but does not solve. Its 11 notes the measured-vs-unmeasured shortcut and proposes
  symmetric measured pairs, which the record shows are saturated.
- I adopt its 9 (slot decoding).
- I rank lower than it does: its 1 (test-distribution normaliser) is post-hoc centring with a log-sum-exp, and the
  log-mean-exp variant is already in the failed set (c2rank NOTES:412); its 2 and 3 (breakdown profiling, batch
  EM) target acquisition shift, which the swap read says is small; its 4 (analog transport) is contradicted by
  macro §2 (close relatives do not separate truth from blocker, .50-.51); its 7 was closed on np-ex.

## 5. What I think the team is most likely getting wrong

1. **Working without a factor-by-factor profile of H1.** The briefs already call H1 a lower bracket, not an
   estimate, so the team is not mistaking it for the hidden set. What is missing is why it differs. H1 is
   Orbitrap, AnalytiCon and eMolecules standards, organiser-supplied adducts; the hidden set is assumed Enveda
   timsTOF. H1 differs from internal eval in at least four ways at once (instrument, compound selection and so
   prior, novelty of chemistry, roster make-up), and the record has no nearest-training-similarity, roster-size or
   peak-count profile of H1. The internal headline is no anchor either: it overshot the board by .04-.22 across
   seven submissions, and only a fitted calibration tracked it (AB:92-118). A panel built to "move like H1" could
   optimise for CASMI 2022. I would have the bench agent report each factor separately and require a change to
   gain on both an H1-like panel and a timsTOF panel with obscurity weights before it is believed. (Corrected
   after review: my first version cited one well-predicted submission as evidence that the internal headline
   tracks the board. The full table says it does not.)
2. **Calling it a transfer failure of spectrum reading.** The standalone table in section 1 says the reading was
   weak wherever chemistry is sparse, and that internal .81 is mostly prior and fusion. The target is the
   standalone evidence RR on unmeasured rivals, which should be reported for every model on every panel.
3. **"The spectra contain enough to reach .9."** Measured on rosters of 2-35 rivals; real rosters have 300-480
   in the truth's formula group. The ceiling on real rosters is unmeasured, so some prior is part of the optimum,
   and the right question is which prior holds on the hidden set.
4. **Taking AlphaFold 3's lesson without its precondition.** Its losses admit no shortcut: a structure is right
   or wrong whatever the selection of training proteins. Ours do, and end-to-end training finds a shortcut faster
   than a stack does (e2s reached train top-1 1.0). One network is the right direction only together with lists
   that cannot be solved blind and a gate that proves it.

## 6. Pre-record draft (frozen, as written before reading the record)

Frame: the posterior is p(m | x, lab) ∝ π_lab(m) · ∫ p(x | m, θ) p(θ | lab) dθ. Three factors with different
transfer: π (who gets measured: lab-specific), p(x | m, θ) (fragmentation: transferable if local and right about
isomer contrasts), θ (energy scale, floor, noise: inferable per query or per test set). Every served component
learns p_train(m | x) with π_train baked in. The cure is structural: factorise.

1. MMI-trained normalised forward model. p(· | m, E) is a categorical over the subformula lattice of the precursor
   formula (shared support for all same-formula candidates) plus a noise bin; log p(x | m) = N · Σ_f x_f log p_f.
   Normalisation over spectra makes a structure-only offset impossible and prices permissive explanations (mass
   spread thin). Train with listwise CE over the real same-formula roster (flat prior), not cosine.
2. Rank likelihood (Plackett-Luce over peak order) as the observation model: invariant to monotone intensity
   distortion; reads "which of two shared fragments is stronger" directly.
3. Censored observation model: detection floor and effective ion count as per-scan nuisances, replacing caps/floors.
4. Energy as a latent: p_f(m, E) with E profiled per scan; the multi-energy query gives appearance order and
   parent/child nesting constraints (child fragment must be a subgraph of its parent) that differ between isomers.
5. Interaction (log-odds-ratio) objective for inverse models: s(xA,A)+s(xB,B)-s(xA,B)-s(xB,A) on measured isomer
   pairs; neither a structure prior nor a spectrum marginal can lower it.
6. Explanation-targeted counterfactual spectra: for (x, m, rival m'), edit x toward m' (delete a peak only m
   explains, insert one only m' explains, swap two shared peaks' order); contrast over spectra with m fixed.
7. Null-spectrum centring of frozen scores: serve s(x,m) - E_x'[s(x',m)] (c2: q - formula-only q). Predicted
   negative on internal panels (the offset is the shortcut there), positive on H1.
8. Few-parameter posterior fusion instead of 141-feature GBMs: log π(m) + τ(x) · PMI terms, fitted by listwise CE.
9. Cross-fitted / novelty-reweighted ranker: ranker training rows get scores from models that never saw the row's
   scaffold cluster; or importance-weight rows by a density ratio on label-free novelty covariates of hidden queries.
10. Uniform-structure simulation pretraining: truths drawn uniformly from the catalogue with simulated spectra, so
    "was measured" carries no signal; real data only teaches the spectrum side.
11. Transductive nuisance fit on the hidden set: a handful of global parameters (energy map, transmission slope,
    noise rate) by marginal likelihood over all hidden queries.
12. Structure visible only through its explanations of observed and expected-missing peaks (bottleneck judge).
13. Separate the two causes: novelty of compound (no relatives in training) vs new lab. The hidden test is Enveda
    timsTOF, a lab present in training; H1 is a different lab. Stratify internal RR by nearest-train similarity.
