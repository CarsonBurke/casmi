# Ideas notepad: accuracy and speed

A running list of ambitious ideas, written before they are filtered by cost. Not a plan and not a record:
plans go to `history/`, results to `../ABLATIONS.md`. Each idea says what it would buy and what would kill it.
Mark an idea `[building]`, `[tested: ...]` or `[dead: ...]` in place instead of deleting it.

Where the score is (hidden-set estimate, W1 at .484): truths in our pool hold about .57 of the weight and
lose about .15 to ranking; truths in no database hold about .43 and score near zero.

## What the model learns from

1. **Discriminate, don't denoise** `[building]`. In `t1` the denoising loss with the spectrum is .272 and
   without it .285: about 5% of the gradient is about the spectrum, and rank among 8 went from .37 to .45
   (chance .34) in 4 GPU-hours. A loss made only of "which of these isomers made this spectrum" spends every
   bit on the spectrum. Kill: judge rank after 20 minutes no better than `t1`'s chain rule. `t1` scored on
   the real shortlist ranks near chance (.02-.04 against the forward model's .26-.29): denoising is dead as
   a ranker, and rank among 8 mined rivals is not a metric to trust. The judge-only arm: .174 on the same
   rows after 19 GPU-minutes (swap control .029), still rising; fused it adds .09 to the forward score but
   .009 beyond forward + inverse, so it has to learn what the inverse model does not know.
2. **Every spectrum is a library of sub-problems** `[building: spectrum readout, Revision 4; per-peak library lookup, Revision 5]`. A peak with formula F says "some connected piece of the
   molecule has formula F (give or take hydrogens)". For a candidate that is checkable exactly. Train the
   model to predict, per peak, which atoms form the fragment (targets from exact enumeration on the truth),
   and give the judge the per-peak "no such piece exists in this candidate" evidence as input. Supervision
   per example goes from one label to hundreds.
3. **The simulator as an infinite teacher** `[building: spectrum readout's second target, Revision 4]`. fwd-v2 can write a spectrum for any of 91M structures. Train
   the judge on simulated pairs at a scale real data cannot reach (billions of isomer comparisons), then
   fine-tune on real spectra. Kill: the judge learns the simulator's habits; test by real-spectrum rank of a
   simulated-only model, and by mixing a "real or simulated" input flag.
4. **Round trip.** Judge, generator and simulator agree on the truth and disagree on wrong structures:
   train each on the others' confident outputs on unlabelled spectra (the test queries included; that is
   allowed, it uses no labels).
5. **Learn from the test set's own spectra.** Masked-peak modelling and instrument adaptation of the trunk
   on the competition's query spectra; per-query fine-tuning of the judge on its own confident candidates.
6. **Hard negatives made by the model.** Once a decoder exists, the best wrong structures are its own
   near-misses (AlphaFold's confidence head is trained on rollouts). Each round's decoys are the previous
   round's top wrong answers.

## What the model sees

7. **Queries are not independent: molecular networks.** `[tested 2026-11-10: query-to-query links give no
   usable seeds (e180: best neighbour median Tanimoto .17, none within 6 edits); library links do carry
   structure (one exchange from the truth for .34-.45 of linked C3 queries) but 81-91% are rows the analog
   search already returns. What survives: analog rows of any formula as generator seeds.]`
   Natural-product samples contain families. Two query spectra with high modified-cosine similarity and a
   precursor difference of 14.016 are a compound and its methyl homologue. So: build the network over all
   test queries and library spectra; an unknown next to a confidently identified neighbour gets that
   neighbour's answer as its seed and the mass difference as the edit (the substituent to exchange). This is
   seed retrieval for the 43% from evidence we have never used, and it also constrains ranking: answers
   along an edge should differ by the edge's formula difference. Joint inference over the graph (belief
   propagation over candidate lists). Kill: test queries have few similar neighbours; measurable today on
   the evaluation queries without any training.
8. **Candidates as an alignment.** AlphaFold reads co-variation across an MSA. A query's top candidates are
   an alignment of hypotheses: let candidates attend to each other (aligned atoms, set attention over the
   list) so the judge scores each relative to the others and reads the consensus substructure.
9. **In-context library** `[building: design Revision 5, both memories inside attention]`. Give the model the k most similar library spectra with their structures as
   context: "this spectrum belonged to that structure; yours differs in these peaks". Analog reasoning in
   one forward pass instead of a separate analog feature.
10. **All the evidence in one model.** Library matches, database popularity, formula confidence, retention
    and collision energy as inputs to the judge, replacing both LightGBM stages. The loss budget says the
    trees lose mostly to same-formula isomers unlike the truth; a model that sees atoms should not.
11. **Know when the truth is not in the database.** A calibrated per-query "novel" probability decides how
    generated and database candidates interleave in the 25 (novel-first scored .074, database-first .484;
    the right answer is per query). The 25 slots as a portfolio: expected reciprocal rank under the
    posterior, no slot spent on a duplicate under the metric's key. The same belief should condition the
    ranker: the stage diagnostic (2026-11-10) shows the trees demote 73 of 149 pub C3 truths that a single
    spectrum score ranks first, because their evidence for known compounds counts against truths that have
    none. Two rankers (known, novel) mixed by the belief, or the belief as a feature with interactions.
12. **Formula as a distribution.** A wrong formula loses the query outright. Carry the top formulas with
    probabilities through generation and ranking instead of one.

## Generating the 43%

13. **Edit, don't write.** Seeds from retrieval and from network neighbours (7); the model marks what is
    wrong, hides it, and decodes under exact valence and formula constraints; the judge scores; repeat.
14. **Substituent exchange as the proposal distribution** `[building]`. One exchange reaches .45 of novel
    natural products from oracle seeds; two an estimated .70. The judge prunes after the first exchange so
    the second is a beam, not a product of two vocabularies.
15. **Biosynthesis as a prior.** Unknown natural products are mostly known scaffolds with known tailoring
    (glycosylation, methylation, oxidation, acylation, prenylation). Enumerate tailoring of known scaffolds
    by formula difference; learn which tailoring each scaffold family takes from the 91M.
16. **Search guided by the judge's error map.** Per-atom error is a gradient for discrete search: MCTS or
    beam over edits where the error head picks the site and the peak-atom attention picks the fragment that
    is unexplained.
17. **Fragment assembly from the spectrum.** Peaks give pieces (2). Assemble candidate structures from
    pieces the spectrum supports, under the formula: generation that starts from evidence, not from a seed.

## Speed

18. **Signal per step, not steps per second** (1). The cheapest order of magnitude is a loss that is all
    signal. Next: sample queries in proportion to their loss; a truth already ranked first with a margin
    teaches nothing.
19. **One pass, every conditional.** The chain rule over 8 blocks costs 8 passes because a mask hides one
    block at a time. A two-stream causal model (content stream sees a block's values, query stream does not;
    atoms sorted by block, attention and the triangle sum restricted to earlier blocks, the triangle sum as
    per-block partial sums accumulated in order) gives all 8 conditionals in one pass: 8x the training signal
    and 8-16x cheaper exact likelihoods. Kill: leaks; the test is exact (change a later block, earlier
    predictions must not move).
20. **Stop paying N^2 for padding.** Buckets of 32 and 64 atoms: a 33-atom molecule costs 4x in pairs and 8x
    in the triangle sum. Buckets at 16/24/32/40/48/64 with one compiled graph each.
21. **Pairs only where they matter.** A full pair state is needed where bonds are unknown. For a visible
    candidate (the judge) pairs within a few bonds carry the chemistry: sparse or low-rank pair state for
    the judge, dense only inside a hidden region.
22. **Trunk once.** The spectrum trunk's output per query does not depend on the candidates. Cache it while
    it is frozen (most of a run), train it only in a last phase; at inference encode each query once for all
    500 candidates and all recycles.
23. **Cascade.** Cheap scores cut 500 to 64, the judge to 16, exact likelihood ratios decide the top. Each
    stage is trained on the survivors of the one before.
24. **Decide in 15 minutes.** A fixed short-budget protocol from a common warm start, read on the same
    validation ranking, for every architectural or objective choice; long runs only for the choice that won.
25. **Small first.** Most molecules are under 32 heavy atoms and cost a fraction; train there, then finish
    on the large ones.
26. **Kernel work from the profile.** The step runs at roughly a tenth of the card's arithmetic: normalise
    and gate pair tensors in fewer passes, keep bf16 through LayerNorm, triangle sums as batched matmul on a
    channels-first layout held across the block, no permute copies.
28. **Late-interaction judge: score the whole database, not a shortlist** `[building: design Revisions 4-5]`. A candidate tower that never sees
    the spectrum can be run once per structure and cached (atoms and a few pair summaries per molecule); the
    spectrum is encoded once per query; one or two layers of peaks x atoms attention decide. Scoring is then
    a small head over cached tensors: every same-formula structure of the 91M per query instead of 500, which
    removes the shortlist cut and retrieval misses, and training sees hundreds of rivals per step for the
    price of 16 now. Kill: interaction that late cannot tell isomers apart; test against the full judge on the
    same rivals.
29. **Judge as a residual.** Train the judge's logit on top of the fixed forward and inverse scores of each
    candidate, so every gradient goes to the queries those get wrong and the fused ranking is what is
    optimised. Needs the reference scores on training candidates out of sample (the inverse model has seen
    the training truths), e.g. by folds.
27. **Distil for serving.** The model that ranks the test set can be a small student of the best judge.
30. **The database as memory the model attends to.** Not a shortlist handed to the model: the 91M structures
    and every library spectrum as cached latents, searched exactly on the card from inside the forward pass
    (by the spectrum, by each candidate, by each peak), with retrieved entries entering as tokens and
    gradients reaching the tower through the top-k. Further: multi-hop (what the first read returns shapes
    the second query); memory that includes the test queries' own spectra and the model's confident answers
    for them (7 and 4, done by attention instead of a graph algorithm); a memory of fragments (every
    substructure seen under every peak formula) that generation assembles from (17).

## Pass from the loss budget, 2026-11-10 (untested; 31 overlaps published ModiFinder)

The ideal is a posterior over all structures given every test spectrum, the databases and the libraries. Where
we depart most, by the loss budget: truths in no database (.43 of the weight, near zero), then the likelihood
on natural products (.25 same-formula RR). Ideas 1-30 are almost all recalled. These rest on facts of this
problem; none is verified.

31. **The library is N^2 pairs, not N examples** (derived; fact: a novel truth is one exchange from some known
    structure for .45 of natural products, and the library holds many pairs of related molecules with both
    spectra measured. Related published work: ModiFinder localises one modification from peak shifts). Make
    the model's one task translation from a reference: given a reference structure, its spectrum, the query
    spectrum and the exact formula difference, score or write the query's structure. Every library pair
    within a similarity radius is a training example (millions from hundreds of thousands of spectra), and it
    is the test regime for novel truths. Ranking a database candidate is the special case "the edit that turns
    the reference into this candidate"; generation is decoding the edit. Check before building: count library
    pairs by edit distance, and how often the peak shifts between a pair localise the edit (computable now).
32. **The 25 slots cover positional ambiguity** (derived; fact: the formula difference to a seed fixes what the
    substituent is made of exactly, so what remains is which seed and where). For a right seed the number of
    positions is often below 25. Spend the slots as seeds x positions under the posterior, not as the top 25
    of one list. Number to get: positions per (seed, exchange) on the evaluation truths.
33. **A label needs a physical sample** (derived; fact: every test truth was confirmed by someone holding the
    compound, so truths are standards that can be bought, or compounds the host isolated). PubChem records
    who deposited each structure; vendors of natural-product standards are a prior on database truths that
    popularity counts only approximate. Check: depositor categories of evaluation truths against their rivals.
34. **Grow the memory, not only the model** (derived; fact: generation is limited by whether a seed within one
    exchange exists in memory). Confident identifications of public unlabelled natural-product spectra become
    memory entries. Needs a data-rule ruling for spectra outside the listed sources before any use; the
    competition's own query spectra are allowed and can enter the memory at inference for free.
35. **Parts, not wholes** (frame break: a candidate is a whole molecule). Posterior over scaffold, substituents
    and attachment separately, each with its own evidence (scaffold from references, substituents from the
    formula difference and neutral losses, attachment from which peaks shift), multiplied only at the end.
    The whole-molecule judge then only has to order the few assemblies that survive.

## AlphaFold 3 mechanisms mapped onto CASMI (2026-11-11, lead; untested)

Source: docs/papers/alphafold3.md and the full main text in data/tmp/af3_notes/. Prompts, not rules.
First-principles review (architect-wild, 2026-11-11, read-only) verdicts in brackets.

1. MSA -> "spectral alignment stack". AF3's MSA = rows of related sequences aligned to the query's tokens;
   information flows only through OuterProductMean into the pair rep (co-variation of positions i, j across
   rows). Analogue: rows = the query's other spectra (adducts, energies) AND library spectra of its nearest
   structures (molecular-network neighbours), aligned to the query's peaks/subformulas by exact mass or by
   mass shift d (the neighbour-query formula difference). Co-variation signal: across an analog series, the
   peaks that shift by d contain the modified site, the ones that don't shift don't. An outer-product over
   rows gives a peak-pair rep that says "these two peaks move together", i.e. they share a substructure.
   This localises structure differences (ModiFinder does a hand-built version for one pair; nobody learns
   it over a stack). Anti-copy: AF3 drops templates/rows at random (k ~ U[0, n]) and date-filters; we have
   the radius withholding already.
2. Pair representation + triangle updates over peaks. Peak-pair features = mass difference (neutral loss
   formula candidates). Fragmentation is transitive: loss(i->k) = loss(i->j) + loss(j->k); triangle
   multiplicative/attention updates are exactly the operation that enforces/learns that consistency, i.e. a
   learned soft fragmentation tree (SIRIUS solves this combinatorially; MIST attends over pairs without
   triangle updates). Same on the candidate side: atom-pair states with triangle updates (the tower).
3. One joint token set ("complex"): candidate atoms + query peaks as tokens, atom-peak pair channel seeded
   by "atom is inside an enumerated fragment whose formula matches peak u" (like AF3's token_bonds channel),
   Pairformer over the union for the top rows. A cross-encoder with a structured pair prior instead of a
   factorised dot product. Expensive, so top rows only (the judge's place), but potentially the strongest
   reader of near-isomer differences (98 % of the near-pair deficit is relative intensity of shared peaks).
4. Confidence head trained on the model's own rollouts (stop-grad). Analogue: generator + scorer produce a
   candidate list at current weights during training; a head predicts each candidate's binned distance to
   the truth (MCES / Tanimoto bins, like PAE/PDE bins), not just a softmax label. Graded targets give
   gradient on near rivals that a one-hot softmax spends almost nothing on, and it is self-generated hard
   negatives by construction.
5. Recycling / analysis-by-synthesis. Feed the current top candidates' predicted spectra (or the residual:
   measured peaks the top candidate does not explain) back into the query trunk and rescore; train with
   random number of cycles and stop-grad as AF2/AF3. Iterative explain-away for the near-rival case.
6. Conditional generation instead of enumeration. AF3's generator is a cheap module conditioned on an
   expensive trunk, sampled many times and ranked by the confidence head ("5 seeds x 5 samples, top
   ranked"). Analogue: a structure generator (edit/diffusion over graphs, seeded from retrieved neighbours,
   like templates) conditioned on the spectrum trunk, sampled widely, ranked by the scorer. Attacks the
   truths no database or exchange reaches.
7. Training data practice: cluster-weighted sampling (by scaffold cluster size), staged training with
   larger "crops" late (here: larger candidate sets / more spectra per query), checkpoint selection on a
   weighted mix of cell metrics with per-ability resampling when one ability overfits. Cross-distillation
   against hallucination: training on other models' outputs to fix a specific failure mode (not to imitate).
8. Conditioning dropout at p .2 (trunk dropped into the generator / confidence head) so each part is
   usable alone; we have channel dropout in the judge, extend to every channel incl. the alignment stack.

## Lessons from the full main text (method, not modules); don't overindex, these are prompts not rules
- Unify instead of special-casing: one general framework beat every specialist tool, and removing
  domain-specific parametrisations (frames, torsions, violation losses) cost little once the objective
  delivered them. Here: one network for generation + scoring + ranking, not three tools glued together.
- Most compute in the conditioning, a cheap generator on top, a confidence head trained on the generator's
  own rollouts ranks samples. Here: trunk over spectra (+ references as templates), cheap structure
  generator, confidence ranker over generated AND database rows. Database rows become one proposal source.
- Generative training gives sharp local answers under global uncertainty (sharp substructure even when the
  scaffold is unsure).
- Test-time scaling: top-ranked quality kept improving up to 1,000 seeds for the hardest class only; more
  samples per seed did not help, more diverse conditioning did. Here: diversity of proposals (seeds,
  formula hypotheses, reference subsets), ranked by a calibrated confidence.
- Abilities learn at different rates and some overfit early: per-ability resampling and checkpoint
  selection on a weighted mix of cell metrics. Strict date / homology cutoffs for every evaluation.
- Cross-distillation used surgically to fix one failure (hallucination), not to imitate.

Verdicts: 1 survives on the energy axis only (co-variation across the query's own energies = breakdown
curves; analog library rows add little: median 2 of 25 seeds reach the truth). 2 drop (formula transitivity is
exact and cheap; isomer discrimination needs the candidate graph). 3 late, small residual (judge J/JD .174 alone,
+.009 beyond forward+inverse). 4 survives as self-mined hard negatives; distance bins auxiliary at most. 5 drop
(one candidate's residual is its likelihood). 6 drop (reach is seed-limited, M4). 7, 8 keep.

## Pass 2026-11-23 (ideate): where the board is lost, and what attacks it

Record: `experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md`.

The loss model. On dev with today's served rows, the truth is listed for .96 of queries and the top 25 holds .919
(genrank). Dev board-weighted RR is .731 against the board's .510, and H1 reproduces the drop (.370 against .811). So
the .32 never-listed budget doesn't hold on dev. What caps the board is how hidden truths differ from dev truths:
present truths rank worse (RR_p .56-.62 against .78-.89). Three assumptions carry that deficit:
1. **The selection prior is learned from labelled truths, which are famous.** np-ex truths are 98% above literature
   10; board prior-only scores .121. Popularity, membership and the structure offsets in q and the inverse all
   encode "is a labelled truth". If the hidden NPs are obscure, all of them are mispriced at once. This is the
   largest unmeasured fact, and one board probe decides it.
2. **Dev windows are narrow and their rivals far** (median 205 identities against 767 on hidden-like NP; nearest
   rival Tanimoto .66 against .73). Thinning bench to dev widths lifts .26 to .55.
3. **Acquisition × NP chemistry is unseen in training**: every training timsTOF spectrum is e180. The token-free
   inverse (S1-P) is addressing this.

Ranked directions (expected board gain per iteration-hour):
1. **Board probe `rows_lowlit_np`** (D1 in the record). It attacks the deficit directly, since it measures
   whether hidden present truths are obscure. Predictions: famous world .02 [.005, .035], obscure world >= .07. Each
   outcome triggers a different refit. Cost: one submission.
2. **Conditional on (1) reading obscure:** an obscure-NP transfer panel, plus a ranker refit with popularity
   monotone-capped. Then a second probe, `rows_lowlit_np & np_vendor`, against the offline vendor share.
3. **Conditional on (1) reading famous:** price popularity x membership on np-ex at the board mix. Close the
   vendor prior.

Tested or withdrawn this pass (don't re-propose without a new reason):
- `[dead: red team]` A vendor/depositor prior read on pub. Pub libraries are vendor plates, so the deposit marks
  the measured library. np-ex has no genuine low-literature truths to decide it.
- `[dead: red team]` The ionisation outcome as evidence (which polarities and adducts formed). The host subsamples
  scans (median 3), never ships multimers, and adduct rates are protocol-specific, so the model learns "is e180".
- `[dead: red team]` Absolute response (MS2 base peak): pos/neg correlation .17, log-ratio SD about 1 decade.
- `[dead: 2026-11-11 fragment-kinetics E1/E2]` CE lability (truth .996 against rival .995).
- `[tested: null]` Protocol-cell weighting of the bag's per-view f0 log likelihoods: np -.0002 [-.009, +.009],
  board mix -.0004. Views of a bag rank candidates near-identically. It stays open only inside an end-to-end bag
  model.
