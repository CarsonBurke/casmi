# The one model: design, plan to 100%, milestones

Maintained design of the model the project is building (`src/casmi/models/one/`, branches `one`, `forward`, `decide`,
`novel-read`). Lead's working copy with full reasoning: `data/tmp/aligned_20261116/agents/lead/TARGET.md`;
independent design that converged on it: `agents/designer/DESIGN.md` (rev 2). Measurements go in ABLATIONS.md and
`data/tmp/aligned_20261116/predictions.md`; this file states what is decided, why, and what would change it.

## The model (revised 2026-11-18 after the user's challenge; agents/objective/DESIGN.md rev 2 + REDTEAM.md)
One network, one shared graph trunk, trained by maximum likelihood of the joint p(G, S) through both of its
factorisations:

    L = -log F(S | G, a) - log q(G | S, f, a) - log q(G | f)        (q(G | f): q with spectra dropped)

The score is both directions read off the same joint, plus an explicit catalogue tilt:

    score(G) = log F(S | G) + alpha log q(G | f) + beta [log q(G | S) - log q(G | f)] + t(G)

- **Why both directions.** On identical S1 rows (cross-fitted):
  - F alone .676; F + .3 prior + .3 pmi .777, with pmi adding +.040 (SE .011) in every subset;
  - fwd-v2 + prior + pmi .792.
  - The forward MLE is invariant to the training structure marginal, but blind where isomers share fragment
    formulas. c's edge over F rises from .32 to .57 with fragment-formula overlap.
  - The inverse MLE carries a spectrum-conditioned channel F lacks, but its minimiser is p_train(G | S).
- **Prior.** q(G | f) on S1 mostly detects catalogue and measured-membership: it adds 0 among COCONUT/LOTUS
  rivals and +.10 against non-catalogue ones, which is the wrong sign for truths in no catalogue. Catalogue facts
  therefore live in an explicit tilt t, with written structures at log w_new tied to the ~.2 non-listed share.
  alpha is fitted on series-held-out rows (expected near 0). No separate p_chem until something learned shows
  value on held-out chemistry.
- **alpha, beta** today are .1-.3. Corrected 2026-11-20 (Astra 3d067bc1): beta -> 1 is not a calibration target.
  If q and F are exact for the same joint and conditioning, log q(G|S,f) - log q(G|f) = log F(S|G,f) + a per-query
  constant. Then the pmi and log F are the same evidence twice, and unit weights on both double it against any
  non-constant tilt t or written-structure weight. A calibrated rule weights the evidence once,
  w log F + (1 - w) pmi with w set by their relative error. Fusing two imperfect estimates (K1) is still supported.
  With a flat prior, rank cannot see the evidence temperature, so judge it by proper list loss out of formula and
  by actual write displacement as well as RR.
  "One readout" (alignment attention in q absorbing F's channel) is a bet, not the core.
- **Writer.** q is a score as well as the proposal. Its log-likelihood must be ranking-grade: either exact
  (masked autoregressive with exact canonical masking) or with a candidate-invariant gap. A diffusion ELBO's
  gap varies by candidate (automorphisms), and so do the leaks of canonical-string models (Bet 5). graph-writer
  must show which before w0.
- **K1 result (2026-11-18, agents/objective/DESIGN.md §6b).** On series-held-out z (n 685, rivals unseen by
  both models, F = f0 step 4737, not clean), RR@25:

  | score | RR |
  |---|---|
  | writer own | .521 |
  | writer prior (spectrum-free) | .075 |
  | writer pmi | .653 -> .668 |
  | F | .659 -> .680 |
  | F + .1 pmi | .742 -> .767 |

  - After the fill (every candidate scored, writer-unspellable rivals at -inf; 2026-11-19), the 55 tie-only
    failures resolve (249 -> 194 not top-1). No rival moved above a truth; beta .10 and alpha 0 unchanged.
  - pmi adds +.082 (SD .016) over F (was +.080); F adds +.169 over writer own. Both kept by the fixed lines.
  - The fitted prior weight is 0.
  - So on novel chemistry the decision rule is log F + beta pmi + t, with alpha = 0 for off-catalogue and written
    structures. A learned structure prior (p_chem or q(G|f)) enters nowhere until one shows value on held-out
    chemistry.
  - The writer's value is its likelihood ratio: in effect a second, inverse-trained evidence term.
  - Next consequences:
    - proposal by guided sampling, q(G|S)^(1+w) / q(G|f)^w (w0 read arm);
    - the F/pmi weight ratio as the calibration target for joint training.
- **Writer likelihood.** It is exact by construction: the forced decode is symmetrised over within-element
  relabellings, times prod n_e!/|Aut| (one 3696097). It is not an ELBO.
- **Decision.** Exact over the store's exact-mass window (cached trunk latents) union q's writes, softmax over
  metric keys, top 25.
- **F gets no discriminative term.** Contrasts over sampled rivals learned p_pos/p_neg (E3, Bet 3), and the
  isomer channel already exists in q. The f1 isomer arm is withdrawn unless K1 says otherwise.

How F fits in (superseded framing kept for history): F was the evidence term of the posterior. It is not a separate model beside the writer. It does three
jobs.
1. It scores every candidate, whether from the database or written by q.
2. It shares T with q and p_chem, so better structure latents improve all three.
3. It supplies the importance weights F * pi / q that train q on unlabelled spectra (wake-sleep), the only signal for
   regions with no labelled structure.

So F's fidelity bounds both the ranking and the writer's novel reach.

## Why this can approach 100% (structural ceilings)
- Support. Every graph over the formula is in q's support. The precursor formula is right 97-100% of the time;
  otherwise the rule marginalises over the top formulas. Every store structure is in the window. No component can
  exclude the truth by construction.
- Information. Same-instrument replicates lose to a measured same-formula rival .001-.011 below Tanimoto .5, and
  .09-.20 at .5-.85 (e180). On host synthetic chemistry every scorer reaches .94-.99. The ~.12 floor
  within one acquisition holds only against measured rivals. Over full DB windows (np-ex median 882 rivals, 0.46% with
  spectra, which carry 93% of the expected confusions) spectra alone cap expected RR at about .61-.79, so the floor is
  .2-.4 (ABLATIONS `toy-observe`, 2026-11-19). WITHDRAWN as a cap 2026-11-20 (Astra challenge,
  `data/tmp/toys_20261119/astra/challenge_observe/`): 145/250 windows carrying 94% of modelled confusions lie beyond
  every e180 calibration query, all Tanimoto >= .85 margins come from one pair, and dependence alone spans .61-.87.
  The full-window ceiling is unknown; near-isomer work stays open. The confusions are near isomers: substituent position .41,
  chain .33, substituent exchange .33, skeletal .19 per truth. The prior must order those without popularity (the
  literature count works on np-ex, .994, only because its truths are famous). c2 beats the spectrum-only ceiling on
  the queries it gets first (.94 vs .68), so its prior already carries part of this.
- Legacy forms (SMILES writer, fwd-v2, W1 ranker) are baselines on identical rows, never components.

## Where the hidden weight is lost (what each milestone targets)
- Reach. P-A .417 / P-B .012 (11-12): hidden loss is mostly truths not listed, not ranking.
- Tail probe (58526901, 11-18): W1's top-formula rows 26-500, ordered by the c2 writer: public .018. That is above P-B
  (.012) and the local-scaled prediction (~.010, range .005-.02), and below the .03 line that would mean many hidden
  truths sit there. Reading: few hidden misses are in W1's lists; most are absent. So reach of structures the database
  and edits lack is the lever (~.21 of hidden weight may be series-absent, inferred by novel-eval).
- Ranking among near rivals (NP .5-.85 Tanimoto): F fidelity on the Enveda condition plus pi.

## Milestones (in order of dependence; each read standalone against what it replaces, identical rows)
| # | Claim | Read | Baseline | State 11-18 |
|---|---|---|---|---|
| A | F on T(G) beats fwd-v2 as a forward scorer | S1 sel, truth NLL | fwd-v2 .750 (e180 .898, other .603) | f0 step 4737: sel .727, NLL .908 vs .986; chain 21291-21298 |
| K1 | DONE: both F (+.169) and q's pmi (+.080) add on series-held-out chemistry; prior weight 0 | novel_z v3 clean z, paired, cross-fitted; kill q-as-score if pmi < +.01, kill F-in-score if F < +.01 | writer A own | F read of cands_holdout (forward-one, sha check first) + writer own/prior/pmi read (novel-trunk) |
| A2 | (withdrawn) discriminative isomer arm on F | | | the isomer channel is q's; F chain held pending K1 |
| B | Graph-over-atoms writer q beats the SMILES writer on novel reach | reach@K, RR on series-held-out cell | SMILES writer on novel_z hold-out: clean z reach@25 .112, bucket RR .497 (z_np .289), against .621/.861 without the hold-out, so the earlier numbers were memorisation (novel-read final, 2026-11-19) | w0 reach read queued 21402-21405 |
| C | pi head + exact decision rule, single model, end to end | harness (decide branch) | fwd-v2 + c + d + meta fusion .832; W1 | harness done (17 tests); waits on A, B checkpoints |
| D | F, q, p_chem trained in one run on one trunk without interference | each readout vs its standalone run | A, B | after A, B |
| E | Wake-sleep on unlabelled spectra raises novel reach | series-held-out cell | D | after D; leakage audit first |
| F | Kaggle kernel of the one model; submit only on a large expected gain | public LB | W1 .484 / fused .498 | after C |

Open design items, 2026-11-18. Sources: K1 follow-ups, and two independent proposals pasted by the user
(data/tmp/objective_2026-11-18/design.md).
- **Reference-spectrum channel (missing from the one model).**
  - The LB library-only anchor is .151, and library similarity gives np C1 .92-.94 offline.
  - The candidate's own reference spectra, and retrieved analogs with shifted-peak flags, must enter the score
    without becoming a popularity shortcut. Owner: objective-design, agents/objective/REFERENCE.md.
- **Selection-correct catalogue tilt.**
  - Every labelled truth has spectra, so popularity looks predictive. Literature count alone gives .79 on NP
    examples against .04 on known NPs without spectra.
  - t must be a density ratio fitted on a hidden-answer-like population (NP-database members without spectra),
    pinned by the LB anchors (prior-only .119, library-only .151). Owner: one-eval.
  - Measured (decide 7f106e9, ABLATIONS "catalogue tilt against a selection-correct population"): on NP members
    without spectra, popularity weights fall to ~0 (in_coconut carries it), and the S2 theta loses .02-.05 RR there.
    On the LB-pinned hidden mix the corrected theta does not change RR (.213 both). The pin is exactly identified
    (5 unknowns, 5 anchors), so it is not a fit, and B's share spans 0-.59.
  - Consequence: no single log-linear t serves both "has a library spectrum" and "has none". The tilt must be
    class-conditional, t(G | S) = log sum_c p(c | S) p(G | c), where c is read from the spectrum (library match,
    analog evidence) through the reference channel. S2 theta stays the default; prior_hidden.json is provisional.
- **F's coverage ceiling.** Measured (forward-one, agents/forward/coverage/): chance-corrected sqrt-intensity
  coverage of F's items equals the sub-formula ceiling (S1 .70 vs .68, K1 clean z .72 vs .72). The raw 83% for
  sub-formulas is mostly chance at 30 ppm. The only gaps: about 5 points above 50 eV, and on F's misses (clean z .60
  vs .70). So keep F's bond-cut items and add a sub-formula component inside the same emission distribution for ions
  no item reaches (ceiling ~.06-.08 coverage on misses). It cannot separate isomers on its own. F-review experiment,
  not registered.
- **Writer support gap.** 132 candidates use tokens outside the writer's vocabulary (radical or charged C, [O+],
  [Cl+3]) and get q = 0. None is a truth here, but a hidden truth containing one would be unreachable, so the
  100%-support claim fails. Extend the vocabulary or fall back to the graph writer, which has no string vocabulary.
- **Join instrument for C3.** 92-95% of non-PubChem training structures are one-bond joins of two known pieces.
  Measured (novel-trunk, agents/novel-read/join/, clean z n 688): 43.9% are one-bond joins of context structures and
  170/302 show a piece ion as a peak (~9x null), but the join set is ~1e7-1e9 pairs per query and literature-order
  lookup adds 0.000 reach@25 over A. No standalone join generator; piece-ion evidence belongs in the writer's memory
  (retrieved piece latents it may attend to and copy from). A perfect join scorer caps reach@25 at .281 vs A's .112.
- **Scoring coverage.** Unspelled candidates are null, and they cost 55 of 685 K1 top-1s through ties. Every
  candidate must be scored.
- **Arbitration between F and pmi.**
  - Failures are F-driven on z_other and pmi-driven on z_np, and an oracle arbiter would add +.07 top-1.
  - pmi's gain peaks at nn .5-.7 (+.15) and is +.04 below .5.
  - Candidate fix: a beta conditioned on test-time similarity or disagreement, after F is clean.
- **Formula.** A ±7 ppm window holds a median of 24 formulas, so the writer must marginalise over formulas, not
  assume one. The decision rule already takes the whole window. Multi-adduct consensus tightens the mass.

Learned instruments, not hardcoded paths: the writer may attend to and copy from retrieved structure and spectrum
latents. It is trained with the truth never retrievable, and judged on the series-held-out cell beside an in-database
cell (amendment, 11-18).

## Guard against drifting back to small local changes
- A run is justified by the milestone it moves and the ceiling it removes. It is not justified by a fusion gain or by
  tuning a legacy part.
- Comparisons use identical row sets. A gain fused with W1 is a diagnostic only.
- Corrections taken (do not repeat):
  - Comparing across row sets ("every form ~.70-.73").
  - Letting database or edit data define the generative mechanism.
  - Hardcoding database-blindness instead of a learned instrument.
  - Treating cost thresholds as targets: every gap to the analytic minimum is waste.
- Basin check (2026-11-19, user warning repeated): every result this week tunes parts of one frame (F + beta pmi
  + t over a DB window plus writer proposals). Offline fixed-pool scores (K1 .767, host-lab F .91) sit far above the
  LB (.484), and no budget yet says where hidden reciprocal rank is lost. Until basin's loss budget lands, GPU goes
  only to measurements every design needs (F np-ex read, w0 novel reach); in-frame tuning (guided sampling arms,
  F architecture sweeps, fusion weights) is held. Out-of-frame candidates on file: transductive inference across
  related hidden queries (Astra D2), local graph questions + constraint search (Astra D1), per-query latent
  acquisition and a learned piece scorer (Gemini). Each is judged by the term of the loss budget it removes.
- Open questions that would change the design:
  - Does F alone reproduce the writer's +13 nats on host chemistry? If not, q may need to be a score as well as a
    proposal.
  - Is the representation (graph against SMILES) what limits novel reach? Milestone B decides.
  - Cost of exact F over the whole window on 2 T4 (omni estimate ~30 min for 4.4M rows at fwd-v2's step).
