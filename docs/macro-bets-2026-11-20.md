# Macro bets for +.02 headline, 2026-11-20 (agent `macro`, for lead2)

Ranked bets that could plausibly add +.02 or more to the final (private) score. Each bet gives its mechanism, why
our evidence does not already rule it out, and the cheapest decisive build. New measurements made for this doc
are marked **(today)**. Scripts are in `data/tmp/macro_20261120/bets/`. An independent red team reviewed the first
draft. Its corrections are folded in, and the retracted bet is listed at the end so nobody re-proposes it.

## What the record says

- **Every failure so far is a reader over frozen scores.** These all lose to, or fail to move, .510's order:
  - the truth-formula judge (−.36 on C2, placebo included);
  - the residual on .510 with q, PMI and analog (−.001, zero first changes);
  - the oracle far-router (−.155);
  - centring and LSE;
  - inverse-checkpoint ensembles in the ranker (ABLATIONS 2026-10-23, "add nothing in the ranker");
  - DreaMS embeddings as stage-2 columns (2026-11-08, −.0034);
  - test-time prior adaptation by label-shift EM (2026-11-09, "do not serve");
  - simulated-reference readers;
  - the analog channel.

  .510's order is a strong optimum *for the features it is built from*. The one change that moved the board was a
  new model of the spectrum, c2: +.0365 judge offline against +.026 on the board, so in judge units it transferred
  at about .7. (The ".22" transfer quoted in `docs/history/lead-2026-11-20.md:67` is np-pool units only.)
- **Where the eval loss is** (judge-weighted, headline units, .510) **(today)**:
  - C1 .023;
  - C2 .131, of which .090 is truths ranked 2-25 and .036 is truths listed but ranked below 25;
  - C3 .256, of which about .085-.095 is never listed (the split depends on the definition).

  A wrong W1 formula accounts for only .020 of the headline. On C2 misses the rank-1 blocker shares the truth's
  formula 95% of the time, and is more literature-cited than the truth only 37% of the time. So the C2 loss is not a
  popularity prior.
- **What the C2 loss is: c2's structure offset, measured.** On held-out measured same-formula pairs (rethink T1),
  c2's 2×2 interaction is .93 pub / .95 np, but its serving row (truth over rival for the same spectrum) is .80 / .81.
  The spectrum is read well; the score also carries a structure-dependent term that does not depend on the spectrum.
  c2 is trained by maximum likelihood on (spectra, structure) and never on the ranking it is served for.
- **Post-hoc removal of that term failed.** pmi (q minus c2's formula-only prior) is worse than raw q on Astra's
  panels and −.483 on movable slots. The residual cannot find it either.
- **The insert channel over-transferred.** On the board the inserts gave +.012, against +.006 offline. Astra's
  placement test shows why they are not worth more: the verifier (f0 + .1q) ranks c2's own writes above correct
  catalogue truths (−.085 over all 2,750). That self-preference is not the structure offset T1 measures (Astra,
  correction to e61534d). On 4,793 harmful own-write crossings the formula-only margin favours the truth by 4.50
  nats. Native spectrum conditioning moves the score 10.01 nats toward the wrong write. Signed matched
  wrong-spectrum controls leave +1.33 [.71, 2.04] for the coupled score. So it comes from how c2 reads the spectrum
  against its own writes, not from a graph-only prior.
- **The np pool is the right instrument but the wrong population** **(today)**. All 250 enveda-np-examples
  molecules have spectra in 3-9 other training libraries (mean 7.3), and 98.8% are in the catalogue. The hidden
  set's library-only probe scored .151. np-ex gains are therefore read through the judge, not np alone.
- **The public board** scores 133 molecules (sd ≈ .04). The top (about .54) is within one sd of .510 and says
  nothing about method. Paired differences under about .025 are not resolved. Every bet needs an offline gate.

**H1 (after this doc's first version).** .510 scores .370 [.307, .432] on 154 catalogue-present CASMI 2022
targets, against eval's .748 (macro doc §1a). Present-truth ranking transfers to a real challenge at about .5. The
small-a branch is favoured, which:
- raises the weight of Bet 1 (present-truth ranking) relative to Bets 2-3 (absent-truth credit);
- discounts all their eval gains.

The 2022 panel is the only independent real-challenge read we have. It should be Bet 1's pre-registered
confirmation arm after the eval gate.

## Bet 1 (reframing: learn the ranking inside the model that transfers): discriminative c2

**Mechanism.** Fine-tune the production c2 with its maximum-likelihood loss kept, plus a listwise cross-entropy
over same-formula candidates for the same spectra. For each training query, the logit of candidate G is c2's
teacher-forced log q(G | spectra, formula). The candidate set is:
- the truth;
- same-formula catalogue isomers drawn as .510's retrieval would draw them (TRAIN molecules only);
- c2's own writes for that query.

The own writes come from Astra's hard-negative store: production-c2 TRAIN own-writes. Round 3 has 896 bags and
118,837 observations, and the signed prefix is 1,024 fit bags plus control64, with formula embargo and ownership
guards (`data/tmp/hardneg_20261120/`).

The loss directly penalises the structure-dependent offset: the part of log q that ranks a rival above the truth
whatever the spectrum. It does so with the spectrum in context, which pmi and the post-hoc readers could not. The
own-write negatives are a separate target. They address the spectrum-conditioned preference for c2's own writes,
which Astra's crossings show is not the graph-only offset. That is a second mechanism, and the gate reads it
separately (C3 and placement), not by analogy to T1. This is the principle in macro §3
(discriminative training with shared nuisance) applied to c2, the model whose gains transfer, rather than to F.

**Why the evidence doesn't rule it out, and the two precedents that lower its odds.**
- Every measured failure is a reader over frozen q. c2 has never been trained with rivals in its normaliser.
- **c2's "board" list training is not this objective** (ABLATIONS, job 21042, run b1). b1 trained the truth's
  likelihood given a board of ruled-out guesses. That only renormalises a posterior, so it cannot reorder it, and
  it changed no ranking in 1,000 updates. A contrastive term over rivals changes the empty-board q itself.
- **The inverse model's same-formula list objective is the closest precedent, and it is mixed** (`sf_lists_a`,
  2026-11-08/10). Same-formula MRR rose .548 → .584 on val and .364 → .424 on npx. Through W1's stage-1/2 refit it
  gave np +.0195 but a weighted headline of −.003 (LB mix −.011), driven by refit flips of a few pub queries.
  - The difference here is that c2 enters after stage 2, through the fixed weight-2 mix. That is the route by which
    c2's own gain reached the board, and it avoids the refit that absorbed the inverse gain.
  - The same risk applies if the mix is refit.
- T1 measures the size of the term this targets: serving row .80 against interaction .93.
- The hard-negative store was built for exactly this population. It has been held only because the judge it was
  meant to feed failed, for reasons that do not apply to training c2.

**Size.** C2 ranks 2-25 plus listed-but-below-25 hold .126 of headline. c2's weight-2 reorder was worth about +.030
judge offline (red-team reconstruction from `rows.parquet`). Suppose the discriminative q closes a quarter of T1's
.80 → .93 gap, and the inverse precedent's standalone-to-served ratio applies. A first-order reading then gives
+.01-.03 judge offline. At the measured ~.5-.7 transfer that is +.005-.02 on the board, before any insert gain
(Bet 2). It is the best-supported route to +.02 I can find. It is not more likely than not to reach it.

**Risks.**
- Listwise training can sharpen q on generated rivals and hurt C3, where the truth is a write. Read C3 separately
  and keep MLE in the loss.
- Hard negatives that are actually correct but labelled wrong (stereo or tautomer spellings of the truth). The
  store already keys by InChIKey-14.

**Cheapest decisive build (priced by c2rank2 before queueing).**
1. **Fine-tune** from the served c2 checkpoint, at matched steps, against an MLE-only continuation (the control).
   Use the FP32 decoder path (D17). Keep 64 peaks so the comparison isolates the objective. The 128-peak change is
   weak: only 6.34% of W1-lost pairs have all their exclusive peaks beyond 64 (integrate2), so it is not bundled.
2. **Rebuild** q on the 2,750 eval rosters for both arms, using the same teacher-forced reader.
3. **Recompute** .510's order with the new q at weight 2, keeping the weight fixed. Read through Astra's movable-slot
   placement runner by class and nn_lib band.
4. **Gate, pre-registered:**
   - ≥ +.03 judge offline over .510 for the treated arm;
   - the MLE-only control within ±.005 (so the gain is the objective, not more steps);
   - C2 first-place changes net positive;
   - C3 not below −.005.

## Bet 2 (follows Bet 1): re-open the insert channel with the discriminative c2 as verifier

**Mechanism.** The inserts over-transferred (board +.012 against +.006 offline), presumably because the hidden set
has more absent truths than eval's simulated C3 weights. They are capped at 50 with a −.5 bias because the verifier
ranks c2's own writes above correct catalogue truths. That preference is spectrum-conditioned: formula-only
favours the truth by 4.50 nats, and conditioning moves it 10.01 nats toward the write (Astra). Bet 1's own-write
negatives train against exactly that pair, with the spectrum in context. Whether that removes it is what this
bet's gate reads. A verifier that separates truths from c2's own near writes lets the insert count and bias
grow without displacing listed truths. Displacement is what costs −.168 in the placement test.

**Why the evidence doesn't rule it out.** The placement losses were all measured with the old verifier (f0 + .1q).
The absent share on the hidden set is open between about .1 and .4 (macro §1a), and both board equations give
gross absent credit a·k_a ≈ .1-.2. That is the term this enlarges.

**Size.** +.005-.015, and more under the large-absent branch.

**Cheapest decisive build.** No new model. After Bet 1 passes:
- rerun Astra's placement runner with the discriminative q as the verifier;
- sweep the insert count (50/100/200) and the bias on out-of-fold folds.

Gate: placement positive over .510 on the judge, with displacement of listed truths ≤ the absent gain. A
diagnostic submission is the user's call.

## Bet 3 (conditional, low odds): far-truth writing

If the hidden absent share is about .35-.4, raising those truths' RR from about .07 to .2 is worth about +.045. Two
measurements today make the obvious builds weak **(today)**:
- **Editing a catalogue relative.** For the 138 never-listed eval C3 truths, the nearest COCONUT/LOTUS relative has
  median Morgan-2 Tanimoto .50, and only 33% have a relative at ≥ .7. Truths .510 already ranks in the top 25 sit at
  .65. This measures subset availability: a third of the missed truths have a close catalogue relative. It is
  not an upper bound on edit reach. Edits can reach truths below .7 (Astra: BOND2 query 25030 is an exact-key hit
  whose best donor is .604). Even a single graph move does not need .7: 5 of 11 verified single-move witnesses fall below it under this same fingerprint (`challenge_switch/similarity.json`; a different cohort, no rate implied). `nn_catalogue.py` also excludes only the standard InChIKey-14 equal to the metric key,
  not every tautomer alias, so the statistic is not a rigorous C3 mask (`nn_catalogue.py`).
- **Glycoside or tailoring enumeration.** 10% of C3 misses are glycosides, and 6% have their aglycone in the
  catalogue. That is worth ≤ .002 (`glyco.py`).

Bet 1 also changes c2 as a writer. Alternate writers (denovo's edit search and others) stay open, each judged by
its actual net-C3 gate (native net ≥ +.005), not by these availability numbers.

## Retracted or closed (do not re-propose)

- **Test-time prior or composition adaptation by EM.** My first draft proposed this. It was run on 2026-11-09
  (`src/casmi/pipeline/prior_shift.py`, ABLATIONS "test-time prior adaptation (label-shift EM) on Stage 2: do not serve").
  It failed: the hidden-vs-eval shift is conditional (instrument, list makeup), EM reads it as a prior change, and it
  estimated the null mass at about half the true absent rate. Synthetic-shift validation on eval subsets cannot
  catch this, because subsampling keeps p(spectrum, list | stratum) fixed.
- **GeMS or DreaMS as more data:**
  - DreaMS columns −.0034 (2026-11-08);
  - GeMS pseudo-label supervision feasibility P(+.02) ≈ .1 (2026-11-17);
  - GeMS shard C stores only 60 peaks and is .2% timsTOF;
  - 42.8% of NP eval queries have a GeMS hit at cosine ≥ .8, so far-cell reads would be contaminated.
- **Inverse or checkpoint ensembles at stage 2:** null.
- **A larger judge on more pseudo-queries:** forecast +.012 (macro §6).
- **Formula hedging:** ≤ .020 even if perfect; #9 null.
- **The stage-1 cut:** .003 (D15).
- **GNPS-ext as reference data** **(today)**: of its 135,852 new structures, 10,347 are in the catalogue and 5% of
  those are COCONUT. It is synthetic multiplex chemistry.
- **Test-set networking:** np-ex molecules' nearest neighbour among themselves (median .44) never beats their
  nearest library structure **(today)**.
- **Copying the board top:** within noise.

## Order

1. Bet 1: c2rank2 prices the fine-tune and the q rebuild, then runs both arms.
2. Bet 2 only after Bet 1's gate.
3. Bet 3 stays on denovo's existing gate.
