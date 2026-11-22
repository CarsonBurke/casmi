---
date: 2026-11-22
line: inverse2
arm: inverse5-pricing-astra-s-bet-1-a-multi-acquisition-reader-in
status: planned
result: pre-registration only: astra bet 1 on a family-held split, A (S1-PF + S2-ft) vs B (+ cross-instrument view objective) vs C (+ acquisition-matched decoys); predicts B - A np113 +.01 [-.02,+.04], C - A +.02 [-.01,+.05]; about 3.6 GPU-h, approved, nothing run
topics: inverse, instrument-shift, domain-token, training-recipe
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### 2026-11-22 · inverse5: pricing astra's bet 1, a multi-acquisition reader in place of token-conditioned inverse evidence (lead, 007d2cf0) · design, prediction and cost before any GPU

Astra (`data/tmp/astra/REPORT.md`, bet 1, +.023 expected): learn the instrument response from copy-disjoint spectra of
the same graph, and chemistry from every measured owner, so the instrument can't stand in for chemistry. Astra also
finds the shortcut needs no mined negatives (f844f216: 15 same-formula decoys, a sampler blind to acquisition), so
positive sampling and the decoy mix are both suspects.

What the inverse can learn here, from its inputs under its loss. Under timstof every positive is an Enveda-180
structure, and the decoys are drawn regardless of acquisition. So "timstof => an e180-like structure" lowers the loss
without reading a peak, through the positives' marginal alone. Removing the token (S1) removes the cue's address but
not its content: density and precursor statistics still identify Enveda-180 (the S2-full entry). A cross-instrument
objective attacks the content: it rewards an embedding whose chemistry carries across instruments. Acquisition-matched
negatives attack the gradient itself: if a timstof positive's rivals are also timstof-measured structures, chemistry
no longer predicts which row is positive.

#### Design

- Split: a new family-held split. Every structure of the 250 np-examples' query families (ranker
  `queries.parquet` family, and their Murcko and Tanimoto >= .7 clusters as npchem's folds use) is held out of every
  stage: pretraining, the cross-instrument objective, NP fine-tuning, and model selection. f844f216's and S1's splits
  hold 222 of the 250 structures and not their families, so neither trunk can be warm-started. Both arms train from
  scratch.
- Base recipe: S1-PF as invfast implements it (token-free: no domain or library embedding; precursor m/z, CE and
  adduct conditioning; the frozen cross-fitted prior), K128, the S1 step count, one seed.
- Arm A (control): that recipe, then the S2-ft cross-fit on npchem's folds (x4 rates, 1,000 steps, r8). This is the
  "token-free plus NP fine-tune" reference, so A's own read prices S1 plus in-regime data.
- Arm B: the same plus a cross-instrument view objective. Batches carry bridge groups: one molecule and adduct with
  spectra on two or more instruments, deduplicated so that no copy spans the pair (the leak check's mirror rule). A
  small head takes one view's spectrum embedding plus the target view's acquisition (instrument one-hot, CE) and
  predicts the target view's sqrt-intensity vector over the source view's peak formulas plus a 1 Da residual grid,
  with a cosine loss at weight lambda, fixed beforehand at .1 of the contrastive loss's scale. The instrument enters
  only the head, so the embedding is rewarded for carrying what transfers. The NP fine-tune is the same as A's, with
  the objective kept on.
- Arm C (astra's second suspect, the cheaper one): A plus acquisition-matched decoys. A positive's same-formula decoy
  slots are drawn first from structures measured on the positive's instrument domain, then from the rest. The
  median timsTOF owner has 28 same-formula owners measured in-domain, the qtof median 1, so this changes timstof
  lists most, which is where the shortcut lives.
- Bridge supply, a CPU census before GPU: astra's 2,849 Pluskal Orbitrap and Enveda timsTOF groups, plus every
  public cross-instrument group (orbitrap with qtof, and so on). It is reported by instrument pair and chemistry
  (NP-member share). The e180 bridge is mostly drug-like and aromatic (E2), so transfer to NP is the hypothesis being
  tested, not given.
- Reads, strict, families held: np113 on predicted-formula catalogue rosters (the board's regime), the 250 on the
  S2o-nbL shortlist with C1 apart, e180 517 and pub C2 for cost. Each arm is also read against f844f216 at its best
  preselected token (qtof), the guarded inverse as served today. The token-sides counterfactual
  (`token_counterfactual.py`, pending) is the prior: if np's gain is mostly a common shift (S), C is the targeted
  arm and B the broader one; if spectrum-dependent (C story), B is the targeted one.
- Diagnostic in every arm: the token-shift read redone with instrument as the only variable. Embed np's timsTOF
  spectra and their bridge partners, then take cos(mean shift, e180 shift) and the share of the shift that is
  common (`token_shift.py`'s reads A and B). It shows whether B actually removed the instrument from the embedding.

#### Predictions (paired, families resampled; np SE about .025 on np113)

| read | prediction |
|---|---|
| B - A, np113 standalone (astra: +.02 to +.05) | +.01 [-.02, +.04] |
| C - A, np113 standalone | +.02 [-.01, +.05] |
| B - A, e180 517 / pub C2 | -.01 / +.00, each [-.03, +.02] |
| A - f844f216 at qtof, np113 | +.02 [-.04, +.08] |
| B's common share of the instrument shift, against A's | .5x A's [.3x, .9x] |

I'm below astra on B for two reasons. The contrastive loss already pulls both instruments' spectra to one z_mol, so a
second invariance pressure from 2,849 mostly drug-like groups against about 1.7M training spectra adds little where
the main loss already has signal. And E2 found that a scalar temperature explains most of the cross-instrument
difference (.86 against .96 replicates), which a CE-conditioned token-free model can already represent. I'm above
on C relative to B, because astra's own census locates the shortcut in the positives' marginal, which only C changes.

#### Decision

- B replaces the token-conditioned evidence if B - A is +.02 or more on np113 with its interval above 0, e180 is at
  -.02 or better, and the end-to-end replay (stage 2, lab.py inc, then T4 issue-file parity) is non-negative.
- C is adopted on the same bar, independently. If both pass, B+C is the release arm, one more fit.
- Neither passing, with A beating f844f216 at qtof: the token-free retrain plus NP fine-tune (S1 + S2-ft) is the fix,
  and the multi-acquisition reader is shelved with this read as its price.

#### Cost

- GPU: three from-scratch fits at S1's measured 25 min. B carries a head and doubled bridge views, about 1.15x (to be
  measured by one `casmi.inverse.bench step`): about 80 min. Three 5-fold NP fine-tune cross-fits at about 7 min per
  arm: 105 min. Reads: about 30 min. Total about 3.6 GPU-h, inside astra's 2-4.
- Analytic floor: the from-scratch fits are irreducible for a family-held split. A single fine-tune fold instead of
  five cuts 84 min, at the price of a 50-query read, too weak at SE .05 to resolve +.02. So five folds stay.
- CPU: the bridge census and deduplication, about 20 min; the family-held split and its masks (`ft_masks` path),
  about 30 min; reads' CPU stages about 30 min. About 1.5 CPU-h.
- Code (inverse-s2 branch, reviewed before submit): the split builder; the bridge sampler and view head (`objective`
  extension, with tests that no bridge pair is a copy and that held families never batch); the matched-decoy draw.
  About a day of work.
- Order: after S2-ft is submitted and token-sides is read. If token-sides says S, C goes first, alone (about 1.3
  GPU-h with its fine-tune and reads), and B is decided on C's result.

#### Lead's notes on the multi-acquisition pricing (109522ed: approved as designed, in that order)

- Arm C reports the share of timsTOF positives that get a full matched set: all 15 decoy slots drawn from
  same-formula structures measured on timsTOF. If that share is under .5, C's read is restricted to queries whose
  truth would have had a full matched set. The census median is 28 in-domain owners, so most should.
- A against f844f216 is read on the same family-held queries and reported as such. f844f216 trained on structures
  of the 250's families that the new split holds, so A - f844f216 on these queries prices how much of f844f216's
  dev number came from structure-level rather than family-level holdout. That is a property of the old split, kept
  apart from any arm effect.

#### 2026-11-22 · amendment (lead, from the user): no checkpoint-selection windows

Every arm of bet 1 (A, B, C, and both NP fine-tunes) selects its checkpoint over every evaluated epoch, on the
family-held validation, the same metric across arms: no selection window and no fixed-epoch read. With an EMA, every
epoch's EMA is a candidate (`ema_selection_epochs` = 1..epochs). A fine-tune's initialiser evaluation is a
candidate too, as the trainer already does.
