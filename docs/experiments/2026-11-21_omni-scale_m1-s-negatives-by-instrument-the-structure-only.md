---
date: 2026-11-21
line: omni-scale
arm: m1-s-negatives-by-instrument-the-structure-only
status: legacy
result: m1 negatives' generated mass flat across instruments (.43-.50), truths differ (.368 timsTOF vs .296 none); omni training does not grow structure-only f(c) (truth AUC e180 .490 -> .442); m2 design: origin as training-only offset
topics: omni, domain-token, training-recipe
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 27667 at b2b89c7b
---
### 2026-11-21 · omni-scale: m1's negatives by instrument, the structure-only term, and m2's origin term · CPU only, design decision
Scripts and outputs: data/tmp/omniscale_20261121/negdom/negdom.{py,json} and fcterm/fcterm.{py,json}.

- **m1's negatives by instrument × source (lead: do the mined negatives teach the timsTOF shortcut?). No rival-side confound.** Per formula group, by its members' instruments:

  | group's members | groups | e180 share of members | generated mass, negatives | generated share, truths |
  |---|---|---|---|---|
  | timsTOF only | 7,174 | 100% | .434 | .368 |
  | mixed | 8,671 | 53% | .431 | .341 |
  | no timsTOF | 2,573 | 0% | .495 | .296 |

  - The negatives' generated mass is flat across instruments (.43–.50).
  - The truths are what differ: generated-form truths are .368 of timsTOF-only groups' and .296 of no-timsTOF groups'.
  - So the ratio of a generated row's truth share to its negative mass is .85 under timsTOF and .60 without it.
  - Under donor-centred matching that contrast is learnable as domain × origin. It points the same way as the domain swap (timsTOF reads favour generated rows relatively).
- **The structure-only term f(c) on S1: omni training does not grow it.**
  - Per (query, donor) cell, the truth's standing among the rivals under another molecule's spectra is what its structure alone earns. Compared on the 527 e180 / 594 other cells finite in all four reads:

    | read | truth AUC over rivals, e180 / other | RR@25, e180 / other |
    |---|---|---|
    | rung 2 kin2 (16400, both omni runs' init) | .490 / .567 | .048 / .077 |
    | omni-kin2 step 0 | .486 / .565 | .045 / .078 |
    | omni-kin2 2822 | .452 / .541 | .043 / .068 |
    | omni-m1 2832 | .442 / .531 | .041 / .078 |

    SE about .012 on the AUCs and .005–.008 on the RRs.
  - Each read's swap gate says the same: omni-kin2 and omni-m1's swap RR never rises against the base at any read step (gains −.008 to +.001).
  - Correction: a first version averaged each read over its own scored cells and showed .49 → .66 on e180. That was coverage, not the model: rung 2's ktrain read scores 34% of donor cells, omni's 2822 read 62%.
  - What donor centring predicts holds: f(c) gets no gradient. Shared parameters let it drift, and here it drifts slightly down.
  - S1 holds no generated-form rows (kinds 1–3 only), so the generated / database split is not readable on S1. It is S2's P1/P2 probes' job (`kread`).
- **m2's generated-truth cue: origin as an explicit nuisance term, not reweighted lists.** The lead offered two options: (A) weight lists so the generated-truth share matches a board estimate per class, or (B) give origin to the model as an explicit input.
  - What the spectrum model can learn here: under donor centring, any c-only term cancels, the origin flag included. So the cue reaches the network only as an interaction of origin with what x says about the query's class: domain, and e180 vs public chemistry. That is the contrast the negdom table shows.
  - m2's draw changes the joint distribution. Its generated stratum is serving's (21% of mass in aggregate, median 5% a group), while training truths stay kgroups' (about .35 generated-form). That turns origin from a cue against the truth (m1) into a cue for it, and the board's C3 truths are the ones only generation reaches.
  - **Pick: B, as a training-only offset.**
    - Add β[s] · 1[row is generated-form] to every row's logit, where s is the query's training stratum: domain × e180/public. It is a learned table, zero-initialised.
    - It is dropped at serve (β = 0), so omni serves an origin-neutral score.
    - The ranker gets the origin flag as a feature and fits its weight per class on board-like data.
    - The table has exactly the function class the shortcut has under centring (origin × class of x). Once it fits, which a few dozen parameters do far faster than the trunk, it absorbs the identifiable part of P(truth | origin, class) at its strata, and the network's gradient to encode that part is zero. Joint learning is a race only in the first steps.
    - It may read training-only labels (source collection) because it never serves.
  - **Why not A.**
    - It needs a per-class board estimate of the generated-truth share. The C3 share is a posterior from kaggle's board probes with wide uncertainty, and an error in it is trained straight into the spectrum model.
    - Class is not observed at serve. So the spectrum model carries one baked-in mixture, which can only be corrected by retraining.
    - Reweighting the truth side down-weights or up-weights the rare generated-only truths, which raises the CE's variance where m2 most needs signal.
    - It leaves a prior in the spectrum model, the thing the lead's principle says to keep out of it.
  - **Limits of B.**
    - The network can still encode origin through x features finer than the table's strata, for example spectrum density.
    - The table can't see that leak. S2's probes can: P1 by u (drawn vs database form of the same compounds) and P2.
  - **Registered check for m2.**
    - P1 by u within .5 ± 2 SE.
    - The fitted β table reported by stratum. Its spread is the size of the cue the network would otherwise have carried.
    - The gap between e180 and public strata at the same domain is the board-shift risk, measured (lead). A large gap means origin's weight is class-specific, so a ranker fitted on a class mix unlike the board's would misweight it.
    - The origin AUC among served rivals by stratum against omni-kin2's.

