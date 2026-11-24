---
date: 2026-11-17
line: legacy
arm: analogue-context-the-ceiling-blind-retrieval-of-measured
status: legacy
result: blind neighbour retrieval passes (53% vs 40% line), far-rival read fails (37% vs 55%); neighbour features add nothing to W1+writer (cross-fitted -.0005); no np truth has a timsTOF analogue (oracle .6+ 1%)
topics: analogs, library-matching, instrument-shift
parent: 2026-11-17: unlabelled spectra (GeMS) as supervision for the writer: feasibility (CPU only; nothing trained)
moved_from: ABLATIONS.md line 13807 at b2b89c7b
---
### Analogue context, the ceiling: blind retrieval of measured neighbours and what they decide (2026-11-17, agent analogue-context; CPU only, nothing trained)

Question: is it worth rebuilding the core model around the K library (spectrum, structure) pairs nearest the query's
spectrum? Scratch `data/tmp/aligned_20261116/agents/analogue-context/` (scripts, logs, per-query tables); predictions
and outcomes in `data/tmp/aligned_20261116/predictions.md`. About 1.3 CPU-h. Verdict by the two lines fixed in
advance: retrieval passes (53% against a 40% line), the far-rival read fails (37% against a 55% line). Not worth a
rebuild as a ranker of database rows; see "inferred" for what this does not test.

- What W1 already holds. `lib_sim_max/mean`, `lib_frag_max` (the candidate's own library spectra); `ana_max`,
  `ana_wmean`, `ana_t1`, `ana_tmax5`, `ana_s1` with gap/percentile/formula transforms (flash-entropy hybrid search,
  2,000 spectra, 25 analogs, Morgan r2 Tanimoto of candidate to analog); `in_library`, `formula_library`. Not in W1:
  DreaMS, rag, per-peak transfer. Prior reads not repeated: analog kernel and its oracle (L641-684, L724-737), the
  library/analog group dropped from P6 (L6840-6862), DreaMS analog column a duplicate of `ana_max` (L8915-8925),
  rag_v1 (L9026-9101), analog transfer (L7309-7320, L7522-7546), query-query neighbours (L9592-9608), far rivals
  (L10244-10263, L10306-10314, L10386-10399).
- Setup. Library = `wpack2` training spectra (1,863,357; 262,895 molecules; no evaluation key, stricter than W1's
  `ana_*` library, which keeps the other evaluation truths). Same polarity, precursor within 300 Da, peaks below
  precursor - 1.6, merged within .02 Da so matches are one-to-one, .01 Da tolerance, molecule score = best spectrum
  pair. Methods: cosine; modified cosine (exact greedy rerank of the top 2,000 spectra per instrument group; an
  exhaustive check on 30 query spectra changed no top-100); subformula cosine (fragment and loss formulae,
  idf-weighted; uses the query's TRUE formula, so not blind); DreaMS embedding cosine. Tanimoto = Morgan r2/2048.
- Retrieval, share of queries whose top K holds a molecule at Tanimoto >= .6 to the truth (own spectra excluded):

| cell (n) | oracle >= .6 | modcos K=1 / 5 / 20 / 100 | cosine 20 | DreaMS 20 | subformula 20 | modcos 20 at >= .5 / .7 / .85 (oracle) |
|---|---|---|---|---|---|---|
| np/pub C2+C3 (1,574) | .78 | .35 / .47 / .53 / .60 | .46 | .50 | .54 | .62 / .41 / .17 (.89 / .60 / .24) |
| np C2 (113) | .88 | .32 / .56 / .68 / .75 | .61 | .67 | .69 | .74 / .52 / .18 (.96 / .75 / .24) |
| np C3 (97) | .93 | .35 / .48 / .62 / .69 | .55 | .62 | .68 | .71 / .41 / .09 (.94 / .69 / .21) |
| pub C2 (779) | .76 | .36 / .47 / .51 / .59 | .46 | .48 | .52 | .60 / .40 / .18 (.89 / .57 / .25) |
| pub C3 (585) | .76 | .34 / .45 / .52 / .58 | .42 | .48 | .51 | .60 / .39 / .16 (.88 / .59 / .24) |
| e180 C2 (536) | .66 | .29 / .40 / .46 / .52 | .31 | .31 | .38 | .75 / .24 / .03 (.96 / .33 / .04) |
| e180 C3 (464) | .71 | .31 / .45 / .52 / .59 | .41 | .40 | .43 | .75 / .28 / .03 (.97 / .41 / .04) |

  Top 20 recovers 69% of the oracle's >= .6 availability on np/pub and 71% on e180. The three blind lists together
  (20 each) reach .605 on np/pub; with subformula .640. MCS on a subsample (rdFMCS, 1 s cap, 4.5% capped; share of
  queries where a top-20 molecule shares >= 70% of the truth's heavy atoms, against the Morgan-nearest molecule):
  np .77 (.90, n 210), pub .67 (.78, n 400), e180 .70 (.65, n 300). At >= .85 the Morgan read flatters pub: 157
  queries have a different-key neighbour at Tanimoto 1.0, lipid homologues with identical bit vectors.
- Instrument. np queries are timsTOF, and no np truth has an analogue in the timsTOF (enveda-180) library: oracle
  >= .6 there 1%, top-20 restricted to it 0%, mean best Tanimoto .19. Every np hit crosses instruments (other-only
  library .63-.72 by method), and 27% of the mixed top 20 is timsTOF distractors. e180 is the mirror: all hits are
  same-instrument (other-only .03). Cross-instrument retrieval works; same-instrument neighbours are not what a
  hidden timsTOF natural product would get.
- C1 with the truth's own reference spectra visible (146 of 176 C1 truths have one): the truth is top-1 for np
  .63-.83 and pub .32-.57 by method (subformula best). Without them C1 reads as C2 (np .55, pub .51 at K=20).
- Discrimination alone. Neighbour score of every same-formula shortlist row (`w1_view()`), RR@25 within the truth's
  formula group, 2,216 queries with the truth on the shortlist. With formulas fixed every row of a group has the
  same mass difference to a neighbour, so the mass-difference variant reduces to substructure containment.

| score | e180 C2 | e180 C3 | np C1 | np C2 | np C3 | pub C1 | pub C2 | pub C3 |
|---|---|---|---|---|---|---|---|---|
| W1 | .871 | .690 | .937 | .829 | .459 | .769 | .763 | .428 |
| writer_canon | .761 | .725 | .705 | .667 | .606 | .529 | .526 | .496 |
| W1 + 1 x z(writer) | .887 | .729 | .931 | .884 | .542 | .794 | .779 | .494 |
| W1's own `ana_wmean` | .474 | .417 | .617 | .440 | .404 | .555 | .293 | .280 |
| modcos neighbours, s^4-weighted mean Tanimoto (25) | .474 | .417 | .584 | .430 | .348 | .563 | .273 | .275 |
| modcos neighbours, sum of s x Tanimoto (20) | .462 | .387 | .528 | .437 | .317 | .520 | .268 | .270 |

  The new retrieval reproduces `ana_wmean` (mean within-group Spearman .92; .43 with the writer, .28 with W1).
  Cosine, subformula and DreaMS sums read .21-.23 on np/pub C2+C3, their blend .28. C1 without the truth's own
  references falls to .2-.33.
- Fused. Adding mu x z(neighbour) within (query, formula) to W1 + 1 x z(writer), all 2,750 queries, unweighted:
  base .5970; cross-fitted gain -.0005 (variants -.0038 to +.0012; blind blend -.0002, modcos .0000, subformula
  -.0014, DreaMS -.0008); every variant negative at mu >= .75. Best in-sample (modcos containment, mu .35) +.0017,
  `headline` .5681 -> .5694 [paired -.001, +.004]; its cells (intervals ignore the selection, so optimistic): e180
  C2 +.005, e180 C3 .000, np C1 -.005, np C2 -.007 [-.025, +.010], np C3 .000, pub C1 +.007, pub C2 -.003, pub C3
  +.008 [+.002, +.013]; 135 queries up, 156 down. W1's rank score already contains `ana_*`, so this gain is the
  incremental value of the neighbours over W1's library features: none. By the best top-20 Tanimoto to the truth
  (np/pub C2+C3): <= .4 (n 478) -.007, .4-.6 (255) +.013, .6-.85 (577) -.001, > .85 (264) +.006, against the
  writer's +.03 to +.04 in every band.
- Far rivals. Fused outcomes with the truth on the shortlist, np/pub C2+C3: win 778, near-rival loss 391,
  far-rival loss (truth rank 2-25, rank-1 row under .5 to it) 172, beyond 25: 71; e180 486 / 105 / 31 / 6. On the
  far-rival losses the top-20 neighbours are nearer the truth than the rival (best Tanimoto) in 36% np/pub (n 172),
  39% e180 (n 31); pooled with C1 37% [90% 32, 42] modcos, 32-35% the other methods, 35% by MCS Tanimoto; clearly
  (margin >= .1) 15-21%, clearly against 35-42%. Any of the three blind methods favouring (np/pub): 56%; majority
  31%. Why: 61% of these truths (pooled, n 223) have a training analogue at >= .6, but only 19% have one in the top 20, while 33% of the
  rivals do. Where one is retrieved (n 34 at .6-.85) the neighbours favour the truth 56%, and 6 of 7 above .85.
  Controls: near-rival losses 25%, wins against the rank-2 row 56%.
- Measured: everything above, on the 2,750 queries. Inferred, not measured: (1) the far-rival losses are mostly
  retrieval failures, so in-context neighbours would not have rescued them whatever read the context; (2) a learned
  model reading neighbour peaks could use more than fingerprint resemblance (shifted-peak edits, shared
  subformulae). The one place the measurement leaves room is retrieval itself (53% blind, 78% oracle), and the open
  set: a writer conditioned on a retrieved scaffold was not tested here, only the ranking of database rows.
- Not verified: whether DreaMS pretraining saw the public query spectra; the hidden set's analogue availability
  (np n 210 is the only cross-instrument timsTOF natural-product read); 30 C1 truths without a usable reference;
  discrimination is conditional on the truth being a shortlist row. Independent review of the scripts found the
  retrieval, scoring and cross-fit sound; one banded table was recomputed and C1's own references leak into the
  pooled far-rival read by .005.

