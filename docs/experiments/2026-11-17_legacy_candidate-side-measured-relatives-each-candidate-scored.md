---
date: 2026-11-17
line: legacy
arm: candidate-side-measured-relatives-each-candidate-scored
status: legacy
result: candidate-side measured relatives refuted: +.03 to +.045 nominal over fused W1+writer but the swap control removes only ~13%; most of the gain is a library-membership (own) artefact, +.039
topics: analogs, shortcut-leakage, library-matching
parent: 2026-11-17: unlabelled spectra (GeMS) as supervision for the writer: feasibility (CPU only; nothing trained)
moved_from: ABLATIONS.md line 13896 at b2b89c7b
---
### Candidate-side measured relatives: each candidate scored against its own nearest measured structure (2026-11-17, agent candidate-analogue; CPU only, nothing trained)

Scripts, logs and per-query tables: `data/tmp/aligned_20261116/agents/candidate-analogue/` (`prep.py`, `feat.py`,
`feat_mcs.py`, `analysis.py`, `analysis2.py`, `analysis_mcs.py`, `bands.py`, `gbm.py`, `mcs_check.py`, `audit/`);
predictions in `data/tmp/aligned_20261116/predictions.md`. The query-side form is the entry above; this is the
other design: for each candidate C its nearest measured training molecules R by structure (so spectral retrieval
cannot miss them), and the question whether the edit R -> C explains R's measured spectrum against the query's.

- Prior art (cited). W1's `ana_*` are query-side (hybrid search, then Tanimoto of the candidate to the retrieved
  analogues). P9 and `casmi.studies.analog_forward` (November 6) put the edit site on the candidate but took the
  analogues from the query side: no increment. Candidate-side retrieval had not been run.
- Lists and sample. W1's truth-formula shortlist rows with c2's scores, listed truths only: np C2 113 and C3 95
  (all), pub C2 200 of 769 and C3 200 of 434, e180 C2 150 of 517 and C3 111 (all): 869 queries, 329,628 rows (median
  ~450 a query). np+pub figures are weighted to the listed population; intervals are 90% query bootstraps.
  Same-formula expected-tie RR@25, the truth's best row against non-true rows.
- References. The 3 nearest by Morgan r2 Tanimoto among the 262,895 training molecules with a training spectrum
  of the query's adduct, any instrument; up to 8 spectra merged per reference. No reference has a query's key (0
  of 262,895), no query spectrum is a library row, and by InChIKey block no truth row retrieves its own
  connectivity; 51 truth rows sit at Tanimoto 1.0 to a different-key homologue.
- Matchers (cosine-normalised, precursor region dropped): `a` m/z equal; `b` equal or shifted by the precursor
  difference; `cn` subformula equal or differing by formula(C) - formula(R); `c` as `cn`, each reference peak
  expected shifted in proportion to the share of the edit site its explaining fragments (<= 2 cuts, H within 3)
  contain, the site being the reference atoms whose radius-1 environment C lacks; `cm` the same with the site from
  an MCS (rdFMCS, 1 s cap, 12% capped), on the fused top-50 rows of 408 np/pub queries only (MCS for every pair:
  ~31 CPU-h). The cheap site and the MCS site agree poorly (Jaccard .27-.37 on 300 pairs).
- Combination and controls. Conditional logit over base + similarities + matcher terms, 5 folds by query, np+pub
  fitted apart from e180. `cov`: the similarities alone. `swapw`: reference spectra exchanged among the query's
  distinct references (structure, site and similarity stay with the candidate). `swapf`: spectra of another
  query's reference. `own`: the candidate's nearest reference is the candidate itself.

Oracle (a truth with a reference >= .6 resolved to rank 1 over the fused score, listed queries):

| cell | n | fused | share >= .6 | gain |
|---|---|---|---|---|
| np C2 | 113 | .883 | .83 | +.098 |
| np C3 | 95 | .542 | .86 | +.350 |
| pub C2 | 200 | .774 | .68 | +.125 |
| pub C3 | 200 | .520 | .83 | +.379 |

Alone, no fit (np+pub, n 608): similarity x match over 3 references `a` .207, `b` .232, `cn` .237, `c` .215; the
same with `swapw` spectra .05-.06; similarity alone .100; W1's `ana_max` .240; writer_pmi .125. The spectral
relation is real, and no better than the query-side feature W1 holds.

Added to a base (np+pub, n 608, every arm with `own`; K3):

| base (RR) | `own` alone | `cov` | best real | real - `swapw` |
|---|---|---|---|---|
| fused, z(W1) + z(writer_canon) (.689) | +.039 | +.043 | +.045 (`cn`) | `b` +.007 [+.002, +.012], `cn` +.006 [.000, +.011], `c` +.002 [-.002, +.006], all +.005 [-.003, +.012] |
| W1 (.648) | +.037 | +.053 | +.050 | -.002 to -.001 |
| writer_pmi (.125) | +.001 | +.233 | +.273 (all) | +.048 [+.032, +.065] |
| writer_pmi + `ana_max`, `ana_wmean` (.343) | +.037 | +.083 | +.098 (`cn`) | +.013 [+.001, +.025] |

- Per cell over the fused score (`b` K3, the first run, without `own`): np C2 +.022, np C3 +.067, pub C2 +.028,
  pub C3 +.033, e180 C2 +.026, e180 C3 +.032; `cov` alone +.028, +.056, +.028, +.037, +.022, +.038.
- Edit localisation adds nothing: `c` - `cn` within +-.003 over the fused score; on the top-50 lists `cm` -
  `swapw` -.003 [-.008, +.002] and `cm` - `cn` -.006 [-.012, -.001] (over writer_pmi `cm` - `swapw` +.017).
- By the truth's nearest reference (fused, `b` K3, real - `cov`, first run): < .4 (n 30) +.044 [.000, +.096];
  .4-.6 (102) -.003; .6-.8 (277) +.001; .8-<1 (148) -.009; 1.0 under another key (51) -.009. With the truth at
  >= .6, by the share of the fused top-25 rivals that also have a reference >= .6: < .25 (n 71) +.006 [.000,
  +.014]; .25-.6 (134) -.003; >= .6 (271) -.006.
- Far-rival losses of the entry above (74 of the 172 are in this sample): real - `swapw` over the fused score `b`
  K3 +.014 [+.001, +.030], `cn` K3 +.034 [+.005, +.070], K1 arms .000 to -.009, top-50 `cm` .000: small and
  unstable.
- LightGBM lambdarank in place of the logit (itself below the plain fused score, .678 against .689): real - `cov`
  +.000, real - `swapw` -.002.

Fixed lines (written before measuring). Refuted if the best matcher adds under +.01 to the fused score on
np/pub: not met (+.03 to +.045 nominal). Refuted if the swap removes less than half of the gain: met, it removes
~13% over the fused score and ~18% over writer_pmi. **Refuted.** Lead candidate at >= +.04 with half spectral: no.
The learned scorer (one GPU job) was conditional on real rule-based evidence and was not run.

**Warning for any reranker read on C2/C3-only lists.** 4,142 rival rows of these lists are library molecules
(their nearest reference is themselves; 647 of them in the fused top 25, in 274 of the 608 np/pub queries) and no
C2/C3 truth is, by the cells' definition. The one indicator `own` is worth +.039 over the fused score, and most
of what first read as a coverage prior (+.02 to +.03 from similarities alone) was this: with `own` in the fit the
similarity coefficients collapse. Any feature that can tell a candidate has measured spectra gains about this much
on these cells and transfers nothing to a set that contains C1 queries. Reads of rerankers on C2/C3 lists need C1
queries in the same fit, or that signal masked.

- Predictions against outcomes: oracle > +.20 (wrong for C2: +.10, +.13); alone .10-.20 and not above `ana_max`
  by .03 (right); added to the fused score +.005 (wrong on the nominal +.03 to +.045, right on the spectral
  part); added to writer_pmi +.05 to +.10 mostly surviving the swap (size wrong, +.25; survival right); `c` adds
  under .005 over `b` (right); refuted (right, by the swap line and not the +.01 line expected).
- Measured: everything above. Inferred, not measured: (1) a relative that spectral retrieval misses mostly does
  not resemble the query under any peak matcher either, so retrieving by structure buys little (the gain over
  writer_pmi falls from +.048 to +.013 once `ana_*` is in the base); (2) a learned comparator, or a forward model
  conditioned on the reference's spectrum and the graph edit, could read more than these rules.
- Not verified: the edit-site weighting of `c` and `cm` by hand (10-47% of reference peaks get an explaining
  fragment); MCS localisation beyond the top-50 lists; references of another adduct; the pub cells beyond their
  subsample; one fold assignment. Independent audit (`audit/`): no truth leak, the swap exact cell by cell on
  64,980 cells, `a` and `b` recomputed to 5 decimals; it found the `own` artefact; `a`, `b` and `cn` depend on the
  candidate only through its choice of reference, and in 48 of the 281 queries where the truth is not first every
  rival above it shares the truth's nearest reference.

