---
date: 2026-11-18
line: legacy
arm: organism-and-collection-co-occurrence-among-truths-as-a
status: legacy
result: organism co-occurrence tie-break prior refuted: np genus concentration 1.17x (line 3x), cross-fitted mixture gain ~0 (np collections -.0065); demoting annotated rivals perfectly would be +.13 per np query
topics: popularity, catalogue-prior
parent: 2026-11-17: unlabelled spectra (GeMS) as supervision for the writer: feasibility (CPU only; nothing trained)
moved_from: ABLATIONS.md line 14180 at b2b89c7b
---
### Organism and collection co-occurrence among truths as a transductive tie-breaking prior (2026-11-18, agent collection-prior; CPU only, nothing trained)

Question: the hidden truths come from one company. Do they co-occur in organisms (LOTUS/COCONUT) or COCONUT
collections enough that the organisms implied by the other queries break spectral ties between the truth and
same-formula catalogued rivals? Scripts and tables: `data/tmp/aligned_20261116/agents/collection-prior/`
(`taxa.py` builds `taxa.parquet`, see docs/data.md; `conc.py`, `conc2.py`, `prior.py`, `exp1.py`-`exp4.py`,
red team in `redteam/`). Pre-fixed predictions and refutation lines: `predictions.md` (collection-prior). The first
concentration run happened before the prediction was written; the entry says so.

**Concentration.** Each truth was compared with up to 20 catalogue decoys of the same formula (nearest mass ± .5 Da
when none existed; 128 of 207 at genus were same-formula), matched on the number of annotations at that level.

| level | np (n 206-227): any shared taxon with the other truths, truth vs null | ratio [90%] | specificity-weighted lift ratio | pub ratio |
|---|---|---|---|---|
| species | .260 vs .140 | 1.86x [1.71, 2.02] | 1.58x | 1.60x |
| genus | .509 vs .436 | 1.17x [1.13, 1.21] | 1.30x | 1.14x |
| family | .735 vs .707 | 1.04x | 1.17x | 1.02x |
| collections | .937 vs .911 | 1.03x | 1.48x | 1.01x |

- Of 250 np truths, 214 carry organisms. They are heavily annotated: median 27.5 genera and 42 species. The top
  genera are Streptomyces, Artemisia, Solanum and Salvia.
- np-examples look like widely distributed, purchasable standards, not isolates from a few extracts.
- e180 truths carry no annotations at all.
- The "any shared taxon" statistic saturates on heavily annotated truths. The specificity-weighted lift (batch taxon
  mixture vs catalogue background) is the better measure and still gives 1.30x at genus.

**Transductive prior.** Each query's rows are rescored by `rank_score + w log lift`. The lift is the leave-one-out
taxon mixture from the other queries' fused posteriors (softmax of rank_score), shrunk toward the catalogue
background, over that row's taxa. Only rows the store flags as catalogued carry taxa, so simulated C3 truths carry
none. The leave-one-out lift was checked against a brute-force recomputation.

- **np, one batch of 250:** the in-sample best `w` is 0 at species, genus and family, in both the normalised and the
  raw form. Collections give +.0016 in-sample and −.0065 cross-fitted on the np-cell mixture (np C3 −.016 ± .009).
- **pub, batches of 400:** cross-fitted mixture change +.0005.
- **Random sub-batches of 100-400 from np+pub, also with 20% e180:** in-sample upper bounds are ≤ +.006 at 100
  queries, ~0 at 400, and ≤ +.0014 with e180.
- **Oracle mixture (the other queries' TRUE answers), red-team corrected:** species, genus and family give 0;
  collections give +.003 to +.004. The first read was genus +.0035 and collections +.020; it came from a degenerate
  non-NP twin, in which withholding truth annotations left the oracle no mass and so demoted every catalogued row.
  `prior.py` now refuses that combination.
- **Static profile of the 250 known np truths, applied to pub/e180:** genus ~0, collections −.005.
- **Tie band (rival-ranker, T .25), np, posterior genus prior:** moves 24 of 314 tie-band winners below the truth
  (+.0015) and adds 71 new winners above it (−.034).
- **The posterior mixture confirms itself:** rivals above the truth get a higher lift than the truths (+.075 vs
  +.045), because the mixture is made of the current top candidates.
- **C3 ceiling:** C3 truths given their REAL annotations (the most any scaffold or congener smoothing could reach)
  gain, in-sample: genus 0, species +.004, family +.005.
- **Class-prior trap, observed:** withholding truth annotations makes a constant penalty on annotated rows worth up to
  +.10 ("catalogued = not the truth"). It is excluded from every read above.

**Verdict.** Refuted on both pre-fixed lines: genus concentration is below 3x, and the cross-fitted mixture gain is
below +.01 (it is ~0 to negative). The tie band is not a lead. The room is real: demoting every annotated rival
perfectly would be worth +.13 per np query. Organism context does not separate the truth from those rivals.

Measured: all tables. Inferred: that the hidden 400 co-occur no more than np-examples. The forensics' obscure,
low-annotation hidden truths would make the prior weaker still; this is not testable locally. Not built: scaffold
smoothing for C3 (only its ceiling was measured).

