---
date: 2026-11-19
line: legacy
arm: toy-holders-retrieving-the-db-holder-of-a-one-exchange-truth
status: completed
result: holder retrieval from the spectrum is weak: best route (R1 inverse, neighbour subset) hit@1/10/25 .12/.34/.42 headline; fragment match near random; implied holder-anchored writing ~.005-.02 MRR
topics: toy, editsearch-guided, retrieval-recall
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11625 at b2b89c7b
---
### toy-holders: retrieving the DB holder of a one-exchange truth (2026-11-19, completed, CPU)

- **Question (lead).** For (b) truths one exchange from a DB molecule (H1 holder: removed / added / exchanged /
  moved on a shared marked core of at least half the truth, substituent on at least 5 world cores), given only the
  query spectra, at what rank does each route return a correct holder at hidden-like weight? How many holders
  per truth, and how large is a holder's edit neighbourhood at the truth's formula?
- **Scope.**
  - Structure counts: M4, 3,000 post-2017 NP targets against the 2017 NP world (324,191).
  - Routes: S, 1,332 C2/C3 eval queries (np + pub) with an H1 holder; truth key excluded.
  - S is not hidden-like: holders are many, close and in the library (.88 have an indexed holder; M4 .36). Rates
    are post-stratified to M4: holder count x best Tanimoto x indexed-holder count. The headline uses the 784
    grammar-unreached M4 targets, toy-unlisted's (b) population.
  - Neighbour subset: world molecules at the truth's formula plus one of 50 deltas mined on M4 (.78 of holders).
    It assumes the formula is known.
- **Predictions** were written before the runs (`predictions.md`; each route agent's NOTES).
- **Structure part (M4).**
  - H1 reach: .450 form path; .502 with moved; .512 with mmp_reach's tautomer key path (+29 targets). S was matched
    by form only.
  - Holders per reached truth: median 3 (predicted 8), q90 45; exactly one .28.
  - Neighbourhood at the truth's formula: median 119 pairs per holder, 500 summed over a truth's holders.
- **Routes** (best H1 holder, headline transfer; hit@1 / 10 / 25 / 100):

  | route | headline hit@1 / 10 / 25 / 100 | raw S hit@25 |
  |---|---|---|
  | R1 inverse two-tower, neighbour subset | .12 / .34 / .42 / .53 | .73 |
  | R1 inverse, whole 324k world | .08 / .20 / .27 / .41 | |
  | R2 spectral analogs | .09 / .14 / .17 / .20 | .62 |
  | R3 fragment-ion match, D | .08 / .20 / .27 / .41 | |
  | random order of the subset | .03 / .09 / .16 / .30 | |

  - Interleaving R2 or R3 into R1 adds nothing at equal length.
  - R3 is near random: the truth itself ranks median 29 of about 730 under it.
  - R4 (c2/F over neighbour formulas) was costed but not run: about 300 and 1,600 GPU-s. Off-formula holders are
    out of distribution for both models.
- **Biases left in the headline** (red team; all optimistic):
  - finer indexed cells, about -.01 to -.04;
  - M4 subsets twice S's size, R1 subset @25 about -.06;
  - known-formula assumption;
  - 324k NP world rather than the 91M DB.
- **Implication (inferred).** Recovered MRR ≈ H1 part of (b) × holder recall@k × within-edit RR.
  - H1 part of (b): .087-.14.
  - Within-edit RR: toy-grammar's holder view, with the holder known: .49 over 94 pairs, prior only, no DB rivals.
  - That gives about .11 × [.12 × .49, .34 × .49] ≈ .005-.02, before the biases above.
  - At k = 1, retrieval loses more than ranking. The merged-list RR for k > 1, with DB rivals present, is unmeasured.
    That measurement decides whether holder-anchored one-exchange writing is worth more than about .01.
- **Cost** (CPU-s / anon peak): panel 69 / 1.0 GB; holders 424 / 4.3 GB (predicted about 3; per-chunk joins of common
  cores, not reduced); similarity 87 / 1.0; R1 5,610 / 6.4 (`CSRCache.rows` loads the SMILES indexes, 4.4 GB, a
  `casmi.cache` defect not fixed); R2 701 / 1.06; R3 63 / 1.6.
  - Cache appends (`docs/data.md`): molgraph +87,066, fp +219,443, molstore +31,480.
- **Files.** `data/tmp/toys_20261119/holders/{NOTES.md,predictions.md,routes*.txt,union.py,inverse/,analogs/,fragments/}`.
  Code: `src/casmi/studies/holders.py`, `tests/test_studies_holders.py`.

