# Design

## Objective

MRR@25 over ~400 hidden molecules, each with 1–16 timsTOF MS/MS spectra, matched on the
tautomer-canonical InChIKey14 (connectivity only). Test molecules belong to three hidden classes:

| class | definition | what reaches it |
|---|---|---|
| 1 | structure has public reference spectra | library search + any structure scorer |
| 2 | structure in PubChem or COCONUT, no public spectra | database retrieval + structure scorer |
| 3 | structure in neither | generation + structure scorer |

Leaderboard probing on the forum suggests roughly 16 / 45 / 39 %, unconfirmed.

## Framing

For a molecule with spectra `S`, rank candidate structures by the posterior

    log P(M | S) = log P(S | M) + log P(M) + const

over a candidate universe `U = library structures ∪ PubChem ∪ COCONUT ∪ generated structures`.

* `P(S | M)` is estimated by a **fragment-grounded forward model**: a molecule encoder predicts a
  distribution over the ions of `M`'s combinatorial bond-cleavage fragments; the observed spectrum is
  scored under that distribution. A forward likelihood is directly comparable across same-formula
  isomers, which is where nearly all of the residual error lives (forum measurements: same-formula
  isomers account for ~95 % of the class-2 gap with a COCONUT-sized pool).
* Complementary evidence that the forward model does not see is combined in a final learned ranker:
  library spectral similarity (class 1), spectral-analog structural similarity, an inverse
  (spectrum → embedding) model score, and structure priors (database membership, natural-product
  likeness, literature/patent counts).
* Class-3 candidates come from generation (analog editing toward the exact formula, and a learned
  generator), scored by the same model so that probabilities stay comparable.

The final ranker must be trained on queries whose candidate lists look like the test's: held-out
structures, timsTOF spectra wherever possible, and a realistic class mix.

## Evaluation (built before any model)

All dev models are trained with an InChIKey14-wide (metric-key-wide) holdout. Held-out molecules
come from three query pools:

* `np`  – the 250 `enveda-np-examples` structures, queried with their timsTOF spectra (same
  instrument and pipeline as the test).
* `e180` – the most natural-product-like `enveda-180` structures (COCONUT/LOTUS members), queried
  with their timsTOF spectra. These are vendor compounds Enveda measured that had no public spectra
  before Enveda released them — the closest available analogue of class 2.
* `pub` – natural-product structures from the other libraries, queried with their spectra
  (not timsTOF; more statistical power, instrument-mismatched).

Each held-out molecule is assigned a simulated class:

* C1: the query spectra are removed, but the structure's other spectra stay in training and in the
  reference library.
* C2: every spectrum of the structure is removed from training and the library; the structure stays
  in the candidate databases.
* C3: additionally removed from every candidate database (by metric key).

Headline metric: class-mix-weighted MRR@25 on `np ∪ e180`, reported per class and pool, scored with
the official metric's canonicalisation.

## Pipeline

1. corpus: cleaned spectra, parsed adducts and collision energies, instrument domains, one row per
   structure with its metric key.
2. candidate DB: PubChem ∪ COCONUT ∪ LOTUS ∪ training structures, indexed by monoisotopic mass, with
   prior features.
3. fragment enumerator (numba): connected atom subsets reachable by ≤ k bond cuts.
4. forward model: graph encoder → per-fragment ion logits (H shifts × ion types) + noise bin;
   trained by spectrum likelihood, then discriminatively against same-formula decoys.
5. inverse model: spectrum encoder ↔ molecule encoder, contrastive with hard negatives.
6. library / analog search.
7. generation for class 3.
8. ranker + slot allocation across candidate sources.
