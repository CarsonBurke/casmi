---
date: 2026-11-10
line: legacy
arm: pair-translation-four-measurements
status: legacy
result: pre-registration only: pair-translation four measurements (library one-exchange pairs, localisation, positions, reach; e.g. predicts .55 of molecules with a one-exchange partner); read in 2026-11-11_legacy_pair-translation-result.md
topics: generation, analogs
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10166 at b2b89c7b
---
### Pair translation: four measurements (2026-11-10, pre-registered 23:05 before any of them is read)

Question: does "translation from a reference" hold as a formulation: (reference structure, its spectrum, query
spectrum, exact formula difference) -> query structure (`docs/ideas.md` 31, 32, 35). Code
`casmi.studies.pair_translation` and `casmi.studies.exchange_bench`; outputs `data/tmp/serve_20261110/pairs/`
and `.../exchange/`; mlq, 3 workers. Exchange = `mmp_reach`'s: one substituent (a hydrogen included) at an
acyclic single bond or a hydrogen swapped on a shared core, structures as stereo-free canonical tautomers,
cores compared as strings (a lower bound: two tautomer forms of one core do not match).

Known before writing (not outcomes): 270,690 library molecules are not held out (`e2s.data.held_out_keys`
removes 3,650), 266,793 of them with spectra; 29.4 single cuts and 155 double cuts per molecule (samples of 60
and 25); reach shards 0-1 exist but only their uncut-seed counts were read.

1. Library pairs. Unordered pairs of non-held library molecules that share a singly marked core (one
   exchange; ordered a -> b additionally needs b's core to be at least half of b, and "generator" needs b's
   substituent in the vocabulary at >= 5 cores), or a doubly marked core that is at least half of both (within
   two); counted with any spectra, a shared ion mode, a shared adduct; Morgan Tanimoto of every such pair, and
   Tanimoto bands of all pairs estimated from 10,000 anchor molecules against the whole library.
   Predictions. Share of molecules with a one-exchange partner .55 (.45-.70): the network study found the
   single best spectral link one exchange away for .34-.45 of linked C3 queries, which bounds it from below
   since only one link per query was read. Pair count: no mechanism for partners per molecule; guess 3e5-3e6
   unordered one-exchange pairs, recorded as a guess. Median Tanimoto of one-exchange pairs .60 (.52-.68): a
   23-atom molecule sets about 45 bits and one changed substituent changes the radius-2 environments within
   two bonds of the site, about 10 bits on each side, (45-10)/(45+10) = .64; so the >= .7 band holds fewer than
   half of the one-exchange pairs and Tanimoto bands and exchanges are different populations. Shared
   [M+H]+ or [M-H]- spectra for .60-.75 of pairs ([M+H]+ is 60% of spectra, [M-H]- 21%).
2. Localisation. Ordered one-exchange generator pairs a -> b (one random reference a per target b) with
   high-resolution spectra of one adduct, [M+H]+ or [M-H]-; each molecule's spectra of that adduct pooled.
   A peak of a is unshifted if b has a peak at its m/z, shifted if b has one at m/z + (mass b - mass a) (0.01
   Da; both: dropped). Peaks of a are explained by `casmi.fragments` atom sets (<= 3 cut bonds, H shifts
   -3..3, the forward model's tolerance). A candidate site is a cut of a for which the generator emits a
   product of b's formula; its marker is the substituent's atoms (the attachment atom for a hydrogen). Site
   score = sum over shifted peaks of weight x share of explanations that contain the marker + sum over
   unshifted peaks of weight x share that avoid it. Read: the true product's place among the distinct
   products ranked by their site's score (expected over ties: top 1/5/25), against uniform chance, against
   the same score with the shifted/unshifted labels permuted among the peaks, and against the generator's own
   order. Pairs of one formula (difference zero) have no shift and are counted apart.
   Predictions. A peak gives one bit per site (marker inside the fragment or not), so sites with the same
   membership in every explained fragment tie. Fragments of <= 3 cuts that are observed are mostly losses of
   whole substituents and ring systems, so positions on one ring are not separated: the true site's tie class
   holds >= 3 sites at the median. With 8-12 candidate sites chance for the top site is .08-.12 and the score
   gets .20-.30 (2-3x chance); the permuted control stays within 1.3x chance. Evidence (>= 1 shifted and >= 1
   unshifted explained peak) in .5-.7 of pairs (assumed, not derived). The mechanism fails if the score is
   not clear of the permuted control, and is too coarse for a 25-slot list if the tie class is the limit.
3. Positions. For every evaluation C3 truth a seed reaches by one exchange (reach shards), the distinct
   products (InChIKey blocks) the generator emits from that one seed for the truth's formula, the distinct
   sites, and the products at the truth's site. Predictions: analog seeds (formula differs) median 12-20
   products, <= 25 for .60-.75 of (truth, seed): six truth-absent queries gave 98-313 products over 6-18
   productive analog seeds, 8-25 per seed. Pool seeds (same formula, so only isomeric substituents) wider and
   weakly derived: median 10-30, <= 25 for about .5.
4. Reach (pool, analog, pool+analog at equal total seeds; earlier pool/world predictions in
   `data/tmp/serve_20261110/predictions.txt`). Analog seeds alone at 25, truth absent: e180 .08-.12, pub
   .03-.05: the network study's .185 / .069 are exchange-or-move over uncovered queries and with any
   vocabulary; exchange alone at count >= 5 is taken as about .6 of that. Pool+analog at 50: e180 .10-.15,
   pub .08-.12.

