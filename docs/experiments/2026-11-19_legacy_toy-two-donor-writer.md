---
date: 2026-11-19
line: legacy
arm: toy-two-donor-writer
status: completed
result: two-donor fragment join writes 3/685 absent truths (MRR@25 .000792) vs 76/685 (.03108) for the holdout SMILES writer on the same bags; 5% reach gate failed
topics: toy, generation, c3-absent-truth
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11611 at b2b89c7b
---
### toy-two-donor-writer (2026-11-19, completed)

Can two retrieved spectra supply the structures and attachment sites to write a genuinely missing identity? Index all exact formula-complementary, attachment-marked fragments from distinct donors. A conditional logit learns from 256/512/1,024/2,048 queries. Normalize actual generated SMILES and deduplicate before issuing up to 25 keys. Evaluate 685 untouched K1 spectrum bags, withholding every v3 structure and twin from fitting and retrieval. All 685 truths were confirmed absent across 90,821,723 admitted catalogue structures, including other-formula rows. Three further clean queries lack cached donors.

The 25-donor fit wrote **3/685** at ranks 5, 7 and 5, with MRR@25 .000792 versus **76/685** and .03108 for the holdout SMILES writer on the identical bags. Two true keys had no occurrence in its 512 draws. All three were NP-like (3/170), with zero top-1. Spectrum-count standardization to the NP-like target gave .61% reach and .00107 MRR, against 6.74% and .01969. Uniform join order reached two. Donor-only fitting reached three. Swapping nearby-mass contexts within source reached 0/684. The favorable four-donor contest with exactly one balanced join gave 0/26. Expanding 4 balanced → 8 → 25 unrestricted donors gave 1 → 2 → 3 top-25 hits, four distinct successes across widths. Fit-size MRR was .001825/.001314/.000744/.000792.

Only 4/685 queries retrieved a literal rooted half with at least half the target's heavy atoms; 675 had some true side. None had two exactly matching stored sides, compared with 1,067/2,048 training queries. **All four distinct writes would be missed by this literal diagnostic.** Independent graph comparison located the joining bond in each target and the corresponding shift of one hydrogen and two bond orders between neutral nitrogen tautomers. Keep metric-normalized completed identity as the validation target. The 5% unconditional reach gate failed. A scorer alone cannot propose a missing large component. Data in `data/tmp/toys_20261119/astra/bond/`. [Report](data/tmp/toys_20261119/astra/BOND2.md) · [Predictions and resources](data/tmp/toys_20261119/astra/BOND2_NOTES.md)

