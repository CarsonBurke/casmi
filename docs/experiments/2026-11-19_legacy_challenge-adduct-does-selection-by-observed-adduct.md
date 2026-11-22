---
date: 2026-11-19
line: legacy
arm: challenge-adduct-does-selection-by-observed-adduct
status: legacy
result: adduct-selection gate fails: equal-truth AUC .507 (M, n=242), .472 (X, n=94), .368 (np/C2); swap controls .49-.59; added to incumbent ranks X F/c2 -.0094/+.0067, CIs cross zero
topics: formula-adduct, instrument-shift
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11926 at b2b89c7b
---
### challenge-adduct — Does selection by observed adduct distinguish catalogue isomers?

E180-only Morgan-to-observed-adduct likelihood, 16,384 training keys, withheld truth series, ten nominal states (seven observed). On selection-matched same-formula NP pairs, equal-truth AUC was .507 (M, n=242), .472 (X, n=94) and .368 (np/C2, n=40). Source- and bag-size-matched swaps gave .494/.593/.528. Even E180 clean-z's .603 (n=177) was .584 under swaps and .599 from polarity alone. The fixed .25 addition to incumbent top-25 ranks changed X F/c2 by −.0094/+.0067 and truth-inserted N F/PMI by −.0011/+.0005, with all intervals crossing zero. The preregistered gate fails. This tests a transported acquisition prior, not the full information content of product peaks, conditional chemistry or hidden-set acquisition. Exact W1-slot tie integration changes C2 cell mean RR by at most .00000659. See [adduct protocol and swap controls](data/tmp/toys_20261119/astra/challenge/rank_notes.md).

