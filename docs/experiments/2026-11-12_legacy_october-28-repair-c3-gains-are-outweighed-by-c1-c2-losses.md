---
date: 2026-11-12
line: legacy
arm: october-28-repair-c3-gains-are-outweighed-by-c1-c2-losses
status: legacy
result: repair StageA headline -.0031 net (C3 +.0027, C2 -.0044, C1 -.0014); 56.6% of deterioration on not-newly-reached C3, pub C2 supplies 52.2% of gross loss; no repair-bag continuation
topics: generation, decision-layer-2q
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6664 at b2b89c7b
---
### October 28: repair C3 gains are outweighed by C1/C2 losses, cached diagnostic completed

Question: does repair StageA's headline deterioration justify C3-only protection? Before reopening
the3941byte saved aggregate, prediction was >=50% of net deterioration on not-newly-reached C3.
This prediction used known StageA totals and one previously inspected NP-C3cell; it was not blind.
ActualC3net share56.5897% meets that prediction, but C3gross loss share is38.5703%. PubChem C2
alone supplies52.1962% of gross weighted negative change:174queries improve,147worsen, with
weighted loss per worsening query1.5481x weighted gain per improving query. C3-only protection
therefore leaves a substantial observed loss population. This does not identify a cause.
The56.5897% denominator is deterioration among not-newly-reached queries, not total treatment
deterioration. Including new-truth gains, class contributions are C3+.0027066, C2-.0043627 and
C1-.0014128, summing to headline-.0030689. C3 is positive overall in this selected contrast.

All2750original StageAqueries, Rfit0 versus RA1mean(A3fit0 plus3matched row-seedrefits), original
headline weights, expected-tieRR@25,78%plain/22%NP-cleared. Other means not newly reached, including
still-absent truths. The saved repair-above-truth flag is plain-only, so it cannot identify a causal
direct-displacement/refit split for the mixed headline. Its2529query count includes847e180queries
with zero headline weight; do not interpret count share as weighted exposure. No new uncertainty
estimate follows from aggregate cells or this selected single-treatment fit.

Cost about0.001s, one3941byte retained JSON plus producer-source reads; no originaldataset/Parquet
scan, model, fit, resampling or GPU. Independent review and root arithmetic agree. Decision:
no repairbag/ranker continuation from this result. Separate plain/cleared rescues/losses and the
repair-above-truth cross-tab if retained exports permit; fresh pairedv2/v3 remains the next model
discriminator. [Self-contained source/result/review](docs/history/repair-displacement-cells-2026-10-28.json).


