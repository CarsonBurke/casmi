---
date: 2026-11-09
line: legacy
arm: part-spectrum-score-as-a-feature-of-w1-s-served-rows
status: completed
result: part-spectrum score as feature of W1 served rows: no gain anywhere (headline W1 .5430: blend +.0001 [-.0000,+.0002], s3 -.0009, s3_nppub -.0025; e180 C2 blend +.000 [-.007,+.008]); W1 forward and analog features already carry it
topics: c3-absent-truth, generation, e180
moved_from: ABLATIONS.md line 9556 at b2b89c7b
---
## 2026-11-09: part-spectrum score as a feature of W1's served rows (completed, CPU only, no gain)

Follows "e180 C3 is a simulated deletion": `partspec` kept only as a feature on served database rows. The claim "464 of 1,000 e180 eval molecules are in no DB" ("part-coupling reachability" and the entries built on it) is wrong, as that entry establishes; re-verified independently (`data/tmp/partspec/e180_pc_hits.tsv`): 443/464 C3 and 519/536 C2 truths are PubChem compounds.

Code: `python -m casmi.studies.partspec_admit feature` (`PartSpectra.score_smiles`, best cut, the query's own molecule withheld from the index) over W1's stage-2 shortlist (`data/eval_v2g/shortlist_v3_frag_nosid_f.parquet`, 1,371,319 rows, 40 s) -> `data/tmp/partspec/admit_work/shortlist_partspec.parquet`; `scripts/partspec/fuse.py` -> `fuse.json`, `fuse_per_query.parquet`. Arms against the stored W1 stage-2 score, paired per query, W1's query folds: `blend` (s2 + w x partspec deficit to the query's best, w chosen on the other folds from 0 to 32), `s3` (LightGBM lambdarank, 100 rounds boosted from s2 as initial score, over s2, its rank, partspec, has-cut, gap, rank, z, the query's cut share and best), `s3_nppub` (same, fit on np and pub only). No stage-1 or stage-2 refit of W1's own stack with the column was run.

Prediction before running: a small gain on e180 C2 (+.01 to +.02), nothing on np/pub. Result: nothing anywhere.

| cell | n | W1 | rows with a cut | truth has a cut | query has no usable spectrum | blend | s3 | s3_nppub |
|---|---|---|---|---|---|---|---|---|
| e180 C2 | 536 | .840 | .18 | .80 | .11 | +.000 [-.007, +.008] | -.001 [-.007, +.005] | -.003 [-.006, +.001] |
| e180 C3 | 464 | .165 | .19 | .21 | .09 | +.003 [-.001, +.007] | +.000 [-.004, +.005] | -.003 [-.006, +.001] |
| np | 250 | .688 | .03 | .04 | .40 | -.001 [-.002, +.000] | -.001 [-.002, +.000] | -.002 [-.005, +.000] |
| pub | 1,500 | .569 | .01 | .01 | .86 | +.000 [+.000, +.001] | +.000 [-.000, +.001] | -.001 [-.002, -.000] |

Brackets: 95% paired bootstrap over queries. Headline (W1 .5430): blend +.0001 [-.0000, +.0002], s3 -.0009 [-.0024, +.0000], s3_nppub -.0025 [-.0054, -.0002] (90%). Blend weights chosen per fold: 1, 2, 1, 1, 1 (the np+pub sweep is flat from 0 to 4 and falls from 8). Gain share of the part-spectrum columns: .30 in `s3`, .13 in `s3_nppub`; used, not useful.

Why, from the truth rows (queries with a usable spectrum, truth in the shortlist):

- e180 C2, truth has a cut (428): W1 ranks it first for .827, partspec alone for .495 (MRR .892 vs .644). Of W1's 74 misses partspec ranks the truth first in 18 and better than W1 in 24; of W1's 354 hits partspec ranks the truth below first in 160. The .83 measured for partspec alone in the module entry was against mass-matched database rows; W1's best 500 are harder rivals.
- np + pub: the truth has an indexed cut in 20 of 602 such queries (parts are measured on enveda-180 molecules only), and 80% of np+pub queries have no [M+H]+ spectrum at 20/40/60/merged at all (other instruments and energies), so the column is absent there. The offline np/pub cells therefore say nothing about part spectra of in-domain molecules; the hidden test is timsTOF at 20/40/60, where the spectrum side would be covered for [M+H]+ (79% of test spectra) and the part side depends on how many hidden molecules cut into enveda-180 parts, which is unknown.
- A first run reported the blend collapsing (headline .136). That was a bug, not a result: in polars `NaN > 0` is true, so rows of queries without a usable spectrum were marked as having a cut. Fixed before the numbers above.

**The 38 e180 eval truths that are not PubChem compounds** (21 C3, 17 C2; `rows_e180.parquet`, masses from the precursor at 5 ppm, 500 molecules per query, ranked by partspec alone): rows generated for 33, truth among the 500 for 26, top-25 for 19, top-1 for 5, MRR@25 .210 (C3 .218, C2 .201). These are withheld members of the same library the parts come from, so this bounds regeneration within enveda-180, not reach on hidden molecules.

Reading (revisable): on served rows W1's forward and analog features already carry what a parameter-free part signature knows; where the two disagree partspec is more often the wrong one. Not tested: the column inside W1's own stage-1/stage-2 fit, a learned part-spectrum model, other adducts. `rows` at formula masses (`partspec_admit rows`) was never completed (a 12-worker fork pool hung; pools now use spawn) and the admission chain is stopped.

