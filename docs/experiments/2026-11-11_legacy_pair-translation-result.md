---
date: 2026-11-11
line: legacy
arm: pair-translation-result
status: legacy
result: pair-translation site heuristic on 1-3 atom edits: .532 vs generator order .383 (known site .737), lift +.033+-.012 overall, +.106 where 11+ sites; no gain for 4+ atom edits; reference intensities add only +.06
topics: analogs, generation
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10422 at b2b89c7b
---
### Pair translation: result (2026-11-11; agent e2s-pairs)

Module `src/casmi/studies/pair_translation.py` final at 11:18, jobs 19576-19580 12:47-14:15; per target, top-1,
pairs with a formula difference; report `data/tmp/serve_20261110/pairs/pair_translation.md`; tie-break run
`data/tmp/serve_20261110/scratch/site_then_order_{eval,library}.parquet` (jobs 19592-19593, not pre-registered);
reviewed by an independent agent. Report tables are pair-weighted; figures here are per target from scratch readers.
1. Library pairs (264,463 molecules). Any one-exchange partner: .942 of molecules are a target (30.3M unordered pairs,
   median Tanimoto .25, top 1 % of targets hold .52 of pairs): hub-driven. Non-hub: substituents <= 3 atoms .280
   (86,705 pairs, Tanimoto .73, top 1 % .085); <= 8 atoms .688 (0.99M, .51, .18); core >= .75 of target .454.
   Shared [M+H]+/[M-H]- .66 of pairs. One-exchange pairs are 6-21 % of all pairs per Tanimoto band >= .4.
   Predictions: share .55 depends on definition (.28-.94); pair count and median Tanimoto missed on the loose
   definition; shared adduct held.
2. Localisation, eval (2,386 pairs, 532 of 1,146 C3 targets; median 48 products, 5 sites): chance .102, score .243,
   permuted .209, reference-only (free_) .216, generator order .301. Ties by generator order: score .335, permuted
   .287, free_ .282, order .301, true site known .485; score - order +.033+-.012, - free_ +.053+-.011.
   By larger substituent: 1-3 atoms (264 targets) .532 vs order .383, free_ .421, known site .737; 4-8 .328 vs
   .330; 9+ .240 vs .245. By candidate sites: 1-2 -.011, 3-5 +.007, 6-10 +.068, 11+ +.106+-.024 over order.
   Truth absent (201 targets) .302 vs order .284 (+.018+-.018). Library (18,749 targets, any draw) replicates:
   1-3 atoms .544 vs order .410, free_ .391; 4-8 +.008; 9+ -.006 over order. Structure-only heuristic .119 vs
   chance .105 (weak baseline). Coverage of target peak weight by the reaching reference .67-.85 vs .08-.16 for a
   random mass-matched decoy, but .76 vs .49 against non-reaching analog seeds of the same query (reviewer).
   Reviewer's null (reference's theoretical ions in place of its measured peaks, 1-3 atoms): .470, so measured
   intensities add +.062+-.023 and reference structure + target spectrum +.087+-.025 over order (reviewer-run,
   `/var/tmp/rt_d.py`, outputs deleted, not re-run). Predictions: ".20-.30, 2-3x chance" held numerically with a
   wrong premise (sites median 4-6 not 8-12, true-site tie class 1 not >= 3; the limit is isomeric products at one
   site); "permuted within 1.3x chance" wrong (2x); P5 missed (judge 1.1x chance); P6 coverage above range.
3. Positions (29,619 reaching pairs, 907 queries). Analog seeds, truth absent: median 33 (e180) / 46 (pub)
   products per seed, <= 25 in .45 / .42 (predicted 12-20 and .60-.75: missed, about 2x more products).
4. Reach, cores >= 5, analog 25 seeds, truth absent: e180 .459 (same without held-out seeds), pub .423 / .401
   (predicted .08-.12 and .03-.05: missed 4-10x; P8's 10-20 % fall from held seeds: 0 % / 5 %). Run by the
   predecessor agent, read but not re-run.
Reading. Heuristic lifts over free_/permuted/order are lower bounds on what a learned model could take from the
labels; all are conditional on a seed that reaches the truth (median 2 of 25 seeds do), so upper bounds for
serving. Supported: candidate-reference atom correspondence with the query's peaks read at unshifted and shifted
subformulae (needs the reference's structure only); gain concentrated where candidate sites are many (small
edits). The reference's measured intensities are the smaller part (+.06 on 1-3 atom edits, ~0 for 4+).
Touched: 552 of 1,146 C3 queries have a reaching analog seed with spectra (.48; truth absent 211 of 491), 264
(.23; 74 of 491) one with a 1-3 atom edit. Untested: whether a reference spectrum separates isomeric
substituents at a known site (the heuristic scores all products at one site equally by construction); all 25
seeds' products scored together with and without measured reference peaks; any learned model. 301 of 552 eval
queries pool two or more spectra, hidden queries may be single. Edit-size and site-count strata were not
pre-registered (they replicate on the library).
Consequence for the design (lead): the judge's reference input is built as two separable channels, (a)
candidate-reference atom correspondence with the query read at shifted subformulae, (b) the reference's measured
intensities; each removed in the full model. Whole-spectrum agreement with a reference is not added as a signal
(not separable from the served analog similarity, AUC .80 vs .74 at 142 queries).

