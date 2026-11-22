---
date: 2026-11-11
line: legacy
arm: e2s-slice-scorer-s0-full-evaluation
status: legacy
result: s0 likelihood-only replacement scores .080 vs W1 .5415 (paired -.427 [-.440,-.413], n 2,749); same-formula all .190 vs fwd_readout .462; swapped spectrum at chance; all predictions missed low
topics: neural-ranker, forward-model
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10674 at b2b89c7b
---
### E2S slice scorer s0: full evaluation (2026-11-11; agent e2s-build; job 19706; `data/tmp/e2s_20261109/s0/score/{scores.parquet,report.json,evaluate.json,score.json}`, log `data/tmp/e2s_20261109/logs/slicescore-s0.log`)

Weights: `runs/e2s/s0/best.pt` (EMA at step 38,768). Likelihood term alone, no prior, no judge, no references.
482 s wall, 1.60M rows at 11.3k rows/s (loader wait .61), GPU 4.8 GiB. Every registered prediction missed low
(headline .30-.42; np/pub same-formula .12-.22; e180 macro .45-.65).

Replacement (W1 shortlist reordered by the score, study weights): .080 against W1 .5415; paired per-query
difference -.427 [-.440, -.413], n 2,749. Cells new / W1: e180 C2 .342 / .840, e180 C3 .072 / .165, np C1
.062 / .917, np C2 .065 / .812, np C3 .045 / .449, pub C1 .123 / .760, pub C2 .121 / .725, pub C3 .096 / .317.
The headline also lacks any popularity term; the same-formula readings are the comparison of likelihoods.

Same formula, A3 shortlist (n 2,210): all | np-pub C2/C3 macro | e180 C2/C3 macro

| score | all | np/pub | e180 |
| --- | --- | --- | --- |
| s0 | .190 | .097 | .335 |
| gf_ll_80 | .432 | .279 | .741 |
| fwd_readout | .462 | .322 | .759 |

Rivals of one source within the truth's formula (s0 / fwd_readout / chance):

| rivals | all | np/pub macro | e180 macro |
| --- | --- | --- | --- |
| database (n 2,197) | .434 / .685 / .085 | .270 / .566 / .083 | .693 / .885 / .055 |
| NP members (n 1,864) | .623 / .792 / .237 | .486 / .721 / .200 | .996 / .998 / .328 |
| generated (n 2,203) | .237 / .515 / .028 | .141 / .381 / .020 | .384 / .816 / .034 |

s0 is below `fwd_readout` against every rival source; the largest gap is against generated rows.
Swap control: own .188, swapped .013, chance .016 (509 same-formula donors: .164 / .012 / .011): at chance
under another spectrum on evaluation lists. Validation's rr_swap .175 is on validation lists and does not
carry over (cause not separated).
Adducts: queries with an [M+H]+ or [M-H]- spectrum (n 1,962) .207 against fwd_readout .499; without (n 248)
.040 against .169.
Cached int8 tier: top 256 keeps the truth for .884 of queries, top 64 .640; reordering only the top 256 gives
the same score.
Corpus-drawn truths: evaluation 9 of 2,212; too few to matter here.
Correction to the trajectory entry above: validation lists hold 512 candidates and training lists 256 (32 was
the scoring slot size). A validation list is up to 64 nearest database isomers, up to a quarter one-edit
generated rows, up to an eighth NP members, the rest uniform isomers. Job 19692 (step-4,846 weights, each
evaluation truth against 31 uniform isomers through the scoring path): rr .416, chance .130, so the scoring
path reproduces the validation regime. Validation sel .735 measures separation from mostly uniform isomers.
Not established: whether the gap to `fwd_readout` is rival distribution in training, fit (5.03M parameters,
about 40 GPU-minutes, loss still falling) or the factorised slot form. Job 19713 splits rival kind from pool;
a reading on training molecules against their near rivals is requested to separate fit from generalisation.

