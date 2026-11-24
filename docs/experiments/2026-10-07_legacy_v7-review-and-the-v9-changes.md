---
date: 2026-10-07
line: legacy
arm: v7-review-and-the-v9-changes
status: completed
result: v7 review: simulated lists easier than real (NP-db share of top 20 0 vs .40-.67; median Tanimoto .23 vs .48); oracle ceilings: same-nest rivals +.153, nest decision +.089; post miscalibrated; v9 changes listed, no run yet
topics: omni, dev-panels
moved_from: ABLATIONS.md line 1256 at b2b89c7b
---
### V7 review and the v9 changes (2026-10-07, analysis and engineering)

A five-agent review of v7 (diagnostics, code audit, data strategy, architecture, systems; outputs in
`data/tmp/v9_{diag,audit,data,arch,sys}/`) and the [v9 plan](docs/history/v9-plan.md) it led to. No run yet.

- **The training lists bind, not the architecture.** v7's simulated lists were an easier task than real ones:

  | | Simulated | Real |
  |---|---|---|
  | NP-database share of the top 20 | 0 | 0.40-0.67 |
  | Median Tanimoto to the truth | 0.23 | 0.48 |
  | Novel-truth share | 0.07-0.10 | 0.43 np, 0.26 pub |

  A simulated novel truth was the hub of its competitors (the generated table holds at most 32 products a
  structure, all of them made from it). Only 3.2k of the 25k COCONUT/LOTUS structures were rank-fold owners.
- **Ceilings (oracle replacements on val_v7).** Same-formula, same-nest rivals hold +0.153, mostly the
  dissimilar ones (Tanimoto below 0.5); near-isomers +0.035. The nest decision +0.089, but no score reaches
  the AUC (0.85 or more) a gain needs; v7's nest AUC is 0.66-0.75. Further fusion of the existing scores:
  -0.0035. The critic's whole value is there by step 500, and checkpoint-to-checkpoint noise is about two
  thirds of it.
- **Audit.** `post` is miscalibrated: its effective critic weight is 6-8 against the fused optimum 0.5. The
  summed score's spread grows with the spectrum count (3 nats at one, 15-20 at five or six) under one set of
  head scales. Real decoys drawn by 1 / (rank + 10) put high-prior decoys in the lists twice as often as
  low ones, so the loss learnt against the prior. The nest's inclusive value over its best 10 differs
  between training lists (20) and evaluation lists (150). No leakage. 2.5% of lists are dropped by the batch
  shape; 30 val truths beyond rank 150 make val slightly optimistic.
- **Systems.** v7 ran at 1.3-2.2 steps/s, loader ceiling about 2.85. `frag_mlp`'s first layer is half the
  step's FLOPs. Peak memory 27.3 GiB.

The v9 changes, each tested on CPU (critic, omni and forward suites: 86 passed):

- **Fold rf2** (`casmi.omni.fold np_fraction=0.5`): 10,712 of 21,425 NP structures and 15% of the rest,
  46,961 in all; the likelihood keeps 216,275. Forward init `runs/forward/v2_rf2` (job 12032, v2's recipe):
  auto-culled at step 4,165, EMA val_ll best -1.449 (v2_rf: -1.400 with 22% more structures), explained
  0.642.
- **Owner weights** `--np-factor 8`: NP 23% of owners, 68% of the weight; effective owners 19.5k.
- **Realistic nests** (`casmi.critic.realism`): first built as importance weights on the draw, then redesigned
  twice; see "Realistic simulated lists" below for the version the runs use.
- **Novel share 0.4 per epoch**; the score divided by n_spec ** beta (beta learned from 0.5); 1-6 spectra in
  the val queries' proportions; the sampled-softmax correction on real lists (Poisson inclusion
  probabilities, within 0.007 of a Monte Carlo of the draw); whole-nest inclusive values.
- **Systems.** `frag_mlp`'s formula block composed with `formula_lin` and its molecule block applied per
  molecule (exact: 2e-6, gradients 5e-5 relative; A/B bench queued as 12037). Final evaluation without the
  full-shortlist streams; gradient statistics every 200 steps. With statistics every 200 and three warmups
  each, v7's capture coordination would have kept the ordinary step eager until step 400: the statistics
  step now also takes the first steps until it is warm.

