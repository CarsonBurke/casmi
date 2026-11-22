---
date: 2026-11-09
line: legacy
arm: lead-takeover-temporal-reach-of-new-natural-products
status: legacy
result: temporal reach: for NPs first reported >=2017, one-edit reach from pre-2017 seeds is .240 NP-seed strict vs control .490, none-reachable .725 vs .446 (predicted .40 vs .65); offline probe stand-ins; fork-and-fuse of public ensemble dropped
topics: catalogue-prior, generation, board-probes
moved_from: ABLATIONS.md line 9515 at b2b89c7b
---
## 2026-11-09: lead takeover: temporal reach of new natural products, partition probes, fork-and-fuse dropped

Code: `src/casmi/studies/temporal_reach.py` (job 19211, CPU, 12 min, peak RSS main 1.2 GiB), `data/tmp/lead_20261109/probe_sim.py` (job 19209). Outputs: `data/tmp/lead_20261109/{temporal/y2017,probe_sim.parquet}`.

**Temporal reach.** Question: of NP structures first reported in 2017 or later, how many are one edit of the served edit vocabulary away from a structure known before 2017? Target = first dated reference >= 2017 and no CID <= 125M (13,472); control = known before the cut (26,939); 3,000 sampled each; seeds restricted to structures known at the cut (strict) or to any database row (loose). Two steps not run (did not fit 15 min).

| group | world | NP seed | PubChem-only seed | none |
|---|---|---|---|---|
| control | strict | .490 | .064 | .446 |
| target | strict | .240 | .035 | .725 |
| control | loose | .507 | .082 | .411 |
| target | loose | .264 | .060 | .675 |

- Predicted before the run: control strict about .65, target strict about .40, target loose about .50. All three were too high; target reach is half the control's.
- A new NP has a median of 1 seed (mean 1.9). Leading edits for targets: attach/move hydroxyl (309/182), attach/move methyl (196/127), oxidise C-C (72), acetyl (63), methoxy (59).
- So the one-edit generator's recall ceiling on newly reported NPs is about .28 to .33 before any ranking. Not measured: two-step reach, reach by scaffold-level recombination, whether the hidden class 3 resembles post-2017 NPs.
- The job's printed "strict" table was wrong (column collision with the sample's own `strict` flag; fixed). The strict rows above are recomputed from `reach.parquet`.

**Offline stand-in for two LB probes** (served W1 ranking `data/eval_v2g/ranked_v3frag_g_s2.parquet`, MRR@25). `known_first` moves generated rows below all database rows; `pconly_last` moves rows that are in PubChem and in no NP database or library below all others; `novel_first` is W0.

| pool, class | n | w1 | known_first | novel_first | pconly_last |
|---|---|---|---|---|---|
| e180 C2 | 536 | .840 | .864 | .004 | .004 |
| e180 C3 | 464 | .165 | .000 | .202 | .182 |
| np C1 | 40 | .920 | .922 | .185 | .925 |
| np C2 | 113 | .822 | .851 | .126 | .836 |
| np C3 | 97 | .449 | .000 | .734 | .485 |
| pub C1 | 136 | .767 | .784 | .048 | .776 |
| pub C2 | 778 | .747 | .764 | .025 | .756 |
| pub C3 | 585 | .317 | .000 | .509 | .357 |

- Generated rows cost database truths .02 to .03 and earn all of C3. Median query: 13,050 candidates, 3,750 generated, 7,331 PubChem-only.
- W0 scored .074 on the LB. With database truths at about .05 under `novel_first` and generated-found truths at about .6, that puts the hidden share of truths our generator finds near .07 (rough; both rates are offline).

**LB predictions, written before submitting** (W1 = .484; kernels `marvintmb/casmi-submit-v10-{known-first,pconly-last}` v1, W1 assets with only the mode changed):

- `known-first`: .469, range .455 to .485. Reading: LB - .484 = +.02 x (database-truth share) - (W1's MRR mass on generated truths). Below .455 means generation earns more than .04 today; above .484 means it earns nothing.
- `pconly-last`: .38, range .25 to .45. Reading: hidden share of PubChem-only truths is about (.496 - LB) / .75. This is the population e180 C2 stands for.

**Fork-and-fuse of the public ensemble is dropped.** Host ruling (forum): every weight and intermediate needs its training or generation code and permitted data, including weights shared by other competitors; non-reproducible submissions can be removed regardless of rank. The public .477 to .484 notebooks sit on intermediates without that. Ideas that are rebuildable are ported instead: metric-identity dedup of the 25 slots, rank-2 hedged insertion, gated rank-1 moves. Report: `data/tmp/public_nb_20261109/REPORT.md`.

