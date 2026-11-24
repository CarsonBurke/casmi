---
date: 2026-11-15
line: legacy
arm: one-model-toy-tests-h1-h3-f2-and-rung-1
status: legacy
result: one-model toy ladder: no variant moves sel off .70 (mle .698, d512 .699, kinetics .699, full .701 vs fwd-v2 .701); H1 seed score +.017 +- .008 reach@300, killed; H3 killed; no fixed memory term
topics: toy, omni, forward-model
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11031 at b2b89c7b
---
### One-model toy tests H1-H3, F2, and rung 1 (2026-11-15, lead + agents t-seed/t-kernel/t-template/t-ownref; CPU except job 20584; `data/tmp/onemodel_20261115/`, each with predictions.md written before reading)

Rung 1 (`casmi.e2s.ktrain`, mle arm, fwd-v2 architecture with a fresh trunk, job 20584, `runs/e2s/ktrain/mle/`):
- Sel .698 against fwd-v2 .701; own RR .636 (e180 .893, other .503); swap .075; NLL excess −.006.
- Sel plateaued from step ~6,000 (.703) to 16,400 while training NLL kept falling.
- Memorisation gap (R members − S2) .011 ± .023 nats/spectrum, predicted +.3 to +1.0.
- S2 own RR .882 against fwd-v2 .941 (fwd-v2 trained on the S2 members; this arm did not).
- Reading: at this size the arm neither memorises nor improves. Form against size is split by the d512 arm (job 20602).
- d512 arm (d 512, 12 layers, `runs/e2s/ktrain/mle_d512/`, jobs 20602 -> 20616 -> 20622; killed for GPU idle at step
  9,100, read at 9,000, past rung 1's plateau at ~6,000):
  - Sel at equal steps (d512 / d256): 1,500 .671/.650, 3,000 .694/.686, 4,500 .699/.684, 6,000 .707/.703,
    7,500 .699/.702, 9,000 .699/.702. Paired against fwd-v2: −.001 ± .008.
  - Training NLL at 9,000 .486 against .608; held-out NLL .958 against .980; memorisation gap −.031 ± .024.
  - Predicted sel .72-.75. Failed: twice the width fits the training spectra much better and moves held-out NLL a
    little, but not the ranking. Size is not the limit; the form is (the omni build, not a bigger fwd-v2).
- Kinetics arm (rung 2's head on the same fresh trunk, paired on rung 1's NLL stream and reads, job 20649,
  `runs/e2s/ktrain/kin/`; killed for GPU idle at 15,400, read at 15,000):
  - Sel .699 against .700 at 15,000; paired against fwd-v2 −.002 ± .009. Own RR .634 (e180 .899, other .498) against
    .636 (.893, .503). Swap .071 against .075.
  - Held-out NLL .404 against .980 nats/spectrum (guard excess −.572 ± .018), predicted .05-.3 better.
  - Predicted sel −.02 to +.03, P(gain ≥ .01) ~.35: inside the prediction, at no gain.
  - Resumed to 16,400 (job 20699, no idle kill): sel .696 against mle .698, held-out NLL .408 against .980.
- Omni port check (`runs/omni/ladder/emission-mle`, job 20706: omni's kinetics emission on rung 1's trunk, NLL only,
  rung 2's gate): sel .700 at 16,400 (paired against fwd-v2 −.001 ± .008), held-out NLL .413 against kin's .408;
  within .006 NLL at every matched read (predicted ±.03). The omni emission reproduces rung 2's.
- matching-pair (`runs/omni/ladder/matching-pair`, job 20700; donor-centred matching on the pair emission, alphas
  .3/.1/.03): killed for GPU idle at 7,400 (loader with 2 workers; fixed: span coalescing, 6 workers). Sel .694 at
  6,000 (paired against fwd-v2 −.009 ± .007). The guard held alpha at .03 from 3,000, with ~1 unit a step and each
  unit seen once: the discriminative gradient was a few percent of the total. Not resumed: superseded by omni-full
  (matching as a primary objective, Q and R on).
  - Reading: the kinetics observation model explains a large share of each spectrum that rung 1's head called
    noise, but that share is explained about equally under every same-formula candidate, so the ranking does not move.
    With d512, three changes to the likelihood (size, head form) leave sel at .70: under a likelihood-only objective
    the discrimination between candidates is set by the trunk's fragment states, not by how well the spectrum is
    modelled. The ladder's predicted order (E form first) is now doubtful; the discriminative streams (matching, R)
    are where the evidence says the gain must come from.
- Full arm (rung 1 with the rank stream and the prior head on the fwd-v2 architecture, `runs/e2s/ktrain/full/`,
  jobs 20585 -> 20589 -> 20600 -> 20621 -> 20672; the last resume, from step ~2,600 with the read-ahead loader, ran to
  16,400 with no GPU-idle kill at 43 ms a combined step):
  - Sel .701 against mle .698; paired against fwd-v2 +.003 ± .008, against mle +.000 ± .008. Own RR .641 (e180
    .888, other .514) against .636 (.893, .503). Swap .075 against .075; swap gate ok; e180 rule −.005 ± .010.
  - Predicted sel +.00 to +.04 over mle, P(≥ .02) ~.35: at the bottom of the range.
  - The NLL guard held the rank weight down: alpha .3 to ~1,500, .1 to ~3,000, 0 from ~3,200 to ~11,000, then .1.
    So the rank stream trained at a non-zero weight for about 8,000 of 16,400 steps.
  - The rank CE fits the training lists almost at once: train top-1 is 1.0 in most logged windows from step ~1,600,
    CE .04-1.2, while S1 RR moves ≤ .005. Under rank CE, kgroups lists with mostly spectrum-free negatives
    (4.9 truths with spectra against ~55 rows without) are separable on structure alone, which is C1's measured
    failure (graph counts alone give AUC .69-.75). A candidate-direction CE on raw scores can be fitted without
    the spectrum. The omni matching stream's donor-centred scores are built to remove that route (any f(c) cancels).
  - Reading: on this trunk, at this weight, the discriminative stream fits the training lists and does not transfer.
    This is evidence for the omni objective's C1 construction, not against discriminative training; the omni
    matching arm (ladder step 3) is the test.

H2, a fixed memory term (`t_kernel/`, read*.py/log):
- `ana_wmean` fused with `fwd_readout` gains only on high-literature cells.
- Leave-dataset-out, `ana` alone on e180 falls from .445 to .109: its e180 value is same-dataset siblings.
- Decision: no fixed memory term in the one model.

H3, nearest-analog residual templates (`t_template/`):
- Moves MRR among a seed's products by −.004 ± .006 (n 527; 1-3 atoms +.010 ± .009), against fwd-v2 alone .691 (chance .156). Cosine +.005 ± .002, predicted +.03 to +.05.
- The transferred residual correlates .40 with the truth's own, but sits in rows the edit leaves alone, so it moves every product alike.
- Killed.

F2, own references as evidence (`t_ownref/`):
- Cross-fitted gain +.000 to +.006 per C2/C3 cell; C1 −.01 to −.07.
- Low-cosine library winners sit in deep losses (median 24-306 rows above the truth); shallow-loss winners match at .90.
- Reading: own references only as a calibrated likelihood-ratio term, mainly C1.

H1, spectrum-conditioned seed score (`t_seed/`; 1,145 eval C3 queries, 1.92M (query, seed) pairs, 300 products per set):
- Reach@300, serving s100 / score-extended hu100 / random-reaching ru100:

  | cell | s100 | hu100 | ru100 |
  |---|---|---|---|
  | C3 all | .765 | .783 | .765 |
  | noe180 | .306 | .289 | .275 |
  | pub absent | .562 | .664 | .657 |
  | nopub | .079 | .068 | .059 |

  M4 strict: .299 / .306.
- hu100 − s100 on C3 all: +.017 ± .008 (+.010 ± .009 at equal seed counts). Kill line +.02: killed. Predicted noe180 .38-.45: missed.
- The score does read the spectrum (+.030 ± .006 over a mass-matched swap). But most of the gain is choosing seeds that can reach the formula at all, which random reaching seeds nearly match.
- Serving order already puts the best reaching seed at median rank 1 (top 50 for .87 of queries), against .61 for the score.
- The true cut outscores a random other cut .51 of the time (swap .46). It ranks first only .14-.17 of the time.
- Decision: the generator's seed choice stays analog/serving order. A spectrum-read edit head from query items alone is near chance on cuts, and depth 2 under it is not viable (inference). G moves to the end of the omni ladder; a learned form must beat this handcrafted bound before it is built.
- Bugs found and fixed before any reading: per-seed index, double adduct, empty F-d arm, padded unions, scores file columns.

Design consequences: `docs/history/omni-model-2026-11-15.md`.

