---
date: 2026-10-08
line: legacy
arm: v9-d-realism-v4-through-the-critic
status: completed
result: v9_d critic (realism v4 lists): standalone +0.045 (SE .022) vs v7, realism v4 alone +0.028 (SE .014); fused pooled gain +0.0067 (SE .0084), no separation from v7; nothing adopted for stage 2
topics: omni, neural-ranker
moved_from: ABLATIONS.md line 1424 at b2b89c7b
---
### v9_d: realism v4 through the critic (2026-10-08)

`runs/critic/v9_d` (`data/tmp/v9/run_d.sh`): v9's changes with realism v4 pools (templates, far sample) and
the regime weights; 4,000 steps, final EMA weights, resumed at step 1,765 after the evaluation OOMs above.
2.6-3.0 steps/s, 24.3 GiB. In-run, `val_v7` (102 np, 400 pub):

| | v7 | v9_d |
|---|---|---|
| fused, gain over constant, np / pub | +0.019 / +0.026 | +0.032 / +0.026 |
| pooled gain over constant | +0.0225 (0.0082) | +0.0292 (0.0095) |
| standalone np / pub | 0.275 / 0.322 | 0.357 / 0.338 |
| memorisation gap np / pub | 0.44 / 0.29 | 0.31 / 0.31 |
| truth NLL ratio to the forward checkpoint np / pub | 1.048 / 1.020 | 1.064 / 1.037 |
| another query's spectra (np) | 0.014 | 0.023 |

Paired on the production scorer's outputs (`data/tmp/v9/paired.py`, which reproduces v7's fused 0.6974 /
0.6281): standalone **+0.045 (SE 0.022)** pooled (np +0.073, 0.039; pub +0.018, 0.020); fused **+0.0067
(SE 0.0084)** (np +0.013, pub +0.000). Over the run the pooled fused gain went 0.011, 0.014, 0.009 (step
2,000), 0.029.

- Realistic lists make a better critic on its own (about 2 SE), mostly on np C2.
- The fusion barely moves: what the critic newly gets right, the deployed stage-2 score mostly already had.
  The critic's value is its disagreement with stage 2, which the training lists do not target.
- The likelihood view degrades a little more than v7's.

**v9_a** (12111, v3 pools, otherwise the same; resumed at 1,730): pooled fused gain over constant +0.0159
(0.0085), standalone np 0.306 / pub 0.340. Paired (`paired.py`, pooled, SE):

| | standalone | fused |
|---|---|---|
| v9_a - v7 (v9's head, weights and other changes; v3 pools) | +0.017 (0.021) | -0.006 (0.010) |
| **v9_d - v9_a (realism v4 alone)** | **+0.028 (0.014)**, np +0.057 (0.023) | +0.013 (0.008) |
| v9_d - v7 | +0.045 (0.022) | +0.007 (0.008) |

Decision: realism v4 is the part of v9 that helps (2.0 SE standalone, 2.5 on np; 1.5 fused), and is kept.
v9's other changes do not separate from v7. Neither v9 run separates from v7 on the fused decision metric,
so nothing is adopted for stage 2 yet. The next lever is the critic's disagreement with stage 2, not its
standalone accuracy.

