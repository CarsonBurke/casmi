---
idea: forward-checkpoint-ensembles
title: Average complementary Forward checkpoint likelihoods
status: open
since: 2026-11-28
pitch: Pool the likelihoods of independently trained Forward checkpoints to cancel estimation error at exact-key decisions.
---

# Average complementary Forward checkpoint likelihoods

## Claim

On one spectrum and one physical candidate list, checkpoints make different errors even under a common molecular fragmentation law. Pool their candidate likelihoods before comparing keys. The pool can yield a better estimate than the strongest individual model. Test whether the improvement survives the incumbent's Forward-dependent decisions and preserves the value of the emitted score across acquisition regimes.

## Attempts

### 2026-11-28: Four overlapping V4 complements plus stock

A fixed arithmetic mean of five log-likelihood vectors gains +.02485 [.01194,.03794] on 1,181 locked W1 same-formula owners. The held-family subset gains +.01629 [.00341,.02882]. T4 inference is five model passes. External checkpoint scores and issued composition effects remain unmeasured. [Exact W1 read](../experiments/2026-11-28_ideate-system_forward-checkpoint-ensemble.md)

Failure locus: none

### 2026-11-28: H1 and NP500 transfer of the fixed five

The five-member pool gives competitive H1 +.00073 [−.04037,+.04187] and NP500 K128 +.02854 [+.01200,+.04512], while passing the official NP500 K64 permutation gates at .09736 MRR and .18945 rho. The four-member variant loses .01365 H1. No independent full-data member tapes were available for replacement. [Transfer result](../experiments/2026-11-28_ideate-system_forward-ensemble-transfer.md)

Failure locus: none

### 2026-11-28: Handoff to the v8.1 residual channel

The five-member external feature tapes are signed on H1 and NP500, including official K64 SwapGuard controls. Only 8.98% of the valid v2 W1 Stage-2 shelf overlaps the old literal Forward study. Selection into that study depended on the truth formula, so it cannot provide a sparse feature. The full v2 W1 replay requires 16.87M candidate-acquisition terms across five passes. [Tape handoff](../experiments/2026-11-28_ideate-system_forward-ensemble-v2-handoff.md)

Failure locus: data. A clean full-shelf score matrix must replace label-conditioned cache support before residual training.

### 2026-11-28: v8.1 feature and serving contract

The two scalar feature columns are available on the signed K128 and fixed K64 slates. Full matched W1/H1/NP500 shelf inference would cost 30.75M candidate-acquisition terms across five Forward passes. The legacy readout depends on per-peak densities that the scalar archive does not retain. T4 projects 39 ms/candidate on the small live fixture and 178–267 ms on the heavy H1 fixture. [v8.1 feasibility and file contract](../experiments/2026-11-28_ideate-system_forward-ensemble-v81-contract.md)

Failure locus: inputs. The desired third channel needs an explicitly defined and validated per-peak treatment. Full-shelf two-channel coverage needs a new scoring run.

### 2026-11-29: Selective inference by the stock margin

Score the full shelf only for owners with the smallest per-acquisition stock top-two key gap, up to half of equivalent Forward workload. This retains 87% of the measurable W1 gain and 74% on whole NP500 K128, where the gated arm gains +.02000 [.00660,.03350]. Whole H1 is +.01301 [−.00576,.03334]. The same budget on large stock margins gives +.00319 W1 and +.00712 NP500. The model work is about three pass equivalents, versus five when all queries use every checkpoint. [Signed selective replay](../experiments/2026-11-29_ideate-system_forward-margin-serve.md)

Failure locus: none. Gate the proposed operating point on exact native composition and both SwapGuard views before serving.

### 2026-11-29: Official SwapGuard at the selective operating point

Half-work low-gap routing keeps .02002 [.00633,.03391] of the full K64 right gain .02703. It passes the wrong-view cap at .09741 and the median Spearman cap at .22141. Median rho is above both stock .20140 and fixed-five .18945, and the wrong MRR is close to its .100 cap. [Signed guard](../experiments/2026-11-29_ideate-system_forward-margin-swapguard.md)

Failure locus: none. Held v8 composition remains decisive.

### 2026-11-29: Two v8 futility lanes actually scored

Two signed tapes cover 50,184 top-64 rows from 391,756 v2 slate rows, using a held-family parent to make the W1 mask. All selected scores are finite and all off-mask scalar values are null. Shared packing plus five model calls require 305.20 s aggregate on the 5090 and peak at 1.98 GiB PyTorch reserve. The preceding full-shelf proposal would have mismatched the candidate coverage at serve. The interim in-sample parent mask was replaced before inference. [Two-lane score contract](../experiments/2026-11-28_ideate-system_forward-ensemble-full-v2.md)

Failure locus: none. Kaggle-v8 owns the issued and shelf futility read.

### 2026-11-29: Top-N query and top-K candidate work allocation

No cell reaches the W1 80%-at-1,500-seconds objective. Served-parent selection retains at most 9.5% W1 and 15.8% NP500 with certified archive overlap. Complete-archive stock selection retains 58.2% W1 at 966–1,403 projected T4 seconds and 99.0% NP500 at 640–957 seconds. These are panel-specific score-only results. The stock-statistics student retains 5.3% W1 and 7.9% NP500. [Allocation grid](../experiments/2026-11-29_ideate-system_forward-value-of-information.md)

Failure locus: comparison. Partial overlap blocks a native release inference, and the fully scored W1 archive still misses the retention threshold.

### 2026-11-29: Held K64 composition meets the futility bound

On W1 lanes 0 and 2 the ensemble's shelf increment over the native residual is −.00040 [−.00401,+.00327]. Its writer-aware increment over v7-fix OOF is −.00003 [−.00648,+.00659]. Both upper endpoints fall below +.01. Close this residual arm after two lanes. [Paired composition read](../experiments/2026-11-28_ideate-system_forward-ensemble-full-v2.md)

Failure locus: comparison. Standalone gains had little incremental value in this held K64 composition.
