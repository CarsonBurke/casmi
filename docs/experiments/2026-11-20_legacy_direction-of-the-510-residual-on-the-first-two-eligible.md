---
date: 2026-11-20
line: legacy
arm: direction-of-the-510-residual-on-the-first-two-eligible
status: legacy
result: q-free analog residual on first two slots, 892 C2 queries: promoted 44 truths, demoted 271, dRR -.09252 [-.13547,-.05371], directional AUROC .464; fails as a first-place preference
topics: decision-layer-2q, analogs
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18386 at b2b89c7b
---
### Direction of the .510 residual on the first two eligible slots (2026-11-20)

The q-free analog residual from 22019 changed the first identity on 2/2,750 released rosters under its trained anchor. A prespecified diagnostic compared its raw residuals on eligible first/second pairs while holding subsequent slots fixed. On 892 positive-weight C2 queries it promoted 44 truths and demoted 271 across 393 swaps, ΔRR −.09252 [−.13547,−.05371]. Its directional AUROC on eligible C2 cases with truth in the first two positions was .464. Removing the fixed rank margin therefore failed to recover a useful first-place preference on these folds. [Registered diagnostic and fixed scorer](data/tmp/toys_20261119/astra/challenge_c2_510/placement/residual/FIRST_TWO_PREDICTIONS.md) · [Exact results](data/tmp/toys_20261119/astra/challenge_c2_510/placement/residual/first_two_summary.tsv)

