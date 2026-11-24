---
date: 2026-11-19
line: legacy
arm: d9-soft-f-continuation-guide-evidence-and-frozen-paired-test
status: legacy
result: soft-F guide preflight passes its gate: held-out concordance .6124 overall, .6222 F-readable, .6182 NP-like (.5843 first all-pairs); paired GPU test priced, unsubmitted here
topics: generation, forward-model
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16783 at b2b89c7b
---
### D9 · Soft F continuation guide evidence and frozen paired test (2026-11-19)

Estimate F-based terminal weights from the original same-query writer archive.
Condition on the observed prefix, shrink the weight to its parent's value, and
shift a legal token logit by the child-minus-parent log weight. Unsupported children
enter an absorbing neutral state. This avoids committing the whole beginning of
one selected molecule. F can reflect structure preferences as well as spectral
information, so the preflight alone is evidence for transfer across emitted
candidates.

Hold out a deterministic quarter of the archived keys. Within held-out original
A-rank quartiles, compare the inferred trajectory score on pairs with different
cached F. Macro concordance is .5843 on 558/564 supported overall, .5905 on 317/322
supported F-readable, and .5864 on 155/157 NP-like. For 98.1% of the readable cases,
at least one D1 spelling reaches a nonneutral learned edge. Its first such
position has median 1.5. These coverage values use known paths. The prior gate
(.55 overall, .52 NP-like, .70 support, .50 coverage) passes. The frozen all-rival
guide uses 118,187 archive keys and 323,328 sparse edges. It shares 200 matching
fresh-restart tape rows with T-D and contains all 564 archive misses. Preflight
used 4.45 CPU-s and .276 GiB process peak. Freeze used 4.61 CPU-s and .378 GiB process
peak. Both use zero GPU. The first freeze invocation stopped at import before
loading data, and the published freeze uses the novel-read holdout builder.

The paired test stages supply 512 draws and at most 32 new F-scored keys per arm.
Primary endpoints are tie-aware reach@25 on all 322 F-readable and all 564, with
the same full formula catalogue and fixed archived writes. Reusing the verified
200 fresh restarts reduces new sampling to 928 query/arm runs. The GPU test is
priced and unsubmitted pending the independent D6 numerical replay.
[Preregistration and costs](data/tmp/denovo_steer_20261119/PREDICTIONS.md) ·
[Per-query preflight](data/tmp/denovo_steer_20261119/preflight.parquet) ·
[Coverage and resources](data/tmp/denovo_steer_20261119/preflight.json) ·
[Guide table](data/tmp/denovo_steer_20261119/guide.parquet) ·
[Guide binding](data/tmp/denovo_steer_20261119/guide.json).

Independent review detected the initial all-pairs versus preregistered high/low F
definition and the missing formula text in the guide. The corrected high/low preflight
gives .6124 overall, .6222 F-readable, and .6182 NP-like at the same support counts.
A readable truth path touches a nonneutral edge past token four on 86.96% of the
322. This remains support on known paths. The revised CPU stages used 4.77 and
4.85 CPU-s and .349 and .405 GiB process peak respectively. The final guide binds
formula text so exact-chemistry keying uses the same original query formula.
[Initial all-pairs receipt](data/tmp/denovo_steer_20261119/all_pair_preflight.json) ·
[Final high/low receipt](data/tmp/denovo_steer_20261119/preflight.json).

