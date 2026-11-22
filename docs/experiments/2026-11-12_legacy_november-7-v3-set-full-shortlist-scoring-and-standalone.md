---
date: 2026-11-12
line: legacy
arm: november-7-v3-set-full-shortlist-scoring-and-standalone
status: legacy
result: v3_set standalone on A3 shortlist worse than fwd-v2 (truth-present RR .3805 vs .3983) but equal-LL mean better (.4169); 654 unsupported decoys over 442 queries, no unsupported truth
topics: forward-model, shortlist
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7560 at b2b89c7b
---
### November 7: v3_set full-shortlist scoring and standalone readout

All eight query-disjoint GPU shards merged successfully (`18262`): exactly 1,371,319 unique
UInt32-qid/String-ik14 keys over 2,749 queries, identical to A3. Raw scoring has 654 unsupported
decoys across 442 queries, no unsupported truth and no wholly unsupported query. Center each
feature within its finite query values and impute only unsupported rows at zero. The exported
`v3_set_only.parquet` / `v3_set_extra.parquet` have finite non-null Float64 features, including
renamed v3_ll/v3_explained and the ensemble's v3_ll_diff; no shortlist column collision.
Nine focused tests and Ruff pass; the coverage policy was independently reviewed.

Standalone scores below are unweighted within-formula expected-tie RR@25 / expected top-1.
All-query readouts count absent truths as zero. The complete-evidence subset excludes queries
with any unsupported row; it is a diagnostic rather than the exported coverage policy.

| scope | n | fwd-v2 RR / top-1 | v3_set RR / top-1 | equal-LL mean RR / top-1 |
|---|---:|---:|---:|---:|
| all queries | 2749 | .320504504 / .234994543 | .306192510 / .215351037 | .335459165 / .248453983 |
| truth present | 2212 | .398312334 / .292043400 | .380525863 / .267631103 | .416897489 / .308770344 |
| complete-evidence truth present | 1887 | .382406190 / .279279279 | .363251559 / .252782194 | .398801091 / .290937997 |
| selected hard panel, full shortlist | 281 | .129735582 / .071174377 | .146045908 / .071174377 | .154593651 / .085409253 |

| truth-present cell | n | fwd-v2 RR / top-1 | v3_set RR / top-1 | equal-LL mean RR / top-1 |
|---|---:|---:|---:|---:|
| np/C1 | 40 | .255797987 / .175000000 | .222048834 / .100000000 | .298605075 / .225000000 |
| pub/C2 | 770 | .281193655 / .176623377 | .261934497 / .150649351 | .302513879 / .193506494 |
| pub/C3 | 429 | .320645471 / .216783217 | .284686169 / .177156177 | .328354000 / .219114219 |
| np/C3 | 95 | .191107337 / .105263158 | .171964751 / .094736842 | .202660785 / .126315789 |

Prediction versus observation: the full-list standalone v3 score is worse than v2 on present
truths (-.017786470 RR), while their simple mean improves +.018585155. On the selected hard
281 queries, the full-list v3 gain is +.016310326; this is not the historical partial-list
.122→.205 assay. Selection on A3 losses and a changed competitor list prevent treating that
older gain as a full-shortlist forecast. The blend suggests complementary ordering on this
substrate, not a fused-system win. PoE swaps/ensemble/gate/all-feature arms remain pending.
This is a checkpoint/scoring-recipe contrast; current-versus-historical scorer calibration
remains a separate condition for attributing a difference specifically to fragment-set attention.

Commands, all through mlq, with `I=0..7`:

```bash
uv run python -m casmi.studies.set_forward --score-shard I --n-shards 8 --workers 8
uv run python -m casmi.studies.set_forward --merge-shards --n-shards 8
```

| shard | wrapper elapsed seconds |
|---|---:|
| 0 | 204.686801 |
| 1 | 169.651247 |
| 2 | 79.808944 |
| 3 | 66.431291 |
| 4 | 77.702121 |
| 5 | 116.637447 |
| 6 | 164.813262 |
| 7 | 107.007137 |

Successful shard timers sum to 986.738249 s (16.45 min), with a 204.686801 s maximum per part.
They include preprocessing/compilation/inference, exclude initial imports/final receipt writing,
and are not GPU-kernel timings or end-to-end queue wall. Charge the earlier monolithic `18142`
900 s timeout separately; it emitted no score export. Shards 0/1 ran as `18194`/`18195`; later
shards ran in exclusive bundles `18260`/`18261`, with source bindings unchanged across parts.
Prepare/merge/audit/export time was 1.257463 s before final JSON writing. Full provenance,
all-query/selected-hard cell tables and raw precision: `data/tmp/refactor_20261106/v3_set_diagnostics.json`
and `v3_set_shards/part_00I_of_008.json` in that directory. No neural training or seed sweep.

Chimera forward production also completed: `uv run python -m casmi.studies.chimera_scores forward
--workers 8`, compiled torch.bfloat16, 142,550 rows / 1,136 queries, 76.961504 receipt seconds.
Receipt: `data/tmp/refactor_20261106/chimera_stage2/forward_00of01.json`. Bundle-supervised child
durations are 65.864185 s inverse / 80.687525 s forward (their process scope differs from the
module timers). Bundle `18261` succeeded within its 840 s inner limit; cached and new neural
tables jointly provide finite coverage of all 143,394 prepared keys. Numerical parity and
readout qualification remain pending.

The additive calibration helper is frozen/reviewed at SHA256
`f9b22bb7461ff2d321f76b142939a796db230d9d95eb047f134b051b571e4dd5`; 13 focused parity/readout
tests pass, including six new tests. This is contract evidence before measured GPU parity.
Its exact planned sequence is:

```bash
uv run python -m casmi.studies.chimera_readout_parity prepare
uv run python -m casmi.studies.chimera_readout dump \
  --candidates data/tmp/refactor_20261106/chimera_readout/calibration/augmented_candidates.parquet
uv run python -m casmi.studies.chimera_readout_parity compare
# heads run only after a passing comparison
uv run python -m casmi.studies.chimera_readout heads
```

Calibration artifacts are written under `data/tmp/refactor_20261106/chimera_readout/calibration/`
(`prepare.json`, `comparison.json`, `compared_rows.parquet`). The dump input will contain
143,490 rows: 143,394 prepared candidates plus 96 calibration rows. The original b09ac12f
producer remains unchanged. Merge/preparation `18274` now also runs parity preparation;
`18280` runs augmented dump → comparison → heads, stopping the GPU track on comparison failure.

Queue scheduling amendment: `18274` is CPU-only max-parallel-runs=2 at priority 14; only the
two v3_add fits `18267`/`18268` move to max-parallel-runs=3 at priority 13 to backfill beside
one unrelated small-memory GPU training job. Thus at most two CASMI heavy CPU fits overlap.
All other PoEs remain at 2 and GPU bundles exclusive at 1; their declarations prevent a third
heavy fit after the external job ends. No external job is modified/preempted. Queued recovery
`18273` is canceled after completed neural work, without discarding scores. These are scheduling
changes, not changes to candidates, fitted recipes, mathematical readouts or selection order.

