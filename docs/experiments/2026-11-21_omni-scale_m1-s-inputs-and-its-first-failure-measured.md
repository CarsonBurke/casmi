---
date: 2026-11-21
line: omni-scale
arm: m1-s-inputs-and-its-first-failure-measured
status: legacy
result: m1 lists r0 built (1.02M rows, generated mass .430); first m1 run failed in 41 s on prepare's uncounted edges (4.05M instances missing); fixed bf5914a, edge counts now stamped with rows id
topics: omni, training-recipe, compute-infra
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22878 at b2b89c7b
---
### 2026-11-21 · omni-scale: m1's inputs (lists r0, prepare) and its first failure · measured

**lists r0 (CPU, 138 s, anonymous peak 3.8 GiB).** 1.02M rows over
18,418 groups (`data/e2s/kmine/lists_r0.parquet`). Generated rows carry
.430 of the weighted negatives (target .43); truths drawn .347. The
drawn-flag AUC is .458 weighted, so the lists don't sort drawn rows by
margin. The CPU `plan` stage fits 2,827 steps (omni-kin2: 2,822).

**prepare (job 22560, 181 s, anonymous 4.3 GiB).** It counted 10.86M
instances in 72 s (about 150k/s) into `edges_m1.npz`.

**m1 failed in 41 s (job 22561)** with "an instance without a counted
edge total". The cause was prepare's plan scope: it drew the epochs from
the groups loaded *without* the held-out exclusion, and counted only the
units' instances, not the solo members'. So the count missed instances
the run's own epochs read. Fixed in bf5914a: `train.training_lists` is
the one loader of the run's groups and lists, used by `inputs`, `plan` and
`prepare`, and `data.epoch_keys` covers units and solos together (test).
The corrected scope found 4,045,551 of 27.9M instances missing over
`edges_m1`. A delta prepare (job 22566) counted them in 31 s, 138 s
wall, into `edges_m1b.npz`. m1 then started from that count (job 22567).

**Hardening that followed (3dcff6f, e4dabf6, 2aecf47).**
- Edge counts now record their store's rows id, and training refuses a
  count made over other row ids. Both kmine counts were made after the
  reorder, and their records were stamped with it (f38457cb).
- `mine reorder` re-rows every row-keyed file the store owns (lists,
  edge counts), not just the pool and the universe, and never writes
  through links into kgroups.
- It resumes after a crash at any point. A table's re-rowing is
  journaled, so it is never applied twice.
- It refuses a table at an unexpected rows id, or a degraded (linked)
  one, before it touches the store.


### 2026-11-22 · kmine's packed records deleted (disk cleanup, lead-approved); how to regenerate them
`data/e2s/kmine/packed` (106G: kgroups' records reflinked, plus 2,767,813 appended pool negatives) was deleted. So
was its profiling copy `data/tmp/omniscale_20261120/kmine_prof`, which shared most of its blocks.
- **Kept in `data/e2s/kmine`** (1.4G): every manifest and every product m1 trained on.
  - `lists_r0.*` is kept because today's `mine lists` refuses this store (its generated stratum is reach's at a
    fixed .43), so these lists can't be redrawn.
  - Also kept: `edges_m1.npz`, `edges_m1b.npz`, `order.npy`, `pool.parquet`, `universe.parquet`, `store.json`
    (rows id f38457cbed104d90bf9413ab14fee55a) and `build.json`.
- **Not regenerable from kmine2.** kmine2 is its own draw over kgroups (m2draw: 2,216,759 appended, rows id
  cdb32b25), not a superset of kmine.
- **The inputs that rebuild it are kept:** the draw `data/tmp/omniscale_20261120/mine3` (258M), kgroups, and the
  molstore.
- **To regenerate.** CPU via cpujob; store12 took 15.4 min at a 4.2G anon peak.
  ```
  python -m casmi.omni.mine store --out data/tmp/omniscale_20261120/mine3 --store <new dir> --groups data/e2s/kgroups --workers 8
  ```
  - Today's `store` writes group order directly; that is what `mine reorder` gave kmine.
  - Check that the new `store.json` rows id equals f38457cb before moving its `packed/` into `data/e2s/kmine`.
  - `evaluate score` and `ktrain prepare` refuse a mismatched rows id.
  - Not yet run, so this recipe is unverified.
