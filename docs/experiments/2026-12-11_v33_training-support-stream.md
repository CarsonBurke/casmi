---
date: 2026-12-11
line: v33
arm: training-support-stream
status: completed
topics: speed, training-recipe, shortcut-leakage
result: "84 synthetic CPU checks passed. Vanilla, control and augmented each wrote and hashed one eligible shard once, with zero output loads and zero wholly blocked writes. No timed full export."
---

## 2026-12-11: training-support-stream (v33)

### 2026-12-11 · Single-pass packing checks

[Training export](2026-12-11_v33_training-slates.md) verified the original fold-1 masks and [acquisitions](2026-12-11_v33_augment-acquisitions.md) established a 121-owner fit quarantine. The current guarded pack writes and hashes every nonempty shard, then _restrict_fit hashes and loads each newly written file, deletes fully excluded shards and rewrites and rehashes mixed shards. The ledger and manifest also get a second read and write. Separate acquisition launchers choose the serving code relative to either the current directory or the launcher's checkout and enforce different pre-publication checks.

Keep complete source, scan, alias and issued-slot verification. Apply fit eligibility once per validated shard before serialization and retain all owners in accounting. Require one output write and one manifest hash per retained shard, zero output loads, zero writes for wholly excluded shards, and unchanged eligible order, targets, source identities, roster, mixed-shard binding and empty support. A bad row from an excluded owner must still stop publication. Use the same export and pre-publication checks for signed baseline, coverage, declared-only and acquisition-pair launchers. Exercise with tiny synthetic CPU fixtures only. No evaluation inputs, full exports, GPU, persistent data or quality claim. Via cpujob expect ~10–31 CPU-s (.009 CPU-h), ~1 GiB RSS against a ~4 CPU-s and .6 GiB import floor. Budget 3G, two CPUs, 81s for targeted tests including the signed training loader and negative examples.

### 2026-12-11 · First fixture pass and report binding

CPU job 36597 passed 84 tests in eight files, including a mixed-shard binding check and independent trainer admission. It used 0.63 GB peak anonymous memory and 0.64 GB resident of 3 GB. The floor estimate was close. The common gate still read the census report a second time after verification. Return both verified inputs to the pack stage, require a versioned assembly receipt whose ordered digests agree with its roster before publication, and inject a changed truth on the blocked row. Expect the same fixture counts and refusal of the tamper cases. Repeat the same isolated CPU suite, ~10–23 CPU-s (.0064 CPU-h) against the same import floor, ~0.64 GB resident. Use two CPUs and 1280M allowing for observed 0.90 GB including page cache. Limit 42 s against the observed 19 s job. No GPU.

### 2026-12-11 · Verified fit boundary

CPU job 36627 passed all 84 tests again (16.27 s pytest, 0.62 GB peak anonymous, 0.63 GB resident, 0.77 GB including page cache under 1.25 GB). Eight synthetic files cover training slates, acquisition augmentation, trainer admission, coverage, precursor policy, A1 context, profiling and fresh observations. The shared launcher uses its own checkout for the replay code. Wrong Spec2FP policy, fallback, reordered receipt digests and missing assembly mode all abort before publication on the three entry paths. Full file hashes remain checked before deserialization at pack time.

Each instrumented vanilla, control and augmented fixture has four owners, two nonempty bags, one eligible miss and one excluded hit. The retained output serialized and hashed once. The excluded output was never written. No output shard was loaded during packing. The all-owner ledger still records seven candidates. Separate checks verified mixed-shard cache identity, hit position and ledger hash. A changed slot or truth on an excluded owner and a wholly excluded fit both failed. Standard shared-cache exports at a custom output root now use the same quarantine and scan-library checks as named arms.

For N nonempty incoming shards, M mixed and E wholly excluded, the old fit step emitted N+M serializations and 2N+M file hashes, and deserialized N freshly written shards. The new writer emits N−E serializations and hashes and makes zero such deserializations. Input verification, input deserialization and independent trainer checks still run. This counts removed work only. The experiment measures neither total elapsed savings on production inputs nor any ranking effect. No live data access, GPU reservation, new store or change to deployment scoring.
