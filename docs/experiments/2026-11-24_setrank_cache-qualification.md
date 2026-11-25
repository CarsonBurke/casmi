---
date: 2026-11-24
line: setrank
arm: cache-qualification
status: completed
topics: neural-ranker, eval-protocol, metric-key, shortcut-leakage
result: "guarded top64 reader/structure oracle np500 .7518/.8113 (500) and H1 .2191/.4334 (154); no W1 family/key fold crossings; writer prior exposes 1,406 W1 keys and processed copies reach three np500 owners. Strict combined fit unavailable."
code: scripts/setrank/qualification.py, src/casmi/setrank_cache.py
scratch: data/tmp/setrank_20261124/
---

## 2026-11-24 · Qualify held-reader caches for the revised fit

The lead requests a five-fold fit on the frozen W1 union and transfer to
H1 and np500 with current readers. Screen the physical reads and splits
before compacting training lists. Preserve the previous archive report
as a diagnostic, since proposal and reader exposure differ across its arms.

- Check the W1 family fold map for identity/family crossings. Count bound
  physical rows in the uk64 and writer caches and count remaining W1
  structure-prior exposures under the shared writer holdout.
- Replay only Omni/Kin2, IsoFormer 1B and the guarded simdata variants
  on the frozen np500 DB panel. Kin2 read a legacy forward config, while
  its model weights start fresh; Omni and 1B use the guarded Kin2 line.
  Record 1B's published tail policy separately from its finite pointwise
  output. Use Kin2 for the blind top-64 proposal.
- Replay the three new guarded simdata readers on the keyed H1 shortlist.
  Use their fixed unweighted score sum for nomination. The physical H1
  shortlist inherits the served proposal path.
- Clean-z guarded simdata scores the truth for fidelity. A candidate-level
  oracle cannot use this artifact. Keep the legacy clean-z oracle diagnostic.

Predictions from the Stage 1, writer and matched forward reads. W1's
stored identity and family groups have no fold crossing. About half its
truths remain eligible in the writer's structure prior. H1 guard-only
fusion is below .20 and the np500 held reader oracle exceeds .68.
Full np500 1B is near .619 and guard-only H1 rearrangement near .145.

Compute. 0 GPU-s. The minimum is one projection and aligned join per
reader, one exact-key fold census, and pairwise structure on at most
41,856 slots. The cached warm four-panel replay read the smaller two
panels in under 20 CPU-s combined. Expect under 0.025 CPU-h and 1.3 GiB
anon. Use cpujob with two CPUs and 4 GiB cap including mmap pages.

Prior reads include [the archived SetRank oracle](2026-11-24_setrank_archived-oracle.md),
the IsoFormer Stage 1 record on gemini-lead (4b5b3a8a),
[writer lossless](2026-11-23_writer_lossless-evidence-encoder.md),
[the matched simdata read](2026-11-24_simdata_matched-forward-read.md)
and the 2026-11-20 Omni held S1 and Kin2 record.

### 2026-11-24 · Updated read registration

Job 24938 reproduced .6188 for 1B on np500, and H1 guarded-only fusion
.1561. Its np500 loader joined the complete matched roster through a
reader wrapper that also projected historical scores before appending
the qualified columns. The revised loader projects eligible sources
directly and records S1-P as an exact-role-held comparison outside the
series-qualified oracle. The W1 inventory also counts exact overlaps
with transfer-panel truth keys. Expect unchanged qualified headline
metrics, 0 GPU-s, under .025 CPU-h and 1.3 GiB anon. Reuse the 4-GiB cap.

### 2026-11-24 · Read

| Panel | Current qualified score inputs | Nomination recall | Fixed fusion | Top-64 reader oracle | Top-64 with structural choices |
|---|---|---:|---:|---:|---:|
| np500, n=500 | guarded Omni/Kin2, IsoFormer 1B, simdata | .9460 | .6002 | .7518 | .8113 |
| H1, n=154 | guarded simdata | .6429 | .1561 | .2191 | .4334 |
| W1, n=2,750 | common combined fit unavailable | | | | |
| clean-z, n=688 | candidate-level fully guarded cache unavailable | | | | |

All scores use expected-tie MRR@25 over unique metric keys, with missing
truths included in the denominator. On the full np500 DB roster,
frozen 1B is .6188 and the fixed Kin2 plus .5 standardized 1B policy is
.6193. S1-P is .5383 and passes the exact measured fit and selection
checks. It has a separate family protocol, so it stays outside the
series-qualified oracle. The H1 read retains the inherited served
proposal pool, so its structural choices can depend on that proposal.
H1's three guarded readers sum to .1561 and a fixed structural mixture
gives .1757. The original H1 read includes additional, differently
exposed archives.

The W1 fold map has 279, 955, 280, 954 and 282 queries, with no exact-key
or registered family crossings. There are zero exact W1 truth overlaps
with the 154 H1, 500 np500 and 688 clean-z keys. Series links beyond
exact identities still need a shared family witness for transfer.

- Archived uk64 has 174,499 finite rows. It used different comparative
  contexts across the truth-formula split, with full Omni EMA 2822
  for W1 nominations and rung-2 control EMA 16400 for W1-rest.
  Job 24946 measured 101 stale packed W1 queries. The current roster
  recovers all keyed rows using consistent current acquisitions.
- Each writer has 1,366,641 finite W1 q values. Of the prior's appended
  evaluation keys, 1,406 remain eligible after the writer's holdout.
  Every np500 target key is in the exact embargo. The writer's training
  store still admits eight scans linked to three np500 owners by the
  NP-series processed-copy audit. The scored release scan 1249253
  on qid 624 has an admitted training copy, release scan 2507577,
  with cosine .999295. The shared legacy forward synthetic teacher
  has incomplete lineage for these panels.
- Ancestral Omni/Kin2 candidate lists include four H1 keys, including
  two in active ranking groups. H1's guarded simdata fit excludes the
  H1 truths from fit and candidate roles. The H1 served Omni reader
  and the partial writer exports stay in the archive diagnostic.
- Stage 2's lists_s2.parquet holds training candidates. Analog-ctx's
  donor and localization outputs hold reference evidence. Their
  certified score exports are pending. The cache loader binds
  physical sites and acquisitions to per-reader source receipts for
  fit, initialization, checkpoint selection, synthetic teachers and
  acquisition copies. Five-fold preparation vetoes calibration,
  outer and external truth keys even as training rivals.

Jobs 24938 and 24965 ran on CPU. The final combined replay and test
job used 1.27 GiB measured anon and 3.80 GiB with page cache. The final
suite passed 19 tests. No SetRank weights or calibrator were fitted.
[Qualification receipt](../../data/tmp/setrank_20261124/cache-qualification.json)
