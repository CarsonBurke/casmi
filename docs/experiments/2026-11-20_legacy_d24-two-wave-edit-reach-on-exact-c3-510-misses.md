---
date: 2026-11-20
line: legacy
arm: d24-two-wave-edit-reach-on-exact-c3-510-misses
status: legacy
result: edits reach 22 of 96 far C3 truths (union with c2 29, c2 alone 12; 17 edit-only) at 512 keys; first 16 keys capture .011440 of .013595 native weight; no .510 issuance result, +.005 gate unresolved
topics: editsearch-guided, c3-absent-truth, generation
parent: Frozen-f0 checkout-only merge
moved_from: ABLATIONS.md line 17938 at b2b89c7b
---
### D24 · Two-wave edit reach on exact C3 .510 misses (2026-11-20)

Evaluated the 138 historical C3 truths absent from the full .510 order,
including 96 with nearest-library Tanimoto below .7. The trusted adapter
bound 2,180 admissible parents from masked native .510 stock and measured
spectral analogs. It found no exact truth-key aliases among the returned
donors or .510 stock. The frozen substituent statistics already exclude
split-held-out keys and this cell's split identities match its competition
keys. Both arms use the stored blind W1 first formula. The edit search
spends at most 256 attempted substitutions in each of two rate-ordered
waves. At most 16 initial parents and two continuation parents enter the
waves. The c2 control is the retained archive from 512 raw samples.
The budget curve counts distinct novel competition keys, not the original
writer's lexical trajectory order.

| Cohort | Novel key budget | Edits | c2 | Both | Union | Edit-only |
|---|---:|---:|---:|---:|---:|---:|
| Far 96 | 16 | 12 | 1 | 0 | 13 | 12 |
| Far 96 | 32 | 14 | 5 | 0 | 19 | 14 |
| Far 96 | 128 | 21 | 12 | 5 | 28 | 16 |
| Far 96 | 512 | 22 | 12 | 5 | 29 | 17 |
| All 138 | 16 | 24 | 1 | 0 | 25 | 24 |
| All 138 | 32 | 27 | 5 | 0 | 32 | 27 |
| All 138 | 128 | 35 | 12 | 5 | 42 | 30 |
| All 138 | 512 | 37 | 12 | 5 | 44 | 32 |

Of the 17 far edit-only catches, 8 are public and 9 E180. No NP catch.
All 8 public catches carry native weight, totalling .013595 on the full
judge. The first 16 novel edit keys already capture .011440 of that
native weight. Among the 77 formula-matched far cases the union reaches 29. The 19
mismatches produce zero hits. On all 138, the union catches 44/109 with
a matching formula and 0/29 with a mismatch. Edits alone beat the planned
far reach range of 4–13. More of the weighted coverage is concentrated in
the first 16 than the uniform counts suggest.

The native F0 cache contains full exact drawing/acquisition scores for
287 of 39,396 edit pairs. All 287 competition keys overlap the archived
writer. The 17 new far truths have no complete exact F0 read. The
independent F0 comparison against masked W1 stock reproduces the
archive's nine top-25 hits and +.002103 gross native RR. When allowing
unread candidate scores, far edit-only gross lies in [0, .013595] and
union gross in [0, .015698]. The bound uses native full-judge weights.
A .005 gross gain from the new far truths alone needs .368 conditional
weighted mean RR even before displacement. None of these intervals is
an actual .510 issuer result. The source cohorts contain only .510
misses, so there are no incumbent truths to displace within them.
Effects on present truths elsewhere were unmeasured. The +.005 net
gate remains unresolved and no GPU job followed.

The cold proposal pass retained all 39,396 edit keys after ~0.20
CPU-h and reached 2.57 GiB process RSS in a live check. Competition-key
certification took most of the CPU time. The process completed generation
then hit a Float32/Float64 append error in the F0 union, so it has no
completed scope receipt. The recovery aggregated cached views in FP64
and reused the sealed emitted keys. It used 1.80 scoped CPU-s, 1.65 GiB
process RSS and .66 GiB anonymous, with no chemistry or GPU. The RSS
overage was substantially larger than the anonymous-memory overage,
consistent with mapped cache pages. Sent the decision and the uncached
F0 limitation to lead 4f18eae8.
[Predictions](data/tmp/denovo_edit_miss_20261120/PREDICTIONS.md) ·
[Curve by source and formula](data/tmp/denovo_edit_miss_20261120/curve.tsv) ·
[Score and bindings](data/tmp/denovo_edit_miss_20261120/result.json).

