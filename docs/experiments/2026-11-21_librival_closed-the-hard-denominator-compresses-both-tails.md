---
date: 2026-11-21
line: librival
arm: closed-the-hard-denominator-compresses-both-tails
status: completed
result: librival closed: hard-denominator LR - matched LIB np C2 -.0080 [-.0266,+.0089], pub C2 -.0031, e180 C2 +.0013, np C1 -.0113 (fails preservation); hard BF compresses both tails; retain LIB, hand residual to prior2
topics: library-matching, ranker-gbdt
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 28496 at b2b89c7b
---
### 2026-11-21 · librival closed · the hard denominator compresses both tails

Bench v3 dev, HELD_EXCLUDE for the LR learner and ranker fit eligibility, shared exposed W1 upstream
features, five formula folds, 679,638 eligible fit rows and the same 1,371,319-row shortlist at
evaluation. The comparison uses the original matched LIB and masked fits, fixed +2q and canonical
expected RR@25. Intervals are paired 95% over queries.

| Pool/class | n | Matched LIB +2q | Hard LR +2q | Hard LR − LIB [95%] |
|---|---:|---:|---:|---:|
| NP C2 | 113 | .9111 | .9031 | −.0080 [−.0266, +.0089] |
| Public C2 | 779 | .7758 | .7727 | −.0031 [−.0088, +.0029] |
| Enveda-180 C2 | 536 | .8861 | .8874 | +.0013 [−.0031, +.0058] |
| NP C1 | 40 | .9550 | .9437 | −.0113 [−.0375, +.0037] |
| Public C1 | 136 | .7577 | .7763 | +.0187 [−.0005, +.0381] |

Known-only fused NP C2 has the same delta (−.0080). Public and Enveda-180 C2 move −.0029 and
+.0021. Fused all-row C3 moves −.0056 NP, −.0025 public and −.0024 Enveda-180.
Directly against the original LR, NP C2 gains +.0041 [−.0111, +.0235] and NP C1 loses
.0125 [−.0375, .0000]. Raw all-row NP C2 is −.0045 [−.0197, +.0070] against matched LIB.
The hard sampler therefore recovers little of the original fused NP C2 loss and sacrifices C1.

**Stop rule.** Fused NP C2 has a negative point estimate and a lower bound below −.005.
The NP C1 point and lower bound both fail preservation. Retain LIB and close librival.
Top-48 mining changed the BF scale without meaningfully separating the supported NP truth
and rival cohorts. The rest of the observed referenced-rival problem is treated as an
identifiability limit of the tested evidence on this shortlist. The guard-clean measured
near-isomer panel and the fixed NP diagnostic cover different populations. This conclusion
does not rule out better spectral measurements or features. Hand residual candidate
prioritization by prior and provenance to prior2. Share the typed overlap with npchem
and omni-full. The board-matched NP panel did not enter any promotion decision.

**Cost.** The only new ranker arm used 937.06 CPU-s, 3.578 GiB peak anonymous and 3.773 GiB
process RSS. Final paired read 9.63 CPU-s and .799 GiB anonymous. Direct hard-versus-original
pairing .48 CPU-s and .079 GiB anonymous. No GPU. [Paired results](data/tmp/librival_20261121/hard/paired.json) ·
[Direct LR comparison](data/tmp/librival_20261121/hard/prior_lr_pair.json) ·
[Typed Bayes-factor read](data/tmp/librival_20261121/hard/types/rival_types.json).

