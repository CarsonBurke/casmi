---
date: 2026-11-28
line: ranker-union
arm: incumbent-shelf-replay
status: completed
result: "Exact 119-feature Stage2-v5.3 replay reproduces all 1,713 W1 disjoint RRs. On 50,114 exact common metric keys, incumbent .61609 vs fixed .40250 chemistry, delta +.21359 [.17840,.24808]. On 19,799 literal common drawings, incumbent .50775 vs fixed .36596, delta +.14179 [.11223,.17292]. All 384 archived C3 truth drawings are legally generated."
topics: eval-protocol, ranker-gbdt, shortlist, metric-key, c3-absent-truth
code: scripts/specworld/read_union_incumbent.py
scratch: data/tmp/ranker_union_20261128/incumbent-shelf-replay/
parent: 2026-11-28_ranker-union_matched-formula-stack.md
---

## 2026-11-28 · Before the refit

The [v5.3 report](2026-11-27_gemini_stage2-v5-refit.md) publishes
the .63792 W1 donor-disjoint full-shelf point from job 27745.
The [matched v6 control](2026-11-27_stage2-v6_consensus-tcv8b.md)
reproduced it and retained its per-query RR. Neither source wrote
the capped-prior candidate logits. The v6 control's candidate tape
is the independent swap-clean noprov K128 arm.

Reproduce the exact 1,713 queries and expected tie RR@25, compare
separately under the .16/.45/.39 class mix and the six-cell
kaggle-v8 chemistry weights, and check the old shelf's C3 key
provenance against the same 739 signed masks used to construct the
catalogue-only append. The archive audit was already in hand when
this refit was registered. Predict the single capped-prior W1
5-fold refit reproduces every archived reciprocal rank. Reuse
published archived Stage 2 engine values and feature assembly.
Use the original 300 rounds, capped-prior feature recipe, .04 LR,
80 minimum child samples, .45 non-NP copies and .50 Writer dropout.
Only fit the W1 donor-disjoint full-shelf arm. Preserve the archive
and write the new score tape only after exact RR parity.

Project archived logits separately onto the shared metric-key and
verified literal-drawing subsets of frozen Top3 + legacy K128 append.
The candidate-limited comparison will read the original full-shelf
normalization and positive provenance on shared rows. Fresh
Stage2-v5.3 predictions on the complete append require serving
features for unmatched rows and within-query feature recomputation.

Prediction for the replay: 450–1,000 CPU-s, floor about 330 CPU-s
for the five histogram fits plus cached feature assembly. Predict
4–6 GiB peak anonymous, lower bound about 2.8 GiB for augmented
dense and binned learner state and immutable input ledgers. Use
four CPUs, an 8.5G cap and an eight-minute attempt including shared
host variance. Zero GPU. The lightweight archived RR and coverage
read uses at most 20 CPU-s and 0.9 GiB anon. H2 stays sealed.

## 2026-11-28 · Signed archival read and replay admission correction

The adjacent v6 control on the original W1 disjoint shelf reproduces
the .63792 result and retains a 1,713-row reciprocal-rank tape.
The W1-disjoint family partitions are one-to-one with the signed
matched-formula read, with 1,460 families. The intervals below use
the same 5,000 family resamples. Retain the full chemistry reference
cell masses and normalize the disjoint subset within each cell.

| W1 incumbent full shelf | MRR@25 | 95% interval |
| --- | ---: | ---: |
| Plain | .63792 | [.61354, .66236] |
| Class mix | .64052 | [.61662, .66441] |
| Chemistry | .80782 | [.78174, .83279] |

C1, C2 and C3 means are .70958/.85883/.36029 across 67/907/739
queries. The exact C3 mask joins 384 old truth drawings on 323
queries. All have generated or guided provenance and no catalogue
or library membership. The 317 positive C3 reciprocal ranks are
on those admitted generated keys. The catalogue-only append has
zero matches to the 739 masked keys. Of its 244,542 candidates,
50,114 share exact historical shelf keys across 1,704 queries.
Those rows cover 848 of the append's 851 truths. The added lane
shares 6,983 of 40,809 rows and all 73 added truths. This is
metric-key coverage. Existing capped-prior logits are unavailable.
The archived swap-clean noprov K128 candidate tape shares 20,193
append keys and 802 truths and measures a distinct model.

CPU 28963 stopped before fitting because the original W1 acquisition
receipt used the earlier Btrfs device ID. Reopen with the existing
boot-local Forward Cascade device rebind, which preserves the rest
of each raw file stamp. The failed attempt used 10 wall seconds at
1.28 GiB peak anon. The replay budget is unchanged.

[Archive receipt](../../data/tmp/ranker_union_20261128/incumbent-shelf-replay/archive/manifest.json).

## 2026-11-28 · Exact incumbent replay

CPU 28964 used 907.67 scoped CPU-s and 261 wall seconds, with
6.10 GiB reported anon peak. It reused the archived five family
folds and reproduced every one of the 1,713 archived reciprocal
ranks, with max absolute difference zero, on the 853,685-row
shelf. The candidate tape has all 119-feature capped-prior logits.

Compare the Physics/Forward fixed blend and the incumbent on
identical rows. Recompute the blend's query z-scores on each
intersection. Retain the incumbent's original full-shelf
feature geometry. Best archived score per metric key counts.
A separate positive witness requires identical literal SMILES
through the signed historic K128 drawings.

| Common support | Rows / truth queries | Weight | Incumbent | Fixed | Fixed minus incumbent, 95% CI |
| --- | ---: | --- | ---: | ---: | ---: |
| Metric key | 50,114 / 848 | Plain | .44834 | .36438 | −.08396 [−.09703, −.07172] |
| Metric key | 50,114 / 848 | Class mix | .46833 | .37406 | −.09427 [−.11033, −.07861] |
| Metric key | 50,114 / 848 | Chemistry | .61609 | .40250 | −.21359 [−.24808, −.17840] |
| Literal drawing | 19,799 / 772 | Plain | .41792 | .35818 | −.05974 [−.07075, −.04961] |
| Literal drawing | 19,799 / 772 | Class mix | .43185 | .36226 | −.06958 [−.08318, −.05684] |
| Literal drawing | 19,799 / 772 | Chemistry | .50775 | .36596 | −.14179 [−.17292, −.11223] |

Using the fixed blend's original full-append normalization adds
.00131/.00164 to its chemistry scores on the respective intersections.
The raw C2 truth-present intersection has 785 metric-key queries
(.91959 incumbent to .75180 fixed) and 718 literal queries
(.94064 to .81197). Each comparison uses both scores on identical
candidate keys. The native drawing witness is limited to the
archived K128 for which literal drawings are bound. These are
post-proposal comparisons and the incumbent is still reading its
original shelf feature values. It needs complete live features
and new within-slate features to rescore the entire append.

[Exact replay receipt](../../data/tmp/ranker_union_20261128/incumbent-shelf-replay/replay/manifest.json).

## 2026-11-28 · Before the component read

Using the verified literal-drawing intersection, check which
historical candidate evidence is missing from the native spectral
blend on C2 where the truth is already proposed. For each channel,
require finite archived values and restandardize the native scores
on those identical candidate rows. Report the standalone channel,
native, fixed equal-z sum with the channel, and full incumbent
logit, using paired C2 family draws. Predict E2E and Stage-1
inverse improve the native blend, with the inverse lift potentially
conflated with its archived W1 exposure. Treat old analogue/library
signals as historical comparisons. A gain cannot establish V4
fold-safe transfer. No new fit. Predict 5–35 CPU-s, lower bound
about 3 from literal drawing and score-tape reads, and .9–1.35 GiB
anon with a .65 GiB floor, two CPUs and 2.5G via cpujob.

## 2026-11-28 · Matched ranking and source read

The two C2 truth-present gaps remain after fixing the admitted
candidate sets. Fixed minus incumbent is −.16779
[−.19238, −.14311] on 785 metric-key queries and −.12867
[−.15260, −.10493] on 718 literal-drawing queries. The
common-shelf chemistry and class-weighted comparisons above
include all 1,713 queries, with zero reciprocal rank on
missing truths. The component estimates below are unweighted
conditional C2 comparisons.

| Historical component | C2 truth queries | Standalone | Native plus channel | Paired lift, 95% CI |
| --- | ---: | ---: | ---: | ---: |
| E2E v10.2 RAG | 718 | .84892 | .84324 | +.03127 [.01538, .04709] |
| E2E v10.2 no-RAG | 718 | .82428 | .82241 | +.01044 [−.00344, .02484] |
| TreeCross-v7b RAG | 718 | .80901 | .84166 | +.02969 [.01133, .04767] |
| Stage-1 inverse max | 718 | .69405 | .82424 | +.01227 [−.00745, .03266] |
| Stage-1 analogue max | 717 | .64364 | .79439 | −.01732 [−.03776, .00328] |
| Stage-1 analogue weighted mean | 717 | .67323 | .81464 | +.00294 [−.01818, .02291] |
| Stage-1 Forward likelihood | 718 | .80443 | .81741 | +.00544 [−.00461, .01556] |
| Archived Stage-2 Forward likelihood | 718 | .80722 | .80936 | −.00261 [−.00923, .00353] |
| Capped PubChem composite | 718 | .51640 | .84426 | +.03229 [.00834, .05553] |

Native is .81197 on 10,761 candidate rows for the complete
channels and .81171 on 10,741 rows for the analogue channels.
Full incumbent is .94064 and .94056, respectively. Each lift
compares its native pair with the same two likelihood z-scores
plus one equally weighted historical channel z-score. The
family resamples keep all scores on identical rows. No
individual addition closes more than about .032 of the .129
raw conditional gap. E2E and TreeCross RAG, plus archived
popularity, explain separate directions of useful signal under
this test. They may share which truth queries they rescue. The
fixed one-channel additions do not attribute the learned
incumbent's interactions. These historical channels inherit
their source exposure, and the read supplies no strict V4
qualification or matched wrong-spectrum gate.

CPU 28980 stopped when a TreeCross alias resolved to the path
recorded by the sealed replay. The retry uses the resolved
path lookup and validates the same content hash. CPU 28981
used 5.09 scoped CPU-s, 10 wall seconds and 1.14 GiB sampled
anon in the scope report. No additional fit ran. H2 stayed
sealed.

[Common-shelf and source receipt](../../data/tmp/ranker_union_20261128/incumbent-shelf-replay/compare/manifest.json).
