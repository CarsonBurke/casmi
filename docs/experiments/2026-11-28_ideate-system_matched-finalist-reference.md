---
date: 2026-11-28
line: ideate-system
arm: matched-finalist-reference
status: completed
result: 'W1 archive matched reference majority on exact native finalist pairs: 21/1,017 covered, 3 rescues and 3 demotions, C1/C2 contribution +.00095 [−.00097,.00383]. Query-domain sensitivity +.00119 [0,.00369], H1 0/82 coverage. Kill +.01 for this recipe.'
topics: library-matching, decision-layer-2q, eval-protocol
---

## 2026-11-28 · Prediction before reading

Intersect the archived native W1 and H1 top-two metric keys with the signed guard-closed reference comparison tape. Retain a known distinct same-formula finalist pair when the truth is a unique first or second key. Join the other finalist by exact key. Use the archived first available truth-reference and first rival-reference comparisons in donor cells matched on acquisition attributes. A win fraction greater than .5 supports the known truth; a fraction less than .5 supports its rival. Score the resulting rank change and leave ties or uncovered outcomes unchanged. Absence of a true key among the top two gives zero RR change even if a swap would occur. Count all owners. Pay special attention to an asymmetry in the archived assay: it can use a later true replicate if an earlier one is invalid. A prospective rule must choose one valid reference for each candidate symmetrically before comparison. Interpret this read as an archive diagnostic.

Report C1 and C2 separately and their .16/.45 raw board contributions. Report the subset with any query-domain match as an eligibility sensitivity, since per-cell scores for a strict domain recomputation are unavailable. The companion H1 test has a different incumbent slate and may have zero matched support. Predict W1 C1/C2 weighted right gain under .01 (P=.85), higher matched comparison coverage among the one-truth finalist subset in C1 than C2 (P=.90), and fewer than ten correct-first W1 demotions in the full 1,713-owner archive (P=.65). Kill this reproduced recipe for +.01 if the upper paired endpoint is below .01. No new analogue, fit, or search.

Floor two small exact-key joins, computing reciprocal-rank effects and one family resample. Forecast <3 CPU-s and <.4 GiB RSS. Zero fits/GPU, H2 sealed.

## 2026-11-28 · Positive and negative controls

| Cell | Same-formula pairs with truth as a unique finalist | Any paired reference comparisons | Rescues / demotions | Population delta |
| --- | ---: | ---: | ---: | ---: |
| W1 C1 | 46 | 3 | 1 / 0 | +.00746 |
| W1 C2 | 768 | 14 | 1 / 2 | −.00055 |
| Full 1,713 W1 | 1,017 | 21 | 3 / 3 | .00000 |
| H1 154 | 82 | 0 | 0 / 0 | .00000 |

W1 C1/C2 contribution is **+.00095 [−.00097,+.00383]** under the fixed .16/.45 class weights, paired 5,000 family bootstrap. The query-domain eligibility sensitivity leaves five W1 owners with any such matched cell and one rescue overall, yielding +.00119 [.00000,.00369] C1/C2. Its win fraction still includes the archived other-domain cells. Neither treatment qualifies as a prospective symmetric rule. The held truths determine which exact matched comparison is read, while the score difference would also be zero after swapping two wrong finalists.

All three preregistered conditions held. Brier .052 on this cycle. The interval rules out +.01 on this archive with the chosen reference predicate. Better matched measurements need a designed sampling study, and library-only condition coverage still has little leverage under this particular assay. This read used .15 CPU-s and .179 GiB RSS. [Pair score and source digests](../../data/tmp/ideate_system_20261128/finalist_ref.json) · [Reproducer](../../data/tmp/ideate_system_20261128/finalist_ref.py)

Failure locus: data. Full archive coverage for the same two finalists under the same reference protocol is about 2%, and a measured candidate can confidently support a wrong promotion. An oracle based on availability alone overstates the actual effect.
