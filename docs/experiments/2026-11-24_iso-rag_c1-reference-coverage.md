---
date: 2026-11-24
line: iso-rag
arm: c1-reference-coverage
status: completed
result: "Independent same-adduct truth-reference opportunities survive on 33/40 NP and 70/136 public W1 C1 bags, and 1,836/14,444 truth-present strict fit bags. Scope is candidate-conditioned opportunity, without a ranking read."
topics: library-matching, eval-protocol, shortcut-leakage, analogs
code: scripts/iso_rag/c1_census.py
scratch: data/tmp/iso_rag_20261124/c1-fit and data/tmp/iso_rag_20261124/c1-w1
---

## 2026-11-24 exact independent-reference opportunity

The [W1 copy audit](2026-11-19_legacy_mirror-audit-acquisition-copies-in-w1-s-training-and.md)
found a real entropy-truncation artifact in library features. The
[analog coverage read](2026-11-24_analog-ctx_guarded-coverage.md) excludes
all outer keys, so its analog bank cannot provide a same-key C1 signal.
The independent-reference inventory covers 40/40 NP and 120/136 public
W1 C1 queries before rebinding acquisition conventions. It overlaps
39 NP and 116 public nominated truths. On the 20,658 strict Stage 3 fit
bags, an initial same-owner, cross-collection public-role join found
3,027 potential C1 opportunities before copy closure.

Predict that 8–15% of strict fit bags retain some candidate-key reference,
and that fresh copy closure leaves same-key nominated truth support on
30–39 NP and 89–111 public C1 queries. Compare the counts before and
after actual containment-copy replay. Certify the physical native bag
and candidate row order, source collection, high resolution, same adduct
and polarity, precursor within 20 mDa, exact metric key, acquisition
independence and the signed role veto. Apply known exact and processed
copy components before replay. The W1-only inference allowback excludes
overlapping held panels, held series and all protected physical copies.
Labels are used only to count nominated truth support after pairing.

These candidate-conditioned pairs establish opportunity bounds. A
production reference slot is retrieved from spectra before reading the
candidate slate, and the present and ABSENT twins receive identical
donor slots. The fitted library branch and model-selection gate require
that separate blind roster and the eligible selection acquisitions.

Per lane: at most 8 million precursor-window comparisons for the scoped
copy replay, 2.19 million spectrum rows in the copy component map, one
candidate/reference metadata join, and one hash over the signed raw peak
payload, around 3.3 GB. This bounds the measurement floor at .012 CPU-h,
with expected .012–.032 CPU-h and .9–1.5 GiB peak anonymous. Use two
workers, 5 GiB including file pages, 125 s limit, zero GPU. The count-only
window pass establishes the scope before replay. No model fit or score.

## 2026-11-24 fit replay budget correction

The W1 job 25280 processed 7,608,255 precursor windows in 5.66 CPU-s
including the shared joins and digest checks. Fit job 25279 stopped before
containment scoring when its count-only pass found 48,713,225 windows
(1.19 GiB peak anon, 3.31 GiB with file pages). Fit contains substantially
more eligible reference scans and 54,996 distinct query scans. Set the fit
limit to 49 million windows against that measured count. The widened bound
adds no new physical rows to the experiment. Based on the W1 run and fit
preflight, allow .010–.035 CPU-h, about 1.25 GiB peak anon and a 4.5 GiB
cap with file pages. Keep the same fit output location and use a 75 s
command limit. The W1 result remains usable.

## 2026-11-24 observed opportunity

The fit replay left 724,613 compatible pairs across 44,986 candidate
rows. Exactly 1,836 of 14,444 truth-present bags retained a nominated
truth reference (12.71%, down from 1,905 before replay). A reference to
any candidate survived on 12,064 of 20,658 bags (58.40%, above the
registered 8–15% prediction). The excess comes from rivals with eligible
references. Training with reference presence as a score could favor
these rivals. The peak evidence must establish the match.

W1 retained 233,040 pairs across 8,603 candidate rows. The nominated
truth reference remained on 33/40 NP and 70/136 public C1 bags, unchanged
by the fresh containment replay. The public result misses the predicted
range. The older 116/136 public overlap used broader acquisition
eligibility than the high-resolution, exact-adduct, 20 mDa lane here.
The C1 evidence must combine with the spectral model on uncovered bags.
An inference release would use the registered independent C1 physical
reference allowlist. This broader opportunity census opens screened W1
keys across classes, so its C2/C3 same-key rows are outside that release
protocol.

The W1 job used 5.66 CPU-s, 1.09 GiB peak anonymous and 2.48 GiB peak
inclusive. The completed fit job 25284 used 7.34 CPU-s, 1.13 GiB peak
anonymous and 4.28 GiB peak inclusive. The count-limited replay made each
lane cheaper than forecast. These are exposure-qualified pair
opportunities within the documented reference census, without a
trained model or MRR measurement.

## 2026-11-24 Stage 3 selection qualification

The native list and its graph/edge payload now cover 20,658 bags and
861,758 candidate rows. Using the inherited 500 validation groups selects
1,601 native validation bags. All 4,300 distinct owner/acquisition
pairs in those bags belong to the sealed Omni-NP fit population.
The same split admits 470 validation identities as 2,417 Stage 3 fit
candidate rows. The strict integration preserves the inherited groups
and removes those fit rows. A separate checkpoint-selection roster
still needs acquisitions and series withheld from the frozen backbone.
An explicitly frozen update budget can support an outer comparison
once the guarded blind fit and outer donor rosters are bound. The
current census does not certify a production roster or a held-out
checkpoint selection.
