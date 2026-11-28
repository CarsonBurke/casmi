---
date: 2026-11-28
line: kaggle
arm: active-v8-noprov
status: completed
result: 'Frozen noprov with sparse clean K16 passes NP500 perm .08264/rho .09091, loses W1 chemistry −.00170 [−.00508,.00154] and fails H1/NP500 noninferiority. No release.'
topics: kaggle-serving, writer, neural-ranker, eval-protocol
parent: 2026-11-28_kaggle_active-v8-clean-writer.md
scratch: data/tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8/noprov-parent
---

## 2026-11-28: active-v8-noprov (kaggle)

Reopen the clean K16 candidate on the Stage2-v5.3 no-provenance
swap-clean parent after the capped-prior candidate failed both
NP500 thresholds. Keep the .518 v7-fix release as the shipping
control. First reproduce the archived NP500 pass from the exact
five native W1 K128 fold boosters and the original NP500 right
spread floors. Verify the expected right .66161, permuted .09761,
and common-key rho .08670 to report rounding. The historical fit
excludes Stage-1 and shelf flags and uses historical Writer PMI.
The artifact must preserve both the fold-fitted floors and the
unlabelled NP500 right calibration used by the archived guard.

Use the signed native W1 disjoint parent and official historical
NP500 lanes. This is one five-fold fit over about 219,000 W1 rows
and two 24,787-row prediction reads. Estimate 180–420 CPU-s,
including an analytic floor of about 140 CPU-s for the histogram
passes and 20 CPU-s for loading and feature packing. Reserve
four CPUs and 6 GiB host, with a 300 s wall cap. No GPU work
is needed to establish parent identity.

The old append has 22,528 novel W1 drawings. None has a finite
incumbent E2E, Forward, TreeCross, two-cut or legacy Writer PMI
value. A matched contrast with the unchanged noprov feature
contract needs those readers on the appended drawings.
Do not use clean Writer PMI as if it came from the legacy
checkpoint. Keep raw generation likelihood, formula-only prior,
and proposal rank out of the noprov feature contract.

Rehearse the whole private T4 release only after the assembled
recipe passes NP500 SwapGuard and held transfer. The approved
cap is 18,000 s. Its notebook is for benchmarking and cannot
be attached to a competition submission. H2 remains sealed.

### 2026-11-28: Historical pass reproduced

Job 29176 reconstructed 218,896 native drawing rows on all
1,713 W1 disjoint queries, with the archived family folds.
Its 52-feature parent reached W1 native OOF MRR@25 .43868.
The NP500 read reproduced .66161 right, .09761 permuted
and .08670 median rho to the historical report's precision.
The five fold fits, held reads and export used 63.58 CPU-s
and 2.59 GiB scoped peak anonymous memory.

Across the five fold boosters, Writer features have zero
splits. Measured two-cut support, its within-query gap and
its acquisition-level maximum each have splits (375, 273
and 1,256). E2E, Forward and TreeCross channels all have
nonzero splits. The archived W1 input had no legacy Writer
PMI and the zero split count confirms that matching this
frozen model requires no additional Writer scorer.
[Frozen parent receipt](../../data/tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8/noprov-parent/manifest.json)

Measure a sparse K16 append on each held W1 fold with the
same unchanged booster and normalization. This diagnostic
leaves the unavailable reader values null. Also compute the
oracle ceiling for an insertion policy that preserves the
parent's order. Give each newly reached truth rank one and
keep all original RR values otherwise. This ceiling does
not constrain a full comparative-reader rerank. Expect
10–35 CPU-s, including one scan of the signed shelf and
roughly 1.3 GiB host peak. Use four CPUs, 3 GiB and a 90 s cap.

Also measure an NP500 sparse guard on the same frozen
ensemble and fixed right-derived spread floors. Append only
the verified clean keys from the two existing physical issue
tapes. Readers for the original rows stay unchanged.
Use common-key median rho and the signed 500-query RR
denominator. Allow 8–25 CPU-s with a 7 CPU-s floor for
the two archive and issue reads, four CPUs, 5 GiB host
and a 70 s cap. This guard measures the missing-reader
mode only.

For a held transfer check, reuse the signed H1 K128 and
NP500 K64 parent shelves and issued offers. Compare the
unchanged noprov ensemble and its sparse append on the same
queries. Keep also the archived H1 control with the same
historical candidates. This is a read of existing features.
The analytic floor is two complete reader-table passes and
five booster predictions per arm. Reserve 6 GiB, four CPUs
and 90 s. Expect 15–45 CPU-s.

### 2026-11-28: Sparse append fails the weighted W1 contrast

Job 29178 applied the same five frozen boosters and
verified parent score parity on every original fold. Of
27,341 signed K16 offers, 23,375 added a key beyond native
K128. The previously audited count of 22,528 excludes every
key in the broader historical shelf. No new reader values
entered this sparse contrast.

| W1 disjoint weighting | Parent MRR@25 | Sparse K16 | Paired delta [95% family CI] |
| --- | ---: | ---: | ---: |
| Unweighted | .43868 | .44840 | +.00972 [.00759,.01179] |
| Chemistry | .41686 | .41516 | −.00170 [−.00508,.00154] |
| Board class mix | .42014 | .42845 | +.00831 [.00637,.01013] |

The 312 previously absent truth keys would yield an oracle
MRR@25 of .62082 unweighted, .47864 chemistry-weighted
and .58426 by board class mix if they all reached rank one
and the parent order were preserved. The weighted oracle
still trails the archived capped-prior shelf by .32919
[−.37576,−.27995] under chemistry and .05626
[−.08832,−.02476] under class mix.
[W1 sparse and oracle receipt](../../data/tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8/noprov-sparse/manifest.json)

The sparse NP500 replay passed both swap thresholds at
permuted .08264 and median rho .09091. Right MRR@25 fell
from .66161 to .64115. Adding null-reader rows changed
query-relative features and scores on the original candidates,
so no frozen order is assumed in the measured sparse result.
[Sparse SwapGuard receipt](../../data/tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8/noprov-sparse-guard.json)

### 2026-11-28: Held losses close the sparse fallback

Job 29183 compared the same frozen boosters on the paired
historical shelves. The held H1 frame stores acquisition
context without bag IDs. The read binds historical bag IDs
from its signed physical bridge.

| Panel and comparator | Parent MRR@25 | Sparse K16 | Paired delta [95% family CI] |
| --- | ---: | ---: | ---: |
| H1 frozen noprov, 154 queries | .29496 | .28269 | −.01228 [−.01823,−.00734] |
| H1 archived ranking, same historical shelf | .52220 | .28269 | −.23951 [−.29773,−.18314] |
| NP500 right frozen noprov, 500 queries | .66161 | .64115 | −.02046 [−.02674,−.01483] |

The H1 append reached zero additional truth keys. Both
held lower confidence bounds miss −.01. The weighted W1
comparison also fails the positive interval criterion.
The sparse fallback cannot advance to full T4 or competition
submission. A dense rerank would be a separate measured
contrast. Its E2E compares candidates jointly, so score both
the base and extended units under the same ordered context
policy. Forward, TreeCross and tight two-cut evidence need
fresh reads on the novel drawings. The private issuance-only
benchmark remains independent of this decision.
[Sparse held receipt](../../data/tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8/noprov-sparse-held.json) ·
[Held runner](../../data/tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8/read_noprov_sparse_held.py)
